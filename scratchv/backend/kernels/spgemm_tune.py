# -*- coding: utf-8 -*-
"""spgemm 调优小工具：生成、测量、扫参数。

spgemm 的规模是一组形状 ``M,K,N,nnzA,nnzB``（A 是 M×K，B 是 K×N）。::

    # 1) 只生成 .s
    python -m scratchv.backend.kernels.spgemm_tune --emit spgemm.s

    # 2) 测量：显式给形状（可重复，或用分号隔开多组）
    python -m scratchv.backend.kernels.spgemm_tune --measure \
        --shapes 8,8,8,32,32 --shapes 16,16,16,96,96

    # 3) 测量：给每个维度的区间/候选值，由本工具随机抽形状
    python -m scratchv.backend.kernels.spgemm_tune --measure \
        --shape-range M=4:32 --shape-range K=4:32 --shape-range N=4:64 \
        --shape-range nnzA=8:512 --shape-range nnzB=8:1024 --count 5

测量在本机完成，计分口径 ``cost = 指令数 + 15 × (d_miss + i_miss)``。
调完参数后加 ``--profile`` 可按代码段看热点，``--annotate`` 把执行次数和
未命中标回 .s。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
from dataclasses import replace

from scratchv.backend.kernels.bodies.spgemm import SpgemmConfig
from scratchv.backend.kernels.pipeline import build_program
from scratchv.backend.kernels.tuning import Bench, regions
from scratchv.backend.kernels.tuning.cases import (parse_range,
                                                   parse_spgemm_shape,
                                                   spgemm_random_cases)
from scratchv.backend.kernels.tuning.sweep import (emit_command,
                                                   parse_grid,
                                                   parse_overrides,
                                                   print_rows,
                                                   rank_records)


def _config_from(cfg: SpgemmConfig, overrides: dict) -> SpgemmConfig:
    return replace(cfg, **overrides)


def _fmt(cfg: SpgemmConfig) -> str:
    return (f'bb={cfg.b_build} sr={cfg.short_row} zu={cfg.zero_unroll} '
            f'ar={cfg.a_row_reuse} tp={cfg.text_pad} al={cfg.data_align} '
            f'cp={cfg.code_pad}')


def _config_dict(cfg: SpgemmConfig) -> dict:
    return {k: getattr(cfg, k) for k in SpgemmConfig.__dataclass_fields__}


def _build_cases(args, ap) -> list:
    cases = []
    for item in args.shapes:
        for part in item.split(';'):
            if part.strip():
                try:
                    cases.append(parse_spgemm_shape(part))
                except ValueError as exc:
                    ap.error(str(exc))
    if args.shape_range:
        ranges = {}
        for item in args.shape_range:
            key, sep, val = item.partition('=')
            if not sep:
                ap.error(f'--shape-range 要写成 维度=区间，收到 {item!r}')
            try:
                ranges[key.strip()] = parse_range(val)
            except ValueError as exc:
                ap.error(str(exc))
        try:
            cases += spgemm_random_cases(ranges, args.count,
                                         random.Random(args.seed))
        except ValueError as exc:
            ap.error(str(exc))
    return cases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='spgemm 生成 / 测量 / 扫参（本机自包含）')
    ap.add_argument('--emit', metavar='FILE', help='把生成的 .s 写到 FILE')
    ap.add_argument('--set', action='append', default=[], metavar='K=V',
                    help='设置一个开关，可重复')
    ap.add_argument('--measure', action='store_true',
                    help='测量 --set 指定的参数（不给则用默认值）')
    ap.add_argument('--sweep', action='append', default=[], metavar='K=V1,V2',
                    help='扫一个开关，可重复')
    ap.add_argument('--shapes', action='append', default=[], metavar='SHAPE',
                    help='显式形状 M,K,N,nnzA,nnzB；可重复或用分号隔开')
    ap.add_argument('--shape-range', action='append', default=[],
                    metavar='KEY=SPEC',
                    help='维度的区间 lo:hi 或候选值 a,b,c；五个维度都要给')
    ap.add_argument('--count', type=int, default=5,
                    help='--shape-range 抽多少个形状，默认 5')
    ap.add_argument('--json', metavar='FILE', help='把逐点结果存成 JSON')
    ap.add_argument('--best', metavar='FILE', help='把扫描最优的配置存成 JSON')
    ap.add_argument('--detail', action='store_true', help='扫描时打印逐点明细')
    ap.add_argument('--profile', action='store_true',
                    help='按代码段统计动态指令数与 L1 未命中（需要 qemu '
                         '单步、缓存插件和 llvm-objdump，比正常测量慢）')
    ap.add_argument('--top', type=int, default=8, metavar='N',
                    help='剖析时列出最热的 N 条指令（带未命中），默认 8')
    ap.add_argument('--annotate', metavar='FILE',
                    help='把每条指令的执行次数和缓存未命中标回 .s 行尾并'
                         '写到 FILE（自动开启 --profile，只能给一个形状；'
                         '给多个时剖析照常但不写文件）')
    ap.add_argument('--seed', type=int, default=1,
                    help='输入与随机形状的种子，默认 1')
    args = ap.parse_args(argv)
    if args.annotate:
        args.profile = True

    fields = SpgemmConfig.__dataclass_fields__
    defaults = _config_dict(SpgemmConfig())
    base = _config_from(SpgemmConfig(), parse_overrides(args.set, fields))

    if args.emit:
        text = build_program('spgemm', config=_config_dict(base))
        with open(args.emit, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f'已写出 {os.path.abspath(args.emit)}（{_fmt(base)}）')

    if not args.measure and not args.sweep and not args.profile:
        if not args.emit:
            ap.error('至少给一个 --emit / --measure / --sweep / --profile')
        return 0

    cases = _build_cases(args, ap)
    if not cases:
        ap.error('测量需要 --shapes 或 --shape-range')
    bench = Bench(cases, seed=args.seed)
    print('用例：' + ', '.join(bench.labels))

    if args.sweep:
        grid = parse_grid(args.sweep, fields)
        keys = list(grid)
        records = []
        combos = list(itertools.product(*grid.values()))
        print(f'扫描 {len(combos)} 组参数 × {len(bench.labels)} 个用例…')
        for idx, combo in enumerate(combos, 1):
            over = dict(zip(keys, combo))
            cfg = _config_from(base, over)
            rows = bench.measure_text(
                build_program('spgemm', config=_config_dict(cfg)))
            records.append({'config': _config_dict(cfg), 'rows': rows})
            bad = [label for label in bench.labels if not rows[label]['ok']]
            status = f'失败 {bad}' if bad else 'ok'
            print(f'  [{idx}/{len(combos)}] {_fmt(cfg)}  {status}')
            if args.detail:
                print_rows(bench.labels, rows)

        ranked = rank_records(records, bench.labels)
        print('\n按「总相对损失 → 最坏一个用例」排序：')
        print('  排名  配置                                       总cost     总和    最坏')
        for i, r in enumerate(ranked, 1):
            c = SpgemmConfig(**r['config'])
            print(f'  {i:<4} {_fmt(c):<42} {r["total_cost"]:<10} '
                  f'{r["sum_rel"]:<7.3f} {r["worst_rel"]:.3f}')

        print('\n每个用例在本次扫描里的最优：')
        for label in bench.labels:
            ok = [r for r in records if r['rows'][label]['ok']]
            if not ok:
                print(f'  {label:<32} 全部失败')
                continue
            best = min(ok, key=lambda r: r['rows'][label]['cost'])
            print(f'  {label:<32} cost={best["rows"][label]["cost"]:<9} '
                  f'{_fmt(SpgemmConfig(**best["config"]))}')

        if ranked:
            print(f'\n推荐配置：{_fmt(SpgemmConfig(**ranked[0]["config"]))}')
            print('生成命令：' + emit_command(
                'spgemm', ranked[0]['config'], defaults))
            if args.best:
                with open(args.best, 'w', encoding='utf-8') as f:
                    json.dump(ranked[0]['config'], f, ensure_ascii=False, indent=2)
                print(f'最优配置已写入 {os.path.abspath(args.best)}')
        else:
            print('\n没有配置在所有用例上都通过，无法推荐生成命令。')
        if args.json:
            with open(args.json, 'w', encoding='utf-8') as f:
                json.dump({'shapes': bench.labels,
                           'records': [{'config': r['config'], 'rows': r['rows']}
                                       for r in records]},
                          f, ensure_ascii=False, indent=2)
            print(f'逐点结果已写入 {os.path.abspath(args.json)}')
        if args.profile:
            print('\n扫描模式不做逐段剖析（--profile 只用于单组参数）')
        return 0

    text = build_program('spgemm', config=_config_dict(base))
    rows = {}
    bad = []
    if args.measure:
        print(f'测量：{_fmt(base)}')
        rows = bench.measure_text(text)
        print_rows(bench.labels, rows)
        bad = [label for label in bench.labels if not rows[label]['ok']]
        if not bad:
            print(f'合计 cost = '
                  f'{sum(rows[label]["cost"] for label in bench.labels)}')
        if args.json:
            with open(args.json, 'w', encoding='utf-8') as f:
                json.dump({'config': _config_dict(base), 'rows': rows},
                          f, ensure_ascii=False, indent=2)

    if args.profile:
        profiles = bench.profile_text(text, top=max(1, args.top))
        print(f'\n逐段剖析（{_fmt(base)}）：')
        for label in bench.labels:
            prof = profiles[label]
            print('\n'.join(regions.format_report(
                label, prof, rows.get(label))))
            print()
            if 'error' in prof and label not in bad:
                bad.append(label)

        if args.annotate:
            if len(bench.labels) != 1:
                ap.error('--annotate 一次只能配一个形状，请用 --shapes 给一个')
            label = bench.labels[0]
            annotated, err = bench.annotate_text(text, label)
            if annotated is None:
                print(f'标注失败：{err}')
                if label not in bad:
                    bad.append(label)
            else:
                with open(args.annotate, 'w', encoding='utf-8') as f:
                    f.write(annotated)
                print(f'已写出带执行次数和类型标注的 .s：'
                      f'{os.path.abspath(args.annotate)}')

    print(f'\n生成命令（当前配置）：'
          f'{emit_command("spgemm", _config_dict(base), defaults)}')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
