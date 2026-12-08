# -*- coding: utf-8 -*-
"""fwht 调优小工具：生成、测量、扫参数。

三条命令：::

    # 1) 只生成 .s（不需要任何外部工具）
    python -m scratchv.backend.kernels.fwht_tune --emit fwht.s

    # 2) 测量：自己指定要测的 N（2 的幂）
    python -m scratchv.backend.kernels.fwht_tune --measure \
        --sizes 64,256,1024 --set radix=16 --set unroll=8

    # 3) 测量：给区间，由本工具随机抽几个 N
    python -m scratchv.backend.kernels.fwht_tune --measure \
        --size-range 64:2048 --count 5

    # 扫参数（按「逐点相对损失」排序）
    python -m scratchv.backend.kernels.fwht_tune --sizes 64,256,1024 \
        --sweep radix=4,8,16 --sweep unroll=4,8,16

测量全部在本机完成：本包自己生成输入、编译、用 qemu 仿真、对答案、统计
``cost = 指令数 + 15 × (d_miss + i_miss)``。需要本机有 clang（RISC-V 目标）、
qemu-riscv32 和 gcc；缓存插件缺失时会自动构建一次（见 tuning/plugin/build.sh）。
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
from dataclasses import replace

from scratchv.backend.kernels.bodies.fwht import FwhtConfig
from scratchv.backend.kernels.pipeline import build_program
from scratchv.backend.kernels.tuning import Bench, FwhtCase, regions
from scratchv.backend.kernels.tuning.cases import fwht_random_cases
from scratchv.backend.kernels.tuning.sweep import (emit_command,
                                                   parse_grid,
                                                   parse_overrides,
                                                   print_rows,
                                                   rank_records)


def _config_from(cfg: FwhtConfig, overrides: dict) -> FwhtConfig:
    return replace(cfg, **overrides)


def _fmt(cfg: FwhtConfig) -> str:
    return (f'radix={cfg.radix:<2} u={cfg.unroll:<2} bu={cfg.block_unroll:<2} '
            f'pad={cfg.text_pad:<3} al={cfg.data_align:<2} cp={cfg.code_pad:<3}')


def _config_dict(cfg: FwhtConfig) -> dict:
    return {k: getattr(cfg, k) for k in FwhtConfig.__dataclass_fields__}


def _build_cases(args, ap) -> list[FwhtCase]:
    cases = []
    if args.sizes:
        try:
            cases += [FwhtCase(int(x)) for x in args.sizes.split(',') if x.strip()]
        except ValueError as exc:
            ap.error(str(exc))
    if args.size_range:
        lo, _, hi = args.size_range.partition(':')
        try:
            cases += fwht_random_cases(int(lo), int(hi), args.count,
                                       random.Random(args.seed))
        except ValueError as exc:
            ap.error(str(exc))
    return cases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='fwht 生成 / 测量 / 扫参（本机自包含）')
    ap.add_argument('--emit', metavar='FILE', help='把生成的 .s 写到 FILE')
    ap.add_argument('--set', action='append', default=[], metavar='K=V',
                    help='设置一个开关，可重复')
    ap.add_argument('--measure', action='store_true',
                    help='测量 --set 指定的参数（不给则用默认值）')
    ap.add_argument('--sweep', action='append', default=[], metavar='K=V1,V2',
                    help='扫一个开关，可重复')
    ap.add_argument('--sizes', default=None,
                    help='逗号分隔的 N（2 的幂），如 64,256,1024')
    ap.add_argument('--size-range', default=None, metavar='LO:HI',
                    help='N 的区间（只取 2 的幂），配合 --count 随机抽取')
    ap.add_argument('--count', type=int, default=5,
                    help='--size-range 抽多少个用例，默认 5')
    ap.add_argument('--json', metavar='FILE', help='把逐点结果存成 JSON')
    ap.add_argument('--best', metavar='FILE',
                    help='把扫描最优的配置存成 JSON')
    ap.add_argument('--detail', action='store_true',
                    help='扫描时额外打印每个配置的逐点明细')
    ap.add_argument('--profile', action='store_true',
                    help='按代码段统计动态指令数与 L1 未命中（需要 qemu '
                         '单步、缓存插件和 llvm-objdump，比正常测量慢）')
    ap.add_argument('--top', type=int, default=8, metavar='N',
                    help='剖析时列出最热的 N 条指令（带未命中），默认 8')
    ap.add_argument('--annotate', metavar='FILE',
                    help='把每条指令的执行次数和缓存未命中标回 .s 行尾并'
                         '写到 FILE（自动开启 --profile，只能给一个尺寸；'
                         '给多个时剖析照常但不写文件）')
    ap.add_argument('--seed', type=int, default=1,
                    help='输入与随机形状的种子，默认 1')
    args = ap.parse_args(argv)
    if args.annotate:
        args.profile = True

    fields = FwhtConfig.__dataclass_fields__
    defaults = _config_dict(FwhtConfig())
    base = _config_from(FwhtConfig(), parse_overrides(args.set, fields))

    if args.emit:
        text = build_program('fwht', config=_config_dict(base))
        with open(args.emit, 'w', encoding='utf-8') as f:
            f.write(text)
        print(f'已写出 {os.path.abspath(args.emit)}（{_fmt(base)}）')

    if not args.measure and not args.sweep and not args.profile:
        if not args.emit:
            ap.error('至少给一个 --emit / --measure / --sweep / --profile')
        return 0

    cases = _build_cases(args, ap)
    if not cases:
        ap.error('测量/剖析需要 --sizes 或 --size-range')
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
                build_program('fwht', config=_config_dict(cfg)))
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
            c = FwhtConfig(**r['config'])
            print(f'  {i:<4} {_fmt(c):<42} {r["total_cost"]:<10} '
                  f'{r["sum_rel"]:<7.3f} {r["worst_rel"]:.3f}')

        print('\n每个用例在本次扫描里的最优：')
        for label in bench.labels:
            ok = [r for r in records if r['rows'][label]['ok']]
            if not ok:
                print(f'  {label:<24} 全部失败')
                continue
            best = min(ok, key=lambda r: r['rows'][label]['cost'])
            c = FwhtConfig(**best['config'])
            print(f'  {label:<24} cost={best["rows"][label]["cost"]:<8} {_fmt(c)}')

        if ranked:
            print(f'\n推荐配置：{_fmt(FwhtConfig(**ranked[0]["config"]))}')
            print('生成命令：' + emit_command(
                'fwht', ranked[0]['config'], defaults))
            if args.best:
                with open(args.best, 'w', encoding='utf-8') as f:
                    json.dump(ranked[0]['config'], f, ensure_ascii=False, indent=2)
                print(f'最优配置已写入 {os.path.abspath(args.best)}')
        else:
            print('\n没有配置在所有用例上都通过，无法推荐生成命令。')
        if args.json:
            with open(args.json, 'w', encoding='utf-8') as f:
                json.dump({'sizes': bench.labels,
                           'records': [{'config': r['config'], 'rows': r['rows']}
                                       for r in records]},
                          f, ensure_ascii=False, indent=2)
            print(f'逐点结果已写入 {os.path.abspath(args.json)}')
        if args.profile:
            print('\n扫描模式不做逐段剖析（--profile 只用于单组参数）')
        return 0

    text = build_program('fwht', config=_config_dict(base))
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
                ap.error('--annotate 一次只能配一个尺寸，请用 --sizes 给一个 N')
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
          f'{emit_command("fwht", _config_dict(base), defaults)}')
    return 1 if bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
