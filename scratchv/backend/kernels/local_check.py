# -*- coding: utf-8 -*-
"""用任意 .s 跑一组用例：生成输入 → qemu 仿真 → 对答案 → 统计代价。

全部在本机完成，不读取任何外部规模表。用例由使用者给出：显式形状，或
区间 + 随机抽取。

用法::

    # fwht：显式给 N
    python3 -m scratchv.backend.kernels.local_check \
        --problem fwht --asm fwht.s --sizes 64,256,1024

    # conv2d：显式给形状
    python3 -m scratchv.backend.kernels.local_check \
        --problem conv2d --asm conv2d.s --shapes 1,8,8,4,8,3

    # spgemm：给区间随机抽 3 个形状
    python3 -m scratchv.backend.kernels.local_check \
        --problem spgemm --asm spgemm.s \
        --shape-range M=8:24 --shape-range K=8:24 --shape-range N=8:32 \
        --shape-range nnzA=16:256 --shape-range nnzB=16:512 --count 3

    # 把输入/期望输出存成裸二进制
    python3 -m scratchv.backend.kernels.local_check \
        --problem conv2d --asm conv2d.s --shapes 1,8,8,4,8,3 \
        --dump-dir /tmp/conv_data
"""
from __future__ import annotations

import argparse
import json
import os
import random

from scratchv.backend.kernels.tuning import Bench, FwhtCase
from scratchv.backend.kernels.tuning.cases import (conv2d_random_cases,
                                                   fwht_random_cases,
                                                   parse_conv_shape,
                                                   parse_range,
                                                   parse_spgemm_shape,
                                                   spgemm_random_cases)


def _parse_kv_ranges(items, ap) -> dict:
    ranges = {}
    for item in items:
        key, sep, val = item.partition('=')
        if not sep:
            ap.error(f'--shape-range 要写成 维度=区间，收到 {item!r}')
        try:
            ranges[key.strip()] = parse_range(val)
        except ValueError as exc:
            ap.error(str(exc))
    return ranges


def _build_cases(args, ap) -> list:
    cases = []
    rng = random.Random(args.seed)

    if args.problem == 'fwht':
        if args.sizes:
            try:
                cases += [FwhtCase(int(x)) for x in args.sizes.split(',')
                          if x.strip()]
            except ValueError as exc:
                ap.error(str(exc))
        if args.size_range:
            lo, _, hi = args.size_range.partition(':')
            try:
                cases += fwht_random_cases(int(lo), int(hi), args.count, rng)
            except ValueError as exc:
                ap.error(str(exc))
        if args.shapes or args.shape_range:
            ap.error('fwht 用 --sizes / --size-range，不用 --shapes')
        return cases

    if args.sizes or args.size_range:
        ap.error(f'{args.problem} 用 --shapes / --shape-range，不用 --sizes')

    parse_shape = (parse_conv_shape if args.problem == 'conv2d'
                   else parse_spgemm_shape)
    for item in args.shapes:
        for part in item.split(';'):
            if part.strip():
                try:
                    cases.append(parse_shape(part))
                except ValueError as exc:
                    ap.error(str(exc))

    if args.shape_range:
        ranges = _parse_kv_ranges(args.shape_range, ap)
        try:
            if args.problem == 'conv2d':
                cases += conv2d_random_cases(ranges, args.count, rng)
            else:
                cases += spgemm_random_cases(ranges, args.count, rng)
        except ValueError as exc:
            ap.error(str(exc))
    return cases


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description='本机跑任意 .s：生成数据 + qemu 仿真 + 对答案')
    ap.add_argument('--problem', required=True,
                    choices=('fwht', 'conv2d', 'spgemm'))
    ap.add_argument('--asm', required=True, help='要测的 .s 文件')
    ap.add_argument('--sizes', help='fwht：逗号分隔的 N，如 64,256,1024')
    ap.add_argument('--size-range', metavar='LO:HI',
                    help='fwht：N 的区间（只取 2 的幂），配合 --count')
    ap.add_argument('--shapes', action='append', default=[], metavar='SHAPE',
                    help='conv2d/spgemm：显式形状，可重复或用分号隔开')
    ap.add_argument('--shape-range', action='append', default=[],
                    metavar='KEY=SPEC',
                    help='conv2d/spgemm：维度的区间或候选值')
    ap.add_argument('--count', type=int, default=5,
                    help='区间随机抽多少个用例，默认 5')
    ap.add_argument('--seed', type=int, default=1,
                    help='输入与随机形状的种子，默认 1')
    ap.add_argument('--dump-dir',
                    help='把每个用例的输入/期望输出存成裸二进制')
    ap.add_argument('--json', dest='json_path', help='把逐点结果存成 JSON')
    args = ap.parse_args(argv)

    if not os.path.isfile(args.asm):
        raise SystemExit(f'找不到 .s 文件：{args.asm}')

    cases = _build_cases(args, ap)
    if not cases:
        raise SystemExit('没有用例：用 --sizes / --shapes / 区间参数指定')

    bench = Bench(cases, seed=args.seed)
    print(f'题目 {args.problem}；提交文件 {args.asm}')
    print('用例：' + ', '.join(bench.labels))

    rows = bench.measure_file(args.asm)
    print('  用例                                 结果   instr      d_miss  i_miss  cost')
    results = []
    any_bad = False
    for label in bench.labels:
        r = rows[label]
        if r['ok']:
            print(f'  {label:<36} PASS   {r["instructions"]:<10} '
                  f'{r["d_miss"]:<7} {r["i_miss"]:<7} {r["cost"]}')
        elif r.get('correct'):
            print(f'  {label:<36} PASS   （未统计：{r["error"]}）')
        else:
            print(f'  {label:<36} 失败：{r["error"]}')
            any_bad = True
        results.append({'case': label, **r})

        if args.dump_dir:
            for path in bench.dump_case(label, args.dump_dir):
                print(f'    已写出 {os.path.abspath(path)}')

    good = [r for r in results if r.get('ok')]
    if good:
        print(f'合计 cost = {sum(r["cost"] for r in good)}')

    if args.dump_dir:
        meta = {'problem': args.problem, 'seed': args.seed,
                'cases': bench.labels,
                'note': 'input_<slug>.bin 是 a0 指向的输入张量（小端 4 字节/'
                        '元素，float 用 IEEE-754，int 用有符号 32 位）；'
                        'expected_<slug>.bin 是 a1 应写出的输出。'}
        with open(os.path.join(args.dump_dir, 'meta.json'), 'w',
                  encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    if args.json_path:
        with open(args.json_path, 'w', encoding='utf-8') as f:
            json.dump({'problem': args.problem, 'seed': args.seed,
                       'asm': args.asm, 'rows': results},
                      f, ensure_ascii=False, indent=2)
        print(f'逐点结果已写入 {os.path.abspath(args.json_path)}')
    return 1 if any_bad else 0


if __name__ == '__main__':
    raise SystemExit(main())
