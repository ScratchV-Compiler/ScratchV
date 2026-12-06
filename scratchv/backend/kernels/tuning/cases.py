# -*- coding: utf-8 -*-
"""形状的解析与随机抽取。

使用者有两种给法：

- **显式形状**：直接写出每个用例的完整形状；
- **区间随机**：给出每个维度的区间或候选集合，由本工具随机抽若干个用例。
  抽到的形状会打印出来，可以复现或手工改成显式形状。

没有任何默认规模表——区间必须由使用者给出。
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .problems import Conv2dCase, FwhtCase, SpgemmCase


@dataclass(frozen=True)
class RangeSpec:
    """一个维度的取值方式：闭区间（可带步长），或一组候选值。"""

    lo: int | None = None
    hi: int | None = None
    step: int = 1
    choices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.choices:
            if self.lo is not None or self.hi is not None:
                raise ValueError('区间和候选值只能给一种')
            if not self.choices:
                raise ValueError('候选值不能为空')
        else:
            if self.lo is None or self.hi is None:
                raise ValueError('区间需要同时给下界和上界')
            if self.lo > self.hi:
                raise ValueError(f'区间下界 {self.lo} 大于上界 {self.hi}')
            if self.step < 1:
                raise ValueError(f'步长必须 ≥ 1，收到 {self.step}')

    def values(self) -> list[int]:
        if self.choices:
            return list(self.choices)
        return list(range(self.lo, self.hi + 1, self.step))

    def sample(self, rng: random.Random) -> int:
        return rng.choice(self.values())

    def clip(self, low: int, high: int) -> 'RangeSpec':
        """把取值限制到 [low, high]；为空时报错。"""
        allowed = [v for v in self.values() if low <= v <= high]
        if not allowed:
            raise ValueError(
                f'取值 {self.describe()} 与允许范围 [{low}, {high}] 没有交集')
        return RangeSpec(choices=tuple(allowed))

    def describe(self) -> str:
        if self.choices:
            return ','.join(str(v) for v in self.choices)
        if self.step == 1:
            return f'{self.lo}:{self.hi}'
        return f'{self.lo}:{self.hi}:{self.step}'


def parse_range(text: str) -> RangeSpec:
    """解析 ``lo:hi``、``lo:hi:step`` 或 ``a,b,c``。"""
    text = text.strip()
    if not text:
        raise ValueError('空的范围表达式')
    if ':' in text:
        parts = [p.strip() for p in text.split(':')]
        if len(parts) not in (2, 3):
            raise ValueError(f'区间应写成 lo:hi 或 lo:hi:step，收到 {text!r}')
        try:
            nums = [int(p) for p in parts]
        except ValueError as exc:
            raise ValueError(f'区间里有非整数：{text!r}') from exc
        return RangeSpec(lo=nums[0], hi=nums[1],
                         step=nums[2] if len(nums) == 3 else 1)
    try:
        return RangeSpec(choices=tuple(int(p) for p in text.split(',') if p.strip()))
    except ValueError as exc:
        raise ValueError(f'候选值里有非整数：{text!r}') from exc


def parse_conv_shape(text: str) -> Conv2dCase:
    parts = [p.strip() for p in text.split(',')]
    if len(parts) != 6:
        raise ValueError(
            f'conv2d 形状应写成 batch,H,W,Cin,Cout,K，收到 {text!r}')
    try:
        nums = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f'conv2d 形状里有非整数：{text!r}') from exc
    return Conv2dCase(*nums)


def parse_spgemm_shape(text: str) -> SpgemmCase:
    parts = [p.strip() for p in text.split(',')]
    if len(parts) != 5:
        raise ValueError(
            f'spgemm 形状应写成 M,K,N,nnzA,nnzB，收到 {text!r}')
    try:
        nums = [int(p) for p in parts]
    except ValueError as exc:
        raise ValueError(f'spgemm 形状里有非整数：{text!r}') from exc
    return SpgemmCase(*nums)


def dedupe(cases: list) -> list:
    """去掉 label 重复的用例，保持原顺序。"""
    seen = set()
    out = []
    for case in cases:
        if case.label in seen:
            continue
        seen.add(case.label)
        out.append(case)
    return out


def fwht_random_cases(lo: int, hi: int, count: int,
                      rng: random.Random) -> list[FwhtCase]:
    powers = [p for p in (1 << k for k in range(0, 32)) if lo <= p <= hi]
    if not powers:
        raise ValueError(f'区间 {lo}:{hi} 里没有 2 的幂')
    if count <= len(powers):
        picked = rng.sample(powers, count)
    else:
        picked = [rng.choice(powers) for _ in range(count)]
    return [FwhtCase(n) for n in picked]


_CONV_KEYS = ('batch', 'H', 'W', 'Cin', 'Cout', 'K')


def conv2d_random_cases(ranges: dict[str, RangeSpec], count: int,
                        rng: random.Random) -> list[Conv2dCase]:
    missing = [k for k in _CONV_KEYS if k not in ranges]
    if missing:
        raise ValueError(
            '随机生成 conv2d 形状需要这些维度：' + ', '.join(_CONV_KEYS)
            + '；缺少：' + ', '.join(missing))
    cases = []
    for _ in range(count):
        cases.append(Conv2dCase(**{k: ranges[k].sample(rng) for k in _CONV_KEYS}))
    return dedupe(cases)


_SPGEMM_KEYS = ('M', 'K', 'N', 'nnzA', 'nnzB')


def spgemm_random_cases(ranges: dict[str, RangeSpec], count: int,
                        rng: random.Random) -> list[SpgemmCase]:
    missing = [k for k in _SPGEMM_KEYS if k not in ranges]
    if missing:
        raise ValueError(
            '随机生成 spgemm 形状需要这些维度：' + ', '.join(_SPGEMM_KEYS)
            + '；缺少：' + ', '.join(missing))
    cases = []
    for _ in range(count):
        M = ranges['M'].sample(rng)
        K = ranges['K'].sample(rng)
        N = ranges['N'].sample(rng)
        # nnz 不能超过矩阵容量；把区间夹到容量内再抽。
        nnzA = ranges['nnzA'].clip(0, M * K).sample(rng)
        nnzB = ranges['nnzB'].clip(0, K * N).sample(rng)
        cases.append(SpgemmCase(M, K, N, nnzA, nnzB))
    return dedupe(cases)
