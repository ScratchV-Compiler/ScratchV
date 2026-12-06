# -*- coding: utf-8 -*-
"""本地调优用的题目定义：形状、内存布局、输入生成、参考实现。

这里只写题目本身公开的东西：输入格式、数值语义、输出形状和计分口径。
**没有任何规模表**——每个用例的形状由使用者显式给出，或由 `cases` 在给定
区间内随机抽取。输入完全由本文件生成，参考结果也在这里算。

计分口径：``cost = 动态指令数 + 15 × (d_miss + i_miss)``。
"""

from __future__ import annotations

import random
import struct
from dataclasses import dataclass

# 保护区大小：任一 guard 区非零即视为越界写。
GUARD_BYTES = 256

# 每次缓存未命中的代价（与计分口径一致）。
MISS_PENALTY = 15

ENTRY_SYMBOL = 'cnn_entry'

# 浮点输入的取值范围。
FLOAT_MIN = -1.0
FLOAT_MAX = 1.0

RTOL = 1e-4


def f32(x: float) -> float:
    """把值取整到 IEEE-754 单精度（等价于 `fmul.s`/`fadd.s` 的结果）。"""
    return struct.unpack('<f', struct.pack('<f', x))[0]


def _layout(workspace_bytes: int, out_elems: int) -> dict:
    guard = GUARD_BYTES
    out_bytes = out_elems * 4
    guard_lo = (0, guard)
    workspace = (guard, workspace_bytes)
    guard_mid = (guard + workspace_bytes, guard)
    output = (guard + workspace_bytes + guard, out_bytes)
    guard_hi = (guard + workspace_bytes + guard + out_bytes, guard)
    return {
        'guard_lo': guard_lo,
        'workspace': workspace,
        'guard_mid': guard_mid,
        'output': output,
        'guard_hi': guard_hi,
        'total': guard + workspace_bytes + guard + out_bytes + guard,
        'stack_top': guard + workspace_bytes,
    }


@dataclass(frozen=True)
class FwhtCase:
    """一维哈达玛变换：N 个 float32 进、N 个出，N 是 2 的幂。"""

    n: int

    kernel = 'fwht'
    march = 'rv32imf'
    entry_symbol = ENTRY_SYMBOL

    def __post_init__(self) -> None:
        if self.n < 1 or self.n & (self.n - 1):
            raise ValueError(f'fwht 的 N 必须是 2 的幂，收到 {self.n}')

    @property
    def label(self) -> str:
        return f'N={self.n}'

    @property
    def slug(self) -> str:
        return f'N{self.n}'

    @property
    def in_elems(self) -> int:
        return self.n

    @property
    def out_elems(self) -> int:
        return self.n

    @property
    def workspace_bytes(self) -> int:
        return max(1024, 8 * self.n)

    @property
    def rtol(self) -> float:
        return RTOL

    @property
    def atol(self) -> float:
        # 全抵消时相对误差失去意义，绝对容差放宽。
        return 1e-3

    def layout(self) -> dict:
        return _layout(self.workspace_bytes, self.out_elems)

    def describe(self) -> str:
        return f'N={self.n}'

    def make_input(self, rng: random.Random) -> list:
        return [f32(rng.uniform(FLOAT_MIN, FLOAT_MAX)) for _ in range(self.n)]

    def reference(self, values: list) -> list:
        """正向 FWHT：逐级 u+v / u-v，每次取整到 float32。"""
        if len(values) != self.n:
            raise ValueError(f'输入长度应为 {self.n}，实际 {len(values)}')
        a = list(values)
        span = 1
        while span < self.n:
            for i in range(0, self.n, 2 * span):
                for j in range(span):
                    u = a[i + j]
                    v = a[i + j + span]
                    a[i + j] = f32(u + v)
                    a[i + j + span] = f32(u - v)
            span <<= 1
        return a


@dataclass(frozen=True)
class Conv2dCase:
    """二维直接卷积：SAME padding、stride 1。

    输入 = [batch,H,W,Cin,Cout,K](int32) ++ 特征图(float32) ++ 权重(float32)；
    输出 = [b][oc][oh][ow]，行主序。
    """

    batch: int
    H: int
    W: int
    Cin: int
    Cout: int
    K: int

    kernel = 'conv2d'
    march = 'rv32imf'
    entry_symbol = ENTRY_SYMBOL

    def __post_init__(self) -> None:
        for name, value in (('batch', self.batch), ('H', self.H), ('W', self.W),
                            ('Cin', self.Cin), ('Cout', self.Cout),
                            ('K', self.K)):
            if value < 1:
                raise ValueError(f'conv2d 的 {name} 必须 ≥ 1，收到 {value}')
        if self.K % 2 == 0:
            raise ValueError(f'conv2d 的 K 必须是奇数（SAME padding），收到 {self.K}')

    @property
    def label(self) -> str:
        return f'{self.batch}x{self.H}x{self.W}x{self.Cin}x{self.Cout}x{self.K}'

    @property
    def slug(self) -> str:
        return (f'b{self.batch}_H{self.H}_W{self.W}_Cin{self.Cin}'
                f'_Cout{self.Cout}_K{self.K}')

    @property
    def n(self) -> int:
        """ABI 的 a2：特征图元素数 batch·H·W·Cin。"""
        return self.batch * self.H * self.W * self.Cin

    @property
    def in_elems(self) -> int:
        return (6 + self.batch * self.H * self.W * self.Cin
                + self.Cout * self.Cin * self.K * self.K)

    @property
    def out_elems(self) -> int:
        return self.batch * self.Cout * self.H * self.W

    @property
    def workspace_bytes(self) -> int:
        return max(8192, 8 * self.in_elems)

    @property
    def rtol(self) -> float:
        return RTOL

    @property
    def atol(self) -> float:
        return 1e-4

    def layout(self) -> dict:
        return _layout(self.workspace_bytes, self.out_elems)

    def describe(self) -> str:
        return f'batch={self.batch} H={self.H} W={self.W} Cin={self.Cin} Cout={self.Cout} K={self.K}'

    def make_input(self, rng: random.Random) -> list:
        header = [self.batch, self.H, self.W, self.Cin, self.Cout, self.K]
        feat = [f32(rng.uniform(FLOAT_MIN, FLOAT_MAX))
                for _ in range(self.batch * self.H * self.W * self.Cin)]
        wt = [f32(rng.uniform(FLOAT_MIN, FLOAT_MAX))
              for _ in range(self.Cout * self.Cin * self.K * self.K)]
        return header + feat + wt

    def reference(self, values: list) -> list:
        """2D 直接卷积；乘、加各取整一次到 float32。"""
        if len(values) != self.in_elems:
            raise ValueError(f'输入长度应为 {self.in_elems}，实际 {len(values)}')
        batch, H, W, Cin, Cout, K = (self.batch, self.H, self.W,
                                     self.Cin, self.Cout, self.K)
        off = 6
        feat = values[off:off + batch * H * W * Cin]
        off += batch * H * W * Cin
        wt = values[off:off + Cout * Cin * K * K]
        pad = K // 2

        out = []
        for b in range(batch):
            for oc in range(Cout):
                for oh in range(H):
                    for ow in range(W):
                        acc = 0.0
                        for c in range(Cin):
                            for kh in range(K):
                                ih = oh - pad + kh
                                if ih < 0 or ih >= H:
                                    continue
                                for kw in range(K):
                                    iw = ow - pad + kw
                                    if iw < 0 or iw >= W:
                                        continue
                                    x = feat[((b * H + ih) * W + iw) * Cin + c]
                                    w = wt[((oc * Cin + c) * K + kh) * K + kw]
                                    acc = f32(acc + f32(x * w))
                        out.append(f32(acc))
        return out


@dataclass(frozen=True)
class SpgemmCase:
    """COO 稀疏矩阵乘稀疏矩阵：C = A·B。

    输入 = [M,K,N,nnzA,nnzB](int32)
           ++ rowA[nnzA] ++ colA[nnzA] ++ valA[nnzA]
           ++ rowB[nnzB] ++ colB[nnzB] ++ valB[nnzB]；
    输出 = 稠密 C[M*N]，行主序。
    """

    M: int
    K: int
    N: int
    nnzA: int
    nnzB: int

    kernel = 'spgemm'
    march = 'rv32imf'
    entry_symbol = ENTRY_SYMBOL

    def __post_init__(self) -> None:
        for name, value in (('M', self.M), ('K', self.K), ('N', self.N)):
            if value < 1:
                raise ValueError(f'spgemm 的 {name} 必须 ≥ 1，收到 {value}')
        if not 0 <= self.nnzA <= self.M * self.K:
            raise ValueError(
                f'nnzA 必须在 [0, M*K={self.M * self.K}] 内，收到 {self.nnzA}')
        if not 0 <= self.nnzB <= self.K * self.N:
            raise ValueError(
                f'nnzB 必须在 [0, K*N={self.K * self.N}] 内，收到 {self.nnzB}')

    @property
    def label(self) -> str:
        return f'{self.M}x{self.K}x{self.N},nnzA={self.nnzA},nnzB={self.nnzB}'

    @property
    def slug(self) -> str:
        return (f'M{self.M}_K{self.K}_N{self.N}'
                f'_nnzA{self.nnzA}_nnzB{self.nnzB}')

    @property
    def n(self) -> int:
        """ABI 的 a2：总非零元个数 nnzA + nnzB。"""
        return self.nnzA + self.nnzB

    @property
    def in_elems(self) -> int:
        return 5 + 3 * self.nnzA + 3 * self.nnzB

    @property
    def out_elems(self) -> int:
        return self.M * self.N

    @property
    def workspace_bytes(self) -> int:
        return max(8192, 8 * self.in_elems)

    @property
    def rtol(self) -> float:
        return RTOL

    @property
    def atol(self) -> float:
        return 1e-4

    def layout(self) -> dict:
        return _layout(self.workspace_bytes, self.out_elems)

    def describe(self) -> str:
        return (f'M={self.M} K={self.K} N={self.N} '
                f'nnzA={self.nnzA} nnzB={self.nnzB}')

    def make_input(self, rng: random.Random) -> list:
        row_a, col_a = _coo(self.M, self.K, self.nnzA, rng)
        row_b, col_b = _coo(self.K, self.N, self.nnzB, rng)
        val_a = [f32(rng.uniform(FLOAT_MIN, FLOAT_MAX)) for _ in range(self.nnzA)]
        val_b = [f32(rng.uniform(FLOAT_MIN, FLOAT_MAX)) for _ in range(self.nnzB)]
        return ([self.M, self.K, self.N, self.nnzA, self.nnzB]
                + row_a + col_a + val_a
                + row_b + col_b + val_b)

    def reference(self, values: list) -> list:
        """B 先 COO→CSR，再按 A 的非零元顺序累加；每步取整到 float32。"""
        if len(values) != self.in_elems:
            raise ValueError(f'输入长度应为 {self.in_elems}，实际 {len(values)}')
        M, K, N, nnzA, nnzB = self.M, self.K, self.N, self.nnzA, self.nnzB
        off = 5
        row_a = values[off:off + nnzA]; off += nnzA
        col_a = values[off:off + nnzA]; off += nnzA
        val_a = values[off:off + nnzA]; off += nnzA
        row_b = values[off:off + nnzB]; off += nnzB
        col_b = values[off:off + nnzB]; off += nnzB
        val_b = values[off:off + nnzB]

        row_ptr = [0] * (K + 1)
        for r in row_b:
            row_ptr[r + 1] += 1
        for k in range(K):
            row_ptr[k + 1] += row_ptr[k]
        pos = row_ptr[:K]
        b_col = [0] * nnzB
        b_val = [0.0] * nnzB
        for q in range(nnzB):
            k = row_b[q]
            d = pos[k]
            pos[k] = d + 1
            b_col[d] = col_b[q]
            b_val[d] = val_b[q]

        out = [0.0] * (M * N)
        for q in range(nnzA):
            i, k, a = row_a[q], col_a[q], val_a[q]
            base = i * N
            for r in range(row_ptr[k], row_ptr[k + 1]):
                j = b_col[r]
                out[base + j] = f32(out[base + j] + f32(a * b_val[r]))
        return out


def _coo(rows: int, cols: int, nnz: int, rng: random.Random):
    """生成 row 非降序、行内列号升序的 COO 结构，恰好 nnz 个非零元。

    在 rows×cols 个格子里无放回抽 nnz 个，摊平后排序即可同时满足两个顺序。
    形状与取值都由 rng 决定，因此换个种子就得到另一组结构。
    """
    if nnz == 0:
        return [], []
    flat = sorted(rng.sample(range(rows * cols), nnz))
    return [i // cols for i in flat], [i % cols for i in flat]


def check_output(got: list, expected: list, case) -> tuple[bool, str]:
    """比对输出；不一致时只报位置，不回显数值。"""
    if len(got) != len(expected):
        return False, (f'输出长度不符：期望 {len(expected)} 个数值，'
                       f'实际 {len(got)} 个')
    for idx, (g, e) in enumerate(zip(got, expected)):
        if abs(g - e) > case.atol + case.rtol * abs(e):
            return False, f'第 {idx} 个输出数值不符'
    return True, ''
