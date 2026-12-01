# -*- coding: utf-8 -*-
"""SAME 填充、stride 1 的二维直接卷积（FP32）

入口：a0 = 输入张量，a1 = 输出张量，a2 = 规模标量（batch·H·W·Cin，本内核未用）

输入张量的布局（与平台 `reference/conv2d.c` 一致）：::

    头部 6 个 int32： [batch, H, W, Cin, Cout, K]
    特征图 float32：   [b][ih][iw][c]（NCHW 的通道在最内层，共 batch·H·W·Cin 个）
    权重   float32：   [oc][c][kh][kw]（OIHW，共 Cout·Cin·K·K 个）

输出：a1 指向 batch·Cout·H·W 个 float32，布局 [b][oc][oh][ow]。
SAME 填充：`pad = K / 2`，输出空间尺寸与输入相同（H×W）。

**这是「clang -O2 水平」的 baseline，不是 -O0 直译。**
算法仍是直接滑窗卷积（6 层循环，与参考解同一累加顺序 c → kh → kw），
但循环里的地址按 clang -O2 的做法做了强度削减：

  * 形状从输入头一次读出，步长在循环外算好；
  * 特征图/权重/输出全部用「指针 + 固定增量」推进，内层不再每次重算下标；
  * 累加器常驻 ft0，乘加用一条 `fmadd.s`；
  * 输出指针按 b → oc → oh → ow 自然前进，正好走完连续的 NCHW。

寄存器占用（见 KERNEL_ARCHITECTURE.md 的「目标机器」）::

    s0=H  s1=W  s2=Cin  s3=Cout  s4=K  s5=pad
    s6=W·Cin·4（行步长）     s7=Cin·4（kw 步长）
    s8=K·K·4（c 步长）       s9=K·4（kh 步长）
    s10=Cin·K·K·4（oc 步长） s11=权重基址
    t0=b 剩余   t1=oc 剩余   t2=oh   t3=ow   t4=c   t5=kh   t6=kw
    a0=特征图 batch 基址  a1=输出游标  a3=特征图行游标
    a4=特征图内层游标    a5=权重 oc 基址  a7=权重游标  a2/a6=暂存
    ft0=acc  ft1=x  ft2=w
"""

from scratchv.backend.kernels.loopgen import prologue, epilogue
from scratchv.backend.kernels.dtypes import mac_instrs, zero_acc


def build(target, dtype, unroll: int = 1) -> list[str]:
    if unroll != 1:
        raise ValueError('conv2d 的 baseline 不支持展开（unroll 必须为 1）')
    # 卷积题在平台上是 FP32；Q16 定点语义（乘后 >>16）这里没有实现。
    if dtype.name != 'f32':
        raise ValueError(f'conv2d 只定义了 f32 路径，收到 {dtype.name!r}')

    L, S = dtype.load, dtype.store
    ACC, X, W = dtype.acc, dtype.tmp1, dtype.tmp2

    return [
        *prologue(),
        # ── 读形状；任一维 <= 0 直接返回（避免倒计数下溢成死循环）──────────
        '    lw   t0, 0(a0)',                        # batch
        '    lw   s0, 4(a0)',                        # H
        '    lw   s1, 8(a0)',                        # W
        '    lw   s2, 12(a0)',                       # Cin
        '    lw   s3, 16(a0)',                       # Cout
        '    lw   s4, 20(a0)',                       # K
        '    blez t0, .Lret',
        '    blez s0, .Lret',
        '    blez s1, .Lret',
        '    blez s2, .Lret',
        '    blez s3, .Lret',
        '    blez s4, .Lret',
        '    srli s5, s4, 1',                        # pad = K / 2（K > 0）
        '    addi a0, a0, 24',                       # a0 = 特征图首址
        # ── 循环外算好所有步长（单位：字节）─────────────────────────────
        f'    slli s7, s2, 2',                       # s7  = Cin*4
        f'    mul  a2, s1, s2',
        f'    slli s6, a2, 2',                       # s6  = W*Cin*4
        f'    mul  a2, s4, s4',
        f'    slli s8, a2, 2',                       # s8  = K*K*4
        f'    slli s9, s4, 2',                       # s9  = K*4
        f'    mul  s10, s2, s8',                     # s10 = Cin*K*K*4
        f'    mul  a2, t0, s0',                      # a2  = batch*H
        f'    mul  a2, a2, s1',                      #       *W
        f'    mul  a2, a2, s2',                      #       *Cin
        f'    slli a2, a2, 2',                       #       *4
        f'    add  s11, a0, a2',                     # s11 = 权重基址
        # ── b 层 ───────────────────────────────────────────────────────
        '.Lb:',
        '    beqz t0, .Lret',
        '    mv   a5, s11',                          # 每个 batch 权重从头开始
        '    mv   t1, s3',                           # t1 = Cout
        # ── oc 层 ──────────────────────────────────────────────────────
        '.Loc:',
        '    beqz t1, .Lb_next',
        '    li   t2, 0',                            # oh = 0
        # ── oh 层 ──────────────────────────────────────────────────────
        '.Loh:',
        '    bge  t2, s0, .Loc_next',
        '    li   t3, 0',                            # ow = 0
        # ── ow 层 ──────────────────────────────────────────────────────
        '.Low:',
        '    bge  t3, s1, .Loh_next',
        *zero_acc(dtype, 'a2'),                      # acc = 0.0
        # x_base = feat[b] + ((oh-pad)*W + (ow-pad)) * Cin*4
        '    sub  a2, t2, s5',                       # row = oh - pad
        '    mul  a2, a2, s1',                       # row * W
        '    sub  a6, t3, s5',                       # col = ow - pad
        '    add  a2, a2, a6',
        '    mul  a2, a2, s7',                       # * Cin*4
        '    add  a3, a0, a2',                       # a3 = 特征图行游标（c=0,kh=0）
        '    mv   a7, a5',                          # a7 = 权重游标（c=0,kh=0）
        '    li   t4, 0',                            # c = 0
        # ── c 层 ───────────────────────────────────────────────────────
        '.Lc:',
        '    bge  t4, s2, .Low_next',
        '    li   t5, 0',                            # kh = 0
        # ── kh 层 ──────────────────────────────────────────────────────
        '.Lkh:',
        '    bge  t5, s4, .Lc_next',
        '    add  a2, t2, t5',                       # ih = oh - pad + kh
        '    sub  a2, a2, s5',
        '    bltz a2, .Lkh_skip',
        '    bge  a2, s0, .Lkh_skip',
        '    mv   a4, a3',                          # 内层从本行行首开始
        '    li   t6, 0',                            # kw = 0
        # ── kw 层 ──────────────────────────────────────────────────────
        '.Lkw:',
        '    bge  t6, s4, .Lkh_done',
        '    add  a6, t3, t6',                       # iw = ow - pad + kw
        '    sub  a6, a6, s5',
        '    bltz a6, .Lkw_adv',
        '    bge  a6, s1, .Lkw_adv',
        f'    {L}  {X}, 0(a4)',                      # 特征图
        f'    {L}  {W}, 0(a7)',                      # 权重
        *mac_instrs(dtype, ACC, X, W),               # acc += x * w
        '.Lkw_adv:',
        f'    add  a4, a4, s7',                      # 下一个 kw 的元素
        '    addi a7, a7, 4',                        # 下一个 kw 的权重
        '    addi t6, t6, 1',
        '    j    .Lkw',
        '.Lkh_done:',
        '    add  a3, a3, s6',                       # 下一行 ih
        '    addi t5, t5, 1',
        '    j    .Lkh',
        '.Lkh_skip:',
        '    add  a7, a7, s9',                       # 整行跳过：权重仍要走 K 个
        '    add  a3, a3, s6',
        '    addi t5, t5, 1',
        '    j    .Lkh',
        '.Lc_next:',
        # kh 循环把 a3 推了 K 行；退回去再进到下一个输入通道（+4 字节）
        '    mul  a2, s4, s6',
        '    sub  a3, a3, a2',
        '    addi a3, a3, 4',
        '    addi t4, t4, 1',
        '    j    .Lc',
        # ── 写完一个输出元素，输出游标前进 ────────────────────────────
        '.Low_next:',
        f'    {S}  {ACC}, 0(a1)',
        '    addi a1, a1, 4',
        '    addi t3, t3, 1',
        '    j    .Low',
        '.Loh_next:',
        '    addi t2, t2, 1',
        '    j    .Loh',
        '.Loc_next:',
        '    add  a5, a5, s10',                      # 下一个输出通道的权重
        '    addi t1, t1, -1',
        '    j    .Loc',
        '.Lb_next:',
        '    mul  a2, s0, s6',                       # H * (W*Cin*4)
        '    add  a0, a0, a2',                       # 下一个 batch 的特征图
        '    addi t0, t0, -1',
        '    j    .Lb',
        *epilogue(),
    ]
