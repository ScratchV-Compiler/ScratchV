# -*- coding: utf-8 -*-
"""SAME 填充、stride 1 的二维直接卷积（FP32）—— 可调优生成器

入口：a0 = 输入张量，a1 = 输出张量，a2 = 规模标量（batch·H·W·Cin，本内核未用）

输入张量的布局：::

    头部 6 个 int32： [batch, H, W, Cin, Cout, K]
    特征图 float32：   [b][ih][iw][c]（通道在最内层，共 batch·H·W·Cin 个）
    权重   float32：   [oc][c][kh][kw]（OIHW，共 Cout·Cin·K·K 个）

输出：a1 指向 batch·Cout·H·W 个 float32，布局 [b][oc][oh][ow]。
SAME 填充：`pad = K / 2`，输出空间尺寸与输入相同（H×W）。

题目只给形状区间（batch 1~2、H/W 2~10、Cin 2~32、Cout 4~24、K∈{3,5}），
所以生成器必须**对任意形状正确**；本地只按公布的那 10 组形状量代价。

────────────────────────────────────────────────────────────────────────────
这条流水线把「朴素六重循环」一步步改成下面这样（开关见 Conv2dConfig）：

  pass 1  循环交换：c 放到最内层
          特征图是 [b][ih][iw][c]，c 连续。换到最内层后，内层读的是连续内存，
          而且 (ih,iw) 的边界判断从「每个 c 做一次」变成「每个 (kh,kw) 做一次」。

  pass 2  输出通道分块（oc_block）
          同一个输入值 x 只读一次，同时乘 B 个输出通道的权重、累加到 B 个寄存器。
          特征图读取量因此降到 1/B。

  pass 3  输入通道展开（c_unroll）
          内层一次处理 u 个 c，把「计数 + 分支」摊薄。

  pass 4  指针递推
          所有跨行/跨通道步长在循环外算好；行、通道的移动全是 `add`/`addi`，
          循环内不再做下标乘法。

  pass 5  段落点微调（text_pad / data_align / code_pad）
          只改字节落点，不改算法；用来微调缓存未命中。

循环顺序是 b → oc 块 → oh → ow → kh → kw → c。这个顺序有三个好处：
  * 输出按 NCHW 自然往前走，不需要额外记「第几个通道平面」；
  * 一个 oc 块的权重在整幅图上反复用，工作集小，容易留在 L1；
  * 特征图按 oc 块重复读，重复次数是 Cout/oc_block，而不是 Cout。

寄存器占用（生成器自己定的，调用方只需要 a0/a1/a2）::

    s0=H  s1=W  s2=Cin  s3=Cout  s4=K  s5=pad
    s6=W·Cin·4（行步长）  s7=Cin·4（像素/通道步长）
    s8=K·K·4（权重 c 步长）  s10=Cin·K·K·4（权重 oc 步长）
    s9=H·W·4（输出通道平面步长）  s11=权重基址
    t0=b 剩余  t1=本 batch 剩余输出通道  t2=oh  t3=ow
    t4=临时/c 计数  t5=kh  t6=kw
    a0=特征图 batch 基址  a1=输出游标
    a3=特征图内层游标
    a7/a6/a4/a2=当前块内第 0/1/2/3 个 oc 的权重游标
    a5=当前 oc 块的权重基址
    f0..f(B-1)=累加器  f8=输入值  f9..f(8+B-1)=权重值

浮点累加顺序从「c → kh → kw」换成了「kh → kw → c」。这不改变数学结果，
只改变舍入顺序；题目的比对用 rtol/atol 容差（1e-4 量级），足以吸收。
"""

from dataclasses import dataclass, replace

from scratchv.backend.kernels.loopgen import prologue, epilogue
from scratchv.backend.kernels.dtypes import mac_instrs


@dataclass(frozen=True)
class Conv2dConfig:
    """卷积生成器的全部开关。字段含义见 `_plan_comment` 和 CONV2D_TUNING.md。"""

    oc_block: int = 4        # 每个输出块同时算几个输出通道：1 / 2 / 4
    c_unroll: int = 4        # 内层一次处理几个输入通道：1 / 2 / 4

    text_pad: int = 0        # .text 尾部垫字节；改变 .data/.bss 的落点
    data_align: int = 0      # .data/.bss 的对齐（如 64 → 缓存行对齐）
    code_pad: int = 0        # 在 cnn_entry 之前垫字节；改变整段代码的落点

    def __post_init__(self) -> None:
        if self.oc_block not in (1, 2, 4):
            raise ValueError(f'oc_block 只能是 1/2/4，收到 {self.oc_block}')
        if self.c_unroll not in (1, 2, 4):
            raise ValueError(f'c_unroll 只能是 1/2/4，收到 {self.c_unroll}')
        if self.text_pad < 0 or self.text_pad % 4:
            raise ValueError(f'text_pad 必须是非负 4 的倍数，收到 {self.text_pad}')
        if self.data_align < 0 or (self.data_align and
                                   (self.data_align & (self.data_align - 1))):
            raise ValueError(f'data_align 必须是非负 2 的幂，收到 {self.data_align}')
        if self.code_pad < 0 or self.code_pad % 4:
            raise ValueError(f'code_pad 必须是非负 4 的倍数，收到 {self.code_pad}')


def _plan_comment(cfg: Conv2dConfig, target) -> list[str]:
    """把本次选的开关写进产物开头，提交前能一眼核对。"""
    return [
        '# ═══════════════════════════════════════════════════════════════',
        '# conv2d 生成计划（由 bodies/conv2d.py 生成，勿手改）',
        f'#   目标机器              : {target.name}',
        f'#   循环顺序              : b → oc 块 → oh → ow → kh → kw → c',
        f'#   输出通道分块          : oc_block={cfg.oc_block}（B 个累加器复用一次 x）',
        f'#   输入通道展开          : c_unroll={cfg.c_unroll}（主循环 + 余数尾循环）',
        '#   边界处理              : 每个 (kh,kw) 判一次 ih/iw；无效就跳过累加',
        f'#   段尾填充 / 段对齐     : text_pad={cfg.text_pad} data_align={cfg.data_align}',
        f'#   代码段对齐            : code_pad={cfg.code_pad}',
        '# ═══════════════════════════════════════════════════════════════',
    ]


def _emit_c_kernel(dtype, cfg: Conv2dConfig, accs: list[str], x: str,
                   fw: list[str], wptrs: list[str], suf: str) -> list[str]:
    """内层 c 循环：读 x 一次，同时累加到 len(accs) 个输出通道。

    进入时：a3 指向 (ih,iw,c=0)，wptrs[j] 指向第 j 个 oc 的 (c=0,kh,kw)；
    fw[j] 是第 j 个 oc 的权重值寄存器。
    退出时：a3 前进 Cin·4（正好是一个像素步长），wptrs[j] 前进 Cin·K·K·4
    （正好是一个 oc 步长）—— 调用方据此把权重游标拉回下一个 kw。
    """
    L = dtype.load
    u = cfg.c_unroll

    def body(n: int) -> list[str]:
        lines: list[str] = []
        for i in range(n):
            lines.append(f'    {L}  {x}, {4 * i}(a3)')
            for acc, wf, wp in zip(accs, fw, wptrs):
                lines.append(f'    {L}  {wf}, 0({wp})')
                lines += [f'    {ins}' for ins in mac_instrs(dtype, acc, x, wf)]
            for wp in wptrs:
                lines.append(f'    add  {wp}, {wp}, s8')
        lines.append(f'    addi a3, a3, {4 * n}')
        return lines

    out: list[str] = []
    if u == 1:
        out += ['    li   t4, 0',
                f'.Lc{suf}:',
                f'    bge  t4, s2, .Lcdone{suf}']
        out += body(1)
        out += ['    addi t4, t4, 1',
                f'    j    .Lc{suf}',
                f'.Lcdone{suf}:']
        return out

    sh = u.bit_length() - 1
    out += [f'    srli t4, s2, {sh}',                 # 完整组数 = Cin / u
            f'    beqz t4, .Lctail{suf}',
            f'.Lcmain{suf}:']
    out += body(u)
    out += ['    addi t4, t4, -1',
            f'    bnez t4, .Lcmain{suf}',
            f'.Lctail{suf}:',
            f'    andi t4, s2, {u - 1}',                # 余数 = Cin % u
            f'    beqz t4, .Lcdone{suf}',
            f'.Lctloop{suf}:']
    out += body(1)
    out += ['    addi t4, t4, -1',
            f'    bnez t4, .Lctloop{suf}',
            f'.Lcdone{suf}:']
    return out


def _emit_block(cfg: Conv2dConfig, dtype, target, block: int,
                suf: str) -> list[str]:
    """一个输出块的完整 oh/ow 循环，块里有 `block` 个输出通道。

    进入时：a1 指向本块第 0 个 oc 的平面起点，a5 指向本块的权重基址。
    退出时：a1 只前进了「一个平面」（H·W·4），本块其余通道的推进由调用方补。
    """
    L, S = dtype.load, dtype.store
    fp = target.fp_regs
    accs = list(fp[:block])
    x = fp[8]
    fw = [fp[9 + j] for j in range(block)]
    wptrs = ['a7', 'a6', 'a4', 'a2'][:block]

    out: list[str] = [
        '    li   t2, 0',
        f'.Loh{suf}:',
        f'    bge  t2, s0, .Ldone{suf}',
        '    li   t3, 0',
        f'.Low{suf}:',
        f'    bge  t3, s1, .Loh_next{suf}',
    ]
    for acc in accs:
        out.append(f'    {dtype.zero[0].format(acc=acc, r="a2")}')
    # 特征图基址 = a0 + ((oh-pad)·W + (ow-pad))·Cin·4
    out += ['    sub  a2, t2, s5',
            '    mul  a2, a2, s1',
            '    sub  a6, t3, s5',
            '    add  a2, a2, a6',
            '    mul  a2, a2, s7',
            '    add  a3, a0, a2',
            f'    mv   {wptrs[0]}, a5']
    for j in range(1, block):
        out.append(f'    add  {wptrs[j]}, {wptrs[j - 1]}, s10')
    out += ['    li   t5, 0',
            f'.Lkh{suf}:',
            f'    bge  t5, s4, .Lstore{suf}',
            '    sub  t4, t2, s5',
            '    add  t4, t4, t5',                     # ih = oh - pad + kh
            f'    bltz t4, .Lkh_skip{suf}',
            f'    bge  t4, s0, .Lkh_skip{suf}',
            '    li   t6, 0',
            f'.Lkw{suf}:',
            f'    bge  t6, s4, .Lkh_next{suf}',
            '    sub  t4, t3, s5',
            '    add  t4, t4, t6',                     # iw = ow - pad + kw
            f'    bltz t4, .Lkw_adv{suf}',
            f'    bge  t4, s1, .Lkw_adv{suf}']
    out += _emit_c_kernel(dtype, cfg, accs, x, fw, wptrs, suf)
    # c 循环把权重游标推进了一个 oc 步长；下一个 kw 只需要 +4 字节。
    for wp in wptrs:
        out.append(f'    sub  {wp}, {wp}, s10')
        out.append(f'    addi {wp}, {wp}, 4')
    out += [f'    j    .Lkw_inc{suf}',
            f'.Lkw_adv{suf}:',
            '    add  a3, a3, s7']
    for wp in wptrs:
        out.append(f'    addi {wp}, {wp}, 4')
    out += [f'.Lkw_inc{suf}:',
            '    addi t6, t6, 1',
            f'    j    .Lkw{suf}',
            f'.Lkh_next{suf}:',
            '    mul  t4, s4, s7',                     # K·Cin·4
            '    sub  t4, s6, t4',                     # 行步长 - K·像素步长
            '    add  a3, a3, t4',
            '    addi t5, t5, 1',
            f'    j    .Lkh{suf}',
            f'.Lkh_skip{suf}:',
            '    add  a3, a3, s6',
            '    slli t4, s4, 2']                      # K·4（跳过一整行权重）
    for wp in wptrs:
        out.append(f'    add  {wp}, {wp}, t4')
    out += ['    addi t5, t5, 1',
            f'    j    .Lkh{suf}',
            f'.Lstore{suf}:',
            f'    {S}  {accs[0]}, 0(a1)']
    prev = 'a1'
    for j in range(1, block):
        t = ('a6', 'a4', 'a2')[j - 1]
        out.append(f'    add  {t}, {prev}, s9')
        out.append(f'    {S}  {accs[j]}, 0({t})')
        prev = t
    out += ['    addi a1, a1, 4',
            '    addi t3, t3, 1',
            f'    j    .Low{suf}',
            f'.Loh_next{suf}:',
            '    addi t2, t2, 1',
            f'    j    .Loh{suf}',
            f'.Ldone{suf}:']
    return out


def build(target, dtype, unroll: int = 1,
          config: Conv2dConfig | None = None) -> list[str]:
    """生成 conv2d 的完整汇编。

    `config` 为 None 时用默认开关；`unroll` 是旧接口，非 1 时覆盖 c_unroll。
    """
    cfg = config or Conv2dConfig()
    if unroll != 1:
        cfg = replace(cfg, c_unroll=unroll)

    if dtype.name != 'f32':
        raise ValueError(f'conv2d 只定义了 f32 路径，收到 {dtype.name!r}')
    if len(target.fp_regs) < 9 + cfg.oc_block:
        raise ValueError(f'oc_block={cfg.oc_block} 需要 {9 + cfg.oc_block} 个浮点寄存器，'
                         f'{target.name} 只有 {len(target.fp_regs)} 个')

    B = cfg.oc_block
    out: list[str] = []
    out += _plan_comment(cfg, target)
    if cfg.code_pad:
        # 纯字节填充，不产生 R_RISCV_ALIGN；cnn_entry 之前的字节不会被执行。
        out += ['.text', f'.space {cfg.code_pad}']
    out += prologue()

    # ── 读形状；任一维 <= 0 直接返回（避免倒计数下溢成死循环）─────────────
    out += [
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
        '    srli s5, s4, 1',                        # pad = K / 2
        '    addi a0, a0, 24',                       # a0 = 特征图首址
        # ── 循环外算好所有步长（单位：字节）─────────────────────────────
        '    slli s7, s2, 2',                        # s7  = Cin·4
        '    mul  a2, s1, s2',
        '    slli s6, a2, 2',                        # s6  = W·Cin·4
        '    mul  a2, s4, s4',
        '    slli s8, a2, 2',                        # s8  = K·K·4
        '    mul  s10, s2, s8',                      # s10 = Cin·K·K·4
        '    mul  s9, s0, s1',
        '    slli s9, s9, 2',                        # s9  = H·W·4（输出平面步长）
        '    mul  a2, t0, s9',
        '    mul  a2, a2, s2',                       # batch·H·W·4·Cin（s9 已含 ×4）
        '    add  s11, a0, a2',                      # s11 = 权重基址
        # ── b 层 ───────────────────────────────────────────────────────
        '.Lb:',
        '    beqz t0, .Lret',
        '    mv   t1, s3',                           # t1 = 本 batch 剩余输出通道
        '    mv   a5, s11',                          # 权重从本 batch 的基址开始
        # ── oc 块层 ────────────────────────────────────────────────────
        '.Locv:',
        '    beqz t1, .Lb_next',
    ]

    if B == 1:
        out += _emit_block(cfg, dtype, target, 1, '_b1')
        out += ['    addi t1, t1, -1',
                '    add  a5, a5, s10',
                '    j    .Locv']
    else:
        out += [f'    li   a2, {B}',
                '    blt  t1, a2, .Loctail']
        out += _emit_block(cfg, dtype, target, B, '_bm')
        out += [f'    addi t1, t1, -{B}']
        # 块内像素循环只把 a1 推进了一个平面，补到第 B 个平面
        out += ['    add  a1, a1, s9'] * (B - 1)
        out += ['    add  a5, a5, s10'] * B
        out += ['    j    .Locv',
                '.Loctail:']
        out += _emit_block(cfg, dtype, target, 1, '_bt')
        out += ['    addi t1, t1, -1',
                '    add  a5, a5, s10',
                '    j    .Locv']

    out += ['.Lb_next:',
            '    mul  a2, s9, s2',                   # H·W·Cin·4
            '    add  a0, a0, a2',                   # 下一个 batch 的特征图
            '    addi t0, t0, -1',
            '    j    .Lb']
    out += epilogue()

    if cfg.text_pad:
        out += ['.text', f'.space {cfg.text_pad}']
    if cfg.data_align:
        out += ['.data', f'.balign {cfg.data_align}', '.word 0',
                '.bss', f'.balign {cfg.data_align}', '.space 1']
    return out
