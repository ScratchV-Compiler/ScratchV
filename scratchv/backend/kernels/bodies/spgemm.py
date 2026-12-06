# -*- coding: utf-8 -*-
"""COO 稀疏 × 稀疏矩阵乘法（SpGEMM，FP32）—— 可调优生成器

入口：a0 = 输入张量，a1 = 输出张量，a2 = 规模标量（nnzA + nnzB，本内核未用）

输入张量的布局：::

    头部 5 个 int32： [M, K, N, nnzA, nnzB]
    A 的 COO：rowA[nnzA] int32、colA[nnzA] int32、valA[nnzA] float32
    B 的 COO：rowB[nnzB] int32、colB[nnzB] int32、valB[nnzB] float32

三元组按行号非降序排列。输出：a1 指向 M·N 个 float32，行主序，
C[i][j] = Σ_k A[i][k] · B[k][j]。

题目只给规模区间（nnzA+nnzB ∈ [8, 2048]，逐点形状见输入头），
所以生成器必须**对任意形状正确**；本地按公布区间里的一组形状量代价。

────────────────────────────────────────────────────────────────────────────
这条流水线把「朴素 COO 三重循环」一步步改成下面这样（开关见 SpgemmConfig）：

  pass 1  B 免重排
          COO 按行号排好序后，同一个 k 的 colB/valB 本身就是连续的一段，
          和 CSR 的行内布局一模一样。所以**不需要**再建 bcol/bval 副本，
          也不需要 scatter 回去；直接用输入里的 colB/valB。

  pass 2  行索引
          对 B 建一张 rowptr[K+1]。两种建法：
            b_build=1  利用「已按行排序」，从 k=0 扫到 K-1，一遍填完；
            b_build=0  计数 + 前缀和（与参考解同思路，作为对照）。
          查询时 rowptr[k] 是行首、rowptr[k+1] 是行尾，O(1)。

  pass 3  A 行基址复用
          A 也按行号排序。同一个输出行 i 的连续多个 A 元素共用
          C 行基址 a1 + i·N·4，只在行号变化时算一次，不再每个元素乘一次。

  pass 4  B 短行专门化（short_row）
          实际数据里 B 每行只有 1~2 个非零元。长度 1 和长度 2 的行
          走不带循环的直落路径，省掉「计数 + 比较 + 跳转」。
          short_row=0 关闭，=1 只做长度为 1，=2 再做长度为 2。

  pass 5  指针递推 + 清零展开
          A 的 rowA/colA/valA 三个游标、B 的 colB/valB 两个游标，
          每轮只做 `addi`；输出清零按 zero_unroll 个一行展开。

  pass 6  段落点微调（text_pad / data_align / code_pad）
          只改字节落点，不改算法；用来微调缓存未命中。

寄存器占用（生成器自己定的，调用方只需要 a0/a1/a2）::

    s0=M  s1=K  s2=N  s3=nnzA 剩余  s4=nnzB
    s5=colA 游标  s6=valA 游标  s8=colB 基址  s9=valB 基址
    s10=rowptr 基址  s11=rowptr 占用的栈字节数
    s7=当前输出行号（建完 rowptr 后复用；之前是 rowB 基址）
    a0=rowA 游标  a1=输出基址  a3=当前 C 行基址
    t0=行号/临时  t1=列下标/rowptr 槽  t2..t6=地址与计数
    f0=0  f1=A 的值  f2=C 累加值  f3/f4=B 的值

浮点累加用 `fmadd.s`（一次舍入），参考解是「先乘后加」（两次舍入）。
顺序相同，只有舍入差；题目的容差（rtol/atol = 1e-4）足以吸收。
"""

from dataclasses import dataclass, replace

from scratchv.backend.kernels.loopgen import prologue, epilogue


@dataclass(frozen=True)
class SpgemmConfig:
    """SpGEMM 生成器的全部开关。字段含义见 `_plan_comment` 和 SPGEMM_TUNING.md。"""

    b_build: int = 1       # B 行索引建法：0=计数+前缀和，1=按行一次扫描
    short_row: int = 2     # B 短行直落：0=关，1=长度 1，2=长度 1 和 2
    zero_unroll: int = 16  # 输出清零一次写几个：1 / 2 / 4 / 8 / 16
    a_row_reuse: int = 1   # 同一输出行只算一次 C 行基址：0/1

    text_pad: int = 0      # .text 尾部垫字节；改变 .data/.bss 的落点
    data_align: int = 0    # .data/.bss 的对齐（如 64 → 缓存行对齐）
    code_pad: int = 0      # 在 cnn_entry 之前垫字节；改变整段代码的落点

    def __post_init__(self) -> None:
        if self.b_build not in (0, 1):
            raise ValueError(f'b_build 只能是 0/1，收到 {self.b_build}')
        if self.short_row not in (0, 1, 2):
            raise ValueError(f'short_row 只能是 0/1/2，收到 {self.short_row}')
        if self.zero_unroll not in (1, 2, 4, 8, 16):
            raise ValueError(f'zero_unroll 只能是 1/2/4/8/16，收到 {self.zero_unroll}')
        if self.a_row_reuse not in (0, 1):
            raise ValueError(f'a_row_reuse 只能是 0/1，收到 {self.a_row_reuse}')
        if self.text_pad < 0 or self.text_pad % 4:
            raise ValueError(f'text_pad 必须是非负 4 的倍数，收到 {self.text_pad}')
        if self.data_align < 0 or (self.data_align and
                                   (self.data_align & (self.data_align - 1))):
            raise ValueError(f'data_align 必须是非负 2 的幂，收到 {self.data_align}')
        if self.code_pad < 0 or self.code_pad % 4:
            raise ValueError(f'code_pad 必须是非负 4 的倍数，收到 {self.code_pad}')


def _plan_comment(cfg: SpgemmConfig, target) -> list[str]:
    """把本次选的开关写进产物开头，提交前能一眼核对。"""
    build = ('按行一次扫描' if cfg.b_build else '计数 + 前缀和')
    short = ('关' if cfg.short_row == 0 else
             '长度 1' if cfg.short_row == 1 else '长度 1 和 2')
    return [
        '# ═══════════════════════════════════════════════════════════════',
        '# spgemm 生成计划（由 bodies/spgemm.py 生成，勿手改）',
        f'#   目标机器              : {target.name}',
        '#   循环顺序              : A 的元素 → B 对应行的元素 → 累加到 C',
        f'#   B 行索引              : {build}（rowptr[K+1]）',
        f'#   B 短行直落            : {short}',
        f'#   输出清零展开          : zero_unroll={cfg.zero_unroll}',
        f'#   A 行基址复用          : {"开" if cfg.a_row_reuse else "关"}',
        f'#   段尾填充 / 段对齐     : text_pad={cfg.text_pad} data_align={cfg.data_align}',
        f'#   代码段对齐            : code_pad={cfg.code_pad}',
        '# ═══════════════════════════════════════════════════════════════',
    ]


def _emit_build_rowptr(cfg: SpgemmConfig) -> list[str]:
    """在 s10 指向的 rowptr[K+1] 里填 B 每一行的起止**字节偏移**。

    存字节而不是下标，查询时就少一次「下标 × 4」；计数版本的
    每个元素按 4 累加，前缀和出来自然也是字节。
    """
    if cfg.b_build:
        # 利用 rowB 已按行排序：q 只向前走，每个 k 存一次行首。
        return [
            '    li   t3, 0',                          # q = 0
            '    li   t4, 0',                          # k = 0
            '    mv   t5, s10',                        # &rowptr[k]
            '.Lkptr_s:',
            '    slli t6, t3, 2',
            '    sw   t6, 0(t5)',                      # rowptr[k] = 4q
            '.Lkskip_s:',
            '    bge  t3, s4, .Lkskipdone_s',
            '    slli t6, t3, 2',
            '    add  t6, s7, t6',                     # &rowB[q]
            '    lw   t6, 0(t6)',
            '    bne  t6, t4, .Lkskipdone_s',          # 不是第 k 行，换行
            '    addi t3, t3, 1',
            '    j    .Lkskip_s',
            '.Lkskipdone_s:',
            '    addi t4, t4, 1',
            '    addi t5, t5, 4',
            '    blt  t4, s1, .Lkptr_s',
            '    slli t6, t3, 2',
            '    sw   t6, 0(t5)',                      # rowptr[K] = 4·nnzB
        ]
    # 对照：先把 rowptr 清零，数每行个数（按 4 累加），再做前缀和。
    out = [
        '    mv   t5, s10',
        '    addi t1, s1, 1',
        '    slli t1, t1, 2',
        '    add  t4, s10, t1',                      # rowptr 末尾
        '.Lrz_s:',
        '    sw   zero, 0(t5)',
        '    addi t5, t5, 4',
        '    blt  t5, t4, .Lrz_s',
        '    mv   t5, s7',                           # &rowB[q]
        '    slli t1, s4, 2',
        '    add  t4, s7, t1',                       # rowB 末尾
        '.Lcnt_s:',
        '    bge  t5, t4, .Lcntdone_s',
        '    lw   t3, 0(t5)',
        '    slli t3, t3, 2',
        '    add  t3, s10, t3',
        '    lw   t6, 4(t3)',                        # rowptr[row+1]
        '    addi t6, t6, 4',
        '    sw   t6, 4(t3)',
        '    addi t5, t5, 4',
        '    j    .Lcnt_s',
        '.Lcntdone_s:',
        '    mv   t5, s10',
        '    lw   t3, 0(t5)',                        # 前缀和
        '    addi t1, s1, 1',
        '    slli t1, t1, 2',
        '    add  t4, s10, t1',
        '.Lpre_s:',
        '    addi t5, t5, 4',
        '    bge  t5, t4, .Lpredone_s',
        '    lw   t6, 0(t5)',
        '    add  t6, t6, t3',
        '    sw   t6, 0(t5)',
        '    mv   t3, t6',
        '    j    .Lpre_s',
        '.Lpredone_s:',
    ]
    return out


def _emit_zero_output(cfg: SpgemmConfig) -> list[str]:
    """把 a1 起的 M·N 个 float32 清零；zero_unroll 决定一次写几个。"""
    u = cfg.zero_unroll
    out = [
        '    mul  t0, s0, s2',
        '    slli t0, t0, 2',
        '    add  t0, a1, t0',                       # 输出末尾
        '    mv   t1, a1',
        '    fmv.w.x f0, zero',
    ]
    if u == 1:
        return out + [
            '.Lz_s:',
            '    bge  t1, t0, .Lzdone_s',
            '    fsw  f0, 0(t1)',
            '    addi t1, t1, 4',
            '    j    .Lz_s',
            '.Lzdone_s:',
        ]
    out += [
        f'    addi t3, t0, -{4 * u}',
        '.Lzmain_s:',
        '    bgt  t1, t3, .Lztail_s',
    ]
    out += [f'    fsw  f0, {4 * i}(t1)' for i in range(u)]
    out += [
        f'    addi t1, t1, {4 * u}',
        '    j    .Lzmain_s',
        '.Lztail_s:',
        '    bge  t1, t0, .Lzdone_s',
        '    fsw  f0, 0(t1)',
        '    addi t1, t1, 4',
        '    j    .Lztail_s',
        '.Lzdone_s:',
    ]
    return out


def _emit_brow(cfg: SpgemmConfig) -> list[str]:
    """B 的一行：从 t4=colB 游标、t5=valB 游标、t6=行内字节数 开始累加。"""
    def one(off: int, valreg: str) -> list[str]:
        return [
            f'    lw   t2, {off}(t4)',
            f'    flw  {valreg}, {off}(t5)',
            '    slli t2, t2, 2',
            '    add  t2, a3, t2',
            '    flw  f2, 0(t2)',
            f'    fmadd.s f2, f1, {valreg}, f2',
            '    fsw  f2, 0(t2)',
        ]

    out: list[str] = []
    if cfg.short_row >= 2:
        out += ['    li   t2, 8',
                '    blt  t6, t2, .Lone_s',
                '    beq  t6, t2, .Ltwo_s']
    elif cfg.short_row == 1:
        out += ['    li   t2, 8',
                '    blt  t6, t2, .Lone_s']
    out += ['    # 一般路径：B 行有 3 个以上非零元',
            '    srli t6, t6, 2',                 # 字节数 → 元素个数
            '.Lb_s:']
    out += one(0, 'f3')
    out += ['    addi t4, t4, 4',
            '    addi t5, t5, 4',
            '    addi t6, t6, -1',
            '    bnez t6, .Lb_s',
            '    j    .Lnexta_s']
    if cfg.short_row >= 1:
        out += ['.Lone_s:']
        out += one(0, 'f3')
        out += ['    j    .Lnexta_s']
    if cfg.short_row >= 2:
        out += ['.Ltwo_s:']
        out += one(0, 'f3')
        out += one(4, 'f4')
        out += ['    j    .Lnexta_s']
    return out


def build(target, dtype, unroll: int = 1,
          config: SpgemmConfig | None = None) -> list[str]:
    """生成 spgemm 的完整汇编。

    `config` 为 None 时用默认开关。`unroll` 是历史接口，本内核不使用。
    """
    cfg = config or SpgemmConfig()
    if dtype.name != 'f32':
        raise ValueError(f'spgemm 只定义了 f32 路径，收到 {dtype.name!r}')
    if len(target.fp_regs) < 5:
        raise ValueError(f'spgemm 需要 5 个浮点寄存器，'
                         f'{target.name} 只有 {len(target.fp_regs)} 个')

    out: list[str] = []
    out += _plan_comment(cfg, target)
    if cfg.code_pad:
        out += ['.text', f'.space {cfg.code_pad}']
    out += prologue()

    # ── 读头部；任一维非法直接返回 ──────────────────────────────────────
    out += [
        '    lw   s0, 0(a0)',                        # M
        '    lw   s1, 4(a0)',                        # K
        '    lw   s2, 8(a0)',                        # N
        '    lw   s3, 12(a0)',                       # nnzA
        '    lw   s4, 16(a0)',                       # nnzB
        '    addi a0, a0, 20',                       # a0 = rowA
        '    blez s0, .Lret',
        '    blez s2, .Lret',
        '    bltz s1, .Lret',
        '    bltz s3, .Lret',
        '    bltz s4, .Lret',
        # ── 六个数组的基址 ─────────────────────────────────────────────
        '    slli t0, s3, 2',
        '    add  s5, a0, t0',                       # colA
        '    add  s6, s5, t0',                       # valA
        '    add  s7, s6, t0',                       # rowB
        '    slli t1, s4, 2',
        '    add  s8, s7, t1',                       # colB
        '    add  s9, s8, t1',                       # valB
        # ── rowptr[K+1] 放栈上（16 字节对齐）──────────────────────────
        '    addi t0, s1, 1',
        '    slli t0, t0, 2',
        '    addi t2, t0, 15',
        '    andi t2, t2, -16',
        '    sub  sp, sp, t2',
        '    mv   s10, sp',
        '    mv   s11, t2',
    ]
    out += _emit_build_rowptr(cfg)
    # ── 输出清零 ───────────────────────────────────────────────────────
    out += _emit_zero_output(cfg)
    # K=0 或 A 没有非零元：输出已经全零，直接收尾。
    out += ['    blez s1, .LdoneA_s',
            '    beqz s3, .LdoneA_s',
            # ── A 的非零元循环 ─────────────────────────────────────────
            ]
    if cfg.a_row_reuse:
        out += ['    li   s7, -1',                # 当前输出行号
                '.La_s:',
                '    lw   t0, 0(a0)',
                '    beq  t0, s7, .Lrowok_s',
                '    mv   s7, t0',
                '    mul  a3, t0, s2',
                '    slli a3, a3, 2',
                '    add  a3, a3, a1',
                '.Lrowok_s:']
    else:
        out += ['.La_s:',
                '    lw   t0, 0(a0)',
                '    mul  a3, t0, s2',
                '    slli a3, a3, 2',
                '    add  a3, a3, a1']
    out += [
        '    lw   t1, 0(s5)',                     # k = colA[q]
        '    flw  f1, 0(s6)',                     # a = valA[q]
        '    slli t1, t1, 2',
        '    add  t1, s10, t1',                   # &rowptr[k]
        '    lw   t2, 0(t1)',                     # 行首（字节）
        '    lw   t3, 4(t1)',                     # 行尾（字节）
        '    sub  t6, t3, t2',                    # 行内字节数
        '    beqz t6, .Lnexta_s',
        '    add  t4, s8, t2',                    # colB 游标
        '    add  t5, s9, t2',                    # valB 游标
    ]
    out += _emit_brow(cfg)
    out += [
        '.Lnexta_s:',
        '    addi a0, a0, 4',
        '    addi s5, s5, 4',
        '    addi s6, s6, 4',
        '    addi s3, s3, -1',
        '    bnez s3, .La_s',
        '.LdoneA_s:',
        '    add  sp, sp, s11',
    ]
    out += epilogue()

    if cfg.text_pad:
        out += ['.text', f'.space {cfg.text_pad}']
    if cfg.data_align:
        out += ['.data', f'.balign {cfg.data_align}', '.word 0',
                '.bss', f'.balign {cfg.data_align}', '.space 1']
    return out
