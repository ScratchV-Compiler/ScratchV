# -*- coding: utf-8 -*-
"""out = H_N · x（快速哈达玛变换，正向）—— 可调优的生成器

入口：a0 = x(N)，a1 = out，a2 = N（2 的幂）

和 `bodies/add.py` 那种"一份写死的循环"不同，这个文件是一组**开关**：
每个开关对应一条优化（下面叫它 pass），全部关掉就是最朴素的写法，
打开哪些、参数多大，就是你要在比赛现场调的。

    FwhtConfig(
        radix=16,        # 前 log2(radix) 级一次性放进寄存器算完
        unroll=8,        # 主循环里每次做几个蝶形
        block_unroll=1,  # 第一段（读输入那一段）每次做几个块
        text_pad=0,      # 在 .text 尾部垫多少字节（改数据段落点）
        data_align=0,    # .data/.bss 的对齐字节数
    )

## 算法本身

    span = 1, 2, 4, … < N
      对每个 (i+j, i+j+span)：
        u = out[i+j]，v = out[i+j+span]
        out[i+j]       = u + v
        out[i+j+span]  = u - v

## 四个 pass（按执行顺序）

1. **复制融合**（radix ≥ 2 时自动生效）
   第一级 span=1 的输入正好是相邻两个元素，可以直接从 a0 读、往 a1 写，
   省掉"先把 x 整段拷到 out"那 N 次读 + N 次写。

2. **寄存器融合**（`radix`）
   把前 log2(radix) 级收进一个长度为 radix 的块里：读 radix 个元素，
   在寄存器里做完这几级蝶形，再写 radix 个元素。块内用两组寄存器轮换，
   每个蝶形只有 2 条浮点指令、没有寄存器搬运。
   radix=16 时一个 16 元素块只要
      16 次 flw + 16 次 fsw + 4 级 × 8 个蝶形 × 2 = 96 条指令。
   如果不在寄存器里融合，这 4 级要走 4 遍内存，约 256 条。

3. **指针递推**（固定开启）
   蝶形地址不再每次用 `i+j` 重算，而是让两个指针 p、q 每轮各加 4；
   分组边界再加一个 `stride = 2*span*4`。这是指令数下降最多的一条：
   原基线每个蝶形约 16 条，现在 6 条。

4. **循环展开**（`unroll`、`block_unroll`）
   主循环一次做 `unroll` 个蝶形，摊薄"指针前进 + 比较 + 跳转"。
   `unroll` 必须 ≤ `radix`，否则最早那一级的 span 比展开因子还小，
   代码会越界读到下一组（生成器会自动把它压到 radix，并在产物里注明）。

## 为什么每个蝶形是 6 条指令（这是地板）

    flw u, 0(p)      # 读
    flw v, 0(q)
    fadd.s w, u, v   # 算
    fsub.s v, u, v
    fsw w, 0(p)      # 写
    fsw v, 0(q)

2 读 + 2 写 + 2 算，缺一不可。想再少只能让数据留在寄存器里——也就是
pass 2 做的事，但它只覆盖前几级；后面的级数跨得远，只能走内存。

现场怎么调、每个开关怎么选、结果怎么看：见同目录 `FWHT_TUNING.md`。
"""

from dataclasses import dataclass, replace

from scratchv.backend.kernels.loopgen import prologue, epilogue


# ═══════════════════════════════════════════════════════════════════════════
# 配置
# ═══════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class FwhtConfig:
    """生成器的全部开关。改这里，或者用命令行 `--set 名字=值`。"""

    radix: int = 16          # 第一段寄存器融合的元素数（2 的幂：2/4/8/16）
    unroll: int = 8          # 主循环内层展开的蝶形数（2 的幂，≤ radix）
    block_unroll: int = 1    # 第一段每次做几个 radix 块（1/2/4，省循环开销）
    text_pad: int = 0        # .text 尾部垫字节；改变 .data/.bss 的落点
    data_align: int = 0      # .data/.bss 的对齐（如 64 → 缓存行对齐）
    code_pad: int = 0        # 在 cnn_entry 之前垫字节；改变整段代码的落点
    # 注：不能用 .balign 对齐 .text 里的各段——链接时带了 --no-relax，
    #     .text 里的 .balign 会生成 R_RISCV_ALIGN 重定位，直接链接失败。

    def __post_init__(self):
        if not _is_pow2(self.radix) or self.radix < 2 or self.radix > 16:
            raise ValueError(f'radix 必须是 2/4/8/16 之一，收到 {self.radix}')
        if not _is_pow2(self.unroll) or self.unroll < 2:
            raise ValueError(f'unroll 必须是 ≥2 的 2 的幂，收到 {self.unroll}')
        if not _is_pow2(self.block_unroll) or self.block_unroll < 1:
            raise ValueError(f'block_unroll 必须是 1/2/4/…，收到 {self.block_unroll}')
        if self.text_pad < 0 or self.text_pad % 4:
            raise ValueError(f'text_pad 必须是非负 4 的倍数，收到 {self.text_pad}')
        if self.data_align < 0 or (self.data_align and
                                   (self.data_align & (self.data_align - 1))):
            raise ValueError(f'data_align 必须是非负 2 的幂，收到 {self.data_align}')
        if self.code_pad < 0 or self.code_pad % 4:
            raise ValueError(f'code_pad 必须是非负 4 的倍数，收到 {self.code_pad}')

    @property
    def effective_unroll(self) -> int:
        """实际使用的展开因子：不能超过 radix（见模块 docstring pass 4）。"""
        return min(self.unroll, self.radix)


def _is_pow2(v: int) -> bool:
    return v > 0 and not (v & (v - 1))


# ═══════════════════════════════════════════════════════════════════════════
# 小工具
# ═══════════════════════════════════════════════════════════════════════════

class _Labels:
    """局部标签发号器，避免各段代码重名。"""

    def __init__(self):
        self._n = 0

    def __call__(self, prefix: str) -> str:
        self._n += 1
        return f'.Lfwht_{prefix}_{self._n}'


def _plan_comment(cfg: FwhtConfig, target) -> list[str]:
    """把「这次开了哪些 pass」写进产物开头，方便事后对照。"""
    u = cfg.effective_unroll
    capped = '' if u == cfg.unroll else f'（unroll {cfg.unroll} 被 radix 压到 {u}）'
    return [
        '# ═══════════════════════════════════════════════════════════════',
        '# fwht 生成计划（改 bodies/fwht.py 的 FwhtConfig 或 --set 可调）',
        f'#   复制融合 + 寄存器融合 : radix={cfg.radix}',
        f'#   指针递推              : 开',
        f'#   主循环展开            : unroll={u}{capped}',
        f'#   第一段块循环展开      : block_unroll={cfg.block_unroll}',
        f'#   段尾填充 / 段对齐     : text_pad={cfg.text_pad} data_align={cfg.data_align}',
        f'#   代码段对齐            : code_pad={cfg.code_pad}',
        f'#   浮点寄存器池          : {len(target.fp_regs)} 个',
        '# ═══════════════════════════════════════════════════════════════',
    ]


# ═══════════════════════════════════════════════════════════════════════════
# pass 2 + 4：第一段（寄存器融合的块循环）
# ═══════════════════════════════════════════════════════════════════════════

def _emit_block_body(cfg, dtype, target, b: int, src: str, dst: str,
                     sbase: int, dbase: int) -> list[str]:
    """一个 b 元素的「读入 → log2(b) 级寄存器蝶形 → 写出」块。

    块内用两组各 b 个的寄存器轮换：第 s 级从当前组读、往另一组写，
    所以每个蝶形只要 1 条加 + 1 条减，没有 fmv。
    两组一共 2b 个寄存器，b=16 时正好用满 32 个浮点寄存器。

    `sbase`/`dbase` 是这个块在输入/输出数组里的字节偏移。
    """
    regs = list(target.fp_regs[:2 * b])
    cur, nxt = regs[:b], regs[b:]
    L, S, ADD, SUB = dtype.load, dtype.store, dtype.add, dtype.sub

    out = [f'    {L} {cur[i]}, {sbase + i * 4}({src})' for i in range(b)]
    for s in range(b.bit_length() - 1):
        span = 1 << s
        for i in range(0, b, 2 * span):
            for j in range(span):
                lo, hi = cur[i + j], cur[i + j + span]
                out.append(f'    {ADD} {nxt[i + j]}, {lo}, {hi}')
                out.append(f'    {SUB} {nxt[i + j + span]}, {lo}, {hi}')
        cur, nxt = nxt, cur
    out += [f'    {S} {cur[i]}, {dbase + i * 4}({dst})' for i in range(b)]
    return out


def _emit_block_path(cfg, dtype, target, b: int, labels: _Labels) -> list[str]:
    """第一段的块循环：把所有元素按 b 个一组过一遍（可以带块循环展开）。"""
    bu = cfg.block_unroll
    L, S, ADD, SUB = dtype.load, dtype.store, dtype.add, dtype.sub
    src, dst = 'a3', 'a4'
    out = [f'.Lfwht_blk{b}:', f'    mv {src}, a0', f'    mv {dst}, a1']

    def one_block(sbase: int, dbase: int) -> list[str]:
        return _emit_block_body(cfg, dtype, target, b, src, dst, sbase, dbase)

    if bu == 1:
        out += [f'    slli t3, a2, 2', f'    add t3, {src}, t3',
                f'.Lfwht_blkloop{b}:',
                *one_block(0, 0),
                f'    addi {src}, {src}, {b * 4}',
                f'    addi {dst}, {dst}, {b * 4}',
                f'    bne {src}, t3, .Lfwht_blkloop{b}']
    else:
        main, tail, tailloop, done = (labels('blkmain'), labels('blktail'),
                                      labels('blktailloop'), labels('blkdone'))
        step = bu * b * 4
        out += [
            f'    srli t2, a2, {b.bit_length() - 1}',       # 块数
            f'    li t0, {bu}',
            f'    blt t2, t0, {tail}',
            f'    andi t4, t2, -{bu}',                       # 主循环覆盖的块数
            f'    slli t4, t4, {b.bit_length() - 1 + 2}',
            f'    add t4, {src}, t4',                        # 主循环结束地址
            f'{main}:',
        ]
        for k in range(bu):
            out += one_block(k * b * 4, k * b * 4)
        out += [
            f'    addi {src}, {src}, {step}',
            f'    addi {dst}, {dst}, {step}',
            f'    bne {src}, t4, {main}',
            f'{tail}:',
            f'    andi t2, t2, {bu - 1}',
            f'    beqz t2, {done}',
            f'{tailloop}:',
            *one_block(0, 0),
            f'    addi {src}, {src}, {b * 4}',
            f'    addi {dst}, {dst}, {b * 4}',
            f'    addi t2, t2, -1',
            f'    bnez t2, {tailloop}',
            f'{done}:',
        ]
    out += [f'    li s6, {b}',
            f'    bge s6, a2, .Lfwht_smallret{b}',   # N == b：已经做完
            '    j .Lfwht_stages',
            f'.Lfwht_smallret{b}:',
            '    ret']
    return out


# ═══════════════════════════════════════════════════════════════════════════
# pass 3 + 4：主循环（span 从 radix 翻倍到 N）
# ═══════════════════════════════════════════════════════════════════════════

def _emit_stages(cfg, dtype) -> list[str]:
    """所有剩余级共用一个循环：

        span = radix, 2·radix, … , N/2
        每组 p..p+span  与  q=p+span..p+2·span
        内层一次做 unroll 个蝶形（unroll 整除 span，无余数）

    寄存器约定（整数）：
        s0 = out 基址   s1 = p   s2 = q   s3 = out 末尾
        s4 = 本组第二个半区起点（内层结束时的 p）
        s7 = span·4（每组的步长）   s6 = 当前 span   a2 = N
    浮点：dtype.tmp1/tmp2/prod 三个（f32 即 ft1/ft2/ft3）

    注意组步长是 **span·4**，不是 2·span·4：内层已经把 p 从组首推进到
    「第二半区起点」，再走一个 span 就正好是下一组的组首。
    """
    u = cfg.effective_unroll
    L, S, ADD, SUB = dtype.load, dtype.store, dtype.add, dtype.sub
    U, V, W = dtype.tmp1, dtype.tmp2, dtype.prod

    def butterfly(off: int) -> list[str]:
        return [
            f'    {L} {U}, {off}(s1)',
            f'    {L} {V}, {off}(s2)',
            f'    {ADD} {W}, {U}, {V}',
            f'    {SUB} {V}, {U}, {V}',
            f'    {S} {W}, {off}(s1)',
            f'    {S} {V}, {off}(s2)',
        ]

    return [
        '.Lfwht_stages:',
        '    bge  s6, a2, .Lret',              # span >= N → 做完
        '    mv   s1, s0',                     # p = out
        '    slli s7, s6, 2',                  # span*4
        '    add  s2, s1, s7',                 # q = p + span*4
        '.Lfwht_group:',
        '    add  s4, s1, s7',                 # 本组内层终点（每组重算）',
        '.Lfwht_inner:',
        *[line for k in range(u) for line in butterfly(k * 4)],
        f'    addi s1, s1, {u * 4}',
        f'    addi s2, s2, {u * 4}',
        '    bne  s1, s4, .Lfwht_inner',
        '    add  s1, s1, s7',                 # 下一组
        '    add  s2, s2, s7',
        '    blt  s1, s3, .Lfwht_group',
        '    slli s6, s6, 1',                  # span <<= 1
        '    j    .Lfwht_stages',
    ]


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════

def _emit_small_n(dtype) -> list[str]:
    """兜底：N = 0/1/2。比赛只给 2 的幂且 ≥4，但尺寸无关的代码不该在这里崩。"""
    L, S, ADD, SUB = dtype.load, dtype.store, dtype.add, dtype.sub
    U, V, W = dtype.tmp1, dtype.tmp2, dtype.prod
    return [
        '.Lfwht_small:',
        '    blez a2, .Lret',                 # N == 0
        f'    {L} {U}, 0(a0)',
        '    li   t0, 2',
        '    blt  a2, t0, .Lfwht_copy1',      # N == 1
        f'    {L} {V}, 4(a0)',
        f'    {ADD} {W}, {U}, {V}',
        f'    {SUB} {V}, {U}, {V}',
        f'    {S} {W}, 0(a1)',
        f'    {S} {V}, 4(a1)',
        '    j    .Lret',
        '.Lfwht_copy1:',
        f'    {S} {U}, 0(a1)',
    ]


def build(target, dtype, unroll: int = 1, config: FwhtConfig | None = None) -> list[str]:
    """生成 fwht 的完整汇编（不含 .data/.bss 之外的任何运行时假设）。

    `unroll` 是旧接口：pipeline 会把它当"主循环展开"传进来。
    `config` 是新的完整开关组；两者都给时以 config 为准，unroll≠1 时覆盖它。
    """
    cfg = config or FwhtConfig()
    if unroll != 1:
        cfg = replace(cfg, unroll=unroll)

    if dtype.bank != 'fp':
        raise ValueError('fwht 的可调生成器只支持浮点寄存器组（f32）；'
                         f'当前 dtype={dtype.name} 在 {dtype.bank} 组')

    max_b = len(target.fp_regs) // 2
    if cfg.radix > max_b:
        raise ValueError(f'radix={cfg.radix} 需要 {2 * cfg.radix} 个浮点寄存器，'
                         f'{target.name} 只有 {len(target.fp_regs)} 个')

    labels = _Labels()
    out: list[str] = []
    out += _plan_comment(cfg, target)
    if cfg.code_pad:
        # 纯字节填充，不产生 R_RISCV_ALIGN；cnn_entry 之前的字节不会被执行。
        out += ['.text', f'.space {cfg.code_pad}']
    out += prologue()

    # ---- 入口：保存 out 基址，算 out 末尾，按 N 选第一段块大小 ----
    out += [
        '    blez a2, .Lret',
        '    li   t0, 4',
        '    blt  a2, t0, .Lfwht_small',      # N = 1/2 走兜底
        '    mv   s0, a1',                     # out 基址（第一段会移动 a1 的副本）
        '    slli t0, a2, 2',
        '    add  s3, s0, t0',                 # out 末尾
    ]

    if cfg.radix == 2:
        radices = [2]
    else:
        radices = [r for r in (4, 8, 16) if r <= cfg.radix]
    # 选块大小：从大到小比 N；都不够就落到最小的那块。
    # 块路径按「小 → 大」发射，让 N=4 的执行路径紧挨着入口（少几条取指未命中）。
    for b in list(reversed(radices))[:-1]:
        out += [f'    li t0, {b}', f'    bge a2, t0, .Lfwht_blk{b}']
    # 直接落到 radices[0] 的块路径（它是紧接着发射的第一段）

    for b in radices:
        out += _emit_block_path(cfg, dtype, target, b, labels)

    out += _emit_stages(cfg, dtype)
    out += _emit_small_n(dtype)
    out += epilogue()

    if cfg.text_pad:
        out += ['.text', f'.space {cfg.text_pad}']
    if cfg.data_align:
        out += ['.data', f'.balign {cfg.data_align}', '.word 0',
                '.bss', f'.balign {cfg.data_align}', '.space 1']
    return out
