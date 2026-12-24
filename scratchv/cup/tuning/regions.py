# -*- coding: utf-8 -*-
"""按代码段统计动态指令数。

数据来源是 qemu 的单步执行日志（``runner.exec_counts``）：日志每条指令一行、
带运行时地址。再用 ``llvm-objdump`` 反汇编，得到「地址 → 汇编指令」和
「地址 → 所在段名」，两边按地址对齐，就能回答：

- 每个代码段（第一段块循环、主循环、入口…）各执行了多少条指令；
- 热点是哪些具体指令，各执行了多少次。

生成的汇编里，每个循环开头都有 ``.L`` 标签（fwht 是 ``.Lfwht_*``，
conv2d 是 ``.Loh/.Lkh/.Lc`` 等，spgemm 是 ``.La/.Lb/.Lz`` 等）；这些本地
标签会保留在 ELF 的符号表里，``llvm-objdump`` 会把它们打印成
``地址 <标签>:`` 的形式，所以不需要为剖析改动生成器。

缓存未命中不是这里算的：插件按指令地址给出 ``d_miss`` / ``i_miss``，
``profile`` 再把它和指令地址对齐后按段汇总。另外按指令类型（读、写、
浮点、整数、分支）汇总静态条数和动态次数，并用往回跳的分支找出最内层
循环，报循环体大小和控制开销。
"""

from __future__ import annotations

import collections
import re
import subprocess

from .problems import MISS_PENALTY

_UNNAMED = '(未命名)'

# 段名归到用户能看懂的区域，按题目分开。前缀规则按顺序匹配，越具体的越靠前
# （例如 `.Lfwht_smallret*` 必须先于 `.Lfwht_small*`）。
_RULES_BY_PROBLEM: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    'fwht': (
        ('第一段块循环', ('.Lfwht_blk', '.Lfwht_smallret')),
        ('主循环', ('.Lfwht_stages', '.Lfwht_group', '.Lfwht_inner')),
        ('小尺寸兜底', ('.Lfwht_small', '.Lfwht_copy1')),
    ),
    'conv2d': (
        ('输出位置循环', ('.Loh', '.Low')),
        ('卷积核循环', ('.Lkh', '.Lkw')),
        ('输入通道循环', ('.Lc',)),
        ('写回输出', ('.Lstore',)),
        ('块收尾', ('.Ldone',)),
        ('批次/通道循环', ('.Lb', '.Locv', '.Loctail')),
    ),
    'spgemm': (
        ('B 行索引', ('.Lkptr', '.Lkskip', '.Lrz', '.Lcnt', '.Lpre')),
        ('输出清零', ('.Lz',)),
        ('A 元素循环', ('.La', '.Lrowok')),
        ('B 行乘累加', ('.Lb', '.Lone', '.Ltwo', '.Lnexta')),
        ('收尾', ('.LdoneA',)),
    ),
}

_DEFAULT_PROBLEM = 'fwht'

_LABEL_RE = re.compile(r'^([0-9a-f]+) <(.+)>:$')
_INSN_RE = re.compile(r'^\s+([0-9a-f]+):\s+(.*)$')

# 指令类型。读/写只算真正访问内存的 load/store；浮点只算浮点运算，
# 浮点 load/store 归到读/写；剩下的整数、地址计算都算「整数」。
_KINDS = ('读', '写', '浮点', '整数', '分支')
_LOADS = {'lw', 'lh', 'lb', 'lbu', 'lhu', 'ld', 'lwu', 'flw', 'fld', 'flh'}
_STORES = {'sw', 'sh', 'sb', 'sd', 'sq', 'fsw', 'fsd', 'fsh'}
_FP_PREFIXES = (
    'fadd', 'fsub', 'fmul', 'fdiv', 'fsqrt', 'fmadd', 'fmsub', 'fnmadd',
    'fnmsub', 'fabs', 'fneg', 'fsgnj', 'fcvt', 'fmv', 'fmin', 'fmax',
    'fclass', 'feq', 'flt', 'fle')


def _opcode(text: str) -> str:
    parts = text.split()
    if not parts:
        return ''
    op = parts[0].lower()
    return op[2:] if op.startswith('c.') else op


def _kind(text: str) -> str:
    op = _opcode(text)
    if op in _LOADS:
        return '读'
    if op in _STORES:
        return '写'
    if op.startswith('b') or op in ('j', 'jal', 'jalr', 'jr', 'ret',
                                    'call', 'tail'):
        return '分支'
    if op.startswith(_FP_PREFIXES):
        return '浮点'
    return '整数'


def _scan(elf_path: str, dump: str | None = None
          ) -> tuple[dict[int, str], list[tuple[int, str]], int | None]:
    """返回 (地址→标签, [(地址, 汇编)], ``cnn_entry`` 地址)。"""
    if dump is None:
        dump = _objdump(elf_path)
    labels: dict[int, str] = {}
    entries: list[tuple[int, str]] = []
    for line in dump.splitlines():
        m = _LABEL_RE.match(line)
        if m:
            labels[int(m.group(1), 16)] = m.group(2)
            continue
        m = _INSN_RE.match(line)
        if m:
            entries.append((int(m.group(1), 16),
                            m.group(2).replace('\t', ' ').strip()))
    cnn = next((addr for addr, name in labels.items()
                if name == 'cnn_entry'), None)
    return labels, entries, cnn


def _branch_target(text: str, by_name: dict[str, int]) -> int | None:
    """从反汇编文本里取直接跳转的目标地址；间接跳转返回 None。"""
    op = _opcode(text)
    if not (op.startswith('b') or op in ('j', 'jal')):
        return None
    m = re.search(r'0x([0-9a-f]+)', text)
    if m:
        return int(m.group(1), 16)
    # 有些 objdump 只打印标签名，不打印地址。
    for token in reversed(re.findall(r'[A-Za-z_.$][\w.$]*', text)):
        if token in by_name:
            return by_name[token]
    return None


def _loops(entries: list[tuple[int, str]], labels: dict[int, str],
           counts: dict[int, int], cnn: int | None) -> list[dict]:
    """找出执行过的最内层循环。

    做法：往回跳的直接分支就是一条循环回边；回边目标到分支之间是循环体。
    外层循环体包含内层循环，直接比较会把内层指令重复算到外层，所以只保留
    最内层（没有别的循环嵌在它里面）。
    """
    if not entries:
        return []
    index_of = {addr: i for i, (addr, _text) in enumerate(entries)}
    by_name = {name: addr for addr, name in labels.items()}
    back: dict[int, tuple[int, int]] = {}   # 循环头 → (起, 止)
    for idx, (addr, text) in enumerate(entries):
        if cnn is not None and addr < cnn:
            continue
        target = _branch_target(text, by_name)
        if target is None or target >= addr:
            continue
        start = index_of.get(target)
        if start is None:
            continue
        old = back.get(target)
        if old is None or idx > old[1]:
            back[target] = (start, idx)

    loops = []
    for header, (start, end) in back.items():
        # 循环头每进一次执行一次；比回边次数稳（循环可能有多个回边，
        # 也可能从循环头直接跳出）。
        rounds = counts.get(header, 0)
        if rounds < 2:
            continue
        body = entries[start:end + 1]
        kinds = collections.Counter(_kind(text) for _addr, text in body)
        dynamic = sum(counts.get(addr, 0) for addr, _text in body)
        if dynamic <= 0:
            continue
        ctrl = kinds['整数'] + kinds['分支']
        loops.append({
            'label': labels.get(header, f'{header:#x}'),
            'start': start,
            'end': end,
            'static': len(body),
            'rounds': rounds,
            'branch': kinds['分支'],
            'integer': kinds['整数'],
            'ctrl': ctrl,
            'kinds': kinds,
            'dynamic': dynamic,
        })

    for loop in loops:
        loop['depth'] = sum(
            1 for other in loops
            if other is not loop
            and loop['start'] <= other['start']
            and other['end'] <= loop['end']
            and (other['start'], other['end']) != (loop['start'], loop['end']))
    inner = [loop for loop in loops if loop['depth'] == 0]
    inner.sort(key=lambda loop: (-loop['dynamic'], loop['label']))
    return inner


def _kind_summary(entries: list[tuple[int, str]], counts: dict[int, int],
                  cnn: int | None
                  ) -> tuple[collections.Counter[str],
                             collections.Counter[str]]:
    """内核代码（``cnn_entry`` 之后）的静态类型条数和动态执行次数。"""
    static: collections.Counter[str] = collections.Counter()
    dynamic: collections.Counter[str] = collections.Counter()
    for addr, text in entries:
        if cnn is not None and addr < cnn:
            continue
        kind = _kind(text)
        static[kind] += 1
        dynamic[kind] += counts.get(addr, 0)
    return static, dynamic


def _kind_rows(static: collections.Counter[str],
               dynamic: collections.Counter[str], indent: str) -> list[str]:
    st = sum(static.values())
    dt = sum(dynamic.values()) or 1
    rows = [f'{indent}类型      静态条数   占比      动态次数    占比']
    for kind in _KINDS:
        s = static[kind]
        d = dynamic[kind]
        rows.append(f'{indent}{kind:<6}{s:>8}  {100 * s / max(st, 1):6.1f}%'
                    f'{d:>12}  {100 * d / dt:6.1f}%')
    rows.append(f'{indent}{"合计":<6}{st:>8}  {100.0:6.1f}%'
                f'{sum(dynamic.values()):>12}  {100.0:6.1f}%')
    return rows


def _loop_rows(loops: list[dict], indent: str) -> list[str]:
    rows = [f'{indent}循环                      循环体   进入次数   分支/轮'
            f'  整数/轮  控制占比   动态指令']
    for loop in loops:
        ratio = 100 * loop['ctrl'] / max(loop['static'], 1)
        rows.append(
            f'{indent}{loop["label"]:<24}{loop["static"]:>7}'
            f'{loop["rounds"]:>7}{loop["branch"]:>8}{loop["integer"]:>8}'
            f'{ratio:>8.1f}%{loop["dynamic"]:>10}')
    return rows


def _rules(problem: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return _RULES_BY_PROBLEM.get(problem,
                                 _RULES_BY_PROBLEM[_DEFAULT_PROBLEM])


def _region_name(label: str, problem: str = _DEFAULT_PROBLEM) -> str:
    for name, prefixes in _rules(problem):
        if any(label.startswith(p) for p in prefixes):
            return name
    if label == 'cnn_entry':
        return '内核入口'
    if label == '_start' or label.startswith('__'):
        return '测试程序'
    return label or _UNNAMED


def _is_region_label(name: str, problem: str) -> bool:
    """这个标签是否该切换代码段归属。

    ``cnn_entry`` 这类全局符号要切；``.Lpcrel_hi`` 是链接器插进来的，
    不切；``.L`` 局部标签里只认本题目规则列出的前缀。
    """
    if not name.startswith('.'):
        return True
    return any(name.startswith(p)
               for _region, prefixes in _rules(problem)
               for p in prefixes)


def _objdump(elf_path: str) -> str:
    """反汇编成文本。

    ``--mattr=+f,+m`` 用来解码浮点/乘除指令；老版本 objdump 不认这个参数
    时退回普通反汇编（浮点指令会显示成 <unknown>，但地址和分组仍然可用）。
    """
    for extra in (['--mattr=+f,+m'], []):
        try:
            res = subprocess.run(
                ['llvm-objdump', '-d', '--no-show-raw-insn', *extra,
                 elf_path],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=60)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return ''
        if res.returncode == 0 and res.stdout:
            return res.stdout.decode('utf-8', 'replace')
    return ''


def _disassemble(elf_path: str, problem: str = _DEFAULT_PROBLEM,
                 dump: str | None = None
                 ) -> tuple[dict[int, str], dict[int, str]]:
    """返回 (地址→段名, 地址→汇编文本)。"""
    if dump is None:
        dump = _objdump(elf_path)
    label_of: dict[int, str] = {}
    text_of: dict[int, str] = {}
    current = ''
    for line in dump.splitlines():
        m = _LABEL_RE.match(line)
        if m:
            name = m.group(2)
            # 只让有意义的段名切换归属；.Lpcrel_hi 之类仍算在入口段里。
            if _is_region_label(name, problem):
                current = name
            continue
        m = _INSN_RE.match(line)
        if m:
            addr = int(m.group(1), 16)
            label_of[addr] = current
            text_of[addr] = m.group(2).replace('\t', ' ').strip()
    return label_of, text_of


def profile(elf_path: str, counts: dict[int, int], top: int = 8,
            pc_stats: dict[int, dict] | None = None,
            cache: dict | None = None,
            problem: str = _DEFAULT_PROBLEM) -> dict:
    """把 ``{地址: 次数}`` 汇总成按段/按指令的报告。

    ``pc_stats`` 是插件给出的 ``{地址: {d_miss, i_miss}}``；``cache`` 是
    插件的汇总数，用来核对按地址拆开后的合计。没有插件数据时只报指令数。

    返回的 dict 包含：``total``、``d_miss``/``i_miss``（按地址合计）、
    ``regions``（``(段名, 指令数, d_miss, i_miss)``，按指令数降序）、
    ``top``（``(地址, 次数, 汇编, 段名, d_miss, i_miss)``）、``unknown``、
    ``miss_unknown``、``distinct``、``lines``、``kinds``（内核代码按指令
    类型的静态/动态计数）和 ``loops``（执行过的最内层循环）。
    """
    dump = _objdump(elf_path)
    label_of, text_of = _disassemble(elf_path, problem, dump)
    _labels, entries, cnn = _scan(elf_path, dump)

    by_region: collections.Counter[str] = collections.Counter()
    unknown = 0
    for pc, n in counts.items():
        label = label_of.get(pc)
        if label is None:
            unknown += n
        else:
            by_region[_region_name(label, problem)] += n

    pc_stats = pc_stats or {}
    have_miss = bool(cache and cache.get('pc_stats_ok'))
    d_region: collections.Counter[str] = collections.Counter()
    i_region: collections.Counter[str] = collections.Counter()
    d_total = i_total = miss_unknown = 0
    for pc, st in pc_stats.items():
        d = int(st.get('d_miss', 0))
        i = int(st.get('i_miss', 0))
        d_total += d
        i_total += i
        label = label_of.get(pc)
        if label is None:
            miss_unknown += d + i
        else:
            name = _region_name(label, problem)
            d_region[name] += d
            i_region[name] += i

    regions = sorted(
        ((name, by_region.get(name, 0),
          d_region.get(name, 0), i_region.get(name, 0))
         for name in set(by_region) | set(d_region) | set(i_region)),
        key=lambda r: (-r[1], r[0]))

    def _row(pc: int, n: int) -> tuple:
        st = pc_stats.get(pc, {})
        return (pc, n, text_of.get(pc, '?'),
                _region_name(label_of.get(pc, ''), problem),
                int(st.get('d_miss', 0)), int(st.get('i_miss', 0)))

    top_rows = [_row(pc, n)
                for pc, n in collections.Counter(counts).most_common(top)]

    # 按「自己贡献的 cost」再排一份：命中多的指令未必最贵，未命中也要算进去。
    by_cost = []
    for pc, n in counts.items():
        row = _row(pc, n)
        by_cost.append((n + MISS_PENALTY * (row[4] + row[5]), row))
    by_cost.sort(key=lambda item: (-item[0], -item[1][1], item[1][0]))
    top_cost = [row for _cost, row in by_cost[:top]]

    return {
        'total': sum(counts.values()),
        'd_miss': d_total,
        'i_miss': i_total,
        'cache': cache,
        'have_miss': have_miss,
        'miss_unknown': miss_unknown,
        'regions': regions,
        'top': top_rows,
        'top_cost': top_cost,
        'unknown': unknown,
        'distinct': len(counts),
        'lines': len({pc >> 6 for pc in counts}),
        'kinds': _kind_summary(entries, counts, cnn),
        'loops': _loops(entries, _labels, counts, cnn),
    }


def annotate(source: str, counts: dict[int, int], elf_path: str,
             note: str = '', pc_stats: dict[int, dict] | None = None,
             cache: dict | None = None,
             problem: str = _DEFAULT_PROBLEM) -> str:
    """把执行次数和缓存未命中注回 .s 源码的行尾。

    做法：链接后的 ELF 里，``cnn_entry`` 之后就是选手代码，按地址顺序列出
    指令；生成的 .s 里指令行也是同一顺序，两边一一对应后把统计写回源码。
    行数对不上（伪指令被展开等）就抛 ``ValueError`` —— 宁可不标，也不标错。
    """
    dump = _objdump(elf_path)
    labels, entries, cnn = _scan(elf_path, dump)
    if cnn is None:
        raise ValueError('反汇编里找不到 cnn_entry，无法标注')
    insns = [(addr, text) for addr, text in entries if addr >= cnn]

    raw = source.splitlines()
    lines: list[int] = []
    for i, line in enumerate(raw):
        s = line.strip()
        if not s or s.startswith('#') or s.startswith('.'):
            continue
        if s.endswith(':'):          # 标签，不是指令
            continue
        lines.append(i)
    if len(lines) != len(insns):
        raise ValueError(
            f'源码指令行数（{len(lines)}）和反汇编指令数（{len(insns)}）'
            '不一致，可能有伪指令被展开，无法逐行标注')

    pc_stats = pc_stats or {}
    have_miss = bool(cache and cache.get('pc_stats_ok'))
    for i, (addr, text) in zip(lines, insns):
        tail = f'# x{counts.get(addr, 0)}'
        st = pc_stats.get(addr, {})
        dm = int(st.get('d_miss', 0))
        im = int(st.get('i_miss', 0))
        if dm:
            tail += f' d_miss={dm}'
        if im:
            tail += f' i_miss={im}'
        tail += f' [{_kind(text)}]'
        raw[i] = f'{raw[i].rstrip():<40}  {tail}'

    in_file = sum(counts.get(addr, 0) for addr, _ in insns)
    extra = sum(counts.values()) - in_file
    where = f'{note}；本文件 {in_file} 条' if note else f'本文件 {in_file} 条'
    if extra:
        where += f'，另 {extra} 条在测试程序入口'

    # 按代码段汇总，百分比以「本文件」的总数为分母；入口那 22 条不在这份
    # 文件里，所以不参与分母，否则占比会凭空少一截。
    label_of, _text_of = _disassemble(elf_path, problem, dump)
    by_region: collections.Counter[str] = collections.Counter()
    d_region: collections.Counter[str] = collections.Counter()
    i_region: collections.Counter[str] = collections.Counter()
    in_d = in_i = 0
    for addr, _text in insns:
        name = _region_name(label_of.get(addr, ''), problem)
        by_region[name] += counts.get(addr, 0)
        st = pc_stats.get(addr, {})
        dm = int(st.get('d_miss', 0))
        im = int(st.get('i_miss', 0))
        in_d += dm
        in_i += im
        d_region[name] += dm
        i_region[name] += im

    if have_miss:
        head = [f'# ── 剖析标注：行尾 xN 是执行次数，'
                f'd_miss/i_miss 是该指令引起的缓存未命中（{where}）──']
    else:
        head = [f'# ── 剖析标注：行尾 xN 是该指令的执行次数（{where}）──']
    if have_miss:
        cd = int(cache.get('d_miss', 0))
        ci = int(cache.get('i_miss', 0))
        line = f'# 缓存：本文件 d_miss={in_d}，i_miss={in_i}'
        if (cd, ci) != (in_d, in_i):
            line += (f'；另 d_miss={cd - in_d}，i_miss={ci - in_i} '
                     '在测试程序入口')
        head.append(line)
    if in_file:
        head.append('# 按代码段：')
        if have_miss:
            cdenom = (in_file + MISS_PENALTY * (in_d + in_i)) or 1
            head.append('#   代码段             指令数   占比    d_miss'
                        '  i_miss      cost   占比')
            for name, n in by_region.most_common():
                dm = d_region[name]
                im = i_region[name]
                cost = n + MISS_PENALTY * (dm + im)
                head.append(f'#   {name:<12}{n:>9} {100 * n / in_file:5.1f}%'
                            f'{dm:>9}{im:>8}{cost:>10}'
                            f' {100 * cost / cdenom:5.1f}%')
        else:
            for name, n in by_region.most_common():
                head.append(f'#   {name:<14}{n:>7}  {100 * n / in_file:5.1f}%')
        head.append('#')

    kind_static, kind_dynamic = _kind_summary(entries, counts, cnn)
    if in_file and any(kind_static.values()):
        head.append('# 按指令类型（本文件，静态 / 动态）：')
        head += _kind_rows(kind_static, kind_dynamic, '#   ')
        head.append('#')

    loops = _loops(entries, labels, counts, cnn)
    if loops:
        head.append('# 最内层循环（控制 = 整数 + 分支，'
                    '按静态循环体算，是上限）：')
        head += _loop_rows(loops, '#   ')
        head.append('#')
    return '\n'.join(head + raw) + '\n'


def format_report(label: str, prof: dict,
                  measured: dict | int | None = None) -> list[str]:
    """把 ``profile`` 的结果排成给人看的几行。

    ``measured`` 是正常测量的结果行；给了就做一致性自检——指令数、
    d_miss、i_miss 任何一项对不上，后面的拆分数字都不能直接信。
    """
    if 'error' in prof:
        return [f'{label}: {prof["error"]}']

    total = prof['total']
    lines = [f'{label}: 共 {total} 条指令，'
             f'{prof["distinct"]} 条不同指令，'
             f'落在 {prof["lines"]} 个 64B 代码块里']

    cache = prof.get('cache')
    m_instr = m_cost = None
    check_from = '正常测量'
    if isinstance(measured, dict):
        m_instr = measured.get('instructions')
        m_cost = measured.get('cost')
    elif isinstance(measured, int):
        m_instr = measured
    if m_instr is None and cache and cache.get('instructions') is not None:
        # 没跑 --measure 时，拿插件自己数的指令数做自检。
        m_instr = cache['instructions']
        check_from = '缓存插件'
    if m_instr is not None:
        if m_instr == total:
            lines.append(f'  自检：与{check_from}的指令数一致')
        else:
            lines.append(f'  自检：与{check_from}不一致'
                         f'（{check_from} {m_instr}，单步统计 {total}），'
                         f'日志格式可能变了，结果仅供参考')
    if prof['unknown']:
        lines.append(f'  有 {prof["unknown"]} 条指令没对上反汇编，'
                     f'占比 {100 * prof["unknown"] / max(total, 1):.1f}%')

    have_miss = prof.get('have_miss', False)
    denom = total or 1
    d_total = prof.get('d_miss', 0)
    i_total = prof.get('i_miss', 0)
    cost_total = total + MISS_PENALTY * (d_total + i_total)
    if cache is None:
        lines.append('  缓存：统计不可用（插件缺失或运行失败），只报指令数')
    elif have_miss:
        cd = cache.get('d_miss', 0)
        ci = cache.get('i_miss', 0)
        line = f'  缓存：d_miss={cd}，i_miss={ci}'
        if cd == d_total and ci == i_total:
            line += f'；按地址合计一致，cost={cost_total}'
        else:
            line += (f'；按地址合计 d_miss={d_total}，i_miss={i_total}，'
                     f'对不上，拆分结果仅供参考')
        lines.append(line)
        if m_cost is not None and m_cost != cost_total:
            lines.append(f'  cost 自检：拆分合计 {cost_total}，'
                         f'正常测量 {m_cost}')
    elif cache.get('d_miss') or cache.get('i_miss'):
        lines.append('  缓存：插件没有输出按指令的未命中明细'
                     '（cache.so 可能是旧版，请重新构建）')
    if prof.get('miss_unknown'):
        lines.append(f'  有 {prof["miss_unknown"]} 次缓存未命中对不上反汇编')

    lines.append('  按代码段：')
    if have_miss:
        cdenom = cost_total or 1
        lines.append('    代码段             指令数   占比    d_miss  i_miss'
                     '      cost   占比')
        for name, n, d, i in prof['regions']:
            cost = n + MISS_PENALTY * (d + i)
            lines.append(
                f'    {name:<12}{n:>9} {100 * n / denom:5.1f}%'
                f'{d:>9}{i:>8}{cost:>10} {100 * cost / cdenom:5.1f}%')
    else:
        for name, n, _d, _i in prof['regions']:
            lines.append(f'    {name:<12} {n:>9}  {100 * n / denom:5.1f}%')

    kinds = prof.get('kinds')
    if kinds and any(kinds[0].values()):
        lines.append('  按指令类型（内核代码，静态 / 动态）：')
        lines += _kind_rows(kinds[0], kinds[1], '    ')

    if prof.get('loops'):
        lines.append('  最内层循环（控制 = 整数 + 分支，'
                     '按静态循环体算，是上限）：')
        lines += _loop_rows(prof['loops'], '    ')

    if prof['top']:
        lines.append(f'  最热的 {len(prof["top"])} 条指令：')
        for pc, n, text, region, d, i in prof['top']:
            if have_miss:
                cost = n + MISS_PENALTY * (d + i)
                lines.append(f'    {pc:#010x} x{n:<7} {text:<26} [{region}]'
                             f' d_miss={d} i_miss={i} cost={cost}')
            else:
                lines.append(f'    {pc:#010x} x{n:<7} {text:<26} [{region}]')

    if have_miss and (d_total or i_total) and prof.get('top_cost'):
        lines.append(f'  最费的 {len(prof["top_cost"])} 条指令'
                     f'（自身 cost = 次数 + {MISS_PENALTY}×未命中）：')
        for pc, n, text, region, d, i in prof['top_cost']:
            cost = n + MISS_PENALTY * (d + i)
            lines.append(f'    {pc:#010x} x{n:<7} {text:<26} [{region}]'
                         f' d_miss={d} i_miss={i} cost={cost}')
    return lines
