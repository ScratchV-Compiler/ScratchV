# -*- coding: utf-8 -*-
"""编译、运行、指令计数与缓存统计。

代价口径与计分公式一致，所有步骤都在本包内完成：

1. 生成一个裸机 wrapper：布置 ``guard | workspace | guard | output | guard``，
   灌入输入，调用 ``cnn_entry``，再把整段内存写到标准输出；
2. ``clang`` 汇编 + 链接 wrapper 和选手代码；
3. ``qemu-riscv32`` 运行，读回 dump；
4. 用 QEMU TCG 插件同时拿到动态指令数与 L1 缓存访问/未命中；
   插件不可用时退回单步 trace，只数指令数。
"""

from __future__ import annotations

import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile

PLUGIN_DIR = pathlib.Path(__file__).resolve().parent / 'plugin'
PLUGIN_SO = PLUGIN_DIR / 'cache.so'
PLUGIN_BUILD = PLUGIN_DIR / 'build.sh'

# L1 缓存模型：32KB / 4 路 / 64B（指令与数据相同）。
CACHE_CFG = {
    'dsize': 32768, 'dways': 4, 'dblock': 64,
    'isize': 32768, 'iways': 4, 'iblock': 64,
}

COMPILE_TIMEOUT = 60
RUN_TIMEOUT = 60
COUNT_TIMEOUT = 300


def plugin_available() -> bool:
    if not PLUGIN_SO.exists():
        return False
    # 源码比 cache.so 新说明改过插件却没重建，按「不可用」处理，
    # 让 build_plugin 重新构建，免得拿着旧插件跑出缺字段的结果。
    src = PLUGIN_DIR / 'qemu_cache_plugin.c'
    return not (src.exists() and
                src.stat().st_mtime_ns > PLUGIN_SO.stat().st_mtime_ns)


def build_plugin(timeout: int = 120) -> tuple[bool, str]:
    """调 plugin/build.sh 构建 cache.so。返回 (ok, 说明)。"""
    if plugin_available():
        return True, ''
    if not PLUGIN_BUILD.exists():
        return False, f'缺少插件构建脚本：{PLUGIN_BUILD}'
    try:
        res = subprocess.run(['sh', str(PLUGIN_BUILD)], cwd=str(PLUGIN_DIR),
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, f'构建缓存插件失败：{exc}'
    if res.returncode != 0 or not plugin_available():
        tail = (res.stdout or b'').decode('utf-8', 'replace').strip()
        return False, ('构建缓存插件失败（需要 gcc 和可用的 qemu-plugin.h）：'
                       + tail[-800:])
    return True, ''


def build_wrapper(case, values: list, path: str) -> str:
    """生成 wrapper：布置内存、灌入输入、调用 ``case.entry_symbol``、dump。"""
    lay = case.layout()
    total = lay['total']
    guard = lay['guard_lo'][1]
    ws = lay['workspace'][1]
    out_bytes = lay['output'][1]

    # 按值的类型发射：float 用 IEEE-754 单精度位型，int 用十进制。
    # 头部是 int32、载荷是 float，必须逐值判断。
    words = ', '.join(
        ('0x%08x' % struct.unpack('<I', struct.pack('<f', v))[0])
        if isinstance(v, float) else str(int(v))
        for v in values)

    asm = f'''# 由本地调优工具生成，勿手改。
# 内存布局：guard({guard}) | workspace({ws}) | guard({guard}) | output({out_bytes}) | guard({guard})
.option norvc
.option norelax

.text
.globl _start
_start:
    la   sp, __stack_top
    la   a0, input_tensor
    la   a1, output_tensor
    li   a2, {case.n}
    call {case.entry_symbol}
    li   a0, 1
    la   a1, __dump_start
    li   a2, {total}
    li   a7, 64
    ecall
    li   t0, {total}
    bne  a0, t0, __failed
    li   a0, 0
    li   a7, 93
    ecall
__failed:
    li   a0, 1
    li   a7, 93
    ecall

.data
.balign 4
input_tensor:
    .word {words}

.bss
.balign 16
__dump_start:
    .space {guard}
__workspace:
    .space {ws}
__stack_top:
    .space {guard}
output_tensor:
    .space {out_bytes}
    .space {guard}
'''
    with open(path, 'w', encoding='utf-8') as f:
        f.write(asm)
    return path


def compile_elf(wrapper_path: str, player_path: str, out_path: str,
                march: str = 'rv32imf', timeout: int = COMPILE_TIMEOUT,
                cwd: str | None = None) -> tuple[bool, str]:
    """汇编并链接 wrapper 和选手代码。返回 (ok, stderr 尾部)。"""
    cmd = [
        'clang', '--target=riscv32-linux-gnu', f'-march={march}', '-mabi=ilp32',
        '-nostdlib', '-static', '-fuse-ld=lld', '-Wl,--no-relax',
        os.path.abspath(wrapper_path), os.path.abspath(player_path),
        '-o', os.path.abspath(out_path),
    ]
    try:
        res = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, timeout=timeout)
    except FileNotFoundError:
        return False, '找不到 clang（需要 RISC-V 目标支持）'
    except subprocess.TimeoutExpired:
        return False, '编译超时'
    if res.returncode != 0:
        err = (res.stderr or b'').decode('utf-8', 'replace')
        return False, _tail(err, 6)
    if not os.path.exists(out_path):
        return False, '编译器未产出可执行文件'
    return True, ''


def run_elf(elf_path: str, timeout: int = RUN_TIMEOUT,
            cwd: str | None = None) -> tuple[int | None, bytes, str]:
    """运行一次。返回 (退出码, stdout, stderr 尾部)；超时退出码为 None。"""
    try:
        res = subprocess.run(['qemu-riscv32', os.path.abspath(elf_path)],
                             cwd=cwd, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, timeout=timeout)
    except FileNotFoundError:
        return None, b'', '找不到 qemu-riscv32'
    except subprocess.TimeoutExpired:
        return None, b'', '运行超时'
    return res.returncode, res.stdout or b'', _tail(
        (res.stderr or b'').decode('utf-8', 'replace'), 4)


def profile_elf(elf_path: str, timeout: int = COUNT_TIMEOUT,
                cwd: str | None = None) -> dict | None:
    """跑一次缓存插件，返回指令数与 L1 统计；失败返回 None。"""
    if not plugin_available():
        return None
    try:
        so = _stage_plugin(cwd)
    except OSError:
        return None
    spec = (f'{so},dsize={CACHE_CFG["dsize"]},dways={CACHE_CFG["dways"]}'
            f',dblock={CACHE_CFG["dblock"]},isize={CACHE_CFG["isize"]}'
            f',iways={CACHE_CFG["iways"]},iblock={CACHE_CFG["iblock"]}')
    try:
        res = subprocess.run(
            ['qemu-riscv32', '-d', 'plugin', '-plugin', spec,
             os.path.abspath(elf_path)],
            cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    blob = (res.stderr or b'') + (res.stdout or b'')
    m = re.search(rb'instructions=(\d+) d_access=(\d+) d_miss=(\d+) '
                  rb'd_hitrate=([\d.]+) i_access=(\d+) i_miss=(\d+)', blob)
    if not m:
        return None

    # 新版插件会在汇总行之后按指令地址输出未命中明细；QEMU_PC_STATS 这行
    # 用来区分「新版插件但一次未命中都没有」和「旧插件没这个功能」。
    pc_stats: dict[int, dict] = {}
    marker = re.search(rb'QEMU_PC_STATS n=(\d+)', blob)
    for pm in re.finditer(
            rb'QEMU_PC pc=([0-9a-f]+) d_miss=(\d+) i_miss=(\d+)', blob):
        pc_stats[int(pm.group(1), 16)] = {
            'd_miss': int(pm.group(2)),
            'i_miss': int(pm.group(3)),
        }
    return {
        'instructions': int(m.group(1)),
        'd_access': int(m.group(2)),
        'd_miss': int(m.group(3)),
        'd_hitrate': float(m.group(4)),
        'i_access': int(m.group(5)),
        'i_miss': int(m.group(6)),
        'pc_stats_ok': marker is not None,
        'pc_stats': pc_stats,
    }


def count_instructions(elf_path: str, trace_path: str | None = None,
                       timeout: int = COUNT_TIMEOUT,
                       cwd: str | None = None) -> int | None:
    """退回方案：单步执行，数 trace 里以 ``Trace`` 开头的行。"""
    trace_path = trace_path or os.path.join(
        cwd or tempfile.mkdtemp(prefix='tuning_trace_'), 'trace.log')
    try:
        res = subprocess.run(
            ['qemu-riscv32', '-singlestep', '-d', 'exec', '-D',
             os.path.abspath(trace_path), os.path.abspath(elf_path)],
            cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if not os.path.exists(trace_path):
        return None
    count = 0
    with open(trace_path, 'rb') as f:
        for line in f:
            if line.startswith(b'Trace'):
                count += 1
    return count


_PC_RE = re.compile(rb'\[[0-9a-f]+/([0-9a-f]+)/')


def exec_counts(elf_path: str, trace_path: str | None = None,
                timeout: int = COUNT_TIMEOUT,
                cwd: str | None = None) -> dict[int, int] | None:
    """单步执行一次，返回 ``{指令地址: 执行次数}``。

    用``qemu-riscv32 -singlestep -d exec``写逐条执行的日志：每条指令一行，
    方括号里第二段是它的运行时地址。按地址数一遍，就得到每条指令执行了
    多少次；总数应当等于 ``instructions``，可以用来交叉校验。

    返回 None 表示 qemu 不可用或超时。日志体积与指令数同阶，调用方
    传入路径时负责清理；未传路径时本函数自己建临时文件并在读完后删除。
    """
    own_trace = trace_path is None
    if own_trace:
        trace_path = os.path.join(
            cwd or tempfile.mkdtemp(prefix='tuning_trace_'), 'trace.log')
    try:
        subprocess.run(
            ['qemu-riscv32', '-singlestep', '-d', 'exec', '-D',
             os.path.abspath(trace_path), os.path.abspath(elf_path)],
            cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None
    if not os.path.exists(trace_path):
        return None
    counts: dict[int, int] = {}
    with open(trace_path, 'rb') as f:
        for line in f:
            m = _PC_RE.search(line)
            if m:
                pc = int(m.group(1), 16)
                counts[pc] = counts.get(pc, 0) + 1
    if own_trace:
        try:
            os.remove(trace_path)
        except OSError:
            pass
    return counts


def parse_dump(data: bytes, case) -> tuple[list | None, bool, str]:
    """解析内存 dump。返回 (输出数值, guard 是否完好, 说明)。

    说明只指出哪段保护区被破坏，不回显任何原始字节。
    """
    lay = case.layout()
    if len(data) != lay['total']:
        return None, False, (f'内存 dump 长度不符：期望 {lay["total"]} 字节，'
                             f'实际 {len(data)} 字节')
    for name, label in (('guard_lo', '工作区之前'),
                        ('guard_mid', '工作区之后'),
                        ('guard_hi', '输出区之后')):
        off, size = lay[name]
        if any(data[off:off + size]):
            return None, False, f'越界写：{label}的保护区被破坏'
    off, size = lay['output']
    values = list(struct.unpack(f'<{size // 4}f', data[off:off + size]))
    return values, True, ''


def _stage_plugin(cwd: str | None) -> str:
    """把插件复制进工作目录，避免路径权限影响加载。"""
    if not cwd:
        return str(PLUGIN_SO)
    dst = os.path.join(cwd, 'cache.so')
    if not os.path.exists(dst):
        shutil.copyfile(PLUGIN_SO, dst)
        os.chmod(dst, 0o755)
    return dst


def _tail(text: str, lines: int) -> str:
    text = (text or '').strip()
    if not text:
        return ''
    return '\n'.join(text.splitlines()[-lines:])[:2000]
