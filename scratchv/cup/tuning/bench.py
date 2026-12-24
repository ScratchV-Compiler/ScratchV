# -*- coding: utf-8 -*-
"""一组用例的测量：生成输入 → 编译 → 运行 → 对答案 → 统计代价。

用法::

    bench = Bench(cases, seed=1)
    rows = bench.measure_text(asm_text)   # {case.label: 结果}
    rows = bench.measure_file('player.s')

结果里每个用例一行：

- ``ok``：是否编译、运行、guard、数值全部通过；
- ``instructions`` / ``d_miss`` / ``i_miss``；
- ``cost = instructions + 15 × (d_miss + i_miss)``；
- ``error``：失败原因（不回显任何输入/输出数值）。
"""

from __future__ import annotations

import os
import random
import tempfile

from . import regions, runner
from .cases import dedupe
from .problems import MISS_PENALTY, check_output


class Bench:
    def __init__(self, cases: list, seed: int = 1,
                 workdir: str | None = None):
        self.cases = dedupe(list(cases))
        if not self.cases:
            raise ValueError('没有用例')
        self.labels = [c.label for c in self.cases]
        self.work = workdir or tempfile.mkdtemp(prefix='kernel_tune_', dir='/tmp')
        self._data: dict[str, dict] = {}
        self._plugin_error = ''

        for case in self.cases:
            rng = random.Random(seed + case.n)
            values = case.make_input(rng)
            expected = case.reference(values)
            wrapper = os.path.join(self.work, f'wrapper_{case.slug}.s')
            runner.build_wrapper(case, values, wrapper)
            self._data[case.label] = {
                'case': case,
                'values': values,
                'expected': expected,
                'wrapper': wrapper,
            }

        if not runner.plugin_available():
            ok, msg = runner.build_plugin()
            if not ok:
                self._plugin_error = msg

    def values_for(self, label: str) -> list:
        return self._data[label]['values']

    def expected_for(self, label: str) -> list:
        return self._data[label]['expected']

    def dump_case(self, label: str, out_dir: str) -> list[str]:
        """把该用例的输入/期望输出写成裸二进制（小端 4 字节/元素）。"""
        import struct as _struct

        def pack(v) -> bytes:
            return (_struct.pack('<f', v) if isinstance(v, float)
                    else _struct.pack('<i', int(v)))

        case = self._data[label]['case']
        os.makedirs(out_dir, exist_ok=True)
        ipath = os.path.join(out_dir, f'input_{case.slug}.bin')
        epath = os.path.join(out_dir, f'expected_{case.slug}.bin')
        with open(ipath, 'wb') as f:
            f.write(b''.join(pack(v) for v in self.values_for(label)))
        with open(epath, 'wb') as f:
            f.write(b''.join(pack(v) for v in self.expected_for(label)))
        return [ipath, epath]

    def measure_text(self, text: str) -> dict:
        return self._measure({case.label: self._write_player(case, text)
                              for case in self.cases})

    def measure_file(self, path: str) -> dict:
        return self._measure({case.label: path for case in self.cases})

    def profile_text(self, text: str, top: int = 8) -> dict:
        """按代码段统计动态指令数与 L1 未命中。

        指令数来自 qemu 单步日志；未命中来自缓存插件按指令地址的明细。
        返回 ``{label: regions.profile(...)}``；编译或 qemu 单步失败时
        对应项是 ``{'error': 说明}``。要跑两次（单步 + 插件），只建议对
        一两个代表尺寸使用。
        """
        out = {}
        for case in self.cases:
            elf, counts, err = self._counts_for(case, text)
            if err:
                out[case.label] = {'error': err}
                continue
            cache = runner.profile_elf(elf, cwd=self.work)
            out[case.label] = regions.profile(
                elf, counts, top=top,
                pc_stats=(cache or {}).get('pc_stats'),
                cache=cache, problem=case.kernel)
        return out

    def annotate_text(self, text: str, label: str) -> tuple[str | None, str]:
        """把每条指令的执行次数标回 .s 源码行尾。

        返回 ``(标注后的文本, 错误说明)``；失败时文本为 None。
        """
        case = next((c for c in self.cases if c.label == label), None)
        if case is None:
            return None, f'没有用例 {label}'
        elf, counts, err = self._counts_for(case, text)
        if err:
            return None, err
        cache = runner.profile_elf(elf, cwd=self.work)
        try:
            return regions.annotate(
                text, counts, elf, note=label,
                pc_stats=(cache or {}).get('pc_stats'),
                cache=cache, problem=case.kernel), ''
        except ValueError as exc:
            return None, str(exc)

    def _counts_for(self, case, text: str):
        """编译并单步执行，返回 ``(elf, {地址: 次数}, 错误说明)``。"""
        path = self._write_player(case, text)
        elf, err = self._compile(case, path)
        if elf is None:
            return None, None, f'编译失败：{err}'
        trace = os.path.join(self.work, f'trace_{case.slug}.log')
        counts = runner.exec_counts(elf, trace_path=trace, cwd=self.work)
        try:
            os.remove(trace)
        except OSError:
            pass
        if counts is None:
            return None, None, '单步统计失败（需要可用的 qemu-riscv32）'
        return elf, counts, ''

    def _write_player(self, case, text: str) -> str:
        path = os.path.join(self.work, f'player_{case.slug}.s')
        with open(path, 'w', encoding='utf-8') as f:
            f.write(text)
        return path

    def _compile(self, case, player_path: str) -> tuple[str | None, str]:
        """编译一个用例，返回 ``(elf 路径, 错误说明)``；失败时路径为 None。"""
        elf = os.path.join(self.work, f'execute_{case.slug}.elf')
        ok, err = runner.compile_elf(self._data[case.label]['wrapper'],
                                     player_path, elf, march=case.march,
                                     cwd=self.work)
        return (elf, '') if ok else (None, err)

    def _measure(self, player_paths: dict[str, str]) -> dict:
        rows = {}
        for case in self.cases:
            label = case.label
            data = self._data[label]
            rows[label] = self._measure_one(
                case, player_paths[label], data['expected'])
        return rows

    def _measure_one(self, case, player: str, expected: list) -> dict:
        elf, err = self._compile(case, player)
        if elf is None:
            return {'ok': False, 'error': f'编译失败：{err}'}

        rc, out, serr = runner.run_elf(elf, cwd=self.work)
        if rc is None:
            return {'ok': False, 'error': f'运行失败：{serr}'}
        if rc != 0:
            return {'ok': False, 'error': f'运行失败（退出码 {rc}）：{serr}'}

        got, guard_ok, gmsg = runner.parse_dump(out, case)
        if not guard_ok:
            return {'ok': False, 'error': gmsg}

        match, mmsg = check_output(got, expected, case)
        if not match:
            return {'ok': False, 'error': f'结果不对：{mmsg}'}

        prof = runner.profile_elf(elf, cwd=self.work)
        if prof is None:
            msg = '数值正确，但指令/缓存统计失败'
            if self._plugin_error:
                msg += f'（{self._plugin_error}）'
            return {'ok': False, 'correct': True, 'error': msg}

        miss = prof['d_miss'] + prof['i_miss']
        return {
            'ok': True,
            'correct': True,
            'instructions': prof['instructions'],
            'd_miss': prof['d_miss'],
            'i_miss': prof['i_miss'],
            'cost': prof['instructions'] + MISS_PENALTY * miss,
        }
