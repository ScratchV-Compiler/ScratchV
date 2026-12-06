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

from . import runner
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
        paths = {}
        for case in self.cases:
            path = os.path.join(self.work, f'player_{case.slug}.s')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
            paths[case.label] = path
        return self._measure(paths)

    def measure_file(self, path: str) -> dict:
        return self._measure({case.label: path for case in self.cases})

    def _measure(self, player_paths: dict[str, str]) -> dict:
        rows = {}
        for case in self.cases:
            label = case.label
            data = self._data[label]
            rows[label] = self._measure_one(
                case, data['wrapper'], player_paths[label],
                data['expected'])
        return rows

    def _measure_one(self, case, wrapper: str, player: str,
                     expected: list) -> dict:
        elf = os.path.join(self.work, f'execute_{case.slug}.elf')
        ok, err = runner.compile_elf(wrapper, player, elf, march=case.march,
                                     cwd=self.work)
        if not ok:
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
