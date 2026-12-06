# -*- coding: utf-8 -*-
"""本地调优工具：生成输入、编译、仿真、对答案、统计代价。

这个包的全部步骤都在本机完成：

- 规模由使用者显式给出，或在给定区间内随机抽取（见 `cases`）；
- 输入由本包按题目公开的格式生成（见 `problems`）；
- 编译 / 运行 / 指令计数 / 缓存统计由本包自己完成（见 `runner`）。

计分口径：``cost = 指令数 + 15 × (d_miss + i_miss)``。
"""

from .bench import Bench
from .problems import (Conv2dCase, FwhtCase, SpgemmCase, MISS_PENALTY,
                       GUARD_BYTES, check_output, f32)

__all__ = [
    'Bench', 'FwhtCase', 'Conv2dCase', 'SpgemmCase',
    'MISS_PENALTY', 'GUARD_BYTES', 'check_output', 'f32',
]
