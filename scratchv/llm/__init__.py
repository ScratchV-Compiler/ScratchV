"""第 1.5 期 · 大模型部署（LLM deploy）代码包。

边界约定：
- ``codegen/``：IR → Tensor-C（C11）代码生成（纯 Python）。
- ``runtime/``：QEMU 会话、KV cache、权重包、tokenizer 与生成循环。

本包只依赖第一期核心的共享模块（``scratchv.ir``、``scratchv.verification``）；
不要反向依赖 ``scratchv.backend`` 或 ``scratchv.cup``。第一期核心也不应导入本包，
除 ``scratchv.compiler`` / ``scratchv.main`` 中允许的延迟扩展点。
"""
