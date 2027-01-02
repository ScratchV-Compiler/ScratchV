# Runtime 接口集成测试

本目录测试第二期构建阶段与 runtime 接口的真实集成：

- `build_session_package` 生成真实 ELF 和模型包
- `Runtime.load` / `Runtime.prefill_session`
- 真实 QEMU 下的冷 Prefill、前缀快照命中、公共前缀 + Decode 后缀
- 恢复后的 KV 与冷启动路径一致

运行要求：Python 3.12、`clang`/`lld` 或 Zig 0.14.1、`qemu-system-riscv64`。在工作流中设置 `SCRATCHV_REQUIRE_RUNTIME_QEMU=1`，缺少工具时直接失败而不是跳过。

```bash
python -m pytest --confcutdir=tests/llm-deploy/runtime tests/llm-deploy/runtime -q
```

普通 PR 的快速接口/状态机测试仍在 `tests/test_runtime_interface.py`，由 `ci.yml` 的 `test` 任务和 `llm-deploy.yml` 的固定回归列表执行。
