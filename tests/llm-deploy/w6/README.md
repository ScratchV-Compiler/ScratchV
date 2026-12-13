# W6 KV 缓存测试

在仓库根目录使用项目的 Python 3.12 大模型环境。运行全部用例需要 Zig 0.14.1、`qemu-system-riscv64` 和本地套接字权限。用例使用临时报告和小型计算图，不需要完整模型权重。

```bash
python -m pytest tests/llm-deploy/w6 -q
```

| 测试 | 通过条件 | 单独运行 |
| --- | --- | --- |
| 分阶段验证 | 上游中断、缺少步骤或重复步骤时不能通过。补齐后允许重试，完整成功的报告不能覆盖。只用临时 JSON，不启动 QEMU。 | `python -m pytest tests/llm-deploy/w6/test_kv_full.py -q` |
| 常驻 QEMU 会话 | 1、2、4 核下连续生成、缓存读取、重置和构建复用结果正确。输错层号后仍能继续生成。异常退出、取消、超时和数值错误能被识别并回收进程。需要编译并启动模拟器。 | `python -m pytest tests/llm-deploy/w6/test_kv_session.py -q` |
