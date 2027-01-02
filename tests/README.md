# 测试目录说明

本目录同时包含第一期编译器/课题测试和第 1.5 期大模型部署测试。当前 `make test` 会收集 `tests/` 下除 `tests/llm-deploy/` 外的全部测试（`pyproject.toml` 的 `norecursedirs` 排除了 `llm-deploy`）。

## 归属

| 阶段 | 位置 / 清单 | 说明 |
| --- | --- | --- |
| 第一期 · 编译器核心与 14 课题 | `tests/topic06/`、`tests/fixtures/`、`tests/stress/`，以及未列入 `llm` 清单的顶层 `tests/test_*.py` | 默认 `make test` 运行 |
| 第 1.5 期 · 大模型部署 | `tests/llm-deploy/{w1,w2,w5,w6}/`，以及 `scripts/test_scopes.json` 中 `llm` 匹配的顶层测试（`test_w1_*`–`test_w6_*`、`test_qwen3*`、`test_tensor*`、`test_kv*` 等） | `tests/llm-deploy/` 需显式 `python -m pytest tests/llm-deploy`；顶层测试仍由默认收集运行 |
| ScratchV 杯 | 无独立测试目录 / CI | 使用 `scratchv/cup/*_tune.py` 与 `tuning/` 本地测量 |
| 第二期 · 运行时接口（准备项） | `tests/test_runtime_interface.py`（快速单元）；`tests/llm-deploy/runtime/`（真实 QEMU 集成） | 快速单测由默认 `ci.yml test` 和 `llm-deploy.yml` 固定回归运行；`tests/llm-deploy/runtime/` 由 `runtime-integration.yml` 显式运行；benchmark 由 `runtime-benchmark.yml` 运行 |

## 维护

- `scripts/test_scopes.json` 是测试归属的单一清单；新增导入 `scratchv.llm` 或 `probes.w1`–`w6` 的顶层测试必须加入 `llm` 清单。
- `tests/test_test_ownership.py` 会检查清单覆盖情况，防止新增部署测试后归错类。
- 目前 `ci.yml` 的 `test` 任务仍运行全量测试；后续按阶段拆分 `test` 任务时以该清单为准。
