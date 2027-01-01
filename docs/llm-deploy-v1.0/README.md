# 第 1.5 期 · 大模型部署准备（llm-deploy-v1.0）阶段说明

> **状态：历史阶段记录，已实施并并入主干。**
>
> 项目阶段顺序：第一期 → **第 1.5 期（大模型部署准备）** → ScratchV 杯 → 第二期（大模型部署优化专题，计划 2027-01 开始）。
>
> 本文档目录保留第 1.5 期 W1–W6 的执行计划、验证报告、实测数据与失败记录，供追溯和复现使用。文中出现的“待验收 / 待团队独立复现 / Nightly 未启用”等是当时状态，不代表当前主干状态；后续工作见 [第二期开发计划](../llm-deploy-v2.0/LLM部署优化二期开发计划.md)。

## 目录入口

| 内容 | 入口 |
|---|---|
| 第 1.5 期总体方案与 W1–W8 排期 | [开发计划.md](开发计划.md) |
| Linux 交付与独立复现约定 | [LINUX_REPRODUCTION.md](LINUX_REPRODUCTION.md) |
| Linux 实跑记录 | [Linux实跑报告-2026-10-09.md](Linux实跑报告-2026-10-09.md) |
| W1：技术预研与接口冻结 | [W1/README.md](W1/README.md) |
| W2：前端与基础后端 | [W2/README.md](W2/README.md) |
| W3：完整 Qwen3 IR 数值验证 | [W3/README.md](W3/README.md) |
| W4：完整代码生成与 QEMU 单次前向 | [W4/README.md](W4/README.md) |
| W5：端到端文本生成与容器部署 | [W5/README.md](W5/README.md) |
| W6：文本生成性能优化（KV cache、短 Prefill 等） | [W6/README.md](W6/README.md) |
| KV cache 性能报告 | [kv-cache-performance/README.md](kv-cache-performance/README.md) |

## 固定模型与工具

- 模型：`Qwen/Qwen3-0.6B`，revision `c1899de289a04d12100db370d81485cdf75e47ca`，资产在 `assets/qwen3-0.6b/`（Git LFS）。
- 编译链：ONNX → 共享 IR → Tensor-C（C11）→ Zig/clang（LLVM）→ RV64GC/LP64D ELF → `qemu-system-riscv64 virt`。
- 当前代码位置见 [项目地图](../项目地图.md)。
