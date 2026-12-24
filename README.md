# ⚡ ScratchV

**从 ONNX 到 RISC-V 机器码 —— 一个可读、可跑、可验证的 AI 编译器。**

[![Python](https://img.shields.io/badge/python-3.8+-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/ScratchV-Compiler/ScratchV/actions/workflows/ci.yml/badge.svg)](https://github.com/ScratchV-Compiler/ScratchV/actions)

ScratchV 是一个用 Python 实现的**教学与实验型 AI 编译器**：把 ONNX 模型或 `.dsl` 程序逐步降为 ScratchV IR，经过优化和代码生成，最终变成能在 RISC-V 模拟器上运行的代码。它不是生产级编译器；目标是让学习和参与者能走通、看懂从模型到机器码的每一步，并在没有真实硬件的情况下也能验证数值和统计指令/缓存代价。

## 当前状态

- **第 1.5 期 · 大模型部署准备：已完成并并入主干。** Qwen3-0.6B（FP32）在 RV64GC / QEMU 裸机上跑通 Prefill/Decode 文本生成（W1–W6：IR 数值、QEMU 前向、文本生成、KV cache、常驻会话、短 Prefill、LM Head 分块等）。
- **第二期 · 大模型部署优化专题：计划 2027-01 开始，规划中，尚无代码。** 目标为 RVV 算子优化 + W8A8/KV8 量化。
- 第一期 14 个课题和 ScratchV 杯已结束，代码与文档保留归档；另有一条独立的 CNN 接入 RV32IMF 计划。

各阶段的先后关系和各文件归属见 [项目地图](docs/项目地图.md)；阶段划分见下方 [发展历程](#发展历程)。

## 适合谁

- 想从零看懂“模型 → IR → 优化 → RISC-V 指令”的开发者或学生。
- 做大模型 RISC-V/RVV 部署、量化与性能建模的开发者（当前主线）。
- 编写 RISC-V 算子内核、关注指令数和缓存代价的参与者。
- 只想使用其中某个编译器、仿真器或调优工具的人。

## 能做什么

| 目标 | 入口 | 说明 |
|---|---|---|
| 编译 CNN 并查看各算子指令估算 | `make bench-cnn` | `models/graph/cnn.onnx` 的独立编译路径，不经过共享 IR |
| 运行编译器单元测试 | `make test` | `tests/`，不含 `tests/llm-deploy` |
| 大模型部署（Qwen3-0.6B） | [W6 说明](docs/llm-deploy-v1.0/W6/README.md)、`scripts/run_inference.py` | 需要 Linux、Zig、QEMU 与 Git LFS 权重，见 [复现约定](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md) |
| 大模型部署测试集 | `python -m pytest tests/llm-deploy` | 需 `pip install -e ".[llm-deploy]"` |
| 比赛内核测量 | `python3 -m scratchv.cup.fwht_tune --measure --sizes 64,256,1024` | 需要 clang、qemu-riscv32、gcc，见 [cup/USAGE.md](scratchv/cup/USAGE.md) |
| 课题 06 DSL 正确性与 TinyFive 基准 | `make bench-topic06` | 历史课题工具，需 `pip install -e ".[topic06]"` |

## 30 秒上手

```bash
git clone https://github.com/ScratchV-Compiler/ScratchV.git
cd ScratchV
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
make test        # 运行 tests/ 单元测试
make bench-cnn   # 编译 models/graph/cnn.onnx，打印各算子动态指令估算
```

基础包支持 Python 3.8+；大模型部署的固定复现环境是 Ubuntu 24.04 / Python 3.12（见 [Linux 复现约定](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md)）。

其他常用命令：

```bash
make bench-ci        # LLVM vs ScratchV 对比与仪表盘
make bench-reports   # 仪表盘与优化历史页面
make docs            # 生成 docs/topics/html 静态页面（早期课程站点存档）
```

大模型部署的门槛比单元测试高（额外的 Python 依赖、固定模型资产、Zig、`qemu-system-riscv64`）：

```bash
git lfs pull --include="assets/qwen3-0.6b/**" --exclude=""
python -m pip install -e ".[llm-deploy]"
python -m pytest tests/llm-deploy
```

完整模型推理和数值对照步骤见 [W6 说明](docs/llm-deploy-v1.0/W6/README.md) 与 [Linux 复现约定](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md)。

## 编译流程

`cnn.onnx` 和 Qwen3-0.6B 走的是不同路径；CNN 本身也有“独立路径”和“共享 IR 路径”两种实现。

### CNN：`models/graph/cnn.onnx`

1. **独立编译路径**（`make bench-cnn` 使用，不经过 `scratchv/ir/`）：

   ```
   cnn.onnx
     │ scratchv/standalone/onnx_to_riscv_standalone.py（自带轻量 ONNX 解析）
     ▼
   MemoryPlan → CNNRISCVGenerator → RV32IM 机器码 / 汇编（Q16.16 定点，权重内联）
   ```

   对照实现 `scratchv/standalone/onnx_to_llvm_standalone.py` 复用同一解析结构，输出 LLVM IR。

2. **共享 IR 路径**（`CompilerDriver`，测试与工具链使用）：

   ```
   cnn.onnx → ONNXParser → ScratchV IR → 优化 pass → 原生 RV32 后端，或 LLVM IR 后端
   ```

### Qwen3-0.6B（大模型部署）

```
ONNX 计算图（Prefill / Decode）+ 外置权重或 KV 导出图（assets/qwen3-0.6b 等）
   │ ONNXParser（scratchv/frontend/onnx_parser.py）
   ▼
共享 IR（静态 FP32 图，支持多输出）
   │ TensorCCodegen（scratchv/llm/codegen/）
   ▼
C11 源码（model.c + guest.c + start.S + link.ld）
   │ Zig / clang（LLVM 负责指令选择、寄存器分配与机器码）
   ▼
RV64GC / LP64D ELF ──► qemu-system-riscv64 virt 裸机（常驻会话 / KV cache）
```

说明：大模型路径中 ScratchV 只负责生成 C 代码，不经过 `scratchv/backend/instruction_select.py` 那套自有 RV32 后端。DSL 程序（`.dsl`）走 `DSL 解析 → 共享 IR → 优化 → 原生 RV32 后端`。

## 如何参与

- **当前活跃方向**：第二期「大模型部署优化专题」（RVV、W8A8/KV8 量化，计划 2027-01 开始）。课题拆分、负责人和验收门槛见 [课题划分](docs/llm-deploy-v2.0/课题划分.md) 与 [第二期开发计划](docs/llm-deploy-v2.0/LLM部署优化二期开发计划.md)。
- **可以先做的事**：从规划课题里的单个算子/工具/测试入手，或补文档、复现记录和 bug 报告。开始前建议先在 GitHub issue 说明计划，避免重复劳动。
- **提交前检查**：至少运行与改动相关的测试；完整 PR 门禁和文档检查规则见 [docs/CI.md](docs/CI.md)。项目流程、代码风格和新增 IR 指令/优化 pass 的步骤见 [CONTRIBUTING.md](CONTRIBUTING.md)。
- **代码边界**：代码按阶段分包（第一期核心 / `scratchv/llm/` / `scratchv/cup/`），新增代码需遵守 [项目地图](docs/项目地图.md) 中的导入方向约定，并由 `tests/test_phase_boundaries.py` 检查。

## 目录与文档

```
ScratchV/
├── scratchv/                  编译器核心（第一期）与按阶段拆出的子包
│   ├── frontend/ ir/ optimizer/ analysis/ verification/   解析、共享 IR、优化 pass、CFG/IR 验证、数值验证
│   ├── backend/               原生 RV32 后端、LLVM IR（不含大模型与比赛代码）
│   ├── llm/                   第 1.5 期：大模型部署（codegen/ Tensor-C，runtime/ QEMU 会话与生成循环）
│   ├── cup/                   ScratchV 杯：内核生成、调优与 QEMU 统计（bodies/、tuning/、插件）
│   ├── simulator/ standalone/ ci/     TinyFive、独立编译探索、CI 与仪表盘
│   ├── codegen/ memory/ utils/        旧导入兼容 shim 与小工具
│   └── __init__.py __main__.py compiler.py main.py pass_manager.py pass_interface.py assembly_passes.py
├── scratchv_dag/              早期 SelectionDAG 基础设施
├── docs/                      INDEX.md、CI.md、项目地图.md；guide/、topics/、llm-deploy-v1.0/、llm-deploy-v2.0/、cnn-deploy-v1.0/、reference/、promo/、archive/
├── benchmarks/ examples/ probes/ scripts/ tests/   基准、示例、探测、工具脚本与测试（tests/ 下含 llm-deploy/、topic06/、fixtures/、stress/）
├── assets/ docker/ requirements/ LICENSES/        模型资产（Git LFS）、Docker 部署、依赖清单、第三方许可
├── models/                    CNN 测试模型
├── benchmark_reports/         性能基线与历史报告
├── .github/                   CI workflows 与 AI code review
└── README.md Makefile pyproject.toml setup.py ci_models.json CONTRIBUTING.md CHANGELOG.md CLAUDE.md LICENSE THIRD_PARTY_NOTICES.txt .gitignore .gitattributes .pre-commit-config.yaml
```

`output/`、`.venv/`、`__pycache__/` 等是本地生成或缓存目录，不入库。

| 文档 | 内容 |
|---|---|
| [项目地图](docs/项目地图.md) | 各阶段对应的代码、测试、文档、代码边界与状态 |
| [文档导航](docs/INDEX.md) | 全部文档索引（含归档提示） |
| [CI 说明](docs/CI.md) | PR 门禁、Actions 报告与本地检查命令 |
| [第 1.5 期 · 大模型部署准备](docs/llm-deploy-v1.0/README.md) | W1–W6 设计、验证、实测记录与复现入口（历史阶段） |
| [第二期 · 大模型部署优化专题](docs/llm-deploy-v2.0/README.md) | RVV + W8A8/KV8 规划、K1 成本模型、课题划分（规划中） |
| [cup/USAGE.md](scratchv/cup/USAGE.md) | 比赛内核与调优框架 |
| [ARCHITECTURE.md](docs/reference/ARCHITECTURE.md) / [ARCHITECTURE_DESIGN.md](docs/reference/ARCHITECTURE_DESIGN.md) | CNN/DSL 架构与面向 LLVM 的设计说明 |
| [课题索引](docs/topics/INDEX.md) | 第一期 14 个课题（已结束，文档归档） |

> 历史性能数据存在多组口径（例如动态指令数有 32.2 亿与 77.7 亿两种说法），统一重测前仅作历史记录；说明见 [项目地图第 6 节](docs/项目地图.md) 与 [ARCHITECTURE_DESIGN.md 附录 C](docs/reference/ARCHITECTURE_DESIGN.md)。

## 发展历程

1. **第一期 · 多课题开源项目**：2026 年 5–6 月完成 14 个课题模块与文档，7–9 月课程实施，9 月 27 日结束；文档归档在 `docs/topics/`。
2. **第 1.5 期 · 大模型部署准备**：2026 年 9 月底至 12 月，Qwen3-0.6B 走通 W1–W6，记录在 `docs/llm-deploy-v1.0/`。
3. **ScratchV 杯**：fwht、conv2d、spgemm 内核生成与 QEMU 调优工具，代码在 `scratchv/cup/`。
4. **第二期 · 大模型部署优化专题**：计划 2027 年 1 月开始，RVV 算子优化与 W8A8/KV8 量化；当前只有规划文档 `docs/llm-deploy-v2.0/`。
5. **CNN 接入 RV32IMF**：独立计划，不属于以上阶段，见 [CNN 部署开发计划](docs/cnn-deploy-v1.0/CNN部署开发计划.md)。

## 社区规划（2027）

2027 年按季度推进：从大模型部署优化，到高校联赛、真实 RISC-V 芯片部署验证与流片。

| 时间 | 计划 | 说明 |
|---|---|---|
| 2027 Q1 | 第二期 · 大模型部署优化项目 | 开启 RVV 算子优化与 W8A8/KV8 量化，当前为规划文档，见 [第二期说明](docs/llm-deploy-v2.0/README.md) |
| 2027 Q2 | 上海市高校联赛 | 举办上海市高校联赛 |
| 2027 Q3 | 第三期 · 真实 RISC-V 芯片部署验证项目 | 计划开启真实 RISC-V 芯片部署验证 |
| 2027 Q4 | 流片相关项目计划 | 计划开启流片相关项目 |

以上内容来自 ScratchV 杯题解 PPT 的社区规划路线图（2026-12），实际安排以后续公告为准。

## 社区与贡献

**QQ 群：`1106852304`**

欢迎通过 issue、PR 参与；参与流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可

MIT License — 详见 [LICENSE](LICENSE)。
