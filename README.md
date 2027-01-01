# ⚡ ScratchV

**从 ONNX 到 RISC-V 机器码 — 一个你完全看得懂的 AI 编译器。**

[![Python](https://img.shields.io/badge/python-3.8+-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/ScratchV-Compiler/ScratchV/actions/workflows/ci.yml/badge.svg)](https://github.com/ScratchV-Compiler/ScratchV/actions)
[![QQ群](https://img.shields.io/badge/QQ%E7%BE%A4-1106852304-12B7F5?logo=tencentqq&logoColor=white)](#社区与贡献)

ScratchV 是一个用 Python 从零实现的教学与实验型 AI 编译器：把模型或 DSL 程序编译成 RISC-V 指令，再放到模拟器里验证。解析、IR、优化和后端的每一步都能在仓库里找到实现，不依赖 MLIR 等大型框架。

**目前实际能跑的模型：**

- [`models/graph/cnn.onnx`](models/graph/cnn.onnx)：一个固定结构的 CNN 分类小模型，编译为 RV32IM 机器码；
- [`.dsl` 程序](benchmarks/cases/)：23 个测试/基准小程序，覆盖基础运算、循环和分支；
- **[Qwen3-0.6B](assets/qwen3-0.6b/README.md)**：目前唯一支持的大模型（固定 FP32 Prefill / Decode 图），通过 Tensor-C → Zig/LLVM 生成 RV64GC 程序，在 QEMU 上完成文本生成。

**适合谁**

- 想弄明白“一个 AI 模型怎么一步步变成 CPU 指令”的学生或开发者；
- 正在学编译原理 / RISC-V，想找一个代码量能读能改的编译器的人；
- 想做大模型在 RISC-V 上的部署、量化或性能优化的开发者；
- 只想看看编译流程、测一下指令数和缓存情况的人。

**能做什么**

- 看 CNN 编译估算：`make bench-cnn`；
- 跑测试确认环境：`make test`（大模型部署测试见 [tests/README.md](tests/README.md)）；
- 跑 Qwen3-0.6B 大模型：见 [W6 说明](docs/llm-deploy-v1.0/W6/README.md)；
- 测比赛内核的指令数和缓存：见 [cup/USAGE.md](scratchv/cup/USAGE.md)。

目前**不支持**任意 ONNX 模型、动态形状或其他模型家族。

## 如何参与

- **现在能做什么**：第二期「大模型部署优化专题」计划 2027 年 1 月开始，方向是 RVV 向量指令和 W8A8/KV8 量化；具体任务见 [第二期开发计划](docs/llm-deploy-v2.0/LLM部署优化二期开发计划.md) 和 [课题划分](docs/llm-deploy-v2.0/课题划分.md)，可以只认领其中一个小课题或工具/测试任务。
- **开始之前**：先在 GitHub issue 说一下你想改什么，避免和别人重复；也可以先提文档修正或 bug 报告。
- **提交代码**：阅读 [CONTRIBUTING.md](CONTRIBUTING.md)；提交 PR 后 CI 会根据改动文件自动选择检查，规则见 [docs/CI.md](docs/CI.md)。
- **代码位置**：第一期核心、`scratchv/llm/`、`scratchv/cup/` 是分开的子包，新增代码不要跨包随意引用；具体边界见 [项目地图](docs/项目地图.md)。


## 快速上手

先跑一个最小的 CNN 编译示例确认环境可用（基础包支持 Python 3.8+）：

```bash
git clone https://github.com/ScratchV-Compiler/ScratchV.git
cd ScratchV
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
make bench-cnn
```

`make bench-cnn` 会编译 `models/graph/cnn.onnx`，打印各算子的动态指令估算表；看到这张表就说明安装成功。

需要跑测试时用 `make test`（`tests/` 单元测试，不含 `tests/llm-deploy`）。大模型部署（Qwen3-0.6B）需要额外依赖、Zig、QEMU 和 Git LFS 权重，固定环境为 Ubuntu 24.04 / Python 3.12，步骤见 [Linux 复现约定](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md) 和 [W6 说明](docs/llm-deploy-v1.0/W6/README.md)。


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
└── README.md Makefile pyproject.toml setup.py CONTRIBUTING.md CHANGELOG.md CLAUDE.md LICENSE THIRD_PARTY_NOTICES.txt .gitignore .gitattributes .pre-commit-config.yaml
```

**通用文档**

| 文档 | 作用 |
|---|---|
| [项目地图](docs/项目地图.md) | 仓库里每个文件属于哪个阶段、代码边界在哪 |
| [文档导航](docs/INDEX.md) | 所有文档的总目录 |
| [CI 说明](docs/CI.md) | PR 会跑哪些检查、怎么看结果 |

**项目文档**

| 文档 | 内容 |
|---|---|
| [第 1.5 期 · 大模型部署准备](docs/llm-deploy-v1.0/README.md) | Qwen3-0.6B 怎么部署到 QEMU：记录、结果和复现命令 |
| [第二期 · 大模型部署优化专题](docs/llm-deploy-v2.0/README.md) | 下一步 RVV + 量化的计划（还没有代码） |
| [cup/USAGE.md](scratchv/cup/USAGE.md) | 比赛内核怎么生成、运行和测量 |
| [ARCHITECTURE.md](docs/reference/ARCHITECTURE.md) | 编译器整体原理和目录结构 |
| [ARCHITECTURE_DESIGN.md](docs/reference/ARCHITECTURE_DESIGN.md) | 和 LLVM 对比的架构设计说明 |
| [课题索引](docs/topics/INDEX.md) | 第一期 14 个教学课题 |


## 编译流程

```
① CNN 独立路径（make bench-cnn，不经过共享 IR）
   cnn.onnx ─► onnx_to_riscv_standalone.py（自带轻量 ONNX 解析）
            ─► MemoryPlan ─► CNNRISCVGenerator ─► RV32IM 机器码 / 汇编（Q16.16）
   （可选复用后端调度/常量合并工具；对照：onnx_to_llvm_standalone.py ─► LLVM IR）

②③ 共用底座
   cnn.onnx / .dsl / Qwen3 ONNX
        │
        ▼
   ONNXParser / DSL 解析（scratchv/frontend/）
        │
        ▼
   ScratchV IR（scratchv/ir/）
        │
        ├── ② CNN / DSL 路径
        │      └─► 优化 pass（scratchv/optimizer/）
        │            ├─► 原生 RV32 后端 ─► 汇编 / 二进制（RV32IM / RV32IMF）
        │            └─► LLVM IR 后端（CNN 对照）
        │
        └── ③ Qwen3-0.6B 大模型路径
               └─► TensorCCodegen（scratchv/llm/codegen/）
                     └─► C11 源码（model.c + guest.c + start.S + link.ld）
                           └─► Zig / clang（LLVM）
                                 └─► RV64GC / LP64D ELF
                                       └─► qemu-system-riscv64 virt 裸机（常驻会话 / KV cache）
```

几点说明：

- ① 的 CNN 独立路径不经过 `scratchv/ir/`；
- ③ 的 Qwen3 路径中 ScratchV 只负责生成 C 代码，不经过 `scratchv/backend/instruction_select.py` 那套自有 RV32 后端；
- ② 和 ③ 共用前端的 `ONNXParser` 和共享 IR；① 与它们没有直接代码依赖，只在可选的调度、常量合并步骤复用少量后端工具。


## 发展历程与规划

| 时间 | 阶段 / 事项 | 状态 | 说明 |
|---|---|---|---|
| 2026-05 ～ 2026-09 | 第一期 · 多课题开源项目 | 已结束 | 2026 年 5–6 月完成 14 个课题模块与文档，7–9 月课程实施，9 月 27 日结束；文档归档在 `docs/topics/` |
| 2026-09 底 ～ 2026-12 | 第 1.5 期 · 大模型部署准备 | 已完成 | Qwen3-0.6B 走通 W1–W6（IR 数值、QEMU 前向、文本生成、KV cache、性能优化），记录在 `docs/llm-deploy-v1.0/` |
| 2026 年 | ScratchV 杯 | 已结束 | fwht、conv2d、spgemm 内核生成与 QEMU 调优工具，代码在 `scratchv/cup/` |
| 2027 Q1 | 第二期 · 大模型部署优化专题 | 计划开启 | RVV 算子优化 + W8A8/KV8 量化；当前为规划文档 `docs/llm-deploy-v2.0/`，见 [第二期说明](docs/llm-deploy-v2.0/README.md) |
| 2027 Q2 | 上海市高校联赛 | 计划 | 举办上海市高校联赛 |
| 2027 Q3 | 第三期 · 真实 RISC-V 芯片部署验证项目 | 计划开启 | 真实 RISC-V 芯片部署验证 |
| 2027 Q4 | 流片相关项目计划 | 计划开启 | 流片相关项目计划 |


## 社区与贡献

**QQ 群：`1106852304`**

欢迎通过 issue、PR 参与；参与流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。


## 许可

MIT License — 详见 [LICENSE](LICENSE)。

