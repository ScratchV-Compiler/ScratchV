# ⚡ ScratchV

**把 AI 模型编译成 RISC-V 指令的编译器 —— 从 ONNX 到能在模拟器里跑出结果的机器码。**

[![Python](https://img.shields.io/badge/python-3.12+-blue)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![CI](https://github.com/ScratchV-Compiler/ScratchV/actions/workflows/ci.yml/badge.svg)](https://github.com/ScratchV-Compiler/ScratchV/actions)

ScratchV 是一个用 Python 写的教学与实验型 AI 编译器。从模型解析、中间表示、优化到 RISC-V 代码生成，链路里的每一步都能在仓库里找到实现，也能在模拟器上跑起来、验证数值、统计指令和缓存代价。

现在仓库里能直接用的是三条线：

- **大模型部署**：Qwen3-0.6B（FP32）经共享 IR 生成 Tensor-C（C11）代码，再由 Zig/clang 编成 RV64GC/LP64D ELF，在 QEMU virt 裸机上完成 Prefill/Decode 文本生成；支持 KV cache、常驻 QEMU 会话、短 Prefill、LM Head 分块等。
- **CNN / DSL 原生路径**：ONNX CNN 或 `.dsl` 程序走 ScratchV 自己的 IR、优化 pass 和 RV32 后端（Q16.16 定点），配有 TinyFive 仿真和指令/缓存统计。
- **内核调优**：ScratchV 杯的 fwht、conv2d、spgemm 内核生成器，以及 QEMU 缓存插件、逐段统计等测量工具。

> 第二期「大模型部署优化专题」（RVV 算子优化 + W8A8/KV8 量化）计划 2027-01 开始，目前是规划文档，尚无实现，见 [第二期说明](docs/llm-deploy-v2.0/README.md)。

## 能跑什么

| 目标 | 入口 | 运行前提 |
|---|---|---|
| 编译 CNN 模型并输出各算子指令估算 | `make bench-cnn` | `pip install -e .` |
| 跑课题 06 的 DSL 正确性与 TinyFive 基准 | `make bench-topic06` | `pip install -e ".[topic06]"` |
| 大模型部署（Qwen3-0.6B）数值验证与推理入口 | [W6 说明](docs/llm-deploy-v1.0/W6/README.md)、`scripts/run_inference.py` | Linux、Zig、QEMU、Git LFS 权重（见 [Linux 复现约定](docs/llm-deploy-v1.0/LINUX_REPRODUCTION.md)） |
| 大模型部署测试集 | `python -m pytest tests/llm-deploy` | `pip install -e ".[llm-deploy]"` |
| 比赛内核测量 | `python3 -m scratchv.cup.fwht_tune --measure --sizes 64,256,1024` | clang、qemu-riscv32、gcc（见 [cup/USAGE.md](scratchv/cup/USAGE.md)） |

## 快速开始

```bash
git clone https://github.com/ScratchV-Compiler/ScratchV.git
cd ScratchV
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -e .
make test
```

常用命令：

```bash
make test            # tests/ 单元测试（不含 tests/llm-deploy）
make bench-cnn       # CNN 编译与指令估算
make bench-topic06   # 课题 06 DSL 正确性与 TinyFive 基准
make bench-ci        # LLVM vs ScratchV 对比与仪表盘
make bench-reports   # 仪表盘与优化历史页面
make docs            # 生成 docs/topics/html 静态页面（早期课程站点存档）
```

大模型部署另外安装依赖：

```bash
python -m pip install -e ".[llm-deploy]"
python -m pytest tests/llm-deploy
```

## 编译流程

`cnn.onnx` 和 Qwen3 走的是不同的路径，CNN 本身也有“独立路径”和“共享 IR 路径”两种实现。

### CNN：`models/graph/cnn.onnx`

1. **独立编译路径**（`make bench-cnn` 使用）：

```
models/graph/cnn.onnx
   │ scratchv/standalone/onnx_to_riscv_standalone.py（自带轻量 ONNX 解析）
   ▼
MemoryPlan → CNNRISCVGenerator → RV32IM 机器码 / 汇编（Q16.16 定点，权重内联）

对照：scratchv/standalone/onnx_to_llvm_standalone.py 复用同一解析结构，输出 LLVM IR
```

这条路径不经过 `scratchv/ir/`。

2. **共享 IR 路径**（`CompilerDriver` / 测试与工具链使用）：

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

大模型路径中 ScratchV 只负责生成 C 代码，不经过 `scratchv/backend/instruction_select.py` 那套自有 RV32 后端。DSL 程序（`.dsl`）走的是 `DSL 解析 → 共享 IR → 优化 → 原生 RV32 后端`。

代码按阶段分包：第一期核心在 `scratchv/`，第 1.5 期大模型部署在 `scratchv/llm/`，ScratchV 杯在 `scratchv/cup/`。

## 目录结构

```
ScratchV/
├── scratchv/              编译器核心（第一期）与按阶段拆出的子包
│   ├── frontend/          DSL 与 ONNX 解析
│   ├── ir/ optimizer/ analysis/ verification/   共享 IR、优化 pass、CFG/IR 验证、数值验证
│   ├── backend/           原生 RV32 后端、LLVM IR（不含大模型与比赛代码）
│   ├── llm/               第 1.5 期：大模型部署
│   │   ├── codegen/       Tensor-C 代码生成（tensor_c_*.py）
│   │   └── runtime/       QEMU 会话、KV cache、权重包、tokenizer、生成循环
│   ├── cup/               ScratchV 杯：内核生成与调优（含 tuning/ 与 QEMU 插件）
│   ├── simulator/ standalone/ ci/              TinyFive、独立编译探索、CI 与仪表盘
│   └── pass_manager.py compiler.py pass_interface.py assembly_passes.py
├── scratchv_dag/          早期 SelectionDAG 基础设施
├── docs/                  文档：guide、topics（14 个课题）、llm-deploy-v1.0/v2.0、cnn-deploy-v1.0、reference、archive
├── benchmarks/ tests/ scripts/ probes/         基准、测试、脚本与探测
├── assets/ deployment/    固定模型资产（Qwen3-0.6B，Git LFS）与容器部署文件
└── models/                CNN 测试模型
```

## 文档

| 文档 | 内容 |
|---|---|
| [项目地图](docs/项目地图.md) | 仓库各条线对应的代码、测试、文档与状态 |
| [文档导航](docs/INDEX.md) | 全部文档索引 |
| [大模型部署准备（第 1.5 期）](docs/llm-deploy-v1.0/README.md) | W1–W6 设计、验证、实测记录与复现入口（历史阶段） |
| [W6 性能优化说明](docs/llm-deploy-v1.0/W6/README.md) | 最新大模型优化结果与复现命令 |
| [大模型部署优化专题（第二期）](docs/llm-deploy-v2.0/README.md) | RVV + W8A8/KV8 规划、K1 成本模型、课题划分（规划中） |
| [cup/USAGE.md](scratchv/cup/USAGE.md) | 比赛内核与调优框架 |
| [ARCHITECTURE.md](docs/reference/ARCHITECTURE.md) | CNN/DSL 的 ONNX→RISC-V 双路径说明 |
| [ARCHITECTURE_DESIGN.md](docs/reference/ARCHITECTURE_DESIGN.md) | 面向兼容并超越 LLVM 的架构设计 |
| [课题索引](docs/topics/INDEX.md) | 第一期 14 个课题（已结束，文档归档） |

> 历史性能数据存在多组口径（例如动态指令数有 32.2 亿与 77.7 亿两种说法），统一重测前仅作历史记录；说明见 [项目地图第 5 节](docs/项目地图.md) 与 [ARCHITECTURE_DESIGN.md 附录 C](docs/reference/ARCHITECTURE_DESIGN.md)。

## 发展历程

- **第一期 · 多课题开源项目**：2026 年 5–6 月完成 14 个课题模块与课程文档，7–9 月课程实施，9 月 27 日结束；文档归档在 `docs/topics/`。
- **第 1.5 期 · 大模型部署准备**：2026 年 9 月底至 12 月，Qwen3-0.6B 走通 W1–W6（IR 数值、QEMU 前向、文本生成、KV cache、性能优化），记录在 `docs/llm-deploy-v1.0/`。
- **ScratchV 杯**：fwht、conv2d、spgemm 内核生成与 QEMU 调优工具，代码在 `scratchv/cup/`。
- **第二期 · 大模型部署优化专题**：计划 2027 年 1 月开始，目标是 RVV 算子优化与 W8A8/KV8 量化；当前只有规划文档 `docs/llm-deploy-v2.0/`。
- **CNN 接入 RV32IMF**：独立计划，不属于以上阶段。

## 社区与贡献

**QQ 群：`1106852304`**

欢迎参与讨论、提交 issue 或 PR；参与方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 许可

MIT License — 详见 [LICENSE](LICENSE)
