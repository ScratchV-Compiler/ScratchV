# ScratchV 文档导航

> **归档提示**：本页的 00–04 入门教程、14 个课题与比赛文档来自已结束的第一期 / ScratchV 杯，仅作历史资料保留；当前项目入口见根目录 [README](../README.md) 与 [项目地图](项目地图.md)。

---

## 第一步：入门（第一期历史教程，30 分钟）

| 序号 | 文档 | 内容 | 时间 |
|------|------|------|------|
| 00 | [环境搭建指南](guide/00-环境搭建指南.md) | 安装 Python、克隆代码、配置环境 | 15 min |
| 01 | [编译器概念入门](guide/01-编译器概念入门.md) | 翻译官/乐高/办公桌类比讲解编译原理 | 15 min |
| 02 | [快速上手教程](guide/02-快速上手教程.md) | DSL→IR→汇编→二进制，完整走一遍 | 30 min |

---

## 第二步：理解指标

| 序号 | 文档 | 内容 |
|------|------|------|
| 03 | [指标解读指南](guide/03-指标解读指南.md) | 静态/动态指令、Cache、Dashboard 解读 |
| 05 | [比赛环境依赖清单](guide/05-比赛环境依赖清单.md) | ScratchV 杯/内核调优的环境与工具依赖 |

---

## 第三步：深入模块（第一期 14 个课题）

详见 [topics/INDEX.md](topics/INDEX.md) — 按入门→中级→高级分级。

| 难度 | 数量 | 代表模块 |
|------|------|---------|
| 🔰 入门·动手做 | 7 个 | 汇编美化、日志增强、DSL 错误提示、CFG、窥孔优化、指令调度、代码规范 |
| 🔰 入门·学会看 | 2 个 | 性能测试套件、指令计数统计器 |
| 📗 中级 | 3 个 | DSL 前端增强器、常量加载合并、寄存器分配 |
| 📕 高级 | 2 个 | IR 验证器、扩展指令选择 |
| ⬜ 第二期规划中 | 11 个 | 课题 29–39（RVV、量化、运行时优化、调度优化、推测解码探索、通用序列长度、非线性定点化），尚未建目录，见 [第二期课题划分](llm-deploy-v2.0/课题划分.md) |

---

## 参考文档

| 文档 | 用途 |
|------|------|
| [项目地图](项目地图.md) | 第一期 → 第 1.5 期 → ScratchV 杯 → 第二期 的发展顺序，以及各阶段代码、测试、文档与状态 |
| [ARCHITECTURE.md](reference/ARCHITECTURE.md) | 架构说明：CNN/DSL 的 ONNX→RISC-V 双路径（大模型路线见项目地图） |
| [ARCHITECTURE_DESIGN.md](reference/ARCHITECTURE_DESIGN.md) | 面向“兼容并超越 LLVM”的架构设计，附现有文档矛盾条款标注 |
| [04-故障排除FAQ](guide/04-故障排除FAQ.md) | 环境/编译/测试/CI/Git 常见问题速查 |
| [developer_guide.md](reference/developer_guide.md) | 开发者指南：代码规范、测试、CI |
| [optimization_guide.md](reference/optimization_guide.md) | 优化指南：从哪里入手、怎么验证 |
| [verification.md](reference/verification.md) | 验证方法：如何确认编译结果正确 |
| [第 1.5 期阶段说明（历史记录）](llm-deploy-v1.0/README.md) | `llm-deploy-v1.0` 目录入口、大模型部署准备阶段说明 |
| [W5 功能、验证与性能数据](llm-deploy-v1.0/W5/README.md#maintainer-overview) | 改动范围、数值/耗时、CI/benchmark、复现及未验证范围 |
| [CNN 部署开发计划（独立线）](cnn-deploy-v1.0/CNN部署开发计划.md) | CNN 接入 RV32IMF 编译链的计划，不属于以上开发阶段 |
| [第二期说明（规划中）](llm-deploy-v2.0/README.md) | 第二期大模型部署优化专题文档入口，计划 2027-01 开始，目前无对应代码 |
| [K1 成本模型](llm-deploy-v2.0/cost-model/K1成本模型.md) | 第二期草案：按 SpacemiT K1 估算大模型优化收益的公式与参数 |
| [K1 成本模型标定与性能基线（项目开始前准备）](llm-deploy-v2.0/cost-model/K1成本模型标定与性能基线.md) | 非课题准备文档：K1 参数实测、FP32 基线与 W1 交接清单 |
| [第二期开发计划](llm-deploy-v2.0/LLM部署优化二期开发计划.md) | RVV 优化 + W8A8/KV8 量化，12 周排期与 CI 门禁 |
| [第二期课题划分](llm-deploy-v2.0/课题划分.md) | 29–39 号课题的主负责人、范围与验收 |
| [运行时开发与优化准备（项目开始前，非课题）](llm-deploy-v2.0/runtime/运行时开发与优化建议.md) | 模型包与 ABI、QEMU/K1 后端、内核分派、前缀复用和运行时观测准备项 |
| [运行时接口实现说明](llm-deploy-v2.0/runtime/运行时接口实现说明.md) | 模型包契约、Runtime API、QEMU/K1 后端接口、内核分派、前缀缓存和运行时指标 |
| [运行时接口迁移指南](llm-deploy-v2.0/runtime/运行时接口迁移指南.md) | 旧 runtime/builder/QemuForward 接口迁移到新模型包和 Runtime API 的步骤与验证 |
| [CODING_STANDARDS.md](reference/CODING_STANDARDS.md) | 代码风格规范 |
| [CONTRIBUTING.md](../CONTRIBUTING.md) | 贡献指南 |

---

## 历史推广页（已归档）

- [ScratchV.md](promo/ScratchV.md) — 第一期招募页（活动已结束）
- [ScratchV.html](promo/ScratchV.html) — 同上的网页版

---

> 💡 **如果只是查阅第一期教程**，可以从 [00-环境搭建指南](guide/00-环境搭建指南.md) 开始。
>
> 🐛 **遇到问题？** 先查 [04-故障排除FAQ](guide/04-故障排除FAQ.md)。

- [Topic 04 PassManager：设计文档与历史归档](topics/04%20IR优化器/Topic04-PassManager-设计文档.md)
