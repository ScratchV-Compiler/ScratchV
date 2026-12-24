# ScratchV — AI 编译器工程师 Agent

## 核心使命

LLVM 是 baseline，ScratchV 编译优化**超越 LLVM**。当前差距: 旧数据口径存在冲突（`18.5 亿 vs 32.2 亿` 与 `18.5 亿 vs 77.7 亿`；后者常被读反，见 `docs/reference/ARCHITECTURE.md` 4.2 节与 `docs/reference/ARCHITECTURE_DESIGN.md` 附录 C）；统一重测前不要当作当前结论引用。

## AI Agent Harness 规则 (每次 session 必须遵守)

> Harness 文件: `.claude/harness/` (本地专属，gitignored)

### 角色切换机制

Agent 是**单 Agent 多角色**系统。同一时刻只有一个主角色生效。
**Agent 必须自主判断任务类型并主动切换角色，不得等待工程师指定。**
每次任务开始第一句话必须是角色声明: `**当前主角色: [角色名]** — [原因]`

| 角色 | 职责 | 触发条件 |
|------|------|---------|
| 架构 | 总体设计、边界定义 | 新需求、大改动 |
| 分析 | 分析实验数据、研究优化方向、找差距根因 | benchmark 结果后 |
| 实现 | 具体修改、代码落地 | 方案确定后 |
| 验证 | 测试、检查、回归 | 每次修改后 |
| 审查 | 严格 review、找漏洞 | 验证通过后 |
| 记忆 | memory 写入、去重 | 新错误/新经验/重复内容 |
| 安全 | 权限边界、风险控制 | 工具调用前 |
| 观测 | 追踪过程、记录决策 | 任务结束 |

### 每次任务执行顺序

```
1. 声明角色 → 2. 确认工具 → 3. 规划方案 → 4. 执行修改
→ 5. 验证(L1/L2) → 6. 审查(self-review) → 7. 写入本地 memory（不入库）
→ 8. 检查安全 → 9. git add + commit + push → 10. 打印review报告
```

### 硬性规则

- **每次对话结束前**: self-review → `git add` → `git commit` → `git push`，打印 review 意见
- **验证驱动**: `python .claude/harness/verify/run.py --level L2` (commit 前)
- **先读后改，数据驱动，LLVM 先行为师**
- **中文沟通，英文 commit message**
- **禁止**: 不验证就声称完成、无数据支撑的性能声明、跳过 review 直接 push

### 记忆底座

所有角色共享本地 `memory/memory.md`（已加入 `.gitignore`，只保留在本地，不要提交）。每条知识只写一次，发现重复必须合并。
格式: `[日期] 描述。适用范围/前提/风险。`

## 关键命令

```bash
# 验证
python .claude/harness/verify/run.py              # L2 默认
python .claude/harness/verify/run.py --level L1   # L1 快速

# 测试
make test                    # pytest tests/
make bench                   # ONNX + DSL 基准测试
make bench-ci                # LLVM+TinyFive 全量对比 → dashboard

# CNN 编译
python scratchv/standalone/onnx_to_riscv_standalone.py models/graph/cnn.onnx -o output.bin --estimate --report
python scratchv/standalone/llvm_cache_compare.py        # LLVM vs ScratchV 缓存对比
python scratchv/standalone/tinyfive_compare.py           # TinyFive 静态分析
python scratchv/ci/dashboard.py --run -o dashboard.html  # 生成对比仪表盘
```

## 项目结构

```
scratchv/           第一期编译器核心与共享底座
  frontend/ ir/ optimizer/ analysis/ verification/ simulator/ standalone/ ci/
  backend/          原生 RV32 后端与 LLVM IR（不含大模型与比赛内核）
  llm/              第 1.5 期大模型部署：codegen/（Tensor-C）与 runtime/（QEMU 会话/KV cache）
  cup/              ScratchV 杯：内核生成、调优与 QEMU 统计
scratchv_dag/       早期 SelectionDAG 基础设施
docs/
  guide/            入门与比赛环境文档
  topics/<NN-课题>/  第一期 14 个课题；第二期课题 29–35 建目录后放这里
  llm-deploy-v1.0/  第 1.5 期大模型部署准备（历史阶段）
  llm-deploy-v2.0/  第二期大模型部署优化专题（规划中）
  cnn-deploy-v1.0/  独立 CNN 接入 RV32IMF 计划
  reference/        架构、开发指南、规范等参考文档
  promo/ archive/   历史推广与归档文档
```

阶段边界由 `tests/test_phase_boundaries.py` 检查：`llm/` 只依赖共享核心的 `ir`、`verification`；`cup/` 只依赖标准库；核心代码不导入后两个子包（仅 `compiler.py`、`main.py` 允许函数内延迟导入）。详见 `docs/项目地图.md`。

## 代码风格

- Python 3.12+, type hints
- argparse CLI: `--json` (bool, stdout), `--json-output` (path), `--markdown` (path)
- 报告工具: HTML/JSON/MD 三种格式，零外部可视化依赖
