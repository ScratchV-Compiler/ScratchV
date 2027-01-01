# ScratchV 大模型部署优化专题（第二期）设计方案

> **状态**：第二期规划草案（2026-12-24），计划 2027-01 开始，尚未实施；仓库里目前无对应代码，课题 29–37 目录将在实施时创建。总说明见 [README.md](README.md)。

**版本**：v1.0  
**范围**：基于 RVV 指令的热点算子优化 + W8A8 量化 + KV8 量化 + 12 项配套算子/运行时优化 + 循环与指令调度优化专题 + 推测解码探索专题  
**目标平台**：RISC-V RV64GCV（QEMU 功能验证，SpacemiT K1 真机校验）  
**团队规模**：5 人初级工程师  
**周期**：12 周（约 3 个月）  
**验收方式**：CI 门禁 + K1 成本模型  

**基线说明（2026-12-23）**：起点为 1.5 期 W6 合并后的主干，包含 KV cache、QEMU 常驻会话、LM Head 按词表分块、Decode Attention 按 KV 头分工；完整模型 France 8 token 在 4 核 QEMU 上为 346.226 s。1.5 期遗留项（完整模型短 Prefill 验证、Decode 入口检查优化、`file-backed-ram` 接入 KV、W7/W8 多轮与复现记录）纳入二期对应周次（W1/W3/W4/W8/W9），不另开一轮。成本模型与参数见 [K1 成本模型](K1成本模型.md)；1.5 期原方案见 [1.5 期开发计划](../llm-deploy-v1.0/开发计划.md)。

---

**交付环境约定**：沿用 1.5 期约定，Linux（Ubuntu 24.04 / Bash / Python 3.12）；QEMU 只用于功能验证和动态计数采集，性能结论以 K1 成本模型预测周期为准，板子实测作为校验。目标板为 SpacemiT K1（8 核 X60，RVV 1.0，VLEN 256 位），**本期只使用单核，不做多核调度**，见 [K1 成本模型](K1成本模型.md)。

## 1. 项目概述

### 1.1 背景

1.5 期完成了 Qwen3-0.6B 在 ScratchV 上的正确部署：ONNX→IR→Tensor-C/Zig/LLVM→RV64GC→QEMU 裸机可以生成固定文本（三例 24 步，logits 最大绝对误差 2.48×10⁻⁵），并通过 KV cache 和 QEMU 常驻会话把 France 8 token 从 3726 s 降到 346 s（4 核 QEMU）。

1.5 期数据同时指明了优化方向：生成耗时中 Prefill 占 72.87%，Prefill 内部 Dense 占 82.94%；Decode 阶段每步读取约 2.384 GB 权重，属于访存瓶颈。二期在真实目标机 K1 上判断优化收益，主要做两件事：用 RVV 向量指令加速热点算子；把权重、激活和 KV 缓存量化到 8 位整数，减少访存字节。同时完成 1.4 节列出的 12 项算子与运行时配套优化。

### 1.2 目标

在 K1 参考机上，用 RVV 优化热点算子并完成 W8A8 + KV8 量化，在精度门槛内降低成本模型预测周期：

- FP32 RVV 路径：完整模型 logits 误差 < 1e-3、greedy token 不变；Prefill 预测周期比标量基线降 ≥ 2×。
- W8A8 路径：权重 2.384 GB → 约 0.596 GB；固定三例 24 步 greedy token 与 FP32 全部一致，logits 误差在 W2 冻结的阈值内。
- KV8 路径：每块 KV 缓存 56 MiB → 14 MiB；约定上下文内精度通过。
- 组合路径（RVV + W8A8 + KV8）：精度不回退；Decode 预测周期比 FP32 基线降 ≥ 2.5×。
- 配套优化：完成 1.4 节列出的 12 项优化（算子融合、权重预打包、LM Head 融合 argmax、非线性函数、Attention 细节、内核循环、Decode 检查前置、短 Prefill 分桶、长上下文与多轮、启动与内存、工作区复用、参考结果缓存），每项给出成本模型对比表。
- 调度优化：完成课题 36，对 MatMul、逐元素融合和量化融合循环实现成本模型引导的调度搜索与软件流水；自动选出的配置不差于手工调优配置（预测周期 ≤ 手工配置 105%），至少一个热点相对默认固定配置预测周期降 ≥ 10%。
- 推测解码（可选探索）：完成课题 37 的检索式草稿、多 token 验证和 KV 回滚；固定 prompt 的 greedy token 与普通 Decode 基线一致；有收益的 workload 上预测周期降 ≥ 10%，无收益则默认关闭并保留实验报告。

### 1.3 第二期范围界定

| 维度 | 第二期决策 | 理由 |
|---|---|---|
| 目标平台 | SpacemiT K1（8 核、RVV 1.0、VLEN 256）；QEMU rv64gcv 做功能验证 | RVV 1.0 是正式标准，K1 板子常见易买 |
| 核数与调度 | 只用 1 个核，不做多核调度 | 先把单核算子优化和量化做稳，多核留到后续版本 |
| RVV 覆盖 | Dense 矩阵乘、Decode Attention、逐元素算子（RMSNorm/RoPE/SwiGLU/softmax）、非线性函数（exp/rsqrt）、量化/反量化内核、融合内核 | 先做热点，不全量改算子 |
| W8 权重 | int8 对称量化，每个输出通道一个 float32 缩放系数 | per-channel 误差小，实现简单 |
| A8 激活 | int8 对称量化，默认静态 per-tensor（校准集）；精度不够改动态 per-token | 从简单方案起步，保留回退 |
| KV8 | int8 对称量化，每个（层，KV 头，token）一个缩放系数 | 按 token 缩放对长上下文更稳 |
| 矩阵乘累加 | int32 累加，累加后反量化到 FP32 | 避免 int8 溢出，层间仍用 FP32 |
| 非线性算子 | RMSNorm、RoPE、softmax、SwiGLU 保持 FP32（第二期做向量化与近似优化，不做量化） | 控制工作量，便于定位量化误差 |
| 模型与输入 | 固定 Qwen3-0.6B，batch=1，KV 容量 256（W9 扩到 512），固定三条参考 prompt | 与 1.5 期验收口径一致，便于对比 |
| 性能口径 | K1 成本模型预测周期（主）；K1 板子上实测抽检（辅） | QEMU 时间不代表目标机性能 |

### 1.4 课题划分与优化项清单

第二期拆成 9 个课题（编号 29–37），各课题的人手、周期、依赖、验收和文档目录见 [课题划分](课题划分.md)。除 RVV 内核和 W8A8/KV8 量化主线外，二期同步完成以下 12 项优化；所属课题、周次与负责人对应如下，周次与第 4 节排期一致：

| 编号 | 优化项 | 内容 | 所属课题 | 计划周次 | 负责人 |
|---|---|---|---|---|---|
| 1 | 算子融合 | Q/K/V 三个投影合成一次矩阵乘，gate 与 up 合成一次；量化/反量化融进矩阵乘内部 | 32、35 | W5 / W10 | E2+E1 / E3 |
| 2 | 权重预先布局 | 导出阶段把 FP32 与 int8 权重排成 RVV 内核好读的顺序，避免运行时转置和搬数据 | 29、35 | W2 / W10 | E1 / E4 |
| 3 | LM Head 边算边取最大值 | greedy 采样在 LM Head 计算中直接得到 argmax，不写回完整 logits；数值验证路径保留完整输出 | 31 | W7 | E3 |
| 4 | 非线性函数优化 | `exp`、`rsqrt`、`softmax` 用 RVV 向量化或查表/多项式近似，精度在阈值内；RMSNorm/RoPE/SwiGLU 同步向量化 | 32 | W5 | E3 |
| 5 | Decode Attention 细节 | 跳过 padding 到 256 的无效位置，只处理有效上下文；调整 K/V 读取布局，减少转置和拷贝 | 31 | W7 | E3 |
| 6 | 内核循环优化 | 分块、展开、独立累加器、循环外提、指针地址递增；课题 36 做调度参数搜索与软件流水 | 29、35、36 | W2–W4 / W8 / W3–W8 | E1 / E2+E1 |
| 7 | Decode 每步重复检查前置 | 入口检查移到会话启动时做一次，逐步循环不再重复 | 34 | W1 | E2 |
| 8 | 短 Prefill 按长度分桶 | 5/16/64/256 预编译图，运行时按提示词长度选桶；先两层小模型，后完整模型 | 34 | W3–W4 | E2+E4 |
| 9 | 长上下文与多轮 | KV 容量 256 → 512；多轮历史拼接与超长截断策略及测试 | 33 | W9 | E4+E5 |
| 10 | 启动和内存 | `file-backed-ram` 接入 KV 会话、权重按需加载、降低 QEMU 内存峰值、编译产物缓存 | 34 | W1 / W8 | E2+E4 |
| 11 | 工作区复用与就地更新 | Prefill/Decode 共用工作区，输出直接写目标位置，减少中间张量分配和拷贝 | 34 | W8 | E2+E3 |
| 12 | 验证与参考计算提速 | 固定 prompt 的 ORT 参考 logits 缓存成固定文件，避免每次重算 | 34 | W1 | E5 |

课题 36「循环与指令调度优化」独立于 12 项配套优化：它在课题 29/35 的内核循环优化（第 6 项）基础上，加入调度原语、K1 成本模型引导的搜索（枚举、坐标下降、beam search）以及软件流水和寄存器压力规则；只处理固定形状的受限循环，不引入完整多面体、ISL/MLIR/Polly 或学习型调度。详见 [课题划分](课题划分.md) 课题 36。

课题 37「推测解码与多 token 验证」为可选探索专题，不计入 12 项优化，也不阻塞 2.5× 量化主线；只做零额外权重的 prompt lookup/n-gram 草稿和 greedy 验证，不训练独立 draft model，不引入 EAGLE/Medusa 或随机采样拒绝采样。详见 [课题划分](课题划分.md) 课题 37。

### 1.5 排除项

- 真实芯片的量产级调优、多板卡适配
- 多核调度、核间并行与共享带宽优化
- 通用多面体编译框架、ISL/MLIR/Polly 依赖和学习型调度
- 独立草稿模型训练、EAGLE/Medusa 草稿头、随机采样推测解码
- INT4、FP8、非对称为主的量化方案
- 非线性算子的量化、全部算子的 RVV 覆盖（1.4 节列出的非线性向量化/近似除外）
- 多 batch 推理、通用动态形状
- 训练、微调、换模型家族
- 1.5 期遗留 Linux mmap 路线的性能优化

## 2. 技术架构设计

### 2.1 整体数据流

```
FP32 ONNX（assets/qwen3-0.6b）
   │
   ├─ 权重分片 ──→ per-channel 对称 int8 ──→ int8 权重包 + scales 清单
   │
   └─ 固定校准集（带 tokenizer）──→ 前向统计激活范围 ──→ 激活 scales 清单
                                              │
                                              ▼
        ScratchV 前端/IR → Tensor-C + RVV 内核库 → RV64GC(V) ELF
                                              │
                                              ▼
   Prefill（矩阵乘 int8/FP32 + 激活量化/反量化，KV 写 int8 缓存）
        │
        ▼
   Decode 循环（int8 权重矩阵乘、读 int8 KV、softmax/RMSNorm 等 FP32）
        │
        ▼
      logits
```

优化项落点：权重预先布局在导出阶段完成（W2 FP32、W10 int8）；QKV 与 gate/up 权重在导出阶段合并（W5）；短 Prefill 按提示词长度选 5/16/64/256 预编译图；Decode 入口检查在会话启动时做一次；LM Head 的 greedy 路径直接输出 argmax，验证路径保留完整 logits。

调度优化落点：课题 36 在 LLM codegen 的内核模板层读取调度配置，对 MatMul、逐元素融合和量化融合循环选择 tile、循环顺序、展开、融合和软件流水方案，用 K1 成本模型评分；内核生成器保留手工调优配置作为回退。

推测解码落点：课题 37 在运行时增加检索式草稿器与 greedy 验证循环，复用多 token 验证图和 KV 回滚；默认关闭，独立开关 A/B，未命中草稿时回退普通 Decode。

### 2.2 ScratchV 编译管线扩展点

| 阶段 | 1.5 期已具备（W6） | 第二期需扩展 | 负责模块 |
|---|---|---|---|
| 前端 | Qwen3 ONNX、KV Prefill/Decode 图、多输出解析 | 量化权重描述（int8 数据、shape、scale 清单）导入；`QuantizeLinear` / `DequantizeLinear` 解析或等效导出包装；QKV/gate-up 合并权重导出；权重预打包布局清单；短 Prefill 多长度图导出 | `scratchv/frontend/` |
| IR | 共享 SSA、verifier、NumPy 解释器 | int8 张量类型、量化/反量化原语、scale 常量绑定；融合算子与 LM Head argmax 输出模式 | `scratchv/ir/` |
| 优化 | none/basic/all、常量折叠 | 保证量化/反量化节点和融合节点不被错误折叠，数值回归 | `scratchv/optimizer/` |
| 后端 | Tensor-C FP32 循环，Zig/LLVM 生成 RV64GC | RVV 内核库（MatMul、Decode Attention、逐元素、非线性函数）；融合内核（QKV/gate-up）；int8 矩阵乘内核（含反量化融合）；量化/反量化内核；LM Head 融合 argmax；权重预打包读取；内核选择开关；课题 36 的调度配置读取、内核模板与软件流水生成；课题 37 的多 token 验证图（q_len=2/4/8） | `scratchv/backend/` |
| 运行时 | KV cache 双缓冲、常驻 QEMU 会话、短 Prefill、LM Head 分块 | int8 KV 缓存布局与 scales 管理；int8 权重包加载；校准数据与 scale 生成工具；短 Prefill 分桶选图；`file-backed-ram` 接入 KV；工作区复用与就地更新；参考 logits 缓存；课题 37 的 prompt lookup/n-gram 草稿器、验证循环与 KV 回滚、默认关闭的推测解码开关 | `scratchv/llm/runtime/` |

### 2.3 Qwen3-0.6B 关键配置

| 参数 | 值 |
|---|---|
| 层数 | 28 |
| hidden_size | 1024 |
| intermediate_size | 3072 |
| Q 注意力头数 | 16 |
| KV 注意力头数 | 8（GQA） |
| head_dim | 128 |
| vocab_size | 151936 |
| 位置编码 | 全 head_dim RoPE，theta=1e6，固定 position_ids=0..255 |
| 激活函数 | SwiGLU |
| 归一化 | RMSNorm |
| 权重绑定 | 是（Embedding 与 LM Head 共享） |
| 权重体积 | FP32 2.384 GB → int8 约 0.596 GB |
| KV 缓存 | 容量 256；FP32 每块 56 MiB → int8 每块 14 MiB（双缓冲 112 → 28 MiB） |

配置来源沿用 1.5 期：`Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca`，资产固定在 `assets/qwen3-0.6b/`，哈希清单为 `probes/w1_qwen3_export/manifest.json`。

### 2.4 推理与量化模式

```
输入：input_ids、position、attention mask
Prefill：处理 L 个提示词位置，矩阵乘（FP32 或 W8A8），每层 K/V 量化后写入 int8 缓存
Decode：每步处理 1 个新 token，读 int8 权重和 int8 KV 缓存，softmax 等运算用 FP32
输出：当前步 logits [1, 1, 151936]
```

会话与优化约定：

- 入口检查（形状、权重、缓存身份等）在会话启动时执行一次，Decode 每步不重复检查。
- Prefill 按提示词长度选择 5/16/64/256 预编译图；W9 起 KV 容量从 256 扩到 512，支持多轮历史拼接与超长截断。
- greedy 采样由 LM Head 融合 argmax 直接给出 token；验证路径仍保留完整 logits。
- QKV 投影和 gate/up 投影在导出阶段合并为一个矩阵乘；量化/反量化融进 int8 矩阵乘内部。

量化约定：

| 对象 | 方式 | 缩放系数粒度 | 计算方式 |
|---|---|---|---|
| 权重 | 对称 int8 | 每个输出通道一个 float32 scale | `w_int8 = round(w / s)`，`s = max|w| / 127` |
| 激活（矩阵乘输入） | 对称 int8 | 静态：每张量一个；回退：每 token 一个 | 反量化在累加后进行：`y = acc_int32 × s_a × s_w` |
| KV 缓存 | 对称 int8 | 每个（层，KV 头，token）一个 float32 scale | 写入时量化，Attention 读数后反量化到 FP32 |
| 矩阵乘累加 | int32 | — | 不溢出前提下累加，之后乘两个 scale 得 FP32 |
| 非线性算子输入输出 | FP32 | — | 在矩阵乘边界做量化/反量化 |

精度门槛：

- FP32 RVV 路径：完整模型 logits 最大绝对误差 < 1e-3，`rtol=0`，三例 greedy token 与 1.5 期参考一致。
- W8A8 路径：固定三例（France/Germany/Japan）24 步 greedy token 与 FP32 全部一致；logits 最大绝对误差阈值在 W2 用校准实验冻结（初定 ≤ 0.05），之后不改。
- KV8 路径：在容量 256、三例参考 prompt 上 greedy token 与 FP32 一致，logits 误差满足同一约定阈值。
- 组合路径：以上三项全部门槛继续通过。

### 2.5 成本模型与性能口径

采用 [K1 成本模型](K1成本模型.md)：

```
单段：T_region = max(T_issue, T_dep, T_mem_stream) + T_mem_random + T_sync
整模型（单核）：T_total = Σ_r T_region(r)
秒 = 周期 / (1.6e9)
```

本期只算单核，不含多核调度、核间同步和共享带宽竞争；测量固定 1 核。

每个优化必须填 K1 成本模型第 5 节的对比表（指令分类、依赖周期、访存行数、各项周期、正确性），Prefill 和 Decode 分开报。QEMU 墙钟只作辅助，不作门槛。

## 3. 团队分工

| 成员 | 主责课题 | 角色 | 主要职责 | 备份 |
|---|---|---|---|---|
| E1 | 29、35 | RVV 内核（Dense） | 工具链接入、MatMul RVV 内核、分块与累加器设计、FP32 权重预打包、内核调优、int8 RVV 与反量化融合、课题 36 内核模板配合 | E3 |
| E2 | 34、36、总集成 | 协调 / 集成 / 成本模型 | 基线冻结、成本模型标定与统计、IR/前端量化与融合接口、短 Prefill 分桶、Decode 检查前置、工作区复用、课题 36 调度搜索与成本模型评分、课题 37 运行时会话与 KV 回滚接口、进度协调与 PR 集成 | E1 |
| E3 | 31、32 | RVV 内核（Attention/逐元素/int8） | Decode Attention（含跳过 padding 与 K/V 布局）、RMSNorm/RoPE/SwiGLU/softmax、非线性函数优化、LM Head 融合 argmax、融合内核、int8 矩阵乘与量化内核向量化 | E1 |
| E4 | 30、33 | 量化格式与精度 | W8A8/KV8 量化规格、校准数据与缩放系数、int8 权重预打包、长上下文与多轮验证、精度回退方案 | E5 |
| E5 | 33（配合）、37、贯穿验证 | 测试 / 验证 / CI | 标量参考实现、参考 logits 缓存、单测与数值门禁、CI 接入、文档与独立复现组织、课题 37 草稿器与验证循环、接受率与收益报告 | E4 |

**协作原则**：

- E2 担任技术协调人，每日 15 分钟站会。
- RVV 线（E1+E3）与量化线（E4+E5）从 W2 起并行，E2 负责两边接口与集成。
- 课题 36 由 E2 主导调度搜索与成本模型评分，E1 提供 MatMul/量化内核模板；调度配置不替代手工调优，找不到更优方案时回退手工配置。
- 课题 37 由 E5 主导草稿器、验证循环和报告，E2 提供运行时会话与 KV 回滚接口；默认关闭，收益不达标时保留实验记录并回退普通 Decode。
- 所有 PR 至少 1 人 review；每个优化对应一张成本模型对比表。
- 每周五为集成日，全员合并、跑回归；日常用两层小模型迭代，完整模型每周跑一次。

## 4. 12 周排期与 CI 验收

### 4.1 CI 分层设计

沿用 1.5 期分层思路，接入现有 `ci.yml` 与 `llm-deploy.yml`，不新建独立流水线；完整模型和量化验收由显式手动/定时入口执行。

| 层级 | 触发 | 用途 | 超时 | 阻塞级别 |
|---|---|---|---|---|
| PR 快速门禁 | 每次 PR | 小模型功能、RVV/量化单算子、数值回归、文档检查 | 15 min | 阻塞合并 |
| Nightly 完整门禁 | 每日夜间/手动 | 完整模型 FP32 RVV、W8A8、KV8、组合数值与成本计数 | 2–4 h | 阻塞里程碑 |
| Weekly/Release 门禁 | 每周五 / tag | K1 板测抽检、性能报告、独立复现、交付物 | 4–8 h | 阻塞发布 |

### 4.2 硬门槛 CI Job

| Job | 引入周 | 通过标准 | 阻塞 |
|---|---|---|---|
| `baseline:k1-cost` | W1 | K1 成本模型参数表与 FP32 基线计数报告入库 | 里程碑 |
| `unit:decode-session-check` | W1 | 入口检查前置后三例输出与基线一致；Decode 单步不再执行重复检查 | 里程碑 |
| `tool:reference-cache` | W1 | 固定 prompt 的 ORT 参考 logits 缓存文件可用，参考计算无需每次重算 | 里程碑 |
| `unit:rvv-matmul` | W2 | RVV MatMul 与标量参考对比 `max_abs < 1e-5` | 里程碑 |
| `unit:weight-prepack` | W2 | FP32 权重预打包后数值与原始布局一致 | 里程碑 |
| `quant:calibration` | W2 | 校准报告完成，W8A8/KV8 精度阈值写入 `quant-spec` | 里程碑 |
| `numeric:rvv-small` | W3 | 两层小模型 RVV 路径与 FP32 基线一致 | 里程碑 |
| `perf:dense-rvv` | W3 | Dense RVV 单算子预测周期比标量降 ≥ 3× | 里程碑 |
| `unit:schedule-consistency` | W3 | 调度配置生成的 MatMul/逐元素内核与标量参考 `max_abs < 1e-5` | 里程碑 |
| `unit:prefill-buckets` | W3 | 5/16/64/256 各长度桶与 256 位置参考一致，工作区按桶下降 | 里程碑 |
| `numeric:full-rvv-fp32` | W4 | 完整模型 logits `max_abs < 1e-3`，greedy token 一致 | 里程碑 |
| `unit:spec-verify` | W4 | 多 token 验证与 KV 回滚后，固定 prompt greedy token 与基线一致 | 里程碑 |
| `perf:short-prefill` | W4 | 完整模型 5-token Prefill 预测周期比 L=256 基线降 ≥ 2× | 里程碑 |
| `quant:layer-w8a8` | W4 | 单层 W8A8 误差达标 | 里程碑 |
| `numeric:full-w8a8` | W5 | 三例 24 步 greedy token 与 FP32 全部一致，logits 误差 ≤ 冻结阈值 | 里程碑 |
| `unit:fusion-proj` | W5 | QKV 合并、gate/up 合并的输出与拆分版一致 `max_abs < 1e-5` | 里程碑 |
| `unit:rvv-nonlinear` | W5 | exp/rsqrt/softmax 近似与向量化结果在精度阈值内 | 里程碑 |
| `perf:rvv-fp32` | W6 | 完整模型 Prefill 预测周期比 W1 基线降 ≥ 2× | 里程碑 |
| `unit:spec-draft` | W6 | prompt lookup/n-gram 草稿与 greedy 校验输出一致，无命中回退正常 | 里程碑 |
| `unit:kv8-attention` | W7 | KV8 Attention 单元误差达标 | 里程碑 |
| `unit:lmhead-argmax` | W7 | 融合 argmax 与完整 logits 的 argmax 一致，logits 写回字节下降 | 里程碑 |
| `unit:schedule-software-pipeline` | W7 | 软件流水/展开版本结果一致，寄存器压力不超过 K1 预算 | 里程碑 |
| `numeric:full-kv8` | W8 | 三例通过；单块 KV 缓存 14 MiB | 里程碑 |
| `mem:workspace` | W8 | 峰值内存或工作区较 W1 基线降 ≥ 20%；就地更新无别名错误 | 里程碑 |
| `perf:schedule-search` | W8 | 成本模型下自动配置 ≤ 手工配置 105%，至少一个热点相对默认配置预测周期降 ≥ 10% | 里程碑 |
| `docs:schedule-report` | W8 | 候选与选定调度配置成本模型对比表入库 | 里程碑 |
| `unit:rvv-int8-matmul` | W9 | int8 RVV 矩阵乘单算子误差达标 | 里程碑 |
| `unit:long-context` | W9 | KV 容量 512 单轮通过；多轮历史拼接/超长截断测试通过 | 里程碑 |
| `unit:dequant-fusion` | W10 | 反量化融合进矩阵乘后输出与分开计算一致 `max_abs < 1e-5` | 里程碑 |
| `numeric:full-quant` | W10 | RVV + W8A8 + KV8 组合三例通过 | 里程碑 |
| `perf:quant-decode` | W10 | Decode 预测周期比 FP32 基线降 ≥ 2.5×；权重包约 0.596 GB | 里程碑 |
| `perf:spec-decode` | W10 | 固定 prompt greedy token 一致；有收益 workload 预测周期降 ≥ 10% 且平均接受长度 > 1，不达标则记录关闭依据 | 探索（不阻塞主线） |
| `docs:spec-report` | W10 | 接受长度、草稿开销、成本模型 A/B 与 go/no-go 结论入库 | 里程碑 |
| `docs:reproduce` | W11 | 干净环境按文档复现成功；所有数值门禁绿 | 里程碑 |
| `release:gate` | W12 | 所有 required checks 绿；7 项交付物完整 | 发布 |

**失败处理**：硬门槛 CI 不绿，暂停下游集成；E2 协调对应负责人修复，修复后重新触发 Nightly，通过后方可进入下一周。精度类门槛不通过时启用 1.5 节/第 5 节写明的回退方案，不靠放宽阈值通过。

### 4.3 周粒度排期

#### W1：基线冻结、工具确认与量化规格

| 项目 | 内容 |
|---|---|
| **目标** | 冻结 1.5 期数值/性能基线；在 K1 上标定成本模型参数；确认 RVV 工具链；收口 1.5 期遗留并完成启动期优化；确定量化规格 |
| **负责人** | E2 主导，E5 负责参考缓存，全员参与 |
| **主要任务** | 收口 1.5 期遗留：完整模型短 Prefill 验证、**Decode 入口检查前置**（移到会话启动时做一次）、`file-backed-ram` 接入评估；**验证与参考计算提速**：固定 prompt 的 ORT 参考 logits 缓存成固定文件，避免每次重算；确认编译产物缓存/构建复用方式；在 K1 上跑微基准测主频、发射宽度、FMA 延迟、缓存大小、主存带宽，替换 [K1 成本模型](K1成本模型.md) 中假设值；确认 `clang -march=rv64gcv` 生成向量指令、QEMU rv64gcv 与 K1 板子均可运行；冻结 FP32 权重/输入/参考 logits 与动态计数（固定单核配置）；写量化规格初稿 |
| **CI 验收** | `baseline:k1-cost`：参数表与基线计数报告入库<br>`unit:decode-session-check`：入口检查前置后三例输出与基线一致<br>`tool:reference-cache`：固定 prompt 参考 logits 缓存可用<br>`unit:rvv-smoke`：向量小循环正确运行<br>`docs:quant-spec`：量化格式与精度口径初稿 |
| **出口标准** | 基线与成本模型参数确认；入口检查前置与参考缓存可用；RVV 工具链跑通；量化规格评审通过 |

#### W2：MatMul RVV 原型与量化阈值冻结

| 项目 | 内容 |
|---|---|
| **目标** | 完成 MatMul RVV 内核原型与 FP32 权重预打包；通过校准实验冻结 W8A8/KV8 精度阈值 |
| **负责人** | E1（RVV MatMul、权重预打包），E4（量化实验、权重导出），E2（课题 36 调度配置、协调），E5（课题 37 预判） |
| **主要任务** | 设计 Dense 矩阵乘的 RVV 版本：VLEN=256（每条指令 8 个 float32）、分块、展开、累加器数 K≥4、循环外提、指针地址递增；先写标量参考版和单元测试；**权重预先布局**：导出阶段把 FP32 权重按 RVV 256 位内核易读的顺序打包；用 NumPy/PyTorch 假量化实验比较静态 per-tensor 与动态 per-token 激活量化误差；固定校准集与评测 prompt；确定量化规格终稿；**课题 36 调度优化**：定义 tile、循环交换、展开、融合、向量化等调度原语与配置格式，接 K1 成本模型评分接口；**课题 37 推测解码**：用 K1 成本模型估算 γ 与接受率下的收益和 go/no-go 门槛 |
| **CI 验收** | `unit:rvv-matmul`：小矩阵乘与标量参考 `max_abs < 1e-5`<br>`unit:weight-prepack`：预打包后数值与原始布局一致<br>`quant:calibration`：校准报告，阈值写入 `quant-spec` |
| **出口标准** | MatMul RVV 单算子通过；FP32 权重预打包布局可用；量化格式与精度阈值冻结 |

#### W3：Dense RVV 接入小模型、int8 标量内核与短 Prefill 分桶

| 项目 | 内容 |
|---|---|
| **目标** | RVV Dense 在两层小模型跑通；int8 权重矩阵乘标量内核通过；小模型短 Prefill 分桶可用 |
| **负责人** | E1（RVV Dense），E5（int8 内核），E2+E4（短 Prefill 分桶），E2+E1（课题 36） |
| **主要任务** | RVV MatMul 接入两层小模型（使用预打包权重）；采集动态指令数、依赖周期和访存行数，按成本模型算收益；实现 per-channel 对称 int8 权重矩阵乘（int32 累加 + 反量化）；单算子数值对比；**短 Prefill 按长度分桶**：导出 5/16/64/256 预编译图，运行时按提示词长度选图，先在小模型验证各桶与 256 位置参考一致；**课题 36 调度优化**：MatMul 循环调度原型（tile、循环顺序、展开），与课题 29 内核模板对接 |
| **CI 验收** | `numeric:rvv-small`：小模型与 FP32 基线一致<br>`perf:dense-rvv`：Dense 单算子预测周期降 ≥ 3×<br>`unit:int8-matmul`：int8 单算子误差达标<br>`unit:prefill-buckets`：各长度桶与 256 位置参考一致，工作区按桶下降<br>`unit:schedule-consistency`：调度配置生成的 MatMul/逐元素内核与标量参考一致 |
| **出口标准** | 小模型 RVV 路径通过；int8 标量单算子通过；小模型分桶通过 |

#### W4：完整模型 RVV Dense、短 Prefill 与单层 W8A8

| 项目 | 内容 |
|---|---|
| **目标** | 完整模型接入 RVV Dense 并通过数值；完整模型短 Prefill 通过；单层 W8A8 通过 |
| **负责人** | E1+E2（完整模型集成与短 Prefill），E4（W8A8 单层），E5+E2（课题 37） |
| **主要任务** | 28 层完整模型接入 RVV Dense；三例固定 prompt 与 ORT 对照；**短 Prefill 完整模型验证**：France 5-token prompt 走 L=5 桶，与 L=256 参考对照并记录成本模型表；实现激活量化/反量化标量内核；在一个完整 Attention 块或 MLP 上验证 W8A8 误差；若静态 per-tensor 超阈值，启动动态 per-token 方案；**课题 37 推测解码**：多 token 验证图（q_len=2/4/8）与 causal mask，KV 临时写入/回滚，greedy 校验与基线一致 |
| **CI 验收** | `numeric:full-rvv-fp32`：完整模型 logits `max_abs < 1e-3`，token 一致<br>`perf:short-prefill`：完整模型 5-token Prefill 预测周期比 L=256 基线降 ≥ 2×<br>`quant:layer-w8a8`：单层误差达标<br>`unit:spec-verify`：多 token 验证与 KV 回滚后 greedy token 与基线一致 |
| **出口标准** | 完整模型 FP32+RVV 通过；完整模型短 Prefill 通过；单层 W8A8 通过（或明确启用动态激活方案） |

#### W5：逐元素、非线性、投影融合与完整模型 W8A8

| 项目 | 内容 |
|---|---|
| **目标** | 逐元素算子与非线性函数 RVV 完成；QKV/gate-up 投影融合完成；完整模型 W8A8（标量内核）跑通并满足精度门槛 |
| **负责人** | E3（逐元素、非线性、融合内核），E2+E1（投影融合权重导出与集成、课题 36），E4+E5（W8A8 集成与验证） |
| **主要任务** | RMSNorm、RoPE、SwiGLU、softmax 的 RVV 版本，先在两层小模型验证；**非线性函数优化**：`exp`、`rsqrt`、softmax 用查表/多项式近似并向量化，误差控制在阈值内；**算子融合**：Q/K/V 三个投影合并为一次矩阵乘，gate 与 up 合并（导出阶段合并权重）；完整模型层间 FP32、矩阵乘内部 int8 接通；三例 24 步 token 与 logits 精度评估；**课题 36 调度优化**：逐元素和投影融合循环的调度候选，实现枚举/坐标下降/beam search 与 K1 成本模型评分 |
| **CI 验收** | `unit:rvv-elementwise`：各算子与参考一致<br>`unit:rvv-nonlinear`：exp/rsqrt/softmax 近似与向量化结果在精度阈值内<br>`unit:fusion-proj`：QKV/gate-up 合并输出与拆分版一致 `max_abs < 1e-5`<br>`numeric:full-w8a8`：三例 24 步 greedy token 全一致，logits 误差 ≤ 冻结阈值 |
| **出口标准** | 逐元素与非线性 RVV 通过；投影融合通过；完整模型 W8A8 精度通过 |

#### W6：中期检查

| 项目 | 内容 |
|---|---|
| **目标** | 中期验收：给出 RVV FP32 性能与 W8A8 精度的阶段结论，确定后半程方案 |
| **负责人** | E2+E5 主导，全员参与 |
| **主要任务** | 完整模型 RVV FP32 按成本模型算 Prefill/Decode 周期，与 W1 基线对比；K1 板抽测；整理 W8A8 精度与访存收益；汇总已完成配套优化（Decode 检查前置、参考缓存、权重预打包、短 Prefill 分桶、算子融合、非线性函数）的 A/B 表；核对课题 36 调度优化中期进度；完成课题 37 prompt lookup/n-gram 草稿器与无命中回退，并做中期 go/no-go 评审；确认 KV8、长上下文、内存优化方案与未达门槛项的回退措施 |
| **CI 验收** | `perf:rvv-fp32`：完整模型 Prefill 预测周期降 ≥ 2×<br>`midterm:report`：中期报告与数据完整<br>`unit:spec-draft`：prompt lookup/n-gram 草稿与 greedy 校验输出一致，无命中回退正常 |
| **出口标准** | 中期报告通过；W8A8 精度达标；未达标项有明确回退方案 |

#### W7：Decode Attention、LM Head 融合 argmax 与 KV8 单元

| 项目 | 内容 |
|---|---|
| **目标** | Decode Attention 的 RVV 内核与细节优化；LM Head 融合 argmax；KV8 量化/反量化单元通过 |
| **负责人** | E3（Attention RVV、LM Head），E4+E5（KV8 单元），E2+E1（课题 36） |
| **主要任务** | 单 token Attention（QK^T、加权 V）向量化；**Attention 细节**：跳过 padding 到 256 的无效位置、只处理有效上下文，调整 K/V 读取布局减少转置和拷贝；**LM Head 融合 argmax**：向量化并在计算中直接取最大值，greedy 路径不写回完整 logits（验证路径保留完整输出）；确定 KV8 缓存布局与缩放系数存放（每层、每 KV 头、每 token 一个 float32 scale）；写 KV8 标量量化/反量化 Attention 单元测试；**课题 36 调度优化**：MatMul 与逐元素内层循环软件流水/指令排列，检查寄存器压力并覆盖 int8 内核模板 |
| **CI 验收** | `unit:rvv-attention`：Decode Attention 与 FP32 参考一致<br>`unit:lmhead-argmax`：融合 argmax 与完整 logits 的 argmax 一致，logits 写回字节下降<br>`unit:kv8-attention`：KV8 单元误差达标<br>`unit:schedule-software-pipeline`：软件流水/展开版本结果一致，寄存器压力不超过 K1 预算 |
| **出口标准** | Attention RVV 与细节优化通过；LM Head 融合 argmax 通过；KV8 单元通过 |

#### W8：KV8 完整模型、内存/工作区优化与内核调优

| 项目 | 内容 |
|---|---|
| **目标** | KV8 接入完整模型，缓存降到 1/4；完成启动、内存与工作区优化；MatMul 内核继续调优无回归 |
| **负责人** | E4+E5（KV8 集成），E2（运行时内存与工作区、课题 36），E3（就地更新），E1（MatMul 调优与课题 36） |
| **主要任务** | KV8 接入常驻 KV 会话：int8 双缓冲缓存与 scales 布局；核对单块 56 MiB → 14 MiB；256 位置上下文三例精度；**启动和内存**：`file-backed-ram` 接入 KV 会话（默认关闭，单独 A/B），权重按需加载，降低 QEMU 内存峰值，沿用 W1 编译产物缓存；**工作区复用与就地更新**：Prefill/Decode 共用工作区，输出直接写目标位置，减少中间张量分配和拷贝；检查寄存器溢出、展开与加载布局，更新成本模型对比表；**课题 36 调度优化**：完成调度搜索验收，输出候选与手工配置 A/B 并对 int8 内核调度参数回归 |
| **CI 验收** | `numeric:full-kv8`：三例通过<br>`mem:kv-cache`：单块 14 MiB，双缓冲 28 MiB<br>`mem:workspace`：峰值内存或工作区较 W1 基线降 ≥ 20%，就地更新无别名错误<br>`perf:dense-tune`：无回归<br>`perf:schedule-search`：自动配置不差于手工配置，至少一个热点相对默认配置周期降 ≥ 10%<br>`docs:schedule-report`：候选与选定配置对比表入库 |
| **出口标准** | KV8 完整模型通过；缓存与工作区/内存达标；MatMul 调优无回归 |

#### W9：int8 RVV、长上下文与多轮、量化精度收尾

| 项目 | 内容 |
|---|---|
| **目标** | int8 矩阵乘的 RVV 版本；长上下文与多轮支持；W8A8+KV8 精度收尾 |
| **负责人** | E3（int8 RVV），E4（精度收尾、长上下文与多轮），E5 验证 |
| **主要任务** | int8 乘加扩位累加（int16/int32）与 RVV 向量化；**长上下文与多轮**：KV 容量 256 → 512，实现多轮历史拼接与超长截断策略并写测试；换不同校准数据、检查边界和长 prompt；若精度不稳，按回退方案调整激活粒度并重测；课题 36 调度参数随 int8 RVV 内核回归；课题 37 在 W8A8 验证路径联调并准备 KV8 回滚测试 |
| **CI 验收** | `unit:rvv-int8-matmul`：单算子误差达标<br>`unit:long-context`：容量 512 单轮通过，多轮历史拼接/超长截断测试通过<br>`quant:stress`：多 prompt/长上下文精度报告 |
| **出口标准** | int8 RVV 单算子通过；长上下文与多轮通过；量化精度稳定 |

#### W10：量化内核向量化、反量化融合与组合集成

| 项目 | 内容 |
|---|---|
| **目标** | RVV + W8A8 + KV8 组合版本完整跑通，反量化融合与 int8 权重预打包完成，性能门槛通过 |
| **负责人** | E3+E5（量化内核向量化、反量化融合），E4（int8 权重预打包），E2（组合集成） |
| **主要任务** | 激活量化/反量化、KV 量化/反量化内核向量化；**反量化融合进 int8 矩阵乘内部**（不把反量化结果写回内存）；**int8 权重预打包布局**（与 W2 的导出工具统一，导出阶段完成）；量化模型接入 RVV int8 矩阵乘；完整模型三例精度与成本模型性能对比；权重包校验（约 0.596 GB）；**课题 37 推测解码**：在 W8A8+KV8 组合路径跑固定 prompt 接受率与预测周期对比，输出报告和 go/no-go 结论 |
| **CI 验收** | `unit:dequant-fusion`：融合后输出与分开计算一致 `max_abs < 1e-5`<br>`numeric:full-quant`：组合版三例通过<br>`perf:quant-decode`：Decode 预测周期降 ≥ 2.5×，权重包大小达标<br>`perf:spec-decode`：固定 prompt greedy 一致；有收益 workload 预测周期降 ≥ 10% 且平均接受长度 > 1（不达标则记录关闭依据，不阻塞主线）<br>`docs:spec-report`：接受率、草稿开销与 A/B 报告入库 |
| **出口标准** | 组合版数值与性能门槛通过；反量化融合与 int8 预打包可用 |

#### W11：K1 实测校验、文档与独立复现

| 项目 | 内容 |
|---|---|
| **目标** | 成本模型预测与 K1 实测排序一致；文档可复现 |
| **负责人** | E1+E3（K1 板测），E5（文档），全员参与复现 |
| **主要任务** | 在 K1 单核上运行完整模型/内核抽测，与成本模型预测对比，修正参数；写部署文档、量化格式规范、长上下文/多轮截断策略、复现步骤；组织第二人按文档独立复现；跑全量数值回归；性能报告覆盖 1.4 节 12 项优化、课题 36 调度优化与课题 37 推测解码的 A/B 对比表和结论 |
| **CI 验收** | `docs:reproduce`：干净环境复现成功<br>`report:perf`：预测 vs 实测对比表<br>`numeric:regression`：所有数值门禁绿 |
| **出口标准** | 独立复现通过；文档与报告完整 |

#### W12：缓冲与交付

| 项目 | 内容 |
|---|---|
| **目标** | 吸收延期；最终验收；交付 |
| **负责人** | 全员，E2+E5 验收 |
| **主要任务** | 修复遗留 P0/P1；最终运行全部门槛；整理交付物；复盘 |
| **CI 验收** | `issue:check`：无 P0/P1 遗留<br>`release:gate`：所有 required checks 绿，7 项交付物存在且完整 |
| **出口标准** | Release Gate 绿；交付物 7/7；复盘完成 |

### 4.4 周验收汇总表

| 周次 | 硬门槛 CI Job | 通过标准 | 验证人 |
|---|---|---|---|
| W1 | `baseline:k1-cost` + `unit:decode-session-check` + `tool:reference-cache` | 参数与基线报告入库；入口检查前置一致；参考缓存可用；RVV 工具链跑通 | E2+E5 |
| W2 | `unit:rvv-matmul` + `unit:weight-prepack` + `quant:calibration` | MatMul 一致；预打包数值一致；精度阈值冻结 | E1+E4 |
| W3 | `perf:dense-rvv` + `unit:prefill-buckets` + `unit:schedule-consistency` | 预测周期降 ≥ 3×；各长度桶一致；调度生成的 MatMul 内核一致 | E1+E2+E5 |
| W4 | **`numeric:full-rvv-fp32`** + `perf:short-prefill` + `unit:spec-verify` | **logits 误差 < 1e-3，token 一致；5-token Prefill 预测降 ≥ 2×；多 token 验证与 KV 回滚一致** | E1+E2+E5 |
| W5 | **`numeric:full-w8a8`** + `unit:fusion-proj` + `unit:rvv-nonlinear` | **三例 token 一致；融合与非线性精度通过** | E2+E3+E4+E5 |
| W6 | **`perf:rvv-fp32`** + `unit:spec-draft` | **Prefill 预测周期降 ≥ 2×；草稿与 greedy 校验一致，回退正常** | E2+E5 |
| W7 | `unit:rvv-attention` + `unit:lmhead-argmax` + `unit:kv8-attention` + `unit:schedule-software-pipeline` | 单元误差达标；argmax 一致；软件流水一致且寄存器不超预算 | E3+E4+E2 |
| W8 | `numeric:full-kv8` + `mem:workspace` + `perf:schedule-search` + `docs:schedule-report` | 三例通过；KV 14 MiB/块；内存或工作区降 ≥ 20%；自动调度不差于手工配置，热点降 ≥ 10%，报告入库 | E2+E4+E5 |
| W9 | `unit:rvv-int8-matmul` + `unit:long-context` | int8 单算子误差达标；512 容量与多轮通过 | E3+E4+E5 |
| W10 | **`numeric:full-quant`** + `perf:quant-decode` + `unit:dequant-fusion` + `perf:spec-decode` + `docs:spec-report` | **组合精度通过；Decode ≥ 2.5×；反量化融合一致；推测解码结论与报告入库** | E2+E5 |
| W11 | `docs:reproduce` + `numeric:regression` | 独立复现成功；数值全绿；12 项优化、课题 36 调度和课题 37 推测解码报告齐全 | E5+E1 |
| W12 | **`release:gate`** | **交付物 7/7** | E2+E5 |

## 5. 风险与应对

| 风险 | 概率 | 影响 | 缓解措施 | Plan B |
|---|---|---|---|---|
| K1 板子到货延迟 | 中 | 高 | W1 先在 QEMU rv64gcv 上开发和标定流程；板测任务集中 W4 以后 | 先用 QEMU 完成功能与成本模型预测，板测后补；报告中注明未实机校验 |
| RVV 工具链支持不确定（Zig/clang 对 intrinsics 支持） | 中 | 高 | W1 先做编译运行冒烟；优先用 clang 编译内核或手写 `.s` 作为独立 kernel helper | 内核改用 `.s` 通过现有内核接口调用 |
| RVV 对 Decode 收益小（访存瓶颈） | 高 | 中 | 只对 Prefill/Attention/逐元素设性能目标，Decode 目标由量化承担 | 不追求 Decode RVV 加速比 |
| W8A8 精度不达标 | 中 | 高 | W2 先用假量化筛方案；静态 per-tensor → 动态 per-token → per-channel | 退回 W8 权重 8 位 + 激活 FP32（W8A32） |
| KV8 长上下文误差大 | 中 | 高 | 每（层, 头, token）缩放系数；先在单元测边界 | 只量化 K 或 V 其中一项；缩短验证上下文并注明 |
| 完整模型回归耗时太长 | 中 | 中 | 日常两层小模型；完整模型每周/Nightly | 复用构建与常驻会话减少启动耗时 |
| 1.5 期遗留收口拖慢第二期 | 中 | 中 | W1 限时一周，只做验证与明确小修 | 超出部分挂起，不占后期关键路径 |
| 初级工程师卡在 RVV/int8 内核 | 高 | 中 | 结对编程、导师每周 review、先标量后向量 | 按第 1.5/5 节砍范围，保证 MatMul + W8 + KV8 最小组合 |
| 成本模型与 K1 实测不一致 | 中 | 中 | W1 标定参数；W11 用实测修正；只比较同一参数下的排序 | 报告中以实测排序为准，成本模型作为预测说明 |
| 量化校准数据偏差 | 中 | 中 | 校准集与评测 prompt 分开，覆盖不同长度 | 增加校准样本或改动态激活量化 |
| 新增 12 项优化与调度/推测解码专题导致范围膨胀、前松后紧 | 高 | 中 | 每项绑定周次、负责人和 CI 门槛；W6 中期检查核对进度；W12 留缓冲 | 按优先级保：RVV MatMul → W8 → KV8 → 融合/分桶/检查前置 → 非线性/长上下文；课题 36/37 不阻塞主线，低优先级项延到三期 |
| 课题 36 调度搜索收益不足或范围失控 | 中 | 中 | 只做固定形状 MatMul/逐元素/量化融合的受限调度；复用 29/35 内核模板；不引入完整多面体、ISL/MLIR/Polly 或学习型调度；每周用 K1 成本模型对比手工配置 | 自动搜索不优于手工配置时保留手工内核，课题 36 降级为调度实验报告，不阻塞主线 |
| 课题 37 推测解码收益不足或 KV 回滚引入回归 | 中 | 中 | 默认关闭、独立开关 A/B；先做零额外权重的检索式草稿和 greedy 验证；拒绝样本检查 KV 回滚与后续输出；W2/W6 按成本模型 go/no-go | 平均接受长度 ≤ 1 或预测周期无收益时关闭推测解码，保留实验报告，不阻塞主线 |
| 分桶或融合改动导出图，数值或复现不一致 | 中 | 高 | 每个桶和融合路径都与 256 位置/拆分版逐项对照；导出脚本固定版本与哈希 | 分桶只保留 L=5 与 L=256 两桶；融合退回运行时选择 |
| 长上下文/多轮引入回归或超出容量 | 中 | 中 | 固定截断策略并写入文档；256 与 512 容量分别回归 | 保留容量 256 与单轮，多轮标为未完成 |
| `file-backed-ram` / 按需加载影响正确性 | 中 | 中 | 默认关闭，单独开关 A/B，与直接加载输出逐位对照 | 保留原加载路径，不作为默认 |

## 6. 交付物清单

`release:gate` 检查以下 7 项存在且完整：

| 编号 | 交付物 | 内容 | 负责人 |
|---|---|---|---|
| 1 | 修改后的 ScratchV 源码 | RVV 内核（含非线性函数）、算子融合、权重预打包、短 Prefill 分桶、LM Head 融合 argmax、Decode 会话检查前置、工作区复用与就地更新、int8 矩阵乘（反量化融合）、量化/反量化算子、int8 KV 缓存与权重包支持、长上下文与多轮、课题 36 调度配置搜索与软件流水、课题 37 检索式草稿/多 token 验证/KV 回滚 | E1–E5 |
| 2 | 量化、校准与导出工具 | 权重 per-channel 量化脚本、校准数据与 scale 生成工具、FP32/int8 权重预打包导出、QKV/gate-up 合并权重导出、短 Prefill 分桶导出、量化配置文件 | E4 |
| 3 | 量化权重包与清单 | FP32 与 int8 权重包校验、预打包布局清单、scale 清单、来源与哈希 | E4+E5 |
| 4 | 数值验证入口 | 小模型/完整模型 FP32 RVV、W8A8、KV8、组合路径、各长度桶、融合路径、长上下文与多轮的验证脚本；参考 logits 缓存 | E5 |
| 5 | 推理与性能入口 | `scripts/run_inference.py` 扩展（量化开关、KV8 开关、分桶选图、argmax 模式、长上下文与多轮入口、默认关闭的推测解码开关）；成本模型统计与报告脚本；调度配置读取与候选对比脚本 | E2+E3 |
| 6 | 文档 | 部署文档、量化格式规范（`quant-spec`）、1.4 节 12 项优化说明、课题 36 调度优化说明与候选对比表、课题 37 推测解码报告与关闭依据、长上下文/多轮截断策略、[K1 成本模型](K1成本模型.md) 终版、复现步骤 | E5+E2 |
| 7 | 技术报告与演示材料 | 架构改动、1.4 节 12 项优化与课题 36 调度优化各自的 A/B 成本模型表、课题 37 推测解码结论、精度与性能数据、经验教训 | E2+E5 |

## 7. 后续演进路径

| 版本 | 功能 | 预期收益 | 预计周期 |
|---|---|---|---|
| v2.1 | KV4、INT4 权重 | 权重和缓存再减半，Decode 进一步提速 | 4–6 周 |
| v2.1 | 通用动态序列长度（超出 5/16/64/256 预编译分桶） | 支持任意长度输入 | 2–3 周 |
| v2.2 | 非线性算子定点化与更低误差近似 | 覆盖剩余非矩阵乘耗时，精度更高 | 3–4 周 |
| v2.2 | 多 batch 推理 | 提升 Prefill 吞吐 | 3–4 周 |
| v2.2 | 通用多面体分析与动态形状调度 | 覆盖更多算子循环，减少手工调度规则 | 4–6 周 |
| v2.2 | 独立小 draft/EAGLE 草稿头与随机采样推测解码 | 提升开放域接受率，扩展推测解码适用场景 | 4–6 周 |
| v2.2 | 多核调度与负载均衡 | 使用 K1 全部 8 核，优化核间同步与共享带宽 | 4–6 周 |
| v3 | 真实硬件多板卡调优、更细的缓存/多核模型 | 生产可用性能 | 持续 |

**演进原则**：每一步都建立在前一步已验证的数值与成本模型基线上；量化路径的精度阈值和评估集固定，不随版本放宽。

## 8. 总结

第二期的核心逻辑：

1. **先用成本模型定方向**：按 K1 成本模型（单核）区分算力瓶颈和访存瓶颈，RVV 主攻 Prefill/Attention/逐元素，量化主攻权重与 KV 字节数，配套做算子融合、权重预打包、短 Prefill 分桶、Decode 检查前置、LM Head 融合 argmax、非线性函数、Attention 细节、内核循环、长上下文与多轮、启动与内存、工作区复用、参考缓存 12 项优化，并用课题 36 的受限调度搜索与软件流水优化热点循环，用课题 37 探索检索式草稿与多 token 验证；不把 QEMU 墙钟当依据；本期不做多核调度。
2. **两条线并行，12 项配套优化与课题 36/37 专题挂到周计划**：RVV 线和量化线从 W2 起并行，12 项优化与课题 36/37 的里程碑全部绑定周次、负责人和 CI 门槛（见 1.4 节）；W6 设中期检查，W12 留缓冲，按“先砍 RVV 扩展算子、再砍 A8、再砍 KV8 增强、最后退 int8 标量”的顺序保底；课题 36 不优就回退手工内核，课题 37 无收益就关闭开关保留实验报告，均不阻塞主线。
3. **精度门槛先定后改**：W2 用校准实验冻结 W8A8/KV8 阈值，之后只通过回退方案解决精度问题，不放宽门槛。
4. **小模型日常迭代，完整模型每周验收**：控制完整模型仿真耗时，K1 板测集中在 W1、W6、W11 做校准与校验。
5. **交付可复现**：沿用 1.5 期要求，固定 commit、权重、工具版本和第二人独立复现，所有性能结论附成本模型对比表。
