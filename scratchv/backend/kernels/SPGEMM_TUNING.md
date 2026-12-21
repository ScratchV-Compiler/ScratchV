# SpGEMM 现场调优手册

> 这份文档是给**比赛现场、不能用 AI、也不想读汇编**的人看的。
>
> 对应代码：
> - `bodies/spgemm.py` —— 生成器本体，所有开关在这里；
> - 本文 —— 怎么用、怎么看结果、什么时候该动哪个开关。
>
> 文中提到的 `spgemm_tune` 是仓库自带的调优脚本，和生成器放在一起；
> 它自己生成输入、编译、仿真、对答案、统计代价，全部步骤都在本机完成，
> 不需要联网。需要本机有 clang（RISC-V 目标）、qemu-riscv32 和 gcc；
> 缓存插件缺失时脚本会自动构建一次。没有这套工具链也能生成和提交，
> 只是不能在本机量代价。

---

## 0. 三分钟版

默认参数是综合代价较好的起点；具体数值请在本机自选形状上测。

**只生成提交文件（仓库自带，任何机器可用）：**

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s
```

`spgemm.s` 就是提交文件，不需要任何测量环境。要换参数就加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16
```

**用仓库自带的调优脚本**可以试跑每组形状的代价，用法见第 4 节。
想调优的话，最小流程就是两条命令：

```bash
# 1) 定候选值：工具把这些值的组合逐个测一遍并排名
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --sweep b_build=0,1 --sweep short_row=0,1,2 --sweep a_row_reuse=0,1

# 2) 按输出最后一行的「推荐配置」生成（这里以默认值为例）
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16
```

扫描范围是你定的，工具只负责穷举和测量；结果怎么读、现场怎么选见第 4 节。
要测哪些形状由你自己指定：`--shapes M,K,N,nnzA,nnzB` 逐组列出，
或用 `--shape-range 维度=区间` 加 `--count` 让工具随机抽
（排名也只在所选的点内有效）。

---

## 1. 比赛到底在比什么

代价口径（与评测一致）：

```
cost = 动态指令数 + 15 × (数据未命中 d_miss + 指令未命中 i_miss)
```

单点得分：

```
该点得分 = 4 分 × (全场最优 cost ÷ 你的 cost)      （做对才计分）
```

所以：

1. **每组形状独立计分。** 每组形状各值 4 分，
   在小组形状上慢 2 倍和大组形状上慢 2 倍，损失一样。
2. **基准是“全场最优”，不是参考解。** 你看不到别人的成绩，
   能做的就是把自己的 cost 压到最低；低到全场第一，该点就是满分。
3. **题目只公布规模区间：nnzA + nnzB ∈ [8, 2048]。**
   M、K、N 和两个矩阵各自的非零元个数都写在输入头里，
   逐点形状不公布，所以生成器必须**对任意形状都正确**。
   同一份 `.s` 对所有形状通用，不需要为某组形状单独生成。
4. **规模标量是 `nnzA + nnzB`，不是 M·N。** 本地测量按这个数索引形状。

代价只有三项，调优就是在这三项里做取舍：

| 项 | 由什么决定 | 能不能降 |
|---|---|---|
| 指令数 | A 的每个非零元都要查一次 B 的行、做若干次乘加 | **主要战场** |
| d_miss | 输入必须完整读一遍、输出必须完整写一遍 | 基本是强制的 |
| i_miss | 实际执行到的代码占多少缓存行 | 代码落点会影响，影响很小 |

> 输入张量 = 头部 5 个 int32 + 3·nnzA + 3·nnzB 个元素。
> A、B 的 COO 都是「row、col、val」三段分开存放。

---

## 2. 生成器是怎么工作的：六个 pass

`bodies/spgemm.py` 不是一份写死的汇编，而是一条 **由开关驱动的流水线**：

```
SpgemmConfig（开关）
      │
      ├─ pass 1  B 免重排：COO 行有序 = CSR 行内布局
      ├─ pass 2  行索引：rowptr[K+1]
      ├─ pass 3  A 行基址复用
      ├─ pass 4  B 短行直落（1 项 / 2 项）
      ├─ pass 5  指针递推 + 输出清零展开
      └─ pass 6  代码/数据落点微调
      │
      ▼
   一份 .s
```

输入（题面已经规定死）：

```
头部 5 个 int32： [M, K, N, nnzA, nnzB]
A: rowA[nnzA] int32, colA[nnzA] int32, valA[nnzA] float32
B: rowB[nnzB] int32, colB[nnzB] int32, valB[nnzB] float32
输出 a1: M·N 个 float32，行主序
```

三元组按行号非降序排列。计算口径：`C[i][j] = Σ_k A[i][k] · B[k][j]`。

### pass 1：B 免重排

参考解会先把 B 的 COO 重排成一份 CSR 副本（bcol/bval），因为通用 COO
的行内元素不一定连续。但题面保证 **三元组按行号排好序**，所以同一个 k
的 colB/valB 本来就是连续的一段 —— 和 CSR 的行内布局完全一样。

于是这一步整个省掉：不建副本、不做 scatter，直接用输入里的
`colB` / `valB`。省下的是 `nnzB` 次读、`nnzB` 次写和一遍地址计算。

### pass 2：行索引（`b_build`）

查询“B 的第 k 行从哪到哪”必须是 O(1)，否则每个 A 元素都要扫一遍 B。
生成器在栈上开一张 `rowptr[K+1]`，存的是每一行的**起止字节偏移**：

```
rowptr[k]     第 k 行在 colB/valB 里的起点（字节）
rowptr[k + 1] 第 k 行的终点（字节）
```

两种建法，用 `b_build` 选：

- `b_build=1`（默认）**按行一次扫描**：因为 rowB 已经排好序，
  从 k=0 走到 K-1，边走边记行首；中间没有计数和前缀和两遍。
- `b_build=0` **计数 + 前缀和**：与参考解同思路，作为对照。
  先把 rowptr 清零，数每行个数，再做前缀和。

存字节而不是下标，查询时就少一次「下标 × 4」；代价是建表时
每个 k 多一条 `slli`，而查询有 nnzA 次，K 通常远小于 nnzA。

### pass 3：A 行基址复用（`a_row_reuse`）

A 也按行号排序，所以同一个输出行 i 的若干个 A 元素是连着的。
C 的行基址是 `a1 + i·N·4`，只需要在行号变化时算一次；
关掉（`a_row_reuse=0`）则每个 A 元素都重算一次乘法和加法。

判断行号变化只要一次 `lw rowA[q]` + `beq`，这比每次做
`mul` + `slli` + `add` 便宜。

### pass 4：B 短行直落（`short_row`）

实际稀疏矩阵里 B 每行通常只有很少的非零元，长度 1 和 2 很常见，
所以短行直落值得做。长度 1 和长度 2 的行不需要“计数 + 比较 + 跳转”的循环，
直接展开成直线代码：

```
short_row=0   一律走循环
short_row=1   长度 1 走直线，其余走循环
short_row=2   长度 1 和 2 都走直线（默认）
```

代价是代码变长，`i_miss` 会略微上升，但指令数省得更多，
综合通常更划算；具体要按本机测量判断。

### pass 5：指针递推 + 清零展开

A 的 rowA/colA/valA 三个游标、B 的 colB/valB 两个游标，
每处理一个元素只做 `addi`，不再重算下标。

输出 `C` 在累加前必须全部清零（稀疏乘法的结果里绝大多数位置是 0）。
清零按 `zero_unroll` 个元素一组展开，默认 16：

```
16 次 fsw + 1 次指针前进 + 1 次比较跳转
≈ 1 条/元素
```

清零不展开时约 3 条/元素，而输出元素总数由 M·N 决定，
所以清零是这一题里仅次于主循环的一笔开销。

### pass 6：段落点微调（`text_pad` / `data_align` / `code_pad`）

只改字节落点，不改算法：

- `code_pad`：在入口之前垫字节，改变整段代码在缓存里的落点；
- `text_pad`：在 `.text` 末尾垫字节，平移后面的 `.data/.bss`；
- `data_align`：抬高 `.data/.bss` 的对齐，让输入张量落在缓存行边界。

这三项是最后的微调，收益通常很小，默认值一般就够用（见第 4 节）。

---

## 3. 开关表

全部开关都在 `bodies/spgemm.py` 的 `SpgemmConfig` 里，命令行用 `--set 名字=值` 覆盖。

| 开关 | 默认 | 一句话 | 怎么调 |
|---|---:|---|---|
| `b_build` | 1 | B 行索引怎么建（0=计数+前缀和，1=按行一次扫描） | 默认 1。1 比 0 少一遍扫描 |
| `short_row` | 2 | B 短行直落（0=关，1=长度 1，2=长度 1 和 2） | 默认 2。它会涨一点 `i_miss`，但指令省得更多；1 和 0 差别不大 |
| `zero_unroll` | 16 | 输出清零一次写几个（1/2/4/8/16） | 越大越快，16 最好；再大代码变长收益很小 |
| `a_row_reuse` | 1 | 同一输出行只算一次 C 行基址（0/1） | 默认 1。关掉会多算地址，主要用来对照 |
| `text_pad` | 0 | 在 `.text` 末尾垫多少字节 | **微调**：改变 `.data/.bss` 的落点。扫 0/16/32/48 |
| `data_align` | 0 | `.data/.bss` 的对齐字节数 | **微调**：试 0/64。收益通常很小 |
| `code_pad` | 0 | 在入口之前垫多少字节 | **微调**：改变代码落点，收益通常很小 |

几条经验（换机器或形状集合可能不同，以本机测量为准）：

- **`short_row` 和 `zero_unroll` 是这题最值的两个开关。** B 行很短、
  输出很大，分别省的是每元素的主循环开销和清零开销。
- **短行直落会让 `i_miss` 上升。** 每个 `i_miss` 等于 15 条指令，
  所以“指令省了、cost 没省”是有可能的；看逐点结果，不要只看指令数。
- **三个 pad/align 是最后一档微调**，不要一上来就调；
  而且**任何改动之后都要重新扫**——代码长度一变，它们的最优值就变。
- 不要在 `.text` 里用 `.balign` 对齐代码段：链接时带了 `--no-relax`，
  `.text` 里的 `.balign` 会产生 `R_RISCV_ALIGN` 重定位，**直接链接失败**。
  要挪代码落点就用 `code_pad`（纯字节填充）。

---

## 4. 调优流程

### 4.1 只生成提交文件（不需要任何测量环境）

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s
```

默认参数通常够用，到这一步就够了。
要换参数就在后面加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16
```

产物开头有一段注释，写明本次开了哪些 pass、每个参数是多少。
**提交前核对这段注释**，确认和你选的配置一致。

> 形状和 nnz 都写在输入头里，生成器运行时自己读。
> 所以**同一份 `.s` 对所有形状通用**，输出区大小也由 M·N 决定。

### 4.2 在本机测量

脚本是 `scratchv/backend/kernels/spgemm_tune.py`，随仓库分发。
它在本机完成全部步骤：按题目格式生成输入、算参考结果、编译、qemu 仿真、
对答案、统计代价。需要 clang（RISC-V 目标）、qemu-riscv32 和 gcc；
缓存插件第一次会由 `tuning/plugin/build.sh` 自动构建。

形状由你自己指定，两种给法都行：

```bash
# 逐组列出完整形状 M,K,N,nnzA,nnzB
--shapes 8,8,8,32,32 --shapes 16,16,16,96,96

# 给每个维度的区间，让工具随机抽 5 组
--shape-range M=4:32 --shape-range K=4:32 --shape-range N=4:64 \
--shape-range nnzA=8:512 --shape-range nnzB=8:1024 --count 5
```

随机抽取时，nnzA/nnzB 会自动夹到矩阵容量（M×K、K×N）以内。
取公布区间里有代表性的形状即可。流程如下：

#### 第 1 步：量一遍默认配置

```bash
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96
```

记下每个形状的 cost 和合计。这是起点。

#### 第 2 步：扫主参数（12 组参数）

```bash
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --sweep b_build=0,1 \
    --sweep short_row=0,1,2 \
    --sweep a_row_reuse=0,1 \
    --json /tmp/spgemm_sweep.json
```

输出三块：

1. 每个配置一行 `ok` / `失败 [规模]`；
2. **按「总相对损失 → 最坏一个形状」排序**的排名；
3. **每组形状在本次扫描里的最优配置**。

#### 第 3 步：读表

- `总cost`：所有被测形状 cost 的算术和。只作参考，**不要只看它**——
  评分是按点给分的。
- `总和`（sum_rel）：把每个点的 cost 除以该点本次扫描的最优值，再相加。
  **越小越好**，它最接近“总分最高”。
- `最坏`（worst_rel）：最差的点比该点最优慢多少。
  比如 1.05 表示最坏一个点慢 5%。**越小越稳**。
- 推荐排序：先看 `总和`，并列再看 `最坏`。

按上面的排序规则选排名第一的配置。
不同机器、不同形状集合的排名可能不同，必须按本机测量结果选，
不要照抄任何固定排名。

#### 第 4 步：微调代码/数据落点（可选）

固定第 3 步选出的参数，再扫：

```bash
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --set b_build=1 --set short_row=2 --set zero_unroll=16 \
    --sweep code_pad=0,16,32,48,64,80,96,112 \
    --sweep text_pad=0,16,32 --sweep data_align=0,64
```

这一步收益通常很小，而且**会变**：
换输入生成方式、工具链或形状集合都要重扫。
时间不够就跳过，默认值也很稳。

#### 第 5 步：用选中的参数生成

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16
# 如果第 4 步扫出了 pad/align，把对应的 --set 也加上
```

#### 第 6 步：备好候选

再生成两三组候选文件放着，按评测反馈选：

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm_default.s
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm_noshort.s \
    --set short_row=0
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm_oldbuild.s \
    --set b_build=0
```

- `spgemm_default.s`：默认，综合通常最好；
- `spgemm_noshort.s`：代码更短，`i_miss` 可能少一点，但主循环更慢；
- `spgemm_oldbuild.s`：行索引用计数+前缀和，通常略慢。

### 4.3 现场怎么选

1. **交文件。** 如果评测结果给逐点分数，就按弱的形状换候选：
   - 看不出哪个形状弱 → 交 `spgemm_default.s`（默认，综合最好）；
   - 只有很大的 nnz 偏弱 → 试 `spgemm_noshort.s`（代码更短）；
   - 交上去报编译或运行异常（理论上不会）→ 换回默认重新生成。
   只给总分、看不出哪一维弱，就交默认，不要盲试。
2. **现场要临时生成**，用仓库自带的命令：
   ```bash
   python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s --set ...
   ```
   不需要测量环境。

> 现场如果没有本机工具链，就按候选文件和评测反馈来选；
> 能带上本机环境时，优先用 4.2 节量出来的结果。

---

## 5. 怎么读测量结果

```
  点       instr      d_miss  i_miss  cost
  <点>     <instr>    <d_miss> <i_miss> <cost>
```

- **instr**：执行了多少条指令。主循环里每个 A 的非零元要做：
  读 rowA/colA/valA、查 rowptr、定位 B 行、做该行的乘加、推进指针。
  B 行越长，摊到每个元素的循环开销越小。
- **d_miss**：数据缓存未命中。输入必须完整读一遍（rowA/colA/valA/
  rowB/colB/valB 六段），输出必须写一遍；此外就是 C 行的反复读写。
  C 行的大小由 N 决定，通常能在 L1 里放下。
- **i_miss**：指令缓存未命中。短行直落会把代码拉长，可能多一两个
  缓存行；每个 `i_miss` 值 15 条指令，选配置时要算进去。
- **cost**：上面三项按公式合起来，**这才是计分的数**。

一个常见的误判：指令数降了，cost 却没降——那多半是 i_miss 涨了。
这一题的代码不大，`i_miss` 通常只有个位数到十几个，但每个都值 15 条指令，
在小形状上占比不低。看逐点结果，别只看合计。

### 5.1 看每一段代码花了多少（可选）

参数和形状定下来后，想知道剩下的指令和未命中落在哪一段，加 `--profile`：

```bash
python3 -m scratchv.backend.kernels.spgemm_tune --measure --profile \
    --shapes 8,8,8,32,32 --top 8
```

它按生成的循环标签把程序拆开，报每段的指令数、d_miss、i_miss 和折算后的
cost。上面这个形状的实测结果（节选）：

```
  按代码段：
    代码段             指令数   占比    d_miss  i_miss      cost   占比
    B 行乘累加           1497  60.5%        4       3      1602  54.8%
    A 元素循环            538  21.7%        5       1       628  21.5%
    B 行索引             308  12.4%        4       1       383  13.1%
    输出清零               81   3.3%        4       2       171   5.8%
  按指令类型（内核代码，静态 / 动态）：
    类型      静态条数   占比      动态次数    占比
    读           23    16.9%         573    23.3%
    写           23    16.9%         196     8.0%
    浮点           5     3.7%         124     5.1%
    整数          60    44.1%        1121    45.7%
    分支          25    18.4%         440    17.9%
    合计         136   100.0%        2454   100.0%
  最内层循环（控制 = 整数 + 分支，按静态循环体算，是上限）：
    循环                      循环体   进入次数   分支/轮  整数/轮  控制占比   动态指令
    .Lb_s                        11    111       1       5    54.5%      1221
    .Lkskip_s                     7     40       3       3    85.7%       260
    .Lzmain_s                    19      5       2       1    15.8%        77
```

「B 行乘累加」是真正做乘加的内层循环，通常占大头；「B 行索引」只在开头
建一次，但每个元素都要查表，在 `b_build=0` 的计数+前缀和版本里会更重。
未命中记在第一个碰到该 64B 缓存行的指令上。

`--profile` 给出的「最内层循环」里，`.Lb_s` 是每轮乘加的主体，11 条里有
5 条整数（地址递推、计数器）和 1 条分支，控制占比 54.5%；`.Lkskip_s`
是跳过零元素的短循环，边界判断多，控制占比高是正常的。这些比例按静态
循环体算，是上限；真正执行时某些分支可能跳过。

`--profile` 要跑两次（单步一次数指令，插件一次统计未命中），比正常测量
慢，只挑一两个代表形状开。自检、「最热/最费指令」列表和缓存模型的说明，
见 `tuning/README.md` 的「逐段剖析」一节。

想直接看汇编里哪一行热，用 `--annotate`（自动开启 `--profile`，一次只能
给一个形状）：

```bash
python3 -m scratchv.backend.kernels.spgemm_tune --shapes 8,8,8,32,32 \
    --annotate ~/spgemm_profiled.s
```

`--annotate` 一次只接受一个形状。如果重复写 `--shapes`、或用分号隔开多组
形状，剖析报告仍会逐个打印，但不会写出标注文件，命令会报错退出。要标
多个形状，就分几次跑，每次换一个输出文件名。

标注文件每条指令行尾有执行次数、未命中（如果有）和类型标签，例如
`fmadd.s ft2, ft1, ft3, ft2  # x111 [浮点]`；文件头除了各代码段，还会
列出按指令类型的统计和最内层循环表。

---

## 6. 看懂生成的汇编（够用就行）

你不需要会写汇编，只要认识下面这些：

| 指令 | 意思 |
|---|---|
| `lw t, 0(p)` | 从地址 p 读一个 int32 到整数寄存器 t |
| `sw t, 0(p)` | 把整数寄存器 t 写到地址 p |
| `flw f, 0(p)` | 从地址 p 读一个 float 到寄存器 f |
| `fsw f, 0(p)` | 把寄存器 f 写到地址 p |
| `fmadd.s f, x, w, c` | f = c + x × w（单精度融合乘加） |
| `fmv.w.x f, zero` | f = 0.0 |
| `addi a, b, 4` | a = b + 4（整数） |
| `add a, b, c` | a = b + c |
| `sub a, b, c` | a = b − c |
| `mul a, b, c` | a = b × c |
| `slli a, b, 2` | a = b << 2（乘 4，把下标换成字节偏移） |
| `srli a, b, 2` | a = b >> 2（除 4，把字节数换成元素个数） |
| `andi a, b, -16` | 向下对齐到 16 字节 |
| `bge / blt / bne / beq / bnez` | 比较后跳转 |
| `j 标签` | 无条件跳转 |
| `li a, 8` | a = 8 |
| `mv a, b` | a = b |
| `ret` | 返回 |

寄存器约定（生成器自己定的）：

- **调用约定**：`a0` = 输入地址，`a1` = 输出地址，
  `a2` = 规模标量（本内核不用）；
- **形状**：`s0=M`、`s1=K`、`s2=N`、`s3=nnzA`（倒计数）、`s4=nnzB`；
- **COO 指针**：`a0` = rowA 游标，`s5` = colA 游标，`s6` = valA 游标，
  `s7` = 当前输出行号（建完 rowptr 后复用，之前是 rowB 基址），
  `s8` = colB 基址，`s9` = valB 基址；
- **rowptr**：`s10` = 栈上的 rowptr 基址，`s11` = 它占的字节数（收尾时还原 sp）；
- **临时**：`a3` = 当前 C 行基址，`t0` = 行号/临时，`t1` = k，
  `t2..t6` = 地址与计数；
- **浮点**：`f0` = 0.0，`f1` = A 的值，`f2` = C 的累加值，
  `f3/f4` = B 的值。

一段真实的主循环（默认配置，取最常走的“B 行长度 1”路径）：

```asm
.La_s:
    lw   t0, 0(a0)               # i = rowA[q]
    beq  t0, s7, .Lrowok_s       # 还是同一输出行？
    mv   s7, t0
    mul  a3, t0, s2              # 换行：a3 = a1 + i·N·4
    slli a3, a3, 2
    add  a3, a3, a1
.Lrowok_s:
    lw   t1, 0(s5)               # k = colA[q]
    flw  f1, 0(s6)               # a = valA[q]
    slli t1, t1, 2
    add  t1, s10, t1             # &rowptr[k]
    lw   t2, 0(t1)               # 行首（字节）
    lw   t3, 4(t1)               # 行尾（字节）
    sub  t6, t3, t2              # 行内字节数
    beqz t6, .Lnexta_s           # 空行：跳过
    add  t4, s8, t2              # colB 游标
    add  t5, s9, t2              # valB 游标
    li   t2, 8
    blt  t6, t2, .Lone_s         # 行内 1 个元素：走直线
    beq  t6, t2, .Ltwo_s         # 行内 2 个元素：走直线
    ...                          # 其余走一般循环

.Lone_s:
    lw   t2, 0(t4)               # j = colB[..]
    flw  f3, 0(t5)               # b = valB[..]
    slli t2, t2, 2
    add  t2, a3, t2              # &C[i][j]
    flw  f2, 0(t2)
    fmadd.s f2, f1, f3, f2       # C[i][j] += a·b
    fsw  f2, 0(t2)
    j    .Lnexta_s

.Lnexta_s:
    addi a0, a0, 4               # 三个 A 游标一起前进
    addi s5, s5, 4
    addi s6, s6, 4
    addi s3, s3, -1
    bnez s3, .La_s
```

`rowptr` 在栈上，入口处这样开：

```asm
    addi t0, s1, 1               # K + 1
    slli t0, t0, 2
    addi t2, t0, 15
    andi t2, t2, -16             # 对齐到 16 字节
    sub  sp, sp, t2
    mv   s10, sp                 # rowptr 基址
    mv   s11, t2                 # 收尾时 add sp, sp, s11
```

**红线：产物开头的 `.option norvc` 不能删。**
评测会把压缩指令（2 字节的 `c.*`）判成指令集违规，整题 0 分。
生成器已经写死，不用你管；但如果你手改了 `.s`，别把它去掉。

---

## 7. 出问题了怎么办

| 现象 | 原因 | 处理 |
|---|---|---|
| `编译失败：R_RISCV_ALIGN ... --no-relax` | 在 `.text` 里用了 `.balign` | 不要手改 `.text` 对齐；用 `code_pad` 挪落点 |
| 某个形状“结果不对” | 参数组合把某条路径写错，或手改了文件 | 先用 `--measure --shapes` 只测几个点缩小范围；用默认参数重新生成 |
| 越界写到输出区之外 | 参数组合或手改把地址算错 | 生成器只写 C 行内的 colB 列；换回默认参数重新生成 |
| 全部“运行失败（退出码 -11）” | 段错误，通常是手改或参数非法 | 换回默认参数重新生成；`--set` 只填文档里列出的名字 |
| 指令数降了但 cost 没降 | `i_miss` 涨了（短行直落会拉长代码） | 正常；看 `i_miss` 列，必要时试 `short_row=1` 或 `0` |
| 生成时报“栈/工作区”问题 | K 特别大，`rowptr[K+1]` 占 4(K+1) 字节 | 本题形状的 K 不大；若手改过形状，按输入头核对工作区 |

---

## 8. 已经到地板、别再花时间的地方

1. **乘加次数是固定的。** 总数是 `Σ_{A 的每个非零元} |B 的对应行|`，
   一次都少不了。
2. **每个乘加至少 5 条。** 读列下标、读 B 值、读 C、`fmadd.s`、写 C。
   地址计算另算；这就是 5 条的地板。
3. **输出必须清零。** 稀疏乘法的结果绝大多数位置是 0，
   而比赛要求输出稠密矩阵。`zero_unroll=16` 能把每条清零压到接近 1 条指令。
4. **B 必须完整读一遍。** 建 rowptr 至少要读一次 rowB；
   `b_build=1` 已经是单遍。想再省只能不建索引，那会把每次查询
   变成 O(nnzB) 的扫描，更慢。
5. **指令调度没有收益。** 评分只数指令数和未命中次数，不数周期；
   把两条指令换个顺序不改变任何一项。
6. **还能做但没做的：** 把 B 打包成 `(col, val)` 交错的副本。
   它能让每个乘加少一次指针前进，但要先花约 `nnzB` 次读写做拷贝；
   估算收益很小，所以没有默认开启。
7. **浮点结果不需要额外处理。** 我们和参考解按同样的 A 顺序、
   同样的 B 行内顺序累加；只是参考解“先乘后加”（两次舍入），
   我们用 `fmadd.s`（一次舍入）。差别远小于 `rtol/atol = 1e-4`。

---

## 9. 命令速查

生成用仓库自带的入口，不需要任何外部环境。
`spgemm_tune` 也在仓库里，测量/扫参需要本机有 clang、qemu-riscv32 和 gcc。

```bash
# 生成默认配置
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s

# 指定参数生成
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16

# 测一组参数（--shapes 逐组列出，或 --shape-range 随机抽）
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --set short_row=2 --set zero_unroll=16

# 给每个维度区间，随机抽 5 组形状
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --shape-range M=4:32 --shape-range K=4:32 --shape-range N=4:64 \
    --shape-range nnzA=8:512 --shape-range nnzB=8:1024 --count 5

# 只测某几组形状（调试更快）
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --shapes 8,8,8,32,32

# 扫主参数
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --sweep b_build=0,1 --sweep short_row=0,1,2 --sweep a_row_reuse=0,1

# 扫清零展开
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --sweep zero_unroll=1,2,4,8,16

# 扫代码/数据落点
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --set short_row=2 --set zero_unroll=16 \
    --sweep code_pad=0,16,32,48,64,80,96,112

# 把扫描结果存下来，事后对比
python3 -m scratchv.backend.kernels.spgemm_tune \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96 \
    --sweep short_row=0,2 --sweep zero_unroll=4,16 --json /tmp/sweep.json

# 看每段代码花了多少（只挑一个代表形状，比正常测量慢）
python3 -m scratchv.backend.kernels.spgemm_tune --measure --profile \
    --shapes 8,8,8,32,32 --top 8

# 把执行次数和未命中标回 .s
python3 -m scratchv.backend.kernels.spgemm_tune --shapes 8,8,8,32,32 \
    --annotate ~/spgemm_profiled.s
```

参数含义再抄一遍：

| 参数 | 默认 | 范围 |
|---|---:|---|
| `b_build` | 1 | 0/1 |
| `short_row` | 2 | 0/1/2 |
| `zero_unroll` | 16 | 1/2/4/8/16 |
| `a_row_reuse` | 1 | 0/1 |
| `text_pad` | 0 | 非负、4 的倍数 |
| `data_align` | 0 | 0 或 2 的幂（如 64） |
| `code_pad` | 0 | 非负、4 的倍数 |

---

