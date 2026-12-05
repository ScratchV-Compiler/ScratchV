# SpGEMM 现场调优手册

> 这份文档是给**比赛现场、不能用 AI、也不想读汇编**的人看的。
>
> 对应代码：
> - `bodies/spgemm.py` —— 生成器本体，所有开关在这里；
> - 本文 —— 怎么用、怎么看结果、什么时候该动哪个开关。
>
> 文中提到的 `spgemm_tune` 是一个本机测量脚本，**不随仓库分发**。
> 没有它也能生成和提交，只是不能在本机量代价。

---

## 0. 三分钟版

默认参数是本机实测最优（10 组形状合计 cost **431,436**，
是 `-O0` 参考解的 **3.6 倍**快）。

**只生成提交文件（仓库自带，任何机器可用）：**

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s
```

`spgemm.s` 就是提交文件，不需要任何测量环境。要换参数就加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16
```

**如果你手上有本机测量脚本**，它可以试跑每组形状的代价，用法见第 4 节；
没有它也不影响生成和提交。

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

1. **每组形状独立计分。** 10 组形状各值 4 分，
   在小组形状上慢 2 倍和大组形状上慢 2 倍，损失一样。
2. **基准是“全场最优”，不是参考解。** 你看不到别人的成绩，
   能做的就是把自己的 cost 压到最低；低到全场第一，该点就是满分。
3. **题目只公布规模区间：nnzA + nnzB ∈ [8, 2048]。**
   M、K、N 和两个矩阵各自的非零元个数都写在输入头里，
   逐点形状不公布，所以生成器必须**对任意形状都正确**。
   同一份 `.s` 对所有形状通用，不需要为某组形状单独生成。
4. **规模标量是 `nnzA + nnzB`，不是 M·N。** 本地测量按这个数索引形状。

代价只有三项，调优就是在这三项里做取舍：

| 项 | 典型值（n=2048） | 由什么决定 | 能不能降 |
|---|---:|---|---|
| 指令数 | 59,538 | A 的每个非零元都要查一次 B 的行、做若干次乘加 | **主要战场** |
| d_miss | 511 | 输入必须完整读一遍、输出必须完整写一遍 | 基本是强制的 |
| i_miss | 11 | 实际执行到的代码占多少缓存行 | 代码落点会影响，影响很小 |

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

实际数据里 B 每行只有很少的非零元。本机 10 组样本合计 9,257 个
A 的非零元，它们对应的 B 行长度分布是：

| B 行长 | A 元素占比 |
|---:|---:|
| 1 | 41% |
| 2 | 43% |
| ≥3 | 16% |

长度 1 和长度 2 的行不需要“计数 + 比较 + 跳转”的循环，
直接展开成直线代码：

```
short_row=0   一律走循环
short_row=1   长度 1 走直线，其余走循环
short_row=2   长度 1 和 2 都走直线（默认）
```

代价是代码变长，`i_miss` 从 9 涨到 11（多 2 个缓存行，
每个数据点多 30 分），但指令数省得更多，综合更划算。

### pass 5：指针递推 + 清零展开

A 的 rowA/colA/valA 三个游标、B 的 colB/valB 两个游标，
每处理一个元素只做 `addi`，不再重算下标。

输出 `C` 在累加前必须全部清零（稀疏乘法的结果里绝大多数位置是 0）。
清零按 `zero_unroll` 个元素一组展开，默认 16：

```
16 次 fsw + 1 次指针前进 + 1 次比较跳转
≈ 1.2 条/元素
```

清零不展开时约 3 条/元素，本机 10 组形状合计 19,718 个输出元素，
就是约 6 万条指令，
是这一题里仅次于主循环的一笔开销。

### pass 6：段落点微调（`text_pad` / `data_align` / `code_pad`）

只改字节落点，不改算法：

- `code_pad`：在入口之前垫字节，改变整段代码在缓存里的落点；
- `text_pad`：在 `.text` 末尾垫字节，平移后面的 `.data/.bss`；
- `data_align`：抬高 `.data/.bss` 的对齐，让输入张量落在缓存行边界。

这三项是最后 0~1% 的微调，本机扫下来默认值就很好（见第 4 节）。

---

## 3. 开关表

全部开关都在 `bodies/spgemm.py` 的 `SpgemmConfig` 里，命令行用 `--set 名字=值` 覆盖。

| 开关 | 默认 | 一句话 | 怎么调 |
|---|---:|---|---|
| `b_build` | 1 | B 行索引怎么建（0=计数+前缀和，1=按行一次扫描） | 默认 1。1 比 0 少一遍扫描，实测省约 1% |
| `short_row` | 2 | B 短行直落（0=关，1=长度 1，2=长度 1 和 2） | 默认 2。它会涨 2 个 `i_miss`，但指令省得更多；`short_row=1` 和 `0` 在本机几乎打平 |
| `zero_unroll` | 16 | 输出清零一次写几个（1/2/4/8/16） | 越大越快，16 最好；再大代码变长收益很小 |
| `a_row_reuse` | 1 | 同一输出行只算一次 C 行基址（0/1） | 默认 1。关掉约慢 3%，主要用来对照 |
| `text_pad` | 0 | 在 `.text` 末尾垫多少字节 | **微调**：改变 `.data/.bss` 的落点。扫 0/16/32/48 |
| `data_align` | 0 | `.data/.bss` 的对齐字节数 | **微调**：试 0/64。收益通常很小 |
| `code_pad` | 0 | 在入口之前垫多少字节 | **微调**：本机扫 0/16/…/112，48 只省 0.01%，不值得依赖 |

几条经验（都是本机实测，换机器可能略有不同）：

- **`short_row` 和 `zero_unroll` 是这题最值的两个开关。** B 行很短、
  输出很大，分别省的是每元素的主循环开销和清零开销。
- **短行直落会让 `i_miss` 上升。** 每个 `i_miss` 等于 15 条指令，
  所以“指令省了、cost 没省”是有可能的；看逐点结果，不要只看指令数。
- **三个 pad/align 是最后 0~1% 的微调**，不要一上来就调；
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

默认参数已经是本机实测最优，通常到这一步就够了。
要换参数就在后面加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16
```

产物开头有一段注释，写明本次开了哪些 pass、每个参数是多少。
**提交前核对这段注释**，确认和你选的配置一致。

> 形状和 nnz 都写在输入头里，生成器运行时自己读。
> 所以**同一份 `.s` 对所有形状通用**，输出区大小也由 M·N 决定。

### 4.2 在本机比较参数（需要自备测量脚本）

仓库不包含测量脚本。如果你手上有它（作者本机保留的那份），
它可以对每组形状跑出指令数、未命中次数和 cost。流程如下：

#### 第 1 步：量一遍默认配置

```bash
python3 -m scratchv.backend.kernels.spgemm_tune --measure
```

记下 10 组形状的 cost 和合计（默认是 431,436）。这是起点。

#### 第 2 步：扫主参数（12 组参数，每组 10 个形状）

```bash
python3 -m scratchv.backend.kernels.spgemm_tune \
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

- `总cost`：10 组形状 cost 的算术和。只作参考，**不要只看它**——
  评分是按点给分的。
- `总和`（sum_rel）：把每个点的 cost 除以该点本次扫描的最优值，再相加。
  **越小越好**，它最接近“总分最高”。
- `最坏`（worst_rel）：最差的点比该点最优慢多少。
  比如 1.05 表示最坏一个点慢 5%。**越小越稳**。
- 推荐排序：先看 `总和`，并列再看 `最坏`。

选排名第一的配置。本机 12 组参数的结果（`zero_unroll=16`）：

| 排名 | 配置 | 合计 cost | 总和 | 最坏 |
|---:|---|---:|---:|---:|
| 1 | `b_build=1, short_row=2, a_row_reuse=1` | 431,436 | 10.053 | 1.053 |
| 2 | `b_build=0, short_row=2, a_row_reuse=1` | 435,790 | 10.217 | 1.120 |
| 3 | `b_build=1, short_row=2, a_row_reuse=0` | 445,105 | 10.302 | 1.048 |
| 4 | `b_build=0, short_row=2, a_row_reuse=0` | 449,339 | 10.434 | 1.068 |
| 5 | `b_build=1, short_row=1, a_row_reuse=1` | 461,633 | 10.650 | 1.091 |
| 6 | `b_build=1, short_row=0, a_row_reuse=1` | 461,994 | 10.679 | 1.104 |
| 7 | `b_build=0, short_row=1, a_row_reuse=1` | 465,987 | 10.814 | 1.100 |
| 8 | `b_build=0, short_row=0, a_row_reuse=1` | 466,423 | 10.844 | 1.126 |
| 9 | `b_build=1, short_row=1, a_row_reuse=0` | 475,302 | 10.899 | 1.125 |
| 10 | `b_build=1, short_row=0, a_row_reuse=0` | 475,738 | 10.929 | 1.153 |
| 11 | `b_build=0, short_row=1, a_row_reuse=0` | 479,536 | 11.032 | 1.134 |
| 12 | `b_build=0, short_row=0, a_row_reuse=0` | 480,137 | 11.066 | 1.159 |

`zero_unroll` 单独扫（其余默认）：

| `zero_unroll` | 合计 cost | 总和 | 最坏 |
|---:|---:|---:|---:|
| 1 | 486,496 | 11.150 | 1.265 |
| 2 | 457,134 | 10.510 | 1.114 |
| 4 | 442,395 | 10.210 | 1.044 |
| 8 | 434,952 | 10.079 | 1.019 |
| 16 | **431,436** | **10.028** | **1.028** |

#### 第 4 步：微调代码/数据落点（可选）

固定第 3 步选出的参数，再扫：

```bash
python3 -m scratchv.backend.kernels.spgemm_tune \
    --set b_build=1 --set short_row=2 --set zero_unroll=16 \
    --sweep code_pad=0,16,32,48,64,80,96,112 \
    --sweep text_pad=0,16,32 --sweep data_align=0,64
```

这一步收益通常只有 0~1%，而且**会变**：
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

- `spgemm_default.s`：默认，10 组形状综合最好（合计 431,436）；
- `spgemm_noshort.s`：代码更短，`i_miss` 少 2，但主循环慢（合计 461,994）；
- `spgemm_oldbuild.s`：行索引用计数+前缀和，慢约 1%（合计 435,790）。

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

> 仓库不带测量脚本；现场按候选文件和评测反馈来选，不要依赖测量。

---

## 5. 怎么读测量结果

```
  n      instr      d_miss  i_miss  cost
  2048   59538      511     11      67368
```

- **instr**：执行了多少条指令。主循环里每个 A 的非零元要做：
  读 rowA/colA/valA、查 rowptr、定位 B 行、做该行的乘加、推进指针。
  B 行长度为 1 时约 27 条；长度为 2 时约 35 条（默认配置、同一输出行内）。
- **d_miss**：数据缓存未命中。输入必须完整读一遍（rowA/colA/valA/
  rowB/colB/valB 六段），输出必须写一遍；此外就是 C 行的反复读写。
  C 行只有 N·4 字节（本机样本 ≤ 128B），通常在 L1 里。
- **i_miss**：指令缓存未命中。默认配置 11（短行直落把代码拉长了），
  `short_row=0` 时是 9。每个 `i_miss` 值 15 条指令，选配置时要算进去。
- **cost**：上面三项按公式合起来，**这才是计分的数**。

一个常见的误判：指令数降了，cost 却没降——那多半是 i_miss 涨了。
这一题的代码不大，`i_miss` 只有 9~11，但两个缓存行就是 30 分，
在小形状上占比不低。看逐点结果，别只看合计。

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
| 某个形状“结果不对” | 参数组合把某条路径写错，或手改了文件 | 先 `--measure --sizes 8,501,2048` 缩小范围；用默认参数重新生成 |
| 越界写到输出区之外 | 参数组合或手改把地址算错 | 生成器只写 C 行内的 colB 列；换回默认参数重新生成 |
| 全部“运行失败（退出码 -11）” | 段错误，通常是手改或参数非法 | 换回默认参数重新生成；`--set` 只填文档里列出的名字 |
| 指令数降了但 cost 没降 | `i_miss` 涨了（短行直落会拉长代码） | 正常；看 `i_miss` 列，必要时试 `short_row=1` 或 `0` |
| 生成时报“栈/工作区”问题 | K 特别大，`rowptr[K+1]` 占 4(K+1) 字节 | 本题形状的 K 不大；若手改过形状，按输入头核对工作区 |

---

## 8. 已经到地板、别再花时间的地方

1. **乘加次数是固定的。** 总数是 `Σ_{A 的每个非零元} |B 的对应行|`，
   本机 10 组合计 16,189 次；一次都少不了。
2. **每个乘加至少 5 条。** 读列下标、读 B 值、读 C、`fmadd.s`、写 C。
   地址计算另算；这就是 5 条的地板。
3. **输出必须清零。** 稀疏乘法的结果绝大多数位置是 0，
   而比赛要求输出稠密矩阵。`zero_unroll=16` 已把它压到约 1.2 条/元素。
4. **B 必须完整读一遍。** 建 rowptr 至少要读一次 rowB；
   `b_build=1` 已经是单遍。想再省只能不建索引，那会把每次查询
   变成 O(nnzB) 的扫描，更慢。
5. **指令调度没有收益。** 评分只数指令数和未命中次数，不数周期；
   把两条指令换个顺序不改变任何一项。
6. **还能做但没做的：** 把 B 打包成 `(col, val)` 交错的副本。
   它能让每个乘加少一次指针前进，但要先花约 `nnzB` 次读写做拷贝；
   本机估算下来基本打平，所以没有默认开启。
7. **浮点结果不需要额外处理。** 我们和参考解按同样的 A 顺序、
   同样的 B 行内顺序累加；只是参考解“先乘后加”（两次舍入），
   我们用 `fmadd.s`（一次舍入）。差别远小于 `rtol/atol = 1e-4`。

---

## 9. 命令速查

生成用仓库自带的入口，不需要任何外部环境。
`spgemm_tune` 是作者本机的测量脚本（不随仓库分发），只有你手上有它时才能用。

```bash
# 生成默认配置（仓库自带）
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s

# 指定参数生成
python3 -m scratchv.backend.kernels --problem spgemm -o spgemm.s \
    --set b_build=1 --set short_row=2 --set zero_unroll=16

# 以下测量/扫参命令需要作者本机的 spgemm_tune（不随仓库分发）
# 测一组参数
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --set short_row=2 --set zero_unroll=16

# 只测某几组形状（调试更快；这里的数是 nnzA+nnzB）
python3 -m scratchv.backend.kernels.spgemm_tune --measure --sizes 8,501,2048

# 扫主参数
python3 -m scratchv.backend.kernels.spgemm_tune \
    --sweep b_build=0,1 --sweep short_row=0,1,2 --sweep a_row_reuse=0,1

# 扫清零展开
python3 -m scratchv.backend.kernels.spgemm_tune \
    --sweep zero_unroll=1,2,4,8,16

# 扫代码/数据落点
python3 -m scratchv.backend.kernels.spgemm_tune \
    --set short_row=2 --set zero_unroll=16 \
    --sweep code_pad=0,16,32,48,64,80,96,112

# 把扫描结果存下来，事后对比
python3 -m scratchv.backend.kernels.spgemm_tune \
    --sweep short_row=0,2 --sweep zero_unroll=4,16 --json /tmp/sweep.json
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

## 附：本机默认配置的实测结果

`b_build=1, short_row=2, zero_unroll=16, a_row_reuse=1`，
`text_pad=0, data_align=0, code_pad=0`。
本机采样形状：10 组覆盖公布区间的 `(M,K,N,nnzA,nnzB)`，
`n = nnzA + nnzB`。输入随机种子不影响指令数。

| n | 形状 (M,K,N,nnzA,nnzB) | instr | d_miss | i_miss | cost | -O0 参考 cost | 倍数 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 8 | (6,2,1,6,2) | 305 | 6 | 11 | 560 | 1,467 | 2.6× |
| 501 | (64,64,16,383,118) | 17,084 | 166 | 11 | 19,739 | 72,767 | 3.7× |
| 725 | (96,128,32,477,248) | 24,532 | 340 | 11 | 29,797 | 132,347 | 4.4× |
| 1153 | (224,128,16,894,259) | 42,424 | 454 | 11 | 49,399 | 191,916 | 3.9× |
| 1155 | (96,96,16,965,190) | 40,262 | 323 | 11 | 45,272 | 155,279 | 3.4× |
| 1212 | (192,128,16,957,255) | 43,905 | 433 | 11 | 50,565 | 189,477 | 3.7× |
| 1413 | (96,128,8,1252,161) | 40,104 | 325 | 11 | 45,144 | 145,611 | 3.2× |
| 1448 | (176,112,16,1212,236) | 54,645 | 460 | 11 | 61,710 | 216,256 | 3.5× |
| 1641 | (128,192,16,1264,377) | 54,832 | 459 | 11 | 61,882 | 216,034 | 3.5× |
| 2048 | (112,160,16,1847,201) | 59,538 | 511 | 11 | 67,368 | 223,600 | 3.3× |
| 合计 | | | | | **431,436** | 1,544,754 | **3.6×** |

> 这些数是本机 qemu 测的。换机器、换工具链后绝对值可能有小幅变化，
> 但**同一台机器上的相对比较**是可靠的——现场扫参就是看相对值。
>
> 生成器对形状是尺寸无关的：除附录这 10 组外，还试过
> `M=1`、`N=1`、`K=1`、`sparsity=0`（稠密）等区间内外的形状，
> 结果都与参考实现一致。比赛按公布区间出题，不需要担心边角形状。
