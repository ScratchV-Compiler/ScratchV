# FWHT 现场调优手册

> 这份文档是给**比赛现场、不能用 AI、也不想读汇编**的人看的。
>
> 对应代码：
> - `bodies/fwht.py` —— 生成器本体，所有开关在这里；
> - 本文 —— 怎么用、怎么看结果、什么时候该动哪个开关。
>
> 文中提到的 `fwht_tune` 是仓库自带的调优脚本，和生成器放在一起；
> 它自己生成输入、编译、仿真、对答案、统计代价，全部步骤都在本机完成，
> 不需要联网。需要本机有 clang（RISC-V 目标）、qemu-riscv32 和 gcc；
> 缓存插件缺失时脚本会自动构建一次。逐段剖析（`--profile`）另外需要
> `llvm-objdump`。没有这套工具链也能生成和提交，只是不能在本机量代价。

---

## 0. 三分钟版

默认参数是综合调过的起点，直接生成就能交；具体数值请在自己机器上按自选尺寸量。

**只生成提交文件（仓库自带，任何机器可用）：**

```bash
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s
```

`fwht.s` 就是提交文件，不需要任何测量环境。要换参数就加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s \
    --set radix=16 --set unroll=8
```

**用仓库自带的调优脚本**可以试跑每个尺寸的代价，用法见第 4 节。
想调优的话，最小流程就是两条命令：

```bash
# 1) 定候选值：工具把这些值的组合逐个测一遍并排名
python3 -m scratchv.backend.kernels.fwht_tune \
    --sizes 64,256,1024 \
    --sweep radix=4,8,16 --sweep unroll=4,8,16 --sweep block_unroll=1,2

# 2) 按输出最后一行的「推荐配置」生成（这里以默认值为例）
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s \
    --set radix=16 --set unroll=8
```

扫描范围是你定的，工具只负责穷举和测量；结果怎么读、现场怎么选见第 4 节。
要测哪些尺寸由你自己指定：`--sizes 64,256,1024` 是逐点列出，
`--size-range 64:2048 --count 5` 是给区间让工具随机抽 5 个 2 的幂。
排名只在所选的点内有效。

---

## 1. 比赛到底在比什么

代价口径（与评测一致）：

```
cost = 动态指令数 + 15 × (数据未命中 d_miss + 指令未命中 i_miss)
```

单点得分：

```
该点得分 = 3 分 × (全场最优 cost ÷ 你的 cost)      （做对才计分）
```

所以：

1. **每个尺寸独立计分。** 在不同尺寸上慢同样的倍数，损失一样。
2. **基准是“全场最优”，不是参考解。** 你看不到别人的成绩，
   能做的就是把自己的 cost 压到最低；低到全场第一，该点就是满分。
3. **N 是 2 的幂，范围见题面。** 生成器写成尺寸无关的，
   任何 N 都能跑；调优时用自己选的一组尺寸即可，不需要知道评测用哪些点。

代价只有三项，调优就是在这三项里做取舍：

| 项 | 由什么决定 | 能不能降 |
|---|---|---|
| 指令数 | 算法和循环结构 | **主要战场** |
| d_miss | 输入输出各完整读写一遍，随 N 增大 | 基本是强制的，降不了 |
| i_miss | 实际执行到的代码占多少缓存行 | 展开因子、代码落点会影响 |


---

## 2. 生成器是怎么工作的：四个 pass

`bodies/fwht.py` 不是一份写死的汇编，而是一条 **由开关驱动的流水线**：

```
FwhtConfig（开关）
      │
      ├─ pass 1  第一级与“拷贝”合并
      ├─ pass 2  前几级在寄存器里一次算完
      ├─ pass 3  指针递推（不再每次重算下标）
      └─ pass 4  循环展开
      │
      ▼
   一份 .s
```

### pass 1：第一级和拷贝合并

朴素写法是“先把 x 整段拷到 out，再在 out 上做变换”。
但第一级 `span=1` 的输入正好是相邻两个元素：

```
u = x[2i]，v = x[2i+1]
out[2i]   = u + v
out[2i+1] = u - v
```

直接从 `a0` 读、往 `a1` 写即可，整段拷贝（N 次读 + N 次写）就没了。

### pass 2：前几级在寄存器里一次算完

`radix=16` 的意思是：**每 16 个元素一组**，读进 32 个浮点寄存器
（两组各 16 个，轮流当输入/输出），在寄存器里把前 4 级蝶形全部做完，
再写回 16 个元素。

一个 16 元素块的指令数：

```
16 次 flw + 16 次 fsw + 4 级 × 8 个蝶形 × 2 条 = 96 条
```

如果这 4 级不在寄存器里做，而是走 4 遍内存，大约要 256 条。
这就是大 N 上省指令最多的一刀。

### pass 3：指针递推

原来的 O0 基线每个蝶形都要：

```
算 i+j → 左移 2 位 → 加基址 → 再算 i+j+span → 左移 → 加基址
```

现在每个蝶形只要：

```
flw u, 0(p)      # 读
flw v, 0(q)
fadd.s w, u, v   # 算
fsub.s v, u, v
fsw w, 0(p)      # 写
fsw v, 0(q)
```

`p`、`q` 每轮各加 4；到一组结束时再加一个 `span×4`。
**每个蝶形 6 条指令，这是地板**（2 读 + 2 写 + 1 加 + 1 减，缺一不可）。

### pass 4：循环展开

主循环一次做 `unroll` 个蝶形，把“指针前进 + 比较 + 跳转”摊薄：

```
unroll=8  → 每 8 个蝶形才付一次循环开销，约 0.4 条/蝶形
unroll=16 → 约 0.2 条/蝶形，但代码变长，i_miss 可能增加
```

`unroll` 会被自动压到不超过 `radix`：最早那一级的 span 只有 `radix`，
展开因子比它还大就会读到下一组去。生成器会在产物开头的注释里注明。

---

## 3. 开关表

全部开关都在 `bodies/fwht.py` 的 `FwhtConfig` 里，命令行用 `--set 名字=值` 覆盖。

| 开关 | 默认 | 一句话 | 怎么调 |
|---|---:|---|---|
| `radix` | 16 | 第一段每块多少个元素（4/8/16） | 默认 16；只有在“代码太长导致小 N 的 i_miss 偏高”时才试 8，通常大 N 会变慢 |
| `unroll` | 8 | 主循环一次做几个蝶形 | 扫 8 和 16。16 指令更少但 i_miss 更多，看逐点结果 |
| `block_unroll` | 1 | 第一段一次做几个 radix 块 | 一般保持 1。2/4 会把块代码复制多份，i_miss 明显上升，通常不划算 |
| `text_pad` | 0 | 在 `.text` 末尾垫多少字节 | **微调**：改变 `.data/.bss` 的落点，可能让 d_miss 变化。扫 0/16/32/48 |
| `data_align` | 0 | `.data/.bss` 的对齐字节数 | **微调**：试 0/64。d_miss 已经接近地板，收益通常很小 |
| `code_pad` | 0 | 在 `cnn_entry` 之前垫多少字节 | **微调**：改变整段代码的落点，主要影响小 N 的 i_miss。扫 0/16/…/112 |

几条经验：

- **`radix=16` 几乎总是对的。** 16 是 32 个浮点寄存器能容纳的最大块
  （两组各 16 个）。32 需要 64 个寄存器，做不到。
- **`unroll` 在 8 和 16 之间选。** 16 指令更少，但代码更长、i_miss 可能更多；
  两者分差通常很小，现场扫一遍按逐点结果选。
- **三个 pad/align 是最后一档微调**，不要一上来就调；
  而且**任何改动之后都要重新扫**——代码长度一变，它们的最优值就变。
- 不要在 `.text` 里用 `.balign` 对齐代码段：链接时带了 `--no-relax`，
  `.text` 里的 `.balign` 会产生 `R_RISCV_ALIGN` 重定位，**直接链接失败**。
  要挪代码落点就用 `code_pad`（纯字节填充）。

---

## 4. 调优流程

### 4.1 只生成提交文件（不需要任何测量环境）

```bash
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s
```

默认参数是综合调过的起点，通常到这一步就够了。
要换参数就在后面加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s \
    --set radix=16 --set unroll=8
```

产物开头有一段注释，写明本次开了哪些 pass、每个参数是多少。
**提交前核对这段注释**，确认和你选的配置一致。

### 4.2 在本机测量

脚本是 `scratchv/backend/kernels/fwht_tune.py`，随仓库分发。
它在本机完成全部步骤：按题目格式生成输入、算参考结果、编译、qemu 仿真、
对答案、统计代价。需要 clang（RISC-V 目标）、qemu-riscv32 和 gcc；
缓存插件第一次会由 `tuning/plugin/build.sh` 自动构建。

尺寸由你自己指定，两种给法都行：

```bash
# 逐点列出
--sizes 64,256,1024

# 给区间，让工具随机抽若干个 2 的幂
--size-range 64:2048 --count 5
```

取公布区间里有代表性的尺寸即可。流程如下：

#### 第 1 步：量一遍默认配置

```bash
python3 -m scratchv.backend.kernels.fwht_tune --measure \
    --sizes 64,256,1024
```

记下各点的 cost 和合计，作为起点。

#### 第 2 步：扫主参数

```bash
python3 -m scratchv.backend.kernels.fwht_tune \
    --sizes 64,256,1024 \
    --sweep radix=4,8,16 \
    --sweep unroll=4,8,16 \
    --sweep block_unroll=1,2 \
    --json /tmp/sweep.json
```

输出三块：

1. 每个配置一行 `ok` / `失败 [尺寸]`；
2. **按「总相对损失 → 最坏一个尺寸」排序**的排名；
3. **每个尺寸在本次扫描里的最优配置**。

#### 第 3 步：读表

- `总cost`：所有被测点 cost 的算术和。只作参考，**不要只看它**——
  评分是按点给分的。
- `总和`（sum_rel）：把每个点的 cost 除以该点本次扫描的最优值，再相加。
  **越小越好**，它最接近“总分最高”。
- `最坏`（worst_rel）：最差的那个点比该点最优慢多少。
  比如 1.09 表示最坏一个点慢 9%。**越小越稳**。
- 推荐排序：先看 `总和`，并列再看 `最坏`。

选排名第一的配置。如果第一和第二很接近，
选**小 N 更好**的那个（小 N 的分更容易被固定开销拉开）。

#### 第 4 步：微调代码/数据落点（可选，约 1~2 分钟）

固定第 3 步选出的 `radix/unroll/block_unroll`，再扫：

```bash
python3 -m scratchv.backend.kernels.fwht_tune \
    --sizes 64,256,1024 \
    --set radix=16 --set unroll=8 \
    --sweep code_pad=0,16,32,48,64,80,96,112 \
    --sweep text_pad=0,16,32 --sweep data_align=0,64
```

这一步收益通常很小，而且**会变**：
换输入生成方式、工具链或 N 集合都要重扫。
时间不够就跳过，默认值也很稳。

#### 第 5 步：用选中的参数生成

```bash
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s \
    --set radix=16 --set unroll=8
# 如果第 4 步扫出了 pad/align，把对应的 --set 也加上
```

#### 第 6 步：备好候选

再生成两三组候选文件放着，按评测反馈选：

```bash
python3 -m scratchv.backend.kernels --problem fwht -o fwht_r16_u8.s
python3 -m scratchv.backend.kernels --problem fwht -o fwht_r16_u16.s \
    --set unroll=16
python3 -m scratchv.backend.kernels --problem fwht -o fwht_r8_u4.s \
    --set radix=8 --set unroll=4
```

- `fwht_r16_u8.s`：默认，综合最稳；
- `fwht_r16_u16.s`：大尺寸更省、小尺寸可能略差；
- `fwht_r8_u4.s`：只有最小的几个 N 更省，大尺寸明显更慢。

### 4.3 现场怎么选

1. **交文件。** 如果评测结果给逐点分数，就按弱的尺寸换候选：
   - 看不出哪个尺寸弱 → 交 `fwht_r16_u8.s`（默认，综合最好）；
   - 只有大尺寸偏弱 → 试 `fwht_r16_u16.s`；
   - 只有最小的几个 N 偏弱 → 试 `fwht_r8_u4.s`。
   只给总分、看不出哪一维弱，就交默认，不要盲试。
   这三份是三种“全局折中”，不能同时让所有点都最优；
   换文件的代价是另一头变慢，要按反馈取舍。
2. **现场要临时生成**，用仓库自带的命令：
   ```bash
   python3 -m scratchv.backend.kernels --problem fwht -o fwht.s --set ...
   ```
   不需要测量环境。

> 现场如果没有本机工具链，就按候选文件和评测反馈来选；
> 能带上本机环境时，优先用 4.2 节量出来的结果。

### 4.4 看每一段代码花了多少（可选）

参数扫完、还想知道「剩下的指令和缓存未命中花在哪」时，加 `--profile`。
它把程序按代码段拆开，报每段的指令数、L1 数据/指令未命中，以及折算后的
`cost`：

```bash
python3 -m scratchv.backend.kernels.fwht_tune --measure --profile \
    --sizes 256,1024 --top 8
```

输出接在正常测量结果后面，形如（N=1024）：

```
N=1024: 共 26247 条指令，198 条不同指令，落在 15 个 64B 代码块里
  自检：与正常测量的指令数一致
  缓存：d_miss=130，i_miss=15；按地址合计一致，cost=28422
  按代码段：
    代码段             指令数   占比    d_miss  i_miss      cost   占比
    主循环             19873  75.7%        0       4     19933  70.1%
    第一段块循环           6343  24.2%      129       7      8383  29.5%
    测试程序               22   0.1%        1       1        52   0.2%
    内核入口                8   0.0%        0       2        38   0.1%
    小尺寸兜底               1   0.0%        0       1        16   0.1%
  最热的 8 条指令：
    0x000114d0 x384     flw ft1, 0(s1)             [主循环] d_miss=0 i_miss=0 cost=384
    ...
  最费的 8 条指令（自身 cost = 次数 + 15×未命中）：
    0x0001132c x64      flw ft3, 12(a3)            [第一段块循环] d_miss=64 i_miss=0 cost=1024
    ...
```

读法：

- **`cost` 这一列才是「这一段真正值多少钱」**，算法就是计分用的
  `指令数 + 15 × (d_miss + i_miss)`。上面的例子里主循环占 75.7% 的指令，
  但数据未命中几乎都在第一段，按 cost 算第一段升到 29.5%。
- 「最热指令」按执行次数排；「最费指令」按每条指令自己的 cost 排。
  次数多但全命中的指令，和最费的那几条可能不是同一批。
- 未命中记在**第一个碰到这条 64B 缓存行的指令**上；同一行后面的访问算
  命中。所以某条 load 只执行 64 次却背了 64 次未命中是正常的：它每次
  迭代都第一个碰到新的一行。

几个注意点：

- 需要本机有 `llvm-objdump`（装 clang 时一般自带）和缓存插件。
  `--profile` 要跑两次：单步一次数指令，插件一次统计未命中，比正常测量
  慢不少，**只挑一两个代表尺寸开，不要放进扫参**。
- 自检有三项：指令数与正常测量一致；按地址拆开的 `d_miss` / `i_miss`
  合计与插件汇总一致；`cost` 合计与正常测量一致。任何一项对不上，拆分
  结果都仅供参考。
- 缓存模型与计分完全一致（32KB、4 路、64B），不是另算一套。
- 改过插件源码后，脚本会发现 `cache.so` 比源码旧并自动重建；也可以手动
  执行 `sh tuning/plugin/build.sh`。
- 扫描模式（`--sweep`）下会自动跳过剖析，只在单组参数时生效。

### 4.5 把执行次数和未命中标回 .s（可选）

想直接对着汇编看哪一行被反复执行、哪一行引起缓存未命中，用 `--annotate`：
它在生成并剖析之后，把统计写成行尾注释，另存一份文件：

```bash
python3 -m scratchv.backend.kernels.fwht_tune --sizes 1024 \
    --annotate ~/fwht_profiled_n1024.s
```

文件开头会写明这个尺寸的指令数、缓存未命中，其中多少来自这份 .s、多少来自
测试程序入口（入口那几条不在选手代码里，所以不会被标注），并列出各代码段的
指令数、未命中、`cost` 和百分比（百分比以「本文件」的数据为分母）。正文就是
原来的生成结果，每条指令后面多了执行次数；有未命中的行再标上 `d_miss=` /
`i_miss=`：

```
# 缓存：本文件 d_miss=129，i_miss=14；另 d_miss=1，i_miss=1 在测试程序入口
# 按代码段：
#   代码段             指令数   占比    d_miss  i_miss      cost   占比
#   主循环             19873  75.8%        0       4     19933  70.3%
#   第一段块循环           6343  24.2%      129       7      8383  29.5%
...
    flw f0, 0(a3)                         # x64 d_miss=1
    flw f3, 12(a3)                        # x64 d_miss=64
    flw f8, 32(a3)                        # x64 i_miss=1
    fsw f0, 0(a4)                         # x64 d_miss=64
```

几点说明：

- `--annotate` 会自动开启 `--profile`，一次只能给一个尺寸（多个尺寸时
  不知道该把哪次的次数写进去）。用 `--sizes 256,1024` 给了多个尺寸时，
  剖析报告仍会逐个打印，但不会写出标注文件，命令会报错退出；要标多个，
  就分几次跑，每次换一个输出文件名。
- 标注按地址顺序一一对应。万一源码指令行数和反汇编指令数对不上
  （例如某条伪指令被展开成多条），工具会直接报错而不写出文件——
  宁可不标，也不标错行。
- 没执行到的行显示 `# x0`，是正常的（比如这个尺寸下不会走的分支）。

---

## 5. 怎么读测量结果

```
  N      instr    d_miss  i_miss  cost
  <N>    <instr>  <d_miss> <i_miss> <cost>
```

> 实际数值用第 4.2 节的脚本按自选尺寸跑出来；这里只说明每一列怎么看。
> 生成和提交都不需要知道具体 N。

- **instr**：执行了多少条指令。主要由 `N log N` 的蝶形数和每个蝶形的 6 条决定。
- **d_miss**：数据缓存未命中。输入和输出各完整读/写一遍，
  未命中数与数据总字节数成正比（按 64B 缓存行算）。
- **i_miss**：指令缓存未命中。实际执行到的代码占多少行。
  `unroll` 变大、代码变长，它通常变大；`code_pad` 改变落点，它可能变小。
- **cost**：上面三项按公式合起来，**这才是计分的数**。

一个常见的误判：指令数降了，cost 却没降——那多半是 i_miss 涨了。
15 分之一的 i_miss 就顶 15 条指令，代码长一倍很容易把省下的指令吃回去。

---

## 6. 看懂生成的汇编（够用就行）

你不需要会写汇编，只要认识下面这些：

| 指令 | 意思 |
|---|---|
| `flw f, 0(p)` | 从地址 p 读一个 float 到寄存器 f |
| `fsw f, 0(p)` | 把寄存器 f 写到地址 p |
| `fadd.s a, b, c` | a = b + c（单精度） |
| `fsub.s a, b, c` | a = b − c |
| `addi a, b, 4` | a = b + 4（整数） |
| `add a, b, c` | a = b + c |
| `slli a, b, 2` | a = b << 2（乘 4，用来把元素下标换成字节偏移） |
| `bge / blt / bne` | 比较后跳转 |
| `j 标签` | 无条件跳转 |
| `li a, 16` | a = 16 |
| `mv a, b` | a = b |
| `ret` | 返回 |

寄存器约定（生成器自己定的）：

- `a0` = 输入地址，`a1` = 输出地址，`a2` = N（调用方传进来）；
- `s0` = 输出基址，`s3` = 输出末尾，`s6` = 当前 span，
  `s1/s2` = 主循环里成对的两个指针 p/q，`s7` = span×4；
- `f0`~`f31` = 浮点寄存器。第一段按 `radix` 分组使用，
  主循环只用其中 3 个当临时值。

一段真实的主循环（`unroll=2` 便于阅读，实际默认 8）：

```asm
.Lfwht_stages:
    bge  s6, a2, .Lret          # span >= N，做完了
    mv   s1, s0                 # p = out
    slli s7, s6, 2              # s7 = span * 4
    add  s2, s1, s7             # q = p + span
.Lfwht_group:
    add  s4, s1, s7             # 本组内层终点
.Lfwht_inner:
    flw  ft1, 0(s1)             # 读 u
    flw  ft2, 0(s2)             # 读 v
    fadd.s ft3, ft1, ft2        # u+v
    fsub.s ft2, ft1, ft2        # u-v
    fsw  ft3, 0(s1)             # 写回 u+v
    fsw  ft2, 0(s2)             # 写回 u-v
    flw  ft1, 4(s1)             # 下一个蝶形
    ...
    addi s1, s1, 8              # p += 2*4
    addi s2, s2, 8
    bne  s1, s4, .Lfwht_inner
    add  s1, s1, s7             # 下一组
    add  s2, s2, s7
    blt  s1, s3, .Lfwht_group
    slli s6, s6, 1              # span *= 2
    j    .Lfwht_stages
```

第一段的写法不同：它把一组元素读进寄存器，在寄存器之间做加减
（两组寄存器轮流当输入/输出），最后再写回。所以你在那里看不到
“每条加减都跟一次 flw/fsw”。

**红线：产物开头的 `.option norvc` 不能删。**
评测会把压缩指令（2 字节的 `c.*`）判成指令集违规，整题 0 分。
生成器已经写死，不用你管；但如果你手改了 `.s`，别把它去掉。

---

## 7. 出问题了怎么办

| 现象 | 原因 | 处理 |
|---|---|---|
| `编译失败：R_RISCV_ALIGN ... --no-relax` | 在 `.text` 里用了 `.balign` | 不要手改 `.text` 对齐；用 `code_pad` 挪落点 |
| 某个尺寸“结果不对” | 参数组合把某条路径写错，或手改了文件 | 先 `--measure --sizes <几个小 N>` 缩小范围；用默认参数重新生成 |
| 越界写到输出区之外 | 参数组合或手改把地址算错 | 生成器不会用栈、也不会写出 `a1` 之外；换回默认参数重新生成 |
| 全部“运行失败（退出码 -11）” | 段错误，通常是手改或参数非法 | 换回默认参数重新生成；`--set` 只填文档里列出的名字 |
| 指令数没变但 cost 变了 | i_miss/d_miss 变了 | 正常；看 `i_miss` 列，必要时扫 `code_pad` |

---

## 8. 已经到地板、别再花时间的地方

1. **每个蝶形 6 条指令。** 2 读 + 2 写 + 1 加 + 1 减。除非数据留在寄存器里
   （只有前 4 级做得到），否则降不下去。
2. **`radix` 不可能大于 16。** 两组各 16 个寄存器正好用满 32 个；
   32 元素块需要 64 个寄存器。
3. **d_miss 是强制的。** 输入和输出各要完整读/写一遍，未命中数与数据字节数成正比，
   分块、换顺序都省不掉。
4. **指令调度没有收益。** 评分只数指令数和未命中次数，不数周期；
   把两条指令换个顺序不改变任何一项。
5. **浮点结果不需要额外处理。** 我们按 `span=1,2,4,…` 的原始顺序算，
   和参考实现逐位一致（融合只是把中间值放在寄存器里，没有换计算顺序），
   远在 `rtol=1e-4` 的容差之内。

---

## 9. 命令速查

生成用仓库自带的入口，不需要任何外部环境。
`fwht_tune` 也在仓库里，测量/扫参需要本机有 clang、qemu-riscv32 和 gcc。

```bash
# 生成默认配置
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s

# 指定参数生成
python3 -m scratchv.backend.kernels --problem fwht -o fwht.s \
    --set radix=16 --set unroll=8

# 测一组参数（--sizes 逐点列出，或 --size-range 随机抽）
python3 -m scratchv.backend.kernels.fwht_tune --measure \
    --sizes 64,256,1024 --set radix=16 --set unroll=8

# 给区间随机抽 5 个 N
python3 -m scratchv.backend.kernels.fwht_tune --measure \
    --size-range 64:2048 --count 5

# 只测某几个尺寸（调试更快）
python3 -m scratchv.backend.kernels.fwht_tune --measure --sizes 64,256

# 看每个代码段的指令数、缓存未命中和 cost（需要插件和 llvm-objdump，较慢）
python3 -m scratchv.backend.kernels.fwht_tune --measure --profile \
    --sizes 256,1024 --top 8

# 把每条指令的执行次数标回 .s（自动开 --profile，一次一个尺寸）
python3 -m scratchv.backend.kernels.fwht_tune --sizes 1024 \
    --annotate ~/fwht_profiled_n1024.s

# 扫主参数
python3 -m scratchv.backend.kernels.fwht_tune \
    --sizes 64,256,1024 \
    --sweep radix=4,8,16 --sweep unroll=4,8,16 --sweep block_unroll=1,2

# 扫代码/数据落点
python3 -m scratchv.backend.kernels.fwht_tune \
    --sizes 64,256,1024 \
    --set radix=16 --set unroll=8 \
    --sweep code_pad=0,16,32,48,64,80,96,112

# 把扫描结果存下来，事后对比
python3 -m scratchv.backend.kernels.fwht_tune \
    --sizes 64,256,1024 \
    --sweep radix=8,16 --sweep unroll=8,16 --json /tmp/sweep.json
```

参数含义再抄一遍：

| 参数 | 默认 | 范围 |
|---|---:|---|
| `radix` | 16 | 2/4/8/16 |
| `unroll` | 8 | ≥2 的 2 的幂（实际会被压到 ≤ radix） |
| `block_unroll` | 1 | 1/2/4/… |
| `text_pad` | 0 | 非负、4 的倍数 |
| `data_align` | 0 | 0 或 2 的幂（如 64） |
| `code_pad` | 0 | 非负、4 的倍数 |


