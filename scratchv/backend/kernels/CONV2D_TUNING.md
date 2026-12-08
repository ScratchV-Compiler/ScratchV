# conv2d 现场调优手册

> 这份文档是给**比赛现场、不能用 AI、也不想读汇编**的人看的。
>
> 对应代码：
> - `bodies/conv2d.py` —— 生成器本体，所有开关在这里；
> - 本文 —— 怎么用、怎么看结果、什么时候该动哪个开关。
>
> 文中提到的 `conv2d_tune` 是仓库自带的调优脚本，和生成器放在一起；
> 它自己生成输入、编译、仿真、对答案、统计代价，全部步骤都在本机完成，
> 不需要联网。需要本机有 clang（RISC-V 目标）、qemu-riscv32 和 gcc；
> 缓存插件缺失时脚本会自动构建一次。没有这套工具链也能生成和提交，
> 只是不能在本机量代价。

---

## 0. 三分钟版

默认参数是综合代价较好的起点；具体数值请在本机自选形状上测。

**只生成提交文件（仓库自带，任何机器可用）：**

```bash
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s
```

`conv2d.s` 就是提交文件，不需要任何测量环境。要换参数就加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s \
    --set oc_block=4 --set c_unroll=4
```

**用仓库自带的调优脚本**可以试跑每组形状的代价，用法见第 4 节。
想调优的话，最小流程就是两条命令：

```bash
# 1) 定候选值：工具把这些值的组合逐个测一遍并排名
python3 -m scratchv.backend.kernels.conv2d_tune \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --sweep oc_block=1,2,4 --sweep c_unroll=1,2,4

# 2) 按输出最后一行的「推荐配置」生成（这里以默认值为例）
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s \
    --set oc_block=4 --set c_unroll=4
```

扫描范围是你定的，工具只负责穷举和测量；结果怎么读、现场怎么选见第 4 节。
要测哪些形状由你自己指定：`--shapes batch,H,W,Cin,Cout,K` 逐组列出，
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
该点得分 = 3 分 × (全场最优 cost ÷ 你的 cost)      （做对才计分）
```

所以：

1. **每组形状独立计分。** 小形状和大形状各值 3 分，
   在大形状上慢 2 倍和小形状上慢 2 倍，损失一样。
2. **基准是“全场最优”，不是参考解。** 你看不到别人的成绩，
   能做的就是把自己的 cost 压到最低；低到全场第一，该点就是满分。
3. **题目只公布形状区间：batch 1~2、H/W 2~10、Cin 2~32、
   Cout 4~24、K ∈ {3,5}。** 逐点的具体形状不公布，
   所以生成器必须**对任意形状都正确**，而不是只对某几组能跑。
   本地按一组覆盖区间的形状量代价。

代价只有三项，调优就是在这三项里做取舍：

| 项 | 由什么决定 | 能不能降 |
|---|---|---|
| 指令数 | 乘加次数和循环结构 | **主要战场** |
| d_miss | 特征图按输出通道块重复读 + 输出写一遍 | 增大 `oc_block` 能降 |
| i_miss | 实际执行到的代码占多少缓存行 | 代码落点会影响，影响很小 |

> `n = batch × H × W × Cin`，是特征图的 float 个数。
> 测量和形状表都按这个数索引；同一个 `n` 可能对应不同的
> `(batch,H,W,Cin,Cout,K)`。测量脚本只按规模顺序编号，不列具体形状。

---

## 2. 生成器是怎么工作的：五个 pass

`bodies/conv2d.py` 不是一份写死的汇编，而是一条 **由开关驱动的流水线**：

```
Conv2dConfig（开关）
      │
      ├─ pass 1  循环交换：c 放到最内层
      ├─ pass 2  输出通道分块（oc_block）
      ├─ pass 3  输入通道展开（c_unroll）
      ├─ pass 4  指针递推
      └─ pass 5  代码/数据落点微调
      │
      ▼
   一份 .s
```

卷积的定义是 SAME 填充、stride 1：

- 特征图 `[b][ih][iw][c]`，**c 在最内层**，所以 c 连续；
- 权重是 OIHW：`[oc][c][kh][kw]`；
- 输出是 NCHW：`[b][oc][oh][ow]`；
- `pad = K / 2`，输出空间尺寸和输入一样，是 H×W。

### pass 1：循环交换，c 放到最内层

朴素写法是 `oh → ow → oc → kh → kw → c`。这里把 `c` 换到最内层：

```
b → oc 块 → oh → ow → kh → kw → c
```

三个好处：

1. 内层读的特征图是**连续内存**，一条 `flw` 一个元素，没有跨步；
2. `ih = oh - pad + kh`、`iw = ow - pad + kw` 的边界判断
   从“每个 c 判一次”变成“每个 (kh,kw) 判一次”，
   判断次数除以 Cin；
3. 输出按 NCHW 自然往前走，不用额外记“第几个通道平面”。

代价是浮点累加顺序从 `c → kh → kw` 变成了 `kh → kw → c`。
数学结果不变，只改舍入顺序；比对用的是 `rtol/atol = 1e-4` 量级的容差，
吸收这点差异绰绰有余。

### pass 2：输出通道分块（`oc_block`）

同一个输入值 `x` 只读一次，同时乘 `B = oc_block` 个输出通道的权重，
累加到 `B` 个浮点寄存器里：

```
x = 特征图[...][c]          # 1 次读
acc0 += x * w[oc+0][...]    # B 次乘加，B 次权重读
acc1 += x * w[oc+1][...]
...
```

特征图的读取量因此降到原来的 `1/B`。B=4 时，一份特征图在
`Cout/4` 个输出通道块里各读一次，而不是 `Cout` 次。

B 个累加器同时活着，所以 `oc_block` 最多 4：
再多浮点寄存器就不够放了（累加器 B 个 + 输入 1 个 + 权重 B 个）。

### pass 3：输入通道展开（`c_unroll`）

内层一次处理 `u` 个连续的 c。生成器把循环拆成两段：

```
完整组：Cin / u 组，每组 u 个通道
余数  ：Cin % u 个通道，一个一个来
```

这样 `Cin=10` 用 `u=4` 也能正确跑（2 组 + 2 个余数）。
展开把“计数 + 比较 + 跳转”摊薄到每 u 个通道才付一次。

### pass 4：指针递推

所有跨行、跨通道的步长都在循环外算好：

```
s6  = W·Cin·4        行步长
s7  = Cin·4          一个像素（一个 c 循环）的步长
s8  = K·K·4          权重里跨一个 c 的步长
s10 = Cin·K·K·4      权重里跨一个 oc 的步长
s9  = H·W·4          输出里跨一个通道平面的步长
```

循环里只剩 `add` / `addi`，不再有下标乘法。
c 循环结束时，特征图游标正好前进一个像素（`Cin·4`），
权重游标正好前进一个 oc 的权重块（`Cin·K·K·4`）；
调用方据此把权重游标拉回来，准备下一个 `kw`。

### pass 5：段落点微调（`text_pad` / `data_align` / `code_pad`）

只改字节落点，不改算法：

- `code_pad`：在入口之前垫字节，改变整段代码在缓存里的落点；
- `text_pad`：在 `.text` 末尾垫字节，平移后面的 `.data/.bss`；
- `data_align`：抬高 `.data/.bss` 的对齐，让输入张量落在缓存行边界。

这三项是最后的微调，收益通常很小，默认值一般就够用（见第 4 节）。

---

## 3. 开关表

全部开关都在 `bodies/conv2d.py` 的 `Conv2dConfig` 里，命令行用 `--set 名字=值` 覆盖。

| 开关 | 默认 | 一句话 | 怎么调 |
|---|---:|---|---|
| `oc_block` | 4 | 每个输出块同时算几个输出通道（1/2/4） | 默认 4。4 最大，特征图读得最少；寄存器不够时生成器会直接报错，不会悄悄退化 |
| `c_unroll` | 4 | 内层一次处理几个输入通道（1/2/4） | 扫 2 和 4。4 指令更少；最小点这种极小形状上 2 偶尔略好 |
| `text_pad` | 0 | 在 `.text` 末尾垫多少字节 | **微调**：改变 `.data/.bss` 的落点，可能让 d_miss 变化。扫 0/16/32/48 |
| `data_align` | 0 | `.data/.bss` 的对齐字节数 | **微调**：试 0/64。d_miss 主要来自特征图重复读，收益通常很小 |
| `code_pad` | 0 | 在入口之前垫多少字节 | **微调**：改变整段代码的落点，收益通常很小 |

几条经验（换机器或形状集合可能不同，以本机测量为准）：

- **`oc_block=4` 通常是首选。** B 越大，特征图重复读的次数越少，
  而特征图读取是 d_miss 和指令数的大头；寄存器不够时生成器会报错，
  再退到 2 或 1。
- **`c_unroll` 在 4 和 2 之间选。** 4 的指令更少；
  极小形状上 2 偶尔略好。时间充裕就扫一遍，时间不够用默认 4。
- **三个 pad/align 是最后一档微调**，不要一上来就调；
  而且**任何改动之后都要重新扫**——代码长度一变，它们的最优值就变。
- 不要在 `.text` 里用 `.balign` 对齐代码段：链接时带了 `--no-relax`，
  `.text` 里的 `.balign` 会产生 `R_RISCV_ALIGN` 重定位，**直接链接失败**。
  要挪代码落点就用 `code_pad`（纯字节填充）。

---

## 4. 调优流程

### 4.1 只生成提交文件（不需要任何测量环境）

```bash
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s
```

默认参数通常够用，通常到这一步就够了。
要换参数就在后面加 `--set`：

```bash
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s \
    --set oc_block=4 --set c_unroll=4
```

产物开头有一段注释，写明本次开了哪些 pass、每个参数是多少。
**提交前核对这段注释**，确认和你选的配置一致。

> 题目形状写在输入头的 6 个 int32 里，生成器在运行时自己读。
> 所以**同一份 `.s` 对所有形状通用**，不需要为每组形状单独生成。

### 4.2 在本机测量

脚本是 `scratchv/backend/kernels/conv2d_tune.py`，随仓库分发。
它在本机完成全部步骤：按题目格式生成输入、算参考结果、编译、qemu 仿真、
对答案、统计代价。需要 clang（RISC-V 目标）、qemu-riscv32 和 gcc；
缓存插件第一次会由 `tuning/plugin/build.sh` 自动构建。

形状由你自己指定，两种给法都行：

```bash
# 逐组列出完整形状 batch,H,W,Cin,Cout,K
--shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5

# 给每个维度的区间或候选值，让工具随机抽 5 组
--shape-range batch=1:2 --shape-range H=2:10 --shape-range W=2:10 \
--shape-range Cin=2:32 --shape-range Cout=4:24 --shape-range K=3,5 \
--count 5
```

取公布区间里有代表性的形状即可。流程如下：

#### 第 1 步：量一遍默认配置

```bash
python3 -m scratchv.backend.kernels.conv2d_tune --measure \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5
```

记下每个形状的 cost 和合计。这是起点。

#### 第 2 步：扫主参数（9 组参数）

```bash
python3 -m scratchv.backend.kernels.conv2d_tune \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --sweep oc_block=1,2,4 \
    --sweep c_unroll=1,2,4 \
    --json /tmp/conv2d_sweep.json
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
  比如 1.04 表示最坏一个点慢 4%。**越小越稳**。
- 推荐排序：先看 `总和`，并列再看 `最坏`。

按上面的排序规则选排名第一的配置。
不同机器、不同形状集合的排名可能不同，必须按本机测量结果选，
不要照抄任何固定排名。

#### 第 4 步：微调代码/数据落点（可选）

固定第 3 步选出的 `oc_block/c_unroll`，再扫：

```bash
python3 -m scratchv.backend.kernels.conv2d_tune \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --set oc_block=4 --set c_unroll=4 \
    --sweep code_pad=0,16,32,48,64,80,96,112 \
    --sweep text_pad=0,16,32 --sweep data_align=0,64
```

这一步收益通常很小，而且**会变**：
换输入生成方式、工具链或形状集合都要重扫。
时间不够就跳过，默认值也很稳。

#### 第 5 步：用选中的参数生成

```bash
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s \
    --set oc_block=4 --set c_unroll=4
# 如果第 4 步扫出了 pad/align，把对应的 --set 也加上
```

#### 第 6 步：备好候选

再生成两三组候选文件放着，按评测反馈选：

```bash
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d_b4_u4.s
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d_b4_u2.s \
    --set c_unroll=2
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d_b2_u4.s \
    --set oc_block=2
```

- `conv2d_b4_u4.s`：默认，综合通常最好；
- `conv2d_b4_u2.s`：只有极小形状可能略好，大形状略差；
- `conv2d_b2_u4.s`：寄存器压力更小，但特征图多读一倍。

### 4.3 现场怎么选

1. **交文件。** 如果评测结果给逐点分数，就按弱的形状换候选：
   - 看不出哪个形状弱 → 交 `conv2d_b4_u4.s`（默认，综合最好）；
   - 只有极小的 n（≤10 这种）偏弱 → 试 `conv2d_b4_u2.s`；
   - 交上去报寄存器不足或编译失败（理论上不会）→ 试 `conv2d_b2_u4.s`。
   只给总分、看不出哪一维弱，就交默认，不要盲试。
   这三份是三种“全局折中”，不能同时让所有点都最优；
   换文件的代价是另一头变慢，要按反馈取舍。
2. **现场要临时生成**，用仓库自带的命令：
   ```bash
   python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s --set ...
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

- **instr**：执行了多少条指令。主要看乘加次数：
  总的乘加数 = `batch × Cout × H × W × Cin × K × K`。
  每 4 个 c × 4 个 oc 一组的理想开销是
  `4 次输入读 + 16 次权重读 + 16 次乘加 + 若干指针前进`，
  合到每次乘加约 2.25 条；实际会多出边界判断和循环控制。
- **d_miss**：数据缓存未命中。大头是：
  - 特征图被读 `Cout / oc_block` 遍；
  - 输出完整写一遍；
  - 权重块很小（B 个 oc × Cin × K × K），在 L1 里反复用，大部分能命中。
  所以 `oc_block` 从 2 加到 4，特征图少读一半，d_miss 会明显下降。
- **i_miss**：指令缓存未命中。实际执行到的代码占多少行。
  展开因子和 `code_pad` 会改变它，通常是个位数到十几个。
- **cost**：上面三项按公式合起来，**这才是计分的数**。

一个常见的误判：指令数降了，cost 却没降——那多半是 i_miss 涨了。
每个 i_miss 值 15 条指令。conv2d 的 i_miss 很小，这个风险比 fwht 低，
但不是零。

### 5.1 看每一段代码花了多少（可选）

参数和形状定下来后，想知道剩下的指令和未命中落在哪个循环，加 `--profile`：

```bash
python3 -m scratchv.backend.kernels.conv2d_tune --measure --profile \
    --shapes 1,8,8,4,8,3 --top 8
```

它按生成的循环标签把程序拆开，报每段的指令数、d_miss、i_miss 和折算后的
cost。上面这个形状的实测结果（节选）：

```
  按代码段：
    代码段             指令数   占比    d_miss  i_miss      cost   占比
    输入通道循环          63888  78.0%       34       4     64458  77.6%
    卷积核循环           14476  17.7%        0       4     14536  17.5%
    输出位置循环           2130   2.6%        0       1      2145   2.6%
    写回输出             1280   1.6%       33       0      1775   2.1%
  按指令类型（内核代码，静态 / 动态）：
    类型      静态条数   占比      动态次数    占比
    读           41    15.1%       19366    23.7%
    写            5     1.8%         512     0.6%
    浮点          30    11.1%       16000    19.6%
    整数         146    53.9%       35582    43.5%
    分支          49    18.1%       10375    12.7%
    合计         271   100.0%       81835   100.0%
  最内层循环（控制 = 整数 + 分支，按静态循环体算，是上限）：
    循环                      循环体   进入次数   分支/轮  整数/轮  控制占比   动态指令
    .Lcmain_bm                   55    968       1      18    34.5%     53240
```

conv2d 的乘加都在最内层 c 循环，所以「输入通道循环」通常占大头；
「写回输出」指令不多，但每个输出缓存行只碰一次，d_miss 的占比会比指令
占比高。未命中记在第一个碰到该 64B 缓存行的指令上。

「按指令类型」里整数占比高，主要是卷积地址计算、循环计数和边界判断，
不是乘加本身；「最内层循环」的 `控制占比` 把整数和分支都算进去，是控制
开销的上限。想确认哪些整数是必要的地址计算，就看下面标注过的 .s。

`--profile` 要跑两次（单步一次数指令，插件一次统计未命中），比正常测量
慢，只挑一两个代表形状开。自检、「最热/最费指令」列表和缓存模型的说明，
见 `tuning/README.md` 的「逐段剖析」一节。

想直接看汇编里哪一行热，用 `--annotate`（自动开启 `--profile`，一次只能
给一个形状）：

```bash
python3 -m scratchv.backend.kernels.conv2d_tune --shapes 1,8,8,4,8,3 \
    --annotate ~/conv2d_profiled.s
```

`--annotate` 一次只接受一个形状。如果重复写 `--shapes`、或用分号隔开多组
形状，剖析报告仍会逐个打印，但不会写出标注文件，命令会报错退出。要标
多个形状，就分几次跑，每次换一个输出文件名。

标注文件每条指令行尾有执行次数、未命中（如果有）和类型标签，例如
`flw fs0, 8(a3)  # x968 d_miss=14 [读]`；文件头除了各代码段，还会列出
按指令类型的统计和最内层循环表。

---

## 6. 看懂生成的汇编（够用就行）

你不需要会写汇编，只要认识下面这些：

| 指令 | 意思 |
|---|---|
| `flw f, 0(p)` | 从地址 p 读一个 float 到寄存器 f |
| `fsw f, 0(p)` | 把寄存器 f 写到地址 p |
| `fmadd.s a, x, w, acc` | a = acc + x × w（单精度融合乘加） |
| `addi a, b, 4` | a = b + 4（整数） |
| `add a, b, c` | a = b + c |
| `sub a, b, c` | a = b − c |
| `mul a, b, c` | a = b × c |
| `slli a, b, 2` | a = b << 2（乘 4，把元素下标换成字节偏移） |
| `srli a, b, 2` | a = b >> 2（除 4；用来算 `Cin / c_unroll`） |
| `andi a, b, 3` | 取低 2 位（用来算 `Cin % 4`） |
| `bge / blt / bne / beqz` | 比较后跳转 |
| `j 标签` | 无条件跳转 |
| `li a, 16` | a = 16 |
| `mv a, b` | a = b |
| `ret` | 返回 |

寄存器约定（生成器自己定的）：

- **调用约定**：`a0` = 输入地址（前 6 个 int32 是形状，后面是特征图和权重），
  `a1` = 输出地址，`a2` = 规模标量（本内核不用）；
- **形状和步长**：`s0=H`、`s1=W`、`s2=Cin`、`s3=Cout`、`s4=K`、`s5=pad`，
  `s6=W·Cin·4`、`s7=Cin·4`、`s8=K·K·4`、`s9=H·W·4`、`s10=Cin·K·K·4`、
  `s11=权重基址`；
- **循环计数**：`t0` = 剩余 batch，`t1` = 本 batch 剩余输出通道，
  `t2=oh`、`t3=ow`、`t5=kh`、`t6=kw`，`t4` 是临时值 / c 计数；
- **地址游标**：`a0` = 本 batch 特征图基址，`a1` = 输出游标，
  `a3` = 特征图内层游标，`a5` = 本 oc 块的权重基址，
  `a7/a6/a4/a2` = 块内第 0/1/2/3 个 oc 的权重游标；
- **浮点**：`f0`~`f3` = 4 个累加器，`f8` = 当前输入值，
  `f9`~`f12` = 4 个输出通道的权重值。

一段真实的内层循环（`oc_block=4`、`c_unroll=1`，便于阅读；
默认 `c_unroll=4` 会把下面 4 个通道的代码重复 4 份再合并指针推进）：

```asm
.Lc_bm:
    bge   t4, s2, .Lcdone_bm     # c 到 Cin 了，退出
    flw   f8, 0(a3)              # x = 特征图[..., c]
    flw   f9, 0(a7)              # w0 = 权重[oc+0][c][kh][kw]
    flw   f10, 0(a6)             # w1
    flw   f11, 0(a4)             # w2
    flw   f12, 0(a2)             # w3
    fmadd.s f0, f8, f9, f0       # acc0 += x * w0
    fmadd.s f1, f8, f10, f1      # 同一个 x，乘另一个 oc 的权重
    fmadd.s f2, f8, f11, f2
    fmadd.s f3, f8, f12, f3
    add   a7, a7, s8             # 四个权重游标各前进一个 c
    add   a6, a6, s8
    add   a4, a4, s8
    add   a2, a2, s8
    addi  a3, a3, 4              # 特征图前进一个 c
    addi  t4, t4, 1
    j     .Lc_bm
.Lcdone_bm:
```

注意 `x` 只读了一次，却做了 4 次乘加——这就是 `oc_block` 省下来的东西。

边界判断（`ih`/`iw` 是否越界）在 `kh`、`kw` 两层，不在 c 循环里。
所以一组 `(kh,kw)` 只判断一次，之后连续跑完整个 c 循环：

```asm
    sub  t4, t2, s5              # t4 = oh - pad
    add  t4, t4, t5              #    + kh  → ih
    bltz t4, .Lkh_skip_bm        # ih < 0，整行跳过
    bge  t4, s0, .Lkh_skip_bm    # ih >= H，整行跳过
    ...
    sub  t4, t3, s5              # iw = ow - pad + kw
    add  t4, t4, t6
    bltz t4, .Lkw_adv_bm         # 越界：只把指针往前挪，不加
    bge  t4, s1, .Lkw_adv_bm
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
| 越界写到输出区之外 | 参数组合或手改把地址算错 | 生成器不会用栈、也不会写出 `a1` 之外；换回默认参数重新生成 |
| 全部“运行失败（退出码 -11）” | 段错误，通常是手改或参数非法 | 换回默认参数重新生成；`--set` 只填文档里列出的名字 |
| 生成时报“浮点寄存器不够” | `oc_block` 超过目标机器的浮点寄存器容量 | 只用 1/2/4；目标机器 32 个浮点寄存器时 4 一定够 |
| 指令数没变但 cost 变了 | i_miss/d_miss 变了 | 正常；看 `i_miss` 列，必要时扫 `code_pad` |

---

## 8. 已经到地板、别再花时间的地方

1. **乘加次数是固定的。** `batch × Cout × H × W × Cin × K × K`，
   一次都少不了。
2. **每个乘加至少要一条 `fmadd.s`。** `oc_block` 已经把输入读取
   摊到 1/B；剩下的权重读是另一个读，除非把相邻输出像素也做分块，
   否则每条乘加都躲不掉一次权重读。理想值约 2.25 条/乘加，
   加上边界判断和循环控制，实际会高一些，但已经接近这条流水线的极限。
3. **d_miss 有一个下限。** 输出必须完整写一遍；
   特征图至少读 `Cout / oc_block` 遍。要再降，需要
   “相邻输出像素共用权重”的像素级分块（P=2），
   估计能再省一截指令，但寄存器会很紧（要多一套输入指针
   和一套权重指针），现版本没有做。别指望 `text_pad` 这类微调降 d_miss。
4. **指令调度没有收益。** 评分只数指令数和未命中次数，不数周期；
   把两条指令换个顺序不改变任何一项。
5. **浮点累加顺序变了，但在容差内。** 从 `c → kh → kw` 变成
   `kh → kw → c`，只是舍入顺序不同；参考实现和我们的差别远小于 `1e-4`。

---

## 9. 命令速查

生成用仓库自带的入口，不需要任何外部环境。
`conv2d_tune` 也在仓库里，测量/扫参需要本机有 clang、qemu-riscv32 和 gcc。

```bash
# 生成默认配置
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s

# 指定参数生成
python3 -m scratchv.backend.kernels --problem conv2d -o conv2d.s \
    --set oc_block=4 --set c_unroll=4

# 测一组参数（--shapes 逐组列出，或 --shape-range 随机抽）
python3 -m scratchv.backend.kernels.conv2d_tune --measure \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --set oc_block=4 --set c_unroll=4

# 给每个维度区间，随机抽 5 组形状
python3 -m scratchv.backend.kernels.conv2d_tune --measure \
    --shape-range batch=1:2 --shape-range H=2:10 --shape-range W=2:10 \
    --shape-range Cin=2:32 --shape-range Cout=4:24 --shape-range K=3,5 \
    --count 5

# 只测某几组形状（调试更快）
python3 -m scratchv.backend.kernels.conv2d_tune --measure \
    --shapes 1,8,8,4,8,3

# 扫主参数
python3 -m scratchv.backend.kernels.conv2d_tune \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --sweep oc_block=1,2,4 --sweep c_unroll=1,2,4

# 扫代码/数据落点
python3 -m scratchv.backend.kernels.conv2d_tune \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --set oc_block=4 --set c_unroll=4 \
    --sweep code_pad=0,16,32,48,64,80,96,112

# 把扫描结果存下来，事后对比
python3 -m scratchv.backend.kernels.conv2d_tune \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5 \
    --sweep oc_block=2,4 --sweep c_unroll=2,4 --json /tmp/sweep.json

# 看每段代码花了多少（只挑一个代表形状，比正常测量慢）
python3 -m scratchv.backend.kernels.conv2d_tune --measure --profile \
    --shapes 1,8,8,4,8,3 --top 8

# 把执行次数和未命中标回 .s
python3 -m scratchv.backend.kernels.conv2d_tune --shapes 1,8,8,4,8,3 \
    --annotate ~/conv2d_profiled.s
```

参数含义再抄一遍：

| 参数 | 默认 | 范围 |
|---|---:|---|
| `oc_block` | 4 | 1/2/4 |
| `c_unroll` | 4 | 1/2/4 |
| `text_pad` | 0 | 非负、4 的倍数 |
| `data_align` | 0 | 0 或 2 的幂（如 64） |
| `code_pad` | 0 | 非负、4 的倍数 |

---

