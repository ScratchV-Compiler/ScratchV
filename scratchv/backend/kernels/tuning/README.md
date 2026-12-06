# 本地调优工具

这个目录让三份调优手册（`FWHT_TUNING.md`、`CONV2D_TUNING.md`、
`SPGEMM_TUNING.md`）能在一台普通机器上跑完整个闭环：

```
给用例（显式形状 / 区间随机）
  → 生成输入和参考结果
  → clang 编译 wrapper + 选手 .s
  → qemu-riscv32 运行
  → 对答案、检查越界
  → QEMU 插件统计指令数与 L1 未命中
  → cost = 指令数 + 15 × (d_miss + i_miss)
```

整个闭环都在这台机器上完成，不访问网络。形状全部由命令行给出，
输入由本目录按题目公开格式生成，参考结果也在这里算。

## 依赖

- `clang`，要支持 `--target=riscv32-linux-gnu`；
- `qemu-riscv32`；
- `gcc`（只在构建缓存插件时需要）。

第一次测量前会自动调 `plugin/build.sh` 构建 `plugin/cache.so`。
本目录带了一份最小的 `plugin/qemu-plugin.h`，不需要联网。若换用的
QEMU 版本加载失败，可以 `QEMU_PLUGIN_HDR=/path/to/qemu-plugin.h sh
plugin/build.sh` 用系统头文件重建。

## 怎么给用例

### 显式形状

```bash
# fwht：N 是 2 的幂
python3 -m scratchv.backend.kernels.fwht_tune --measure --sizes 64,256,1024

# conv2d：batch,H,W,Cin,Cout,K
python3 -m scratchv.backend.kernels.conv2d_tune --measure \
    --shapes 1,8,8,4,8,3 --shapes 2,10,10,8,16,5

# spgemm：M,K,N,nnzA,nnzB
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --shapes 8,8,8,32,32 --shapes 16,16,16,96,96
```

### 区间随机

给每个维度的闭区间 `lo:hi`（可加步长 `lo:hi:step`），或候选值 `a,b,c`，
再加 `--count`。工具抽到哪些形状会打印出来。

```bash
# fwht：区间内只取 2 的幂
python3 -m scratchv.backend.kernels.fwht_tune --measure \
    --size-range 64:2048 --count 5

# conv2d
python3 -m scratchv.backend.kernels.conv2d_tune --measure \
    --shape-range batch=1:2 --shape-range H=2:10 --shape-range W=2:10 \
    --shape-range Cin=2:32 --shape-range Cout=4:24 --shape-range K=3,5 \
    --count 5

# spgemm（nnz 会自动夹到 M×K、K×N 以内）
python3 -m scratchv.backend.kernels.spgemm_tune --measure \
    --shape-range M=4:32 --shape-range K=4:32 --shape-range N=4:64 \
    --shape-range nnzA=8:512 --shape-range nnzB=8:1024 --count 5
```

同一个 `--seed` 会抽出同一组形状和同一批输入，便于复现。

## 结果怎么读

每个用例一行：

| 列 | 意思 |
|---|---|
| `instr` | 动态指令数 |
| `d_miss` | L1 数据缓存未命中 |
| `i_miss` | L1 指令缓存未命中 |
| `cost` | `instr + 15 × (d_miss + i_miss)`，计分用的数 |

`--sweep` 会按「总相对损失 → 最坏一个用例」排序，并给出推荐配置和生成命令。
相对损失的算法：每个用例取本次扫描的最小 cost 当假想榜首，
各配置的 cost 除以它再求和；越小越接近“总分最高”。

## ABI 与内存布局

选手代码只定义一个全局符号 `cnn_entry`：

- `a0` = 输入张量首址；
- `a1` = 输出张量首址；
- `a2` = 规模标量（fwht 是 N；conv2d 是 `batch·H·W·Cin`；
  spgemm 是 `nnzA+nnzB`）。

wrapper 布置的内存：

```
guard(256) | workspace | guard(256) | output | guard(256)
```

`sp` 指向 workspace 顶端，栈向下长在 workspace 内。任一 guard 区非零
即判越界写。workspace 大小：fwht `max(1024, 8N)`，conv2d/spgemm
`max(8192, 8×输入元素数)`。

## 输入格式

- **fwht**：N 个 float32，取值 `[-1,1]`；输出 N 个 float32。
- **conv2d**：`[batch,H,W,Cin,Cout,K]`（int32）
  ++ 特征图（`batch·H·W·Cin` 个 float32）
  ++ 权重（`Cout·Cin·K·K` 个 float32）；SAME padding、stride 1；
  输出 `batch·Cout·H·W` 个 float32。
- **spgemm**：`[M,K,N,nnzA,nnzB]`（int32）
  ++ A 的 COO：`rowA[nnzA]`、`colA[nnzA]`（int32）、`valA[nnzA]`（float32）
  ++ B 的 COO：`rowB[nnzB]`、`colB[nnzB]`、`valB[nnzB]`；
  行号非降序、行内列号升序；输出稠密 `C[M*N]`。

浮点题按 `rtol=1e-4` 比对；fwht 的 `atol=1e-3`，conv2d/spgemm 为 `1e-4`。

## 目录

| 文件 | 作用 |
|---|---|
| `problems.py` | 三道题的形状、布局、输入生成、参考实现 |
| `cases.py` | 形状解析与区间随机 |
| `bench.py` | 一组用例的完整测量流程 |
| `runner.py` | wrapper、编译、运行、插件统计、dump 解析 |
| `sweep.py` | `--set` / `--sweep` 解析与排名 |
| `plugin/` | QEMU 缓存插件源码与构建脚本 |

再加一道题时，实现一个带 `label/slug/march/n/in_elems/out_elems/
workspace_bytes/layout/make_input/reference` 的 case 类即可；
`Bench` 只依赖这些接口。
