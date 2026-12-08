/* QEMU TCG 插件：L1 数据/指令缓存模拟 + 动态指令计数
 *
 * 为什么在插件内做模拟：完整访存日志体积与指令数同阶（数百字节/指令），
 * 稍大的用例就能写出上 GB 的文件。插件在进程内累加，只输出一行汇总，
 * 日志体积与程序规模无关。
 *
 * 用法：
 *   qemu-riscv32 -d plugin \
 *     -plugin ./cache.so,dsize=32768,dways=4,dblock=64,isize=32768,iways=4,iblock=64 \
 *     <elf>
 *
 * 输出一行：
 *   QEMU_CACHE instructions=... d_access=... d_miss=... d_hitrate=...
 *              i_access=... i_miss=... i_hitrate=...
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "qemu-plugin.h"

QEMU_PLUGIN_EXPORT int qemu_plugin_version = QEMU_PLUGIN_VERSION;

/* ---- 集合相联 LRU 缓存 ---- */
typedef struct {
    long nsets, nways, block;
    unsigned long long *tags, *age, tick;
    unsigned long long access, miss;
} Cache;

static Cache D, I;
static unsigned long long n_insn;

/* ---- 按指令地址归集未命中 ----
 * 只在发生未命中时查表，正常访存不增加开销。表大小取 2^16，足够容纳
 * 实际执行到的不同指令数（通常几百条）；表满时该次未命中不计入明细，
 * 汇总数不受影响，Python 侧会用汇总数自检。
 */
#define PC_SLOTS (1u << 16)

typedef struct {
    unsigned long long pc;
    unsigned long long d_miss, i_miss;
    int used;
} PcStat;

static PcStat pc_slots[PC_SLOTS];

static PcStat *pc_slot(unsigned long long pc)
{
    unsigned long long h = (pc >> 2) * 2654435761ULL;
    unsigned idx = (unsigned)(h & (PC_SLOTS - 1));
    for (unsigned i = 0; i < PC_SLOTS; i++) {
        PcStat *s = &pc_slots[(idx + i) & (PC_SLOTS - 1)];
        if (!s->used) {
            s->used = 1;
            s->pc = pc;
            return s;
        }
        if (s->pc == pc)
            return s;
    }
    return NULL;
}

static void cache_init(Cache *c, long size, long ways, long block)
{
    c->nways = ways > 0 ? ways : 1;
    c->block = block > 0 ? block : 64;
    c->nsets = size / (c->nways * c->block);
    if (c->nsets < 1) c->nsets = 1;
    c->tags = calloc((size_t)c->nsets * c->nways, sizeof(*c->tags));
    c->age  = calloc((size_t)c->nsets * c->nways, sizeof(*c->age));
}

/* 返回 1 表示未命中，0 表示命中。 */
static int cache_access(Cache *c, unsigned long long addr)
{
    if (!c->tags) return 0;
    unsigned long long blk = addr / (unsigned long long)c->block;
    long set = (long)(blk % (unsigned long long)c->nsets);
    unsigned long long tag = blk / (unsigned long long)c->nsets;
    unsigned long long base = (unsigned long long)set * c->nways;

    c->access++;
    for (long w = 0; w < c->nways; w++) {
        if (c->age[base + w] && c->tags[base + w] == tag) {
            c->age[base + w] = ++c->tick;       /* 命中 */
            return 0;
        }
    }
    c->miss++;
    long victim = 0;                             /* 淘汰最久未用 */
    for (long w = 1; w < c->nways; w++)
        if (c->age[base + w] < c->age[base + victim]) victim = w;
    c->tags[base + victim] = tag;
    c->age[base + victim] = ++c->tick;
    return 1;
}

/* ---- 数据访问回调 ---- */
static void mem_cb(unsigned int vcpu, qemu_plugin_meminfo_t info,
                   uint64_t vaddr, void *ud)
{
    (void)vcpu; (void)info;
    if (cache_access(&D, vaddr)) {
        /* ud 是注册回调时带上的指令地址，见 tb_trans_cb */
        PcStat *s = pc_slot((unsigned long long)(uintptr_t)ud);
        if (s)
            s->d_miss++;
    }
}

/* ---- 每个 TB 记录自己的指令地址，供 I-cache 在执行时使用 ---- */
typedef struct { unsigned long long *addrs; size_t n; } TbInfo;

static void tb_exec_cb(unsigned int vcpu, void *ud)
{
    (void)vcpu;
    TbInfo *t = ud;
    for (size_t i = 0; i < t->n; i++) {
        if (cache_access(&I, t->addrs[i])) {
            PcStat *s = pc_slot(t->addrs[i]);
            if (s)
                s->i_miss++;
        }
    }
}

static void tb_trans_cb(qemu_plugin_id_t id, struct qemu_plugin_tb *tb)
{
    (void)id;
    size_t n = qemu_plugin_tb_n_insns(tb);
    TbInfo *t = malloc(sizeof(TbInfo));
    t->n = n;
    t->addrs = malloc(n * sizeof(unsigned long long));

    for (size_t i = 0; i < n; i++) {
        struct qemu_plugin_insn *insn = qemu_plugin_tb_get_insn(tb, i);
        t->addrs[i] = qemu_plugin_insn_vaddr(insn);
        /* 只注册一次 MEM_RW：注册 R 与 W 两次会让每次访存触发两遍 */
        qemu_plugin_register_vcpu_mem_cb(
            insn, mem_cb, QEMU_PLUGIN_CB_NO_REGS, QEMU_PLUGIN_MEM_RW,
            (void *)(uintptr_t)t->addrs[i]);
        /* 指令数内联累加，几乎零开销 */
        qemu_plugin_register_vcpu_insn_exec_inline(insn, QEMU_PLUGIN_INLINE_ADD_U64,
                                                   &n_insn, 1);
    }
    /* I-cache 按 TB 粒度记账，避免逐指令回调的开销 */
    qemu_plugin_register_vcpu_tb_exec_cb(tb, tb_exec_cb,
                                         QEMU_PLUGIN_CB_NO_REGS, t);
}

static int pc_cmp(const void *a, const void *b)
{
    const PcStat *pa = *(const PcStat * const *)a;
    const PcStat *pb = *(const PcStat * const *)b;
    if (pa->pc < pb->pc) return -1;
    if (pa->pc > pb->pc) return 1;
    return 0;
}

static void plugin_exit(qemu_plugin_id_t id, void *p)
{
    (void)id; (void)p;
    char buf[320];
    double dhr = D.access ? 100.0 * (D.access - D.miss) / D.access : 0.0;
    double ihr = I.access ? 100.0 * (I.access - I.miss) / I.access : 0.0;
    snprintf(buf, sizeof(buf),
             "QEMU_CACHE instructions=%llu d_access=%llu d_miss=%llu d_hitrate=%.2f "
             "i_access=%llu i_miss=%llu i_hitrate=%.2f\n",
             n_insn, D.access, D.miss, dhr, I.access, I.miss, ihr);
    qemu_plugin_outs(buf);
    fputs(buf, stderr);

    /* 按地址输出未命中明细。只列有未命中的地址，并标明新版插件已输出
     * 明细（n=0 也表示新版），Python 侧据此区分「没未命中」和「旧插件」。 */
    PcStat **list = malloc(PC_SLOTS * sizeof(*list));
    size_t n = 0;
    if (list) {
        for (size_t i = 0; i < PC_SLOTS; i++)
            if (pc_slots[i].used &&
                (pc_slots[i].d_miss || pc_slots[i].i_miss))
                list[n++] = &pc_slots[i];
        qsort(list, n, sizeof(*list), pc_cmp);
    }
    snprintf(buf, sizeof(buf), "QEMU_PC_STATS n=%zu\n", n);
    qemu_plugin_outs(buf);
    fputs(buf, stderr);

    for (size_t i = 0; i < n; i++) {
        snprintf(buf, sizeof(buf), "QEMU_PC pc=%llx d_miss=%llu i_miss=%llu\n",
                 list[i]->pc, list[i]->d_miss, list[i]->i_miss);
        qemu_plugin_outs(buf);
        fputs(buf, stderr);
    }
    free(list);
}

QEMU_PLUGIN_EXPORT int qemu_plugin_install(qemu_plugin_id_t id,
                                           const qemu_info_t *info,
                                           int argc, char **argv)
{
    (void)info;
    long dsize = 32768, dways = 4, dblock = 64;
    long isize = 32768, iways = 4, iblock = 64;
    for (int i = 0; i < argc; i++) {
        if (sscanf(argv[i], "dsize=%ld", &dsize) == 1) continue;
        if (sscanf(argv[i], "dways=%ld", &dways) == 1) continue;
        if (sscanf(argv[i], "dblock=%ld", &dblock) == 1) continue;
        if (sscanf(argv[i], "isize=%ld", &isize) == 1) continue;
        if (sscanf(argv[i], "iways=%ld", &iways) == 1) continue;
        if (sscanf(argv[i], "iblock=%ld", &iblock) == 1) continue;
    }
    cache_init(&D, dsize, dways, dblock);
    cache_init(&I, isize, iways, iblock);
    qemu_plugin_register_vcpu_tb_trans_cb(id, tb_trans_cb);
    qemu_plugin_register_atexit_cb(id, plugin_exit, NULL);
    return 0;
}
