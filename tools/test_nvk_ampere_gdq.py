#!/usr/bin/env python3
"""Exercise the NVK Ampere barrier, root upload and launch checks without a GPU or Mesa checkout."""
import pathlib
import re
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
build = (root / 'build/build_nvk.sh').read_text()
chains = re.findall(r'^\s*(\d+\.\d+)\)\s+FIXES=.*?CHAIN="([^"]*)"', build, re.M | re.S)
assert [rel for rel, chain in chains if 'nvk-ampere-gdq' in chain.split()] == ['3.1']

patch = (root / 'nvk/nvk-ampere-gdq.patch').read_text()
src = '\n'.join(line[1:] for line in patch.splitlines() if line.startswith(('+', ' ')))
matcher = src[src.index('static bool\nnvk_gdq_ampere_barrier'):src.index('VKAPI_ATTR void VKAPI_CALL')]
decision = src[src.index('   const bool after_dispatch'):src.index('   /* a chainable barrier')]
remember = src[src.index('   if (gdq_chainable && cmd->push.start'):src.index('   /* k6: what')]
eligible = src[src.index('   const bool ampere ='):src.index('   nvk_gdq_stat(NVK_GDQ_STAT_DISPATCH)')]
link = src[src.index('   if (gdq->dq && cs->gdq_prev_qmd'):].split(' {', 1)[0]
roots = src[src.index('static bool\nnvk_gdq_ampere_direct'):src.index('static VkResult\nnvk_cmd_upload_qmd')]
upload = src[src.index('   uint64_t root_desc_addr;'):src.index('   uint64_t qmd_addr = 0;')]
advance = next(line for line in src.splitlines() if '++cs->gdq_ampere_links' in line)

program = r"""
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT 0x400
#define VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT 0x800
#define VK_PIPELINE_STAGE_2_TRANSFER_BIT 0x1000
#define VK_ACCESS_2_TRANSFER_WRITE_BIT 0x1000
#define VK_ACCESS_2_SHADER_WRITE_BIT 0x40
#define VK_ACCESS_2_SHADER_READ_BIT 0x20
#define VK_ACCESS_2_UNIFORM_READ_BIT 8
#define AMPERE_COMPUTE_B 0xc7c0
#define VK_COMMAND_BUFFER_LEVEL_PRIMARY 0
#define NVVAL_MW_GET(q,cls,version,field) ((q)->field)
#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
typedef struct {
    uint64_t srcStageMask, srcAccessMask, dstStageMask, dstAccessMask;
    void *pNext;
} VkMemoryBarrier2;
typedef struct {
    const VkMemoryBarrier2 *pMemoryBarriers;
    unsigned memoryBarrierCount, dependencyFlags, bufferMemoryBarrierCount, imageMemoryBarrierCount;
    void *pNext;
} VkDependencyInfo;
MATCHER
struct nvk_root_descriptor_table {
    uint8_t grid[56];
    struct { uint64_t base_addr; } sets[1];
    uint32_t dynamic_buffers[1][1];
    uint8_t rest[1980];
};
struct descriptors { _Alignas(16) uint8_t root[sizeof(struct nvk_root_descriptor_table)]; };
struct nvk_compute_state {
    unsigned gdq_push_start, gdq_chain_fence;
    const void *gdq_prev_qmd;
    int *gdq_push_after_disp, *gdq_push_after_bar;
    bool gdq_ampere_order;
    bool active_compute_invocations_query;
    uint32_t gdq_saved_bar_dw, gdq_saved_bar[64];
    uint8_t gdq_ampere_links;
    struct descriptors descriptors;
    struct { const void *map; uint64_t addr, tag; } gdq_roots[2];
};
struct device { unsigned cls_compute; };
struct nvk_cmd_buffer {
    struct {unsigned start; int *end;} push;
    struct device info;
    struct {unsigned level;} vk;
    struct {bool conditional_rendering; unsigned inherited_pipeline_statistics; struct nvk_compute_state cs;} state;
};
#define nvk_device_physical(c) (c)
#define nvk_cmd_buffer_device(c) (c)
struct nvk_gdq_cfg { bool dq, res; unsigned pcas; };
static struct nvk_gdq_cfg cfg = {true, false, 3};
#define nvk_gdq_cfg() (&cfg)
typedef int VkResult;
#define VK_SUCCESS 0
#define unlikely(x) (x)
static uint8_t slots[16][2048];
static unsigned used;
static int nvk_cmd_buffer_upload_alloc(struct nvk_cmd_buffer *cmd, uint32_t size, uint32_t alignment,
                                       uint64_t *addr, void **map) {
    if (used >= ARRAY_SIZE(slots) || size != sizeof(slots[0]) || alignment != 256) return -1;
    *map = slots[used];
    *addr = ++used * sizeof(slots[0]);
    return 0;
}
ROOTS
/* Return a one-based upload slot, or the allocation error. */
static int upload_root(struct nvk_cmd_buffer *cmd, const struct descriptors *desc,
                       uint64_t *root_desc_addr_out, unsigned x) {
    const struct nvk_cmd_buffer *pdev = cmd;
    const void *root = cmd->state.cs.descriptors.root;
    const unsigned root_size = sizeof(desc->root), min_cbuf_alignment = 256;
    unsigned global_size[3] = {x,1,1};
    bool shader = true;
    int result;
    UPLOAD
    return (int)(root_desc_addr / sizeof(slots[0]));
}
static void advance_chain(struct nvk_compute_state *cs, void *qmd_map) {
    ADVANCE
}
struct qmd { unsigned QMD_MAJOR_VERSION, QMD_VERSION; };
static bool can_link(struct nvk_cmd_buffer *cmd, struct nvk_compute_state *cs, struct nvk_gdq_cfg *gdq,
                     struct qmd *qmd_map, uint64_t qmd_addr) {
    const struct device *info = &cmd->info;
    const bool gdq_cap = false, bar_saved = false;
    const unsigned bar_dw = 2;
    ELIGIBLE
    LINK
        return true;
    return false;
}
static struct qmd v3 = {3, 0};
static bool record(struct nvk_cmd_buffer *cmd, const VkDependencyInfo *pDependencyInfo) {
    struct nvk_compute_state *cs = &cmd->state.cs;
    const bool gdq_ok = true;
    const unsigned gdq_waits = 3;
    DECISION
    ++cmd->push.end;
    cs->gdq_push_after_bar = NULL;
    REMEMBER
    return can_link(cmd, cs, &cfg, &v3, 0x100);
}
#define CHECK(expr) do { if (!(expr)) return __LINE__; } while (0)
int main(void) {
    int words[10];
    VkMemoryBarrier2 order = {0xc00,0x40,0x1000,0x1000,0};
    VkMemoryBarrier2 compute = {0x800,0x40,0x800,0x68,0};
    VkDependencyInfo a = {&order,1,0,0,0,0}, b = {&compute,1,0,0,0,0};
    struct nvk_cmd_buffer cmd;
    struct nvk_compute_state *cs = &cmd.state.cs;
    #define RESET() do { \
        cmd=(struct nvk_cmd_buffer){{1,words},{0xc7c0}}; \
        *cs=(struct nvk_compute_state){1,3,words,words,NULL,false}; \
    } while(0)
    RESET(); CHECK(!record(&cmd,&a)); CHECK(record(&cmd,&b));
    #define BLOCK(field, value) do { \
        unsigned old = field; field = value; \
        CHECK(!can_link(&cmd, cs, &cfg, &v3, 0x100)); field = old; \
    } while (0)
    BLOCK(cmd.state.conditional_rendering, true);
    BLOCK(cmd.state.inherited_pipeline_statistics, 1);
    BLOCK(cmd.vk.level, 1);
    BLOCK(cs->active_compute_invocations_query, true);
    BLOCK(cs->gdq_saved_bar_dw, 63);
    BLOCK(cfg.res, true); BLOCK(cfg.dq, false); BLOCK(cfg.pcas, 1);
    BLOCK(v3.QMD_MAJOR_VERSION, 5); BLOCK(v3.QMD_VERSION, 1);
    CHECK(!can_link(&cmd, cs, &cfg, NULL, 0x100));
    CHECK(!can_link(&cmd, cs, &cfg, &v3, 0x101));
    CHECK(!can_link(&cmd, cs, &cfg, &v3, 1ull<<40));
    CHECK(!record(&cmd,&b));
    RESET(); CHECK(!record(&cmd,&b));
    RESET(); CHECK(!record(&cmd,&a)); ++cmd.push.end; CHECK(!record(&cmd,&b));
    RESET(); CHECK(!record(&cmd,&a)); ++cmd.push.start; CHECK(!record(&cmd,&b));
    RESET(); cs->gdq_chain_fence=1; CHECK(!record(&cmd,&a)); CHECK(!record(&cmd,&b));
    RESET(); cs->gdq_prev_qmd=NULL; CHECK(!record(&cmd,&a)); CHECK(!record(&cmd,&b));
    RESET(); cmd.info.cls_compute=0xcdc0; CHECK(record(&cmd,&b));
    RESET();
    for (unsigned n=2; n<=64; ++n) {
        advance_chain(cs, words);
        CHECK(cs->gdq_prev_qmd == (n < 64 ? words : NULL));
    }
    struct descriptors *desc = &cmd.state.cs.descriptors;
    uint64_t indirect;
    #define DIRECT() upload_root(&cmd, desc, NULL, 1)
    CHECK(DIRECT() == 1 && DIRECT() == 1);
    CHECK(upload_root(&cmd, NULL, NULL, 1) == 2);
    CHECK(upload_root(&cmd, desc, &indirect, 1) == 3);
    CHECK(upload_root(&cmd, desc, NULL, 0) == 4);
    cfg.dq = false; CHECK(DIRECT() == 5); cfg.dq = true;
    cmd.info.cls_compute = 0xcdc0; CHECK(DIRECT() == 6); cmd.info.cls_compute = 0xc7c0;
    CHECK(DIRECT() == 1);
    /* Same tag, different last byte. Reusing either table here would corrupt the other. */
    desc->root[2047] = 1; CHECK(DIRECT() == 7);
    desc->root[2047] = 0; CHECK(DIRECT() == 1);
    desc->root[2047] = 1; CHECK(DIRECT() == 7);
    CHECK(upload_root(&cmd, desc, &indirect, 1) == 8);
    slots[7][0] = 1; /* Simulate the indirect grid patch. */
    CHECK(DIRECT() == 7);
    desc->root[0] = 1; CHECK(DIRECT() == 9);
    CHECK(!slots[0][2047] && slots[6][2047] && !slots[6][0]);
    desc->root[0] = desc->root[2047] = 0;
    CHECK(DIRECT() == 10); /* The oldest entry was evicted. */
    RESET(); CHECK(DIRECT() == 11);
    desc->root[56] = 1; CHECK(DIRECT() == 12 && DIRECT() == 12);
    desc->root[64] = 1; CHECK(DIRECT() == 13 && DIRECT() == 13);
    used = ARRAY_SIZE(slots);
    desc->root[512] = 1; CHECK(DIRECT() == -1);
    desc->root[512] = 0; CHECK(DIRECT() == 13);
    for (unsigned i=0; i<2; ++i) {
        VkDependencyInfo d = i ? a : b;
        VkMemoryBarrier2 m = *d.pMemoryBarriers;
        d.pMemoryBarriers=&m;
        #define REJECT(field, value) do { field=value; CHECK(!nvk_gdq_ampere_barrier(&d,i)); field=0; } while(0)
        REJECT(d.pNext,&cmd); REJECT(m.pNext,&cmd); REJECT(d.dependencyFlags,1);
        REJECT(d.bufferMemoryBarrierCount,1); REJECT(d.imageMemoryBarrierCount,1);
        d.memoryBarrierCount=2; CHECK(!nvk_gdq_ampere_barrier(&d,i)); d.memoryBarrierCount=1;
        #define FLIP(field) do { field ^= 1ull<<34; CHECK(!nvk_gdq_ampere_barrier(&d,i)); field ^= 1ull<<34; } while(0)
        FLIP(m.srcStageMask); FLIP(m.srcAccessMask); FLIP(m.dstStageMask); FLIP(m.dstAccessMask);
    }
    return 0;
}
"""
program = program.replace('MATCHER', matcher).replace('DECISION', decision).replace('REMEMBER', remember)
program = program.replace('ELIGIBLE', eligible).replace('LINK', link)
program = program.replace('ROOTS', roots)
program = program.replace('UPLOAD', upload).replace('ADVANCE', advance)
with tempfile.TemporaryDirectory() as d:
    exe = pathlib.Path(d) / 'barrier'
    for control in (None, 'cmd->push.end == cs->gdq_push_after_bar',
                    '!memcmp(cs->gdq_roots[i].map, root, sizeof(*root))'):
        # Both a missing adjacency check and a tag-only match must fail.
        code = program.replace(control, 'true') if control else program
        subprocess.run(['cc', '-std=c11', '-Wall', '-Werror', '-x', 'c', '-', '-o', exe],
                       input=code, text=True, check=True)
        rc = subprocess.run([exe]).returncode
        assert (rc > 0 if control else rc == 0), (control, rc)
print('PASS Ampere roots, chain bounds, barrier pair, fence coverage, exclusions and negative controls')
