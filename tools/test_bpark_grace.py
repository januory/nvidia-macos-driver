#!/usr/bin/env python3
"""Buffer park (NVMTL_BUFPARK_N=256) reuses >32-buffer bursts and never recycles a buffer while a submit still reads it.

Compiles the production bpark + buffer-grace + nvmtl_vk_buffer_retire straight from plugin/nvmtl_vk.c and checks:
  1. Cache128 data-error regression (outputs/Cache128-test-ve-veri-hatasi-20261025.txt): when an ahead-submitted (G-SUB)
     producer command buffer is still in flight (live in the begin-id registry) and the owner retires its buffer,
     an un-graced retire (negative control) hands the same backing memory to the next allocation and corrupts the
     in-flight GPU read when the next caller uploads bytes; production nvmtl_vk_buffer_retire holds the buffer in g_bg
     with 0 corrupted words and parks it for zero-alloc reuse once the registry's low-water mark passes it.
  2. 2.9 FIFO thrash fix (driver.log:241-243 '128 parked, 0 reused, 96 evicted'): a 96-buffer cyclic OpenCL step
     (64 small <16 KiB Managed NoCopy buffers + 32 >=1 MiB Private res3 buffers) achieves 96/96 reuse and 0 evictions.
  3. bind_lost buffers never enter g_bpark, and total parked bytes stay <= NVMTL_BUFPARK_BYTES (1024 MiB).
  4. A VRAM request takes only the oldest completed backing it needs from the budgeted heap before paging.
     A real device allocation failure gets one retry after trimming, even when the budget admitted it.
  5. Idle expiry releases completed buffers without another allocation, respecting reuse and in-flight work."""
import pathlib
import re
import subprocess
import sys
import tempfile

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
vk_h = (root / 'plugin/nvmtl_vk.h').read_text()
vk_c = (root / 'plugin/nvmtl_vk.c').read_text()
fails = 0


def check(name, ok, detail=''):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    fails += not ok


nvk_buf_decl = vk_h[vk_h.index('typedef struct { void *buf;'):vk_h.index('} nvk_buffer;') + len('} nvk_buffer;')]
release_fn = re.search(r'^typedef void \(\*nvmtl_buffer_release_fn\).*?;$', vk_h, re.M)[0]
grace_decl = vk_c[vk_c.index('typedef struct nvmtl_bgrace'):vk_c.index('static void nvmtl_live_add(')]
# The production begin-id registry: the horizon a freed buffer is stamped with and the low-water release mark.
life_registry = vk_c[vk_c.index('/* Live command-buffer registry:'):vk_c.index('static void nvmtl_vk_texel_view_destroy_now')]
bpark_slice = vk_c[vk_c.index('#define NVMTL_BUFPARK_N'):vk_c.index('static int nvmtl_vk_buffer_create_body(')]
retire_slice = vk_c[vk_c.index('static void nvmtl_vk_buffer_destroy_body(nvk_buffer *b);'):
                    vk_c.index('\nvoid nvmtl_vk_image_destroy(nvk_image *i)')]
wall_start = re.search(r'^static int nvmtl_vk_vram_wall\([^\n]+\)\n\{', vk_c, re.M).start()
wall = vk_c[wall_start:vk_c.index('\n}', wall_start) + 2]
allocate = ('nvmtl_vk_alloc_local_mem(&info, &mem)' if 'static VkResult nvmtl_vk_alloc_local_mem(' in bpark_slice
            else 'pvkAllocateMemory(g_dev, &info, NULL, &mem)')

check('NVMTL_BUFPARK_N is 256', '#define NVMTL_BUFPARK_N     256' in bpark_slice)

HARNESS = f'''
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "{root / 'plugin/nvmtl_page_life.h'}"

typedef void *VkDevice;
typedef void *VkBuffer;
typedef void *VkDeviceMemory;
typedef int VkResult;
typedef struct {{ unsigned memoryTypeIndex; uint64_t allocationSize; }} VkMemoryAllocateInfo;
enum {{ VK_SUCCESS = 0, VK_ERROR_OUT_OF_DEVICE_MEMORY = -2, VK_ERROR_OUT_OF_HOST_MEMORY = -1,
        VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1 }};
static const struct {{
    unsigned memoryTypeCount;
    struct {{ unsigned heapIndex; }} memoryTypes[3];
    struct {{ unsigned flags; }} memoryHeaps[3];
}} g_memp = {{ 3, {{{{0}}, {{1}}, {{2}}}}, {{{{1}}, {{0}}, {{1}}}} }};
{nvk_buf_decl}
{release_fn}

enum {{ NVMTL_LV_DYING = 1, NVMTL_LV_PARKED = 2, NVMTL_FX_POOLED = 1, NVMTL_FX_PLACED = 2, NVMTL_FX_PARKED = 4, NVP_BUFDEL = 3 }};
static VkDevice g_dev = (void *)0x1;
static _Atomic int g_state = 1;
static _Atomic size_t g_alloc_bytes;
static _Atomic uint64_t g_buf_made, g_buf_gone;
static size_t g_bar1_bytes;
static int g_bar1_off;
static uint64_t g_bind_lost, g_bind_lost_bytes;
/* The counters and lock the production begin-id registry shares with the rest of the plugin; the registry itself
   (nvmtl_life_begin / nvmtl_grace_horizon / nvmtl_grace_drained) is extracted from plugin/nvmtl_vk.c below. */
static _Atomic uint64_t g_cmd_submitted, g_cmd_abandoned;
static pthread_mutex_t g_grace_lock = PTHREAD_MUTEX_INITIALIZER;
static _Atomic int g_budget_stale;
static uint64_t g_used, g_release_charge;
static unsigned g_purges, g_pages;

static void nvlog(const char *fmt, ...) {{ (void)fmt; }}
static uint64_t nvmtl_perf_now(void) {{ return 0; }}
static void nvmtl_perf_note(int what, uint64_t t0, uint64_t bytes) {{ (void)what; (void)t0; (void)bytes; }}
static void nvmtl_fx_note_buffer_gone(nvk_buffer *b, uint32_t where) {{ (void)b; (void)where; }}
static void nvmtl_live_relabel(nvk_buffer *b, uint32_t kind) {{ (void)b; (void)kind; }}
static void nvmtl_live_remove(nvk_buffer *b) {{ (void)b; }}
static void pool_buffer_release(nvk_buffer *b) {{ (void)b; }}
static void nvmtl_vk_budget_note_free(void) {{ g_used -= g_release_charge; }}
static int nvmtl_imported_reap_enqueue(const nvk_buffer *b) {{ (void)b; return 0; }}

static _Atomic unsigned g_destroyed, g_freed;
static unsigned g_allocation_calls, g_frees_to_succeed;
static VkResult g_alloc_error;
static VkResult pvkAllocateMemory(VkDevice d, const VkMemoryAllocateInfo *info, const void *a, VkDeviceMemory *m) {{
    (void)d; (void)info; (void)a;
    g_allocation_calls++;
    if (g_alloc_error == VK_ERROR_OUT_OF_HOST_MEMORY || g_freed < g_frees_to_succeed) return g_alloc_error;
    *m = (VkDeviceMemory)0x100;
    return VK_SUCCESS;
}}
static void mock_DestroyBuffer(VkDevice d, VkBuffer b, const void *a) {{ (void)d; (void)b; (void)a; atomic_fetch_add(&g_destroyed, 1); }}
static void mock_FreeMemory(VkDevice d, VkDeviceMemory m, const void *a) {{ (void)d; (void)m; (void)a; atomic_fetch_add(&g_freed, 1); }}
static void mock_UnmapMemory(VkDevice d, VkDeviceMemory m) {{ (void)d; (void)m; }}
static void (*pvkDestroyBuffer)(VkDevice, VkBuffer, const void *) = mock_DestroyBuffer;
static void (*pvkFreeMemory)(VkDevice, VkDeviceMemory, const void *) = mock_FreeMemory;
static void (*pvkUnmapMemory)(VkDevice, VkDeviceMemory) = mock_UnmapMemory;

{life_registry}
{grace_decl}
/* Drive the real expiry callback without sleeping or relying on queue latency. */
static uint64_t now_ns, deadline;
static void (*wake)(void *);
static void schedule(uint64_t when, void (*fn)(void *)) {{
    if (wake || when <= now_ns) abort();
    deadline = when;
    wake = fn;
}}
static void advance(uint64_t ns) {{
    now_ns += ns;
    if (wake && now_ns >= deadline) {{
        void (*fn)(void *) = wake;
        wake = NULL;
        fn(NULL);
    }}
}}
#define clock_gettime_nsec_np(clk) now_ns
#define dispatch_time(base, delay) (now_ns + (delay))
#define dispatch_after_f(when, q, ctx, fn) schedule((when), (fn))
{bpark_slice}
{retire_slice}

static uint64_t begin_recording(void) {{
    uint64_t id = 0;
    nvmtl_life_begin(&id);
    return id;
}}

#define MiB (UINT64_C(1) << 20)
enum {{ IMAGE_POOL_COMPOSITOR = 2 }};
static int pool_mode, trims;
static int image_pool_mode(void) {{ return pool_mode; }}
static int compositor_pool_trim(void) {{ trims++; g_used -= 32 * MiB; return 1; }}
static int nvmtl_vk_vram_heap_index(void) {{ return 0; }}
static uint64_t nvmtl_vk_headroom_eff(uint64_t bd, int ms) {{ (void)bd; (void)ms; return 32 * MiB; }}
static int nvmtl_vk_vram_wall0(uint64_t want, uint64_t *freev, uint64_t *bd, uint64_t *used, int *ms) {{
    *bd = 512 * MiB; *used = g_used; *freev = *bd - *used; *ms = 1;
    return want + 32 * MiB > *freev;
}}
static uint64_t purge(uint64_t want) {{ (void)want; g_purges++; return 0; }}
static uint64_t evict(uint64_t want) {{ (void)want; g_pages++; return 0; }}
static uint64_t (*nvmtl_reclaim_hook)(uint64_t) = purge;
static uint64_t (*nvmtl_res2_evict_hook)(uint64_t) = evict;
static void (*nvmtl_res2_pressure_hook)(uint64_t);
static int nvmtl_res2_evict_off(void) {{ return 0; }}
static __thread int t_in_reclaim;
static uint64_t g_res1_calls, g_res1_credit, g_res1_seen_free, g_res1_admit;
static uint64_t g_res2_evict_calls, g_res2_evict_won;
{wall}

static uintptr_t g_next_id = 100;
static nvk_buffer fresh_buf(size_t sz, int host_vis, void *backing) {{
    nvk_buffer b;
    memset(&b, 0, sizeof b);
    uintptr_t id = ++g_next_id;
    b.buf = (void *)(id * 2 + 1);
    b.mem = (void *)(id * 2 + 2);
    b.map = host_vis ? (backing ? backing : (void *)(0x200000 + id * 0x1000)) : NULL;
    b.size = sz;
    b.alloc = sz;
    b.mtype1 = host_vis ? 2 : 1;
    b.fresh = host_vis ? 1 : 0;
    g_alloc_bytes += sz;
    g_buf_made++;
    return b;
}}

/* Negative control: pre-fix retire that parked straight into g_bpark without checking the grace mark. */
static void ungraced_retire(nvk_buffer *b) {{
    nvmtl_bpark_put_now(b);
}}

/* Reproduces the Cache128 ahead-submission hazard across 68 MiB and 118 MiB logical buffer tags (using 65536 words). */
static unsigned run_cache128_scenario(int use_production_grace, int *reused_after_fence) {{
    enum {{ NWORDS = 65536 }};
    uint32_t *mem1 = malloc(NWORDS * sizeof(uint32_t));
    uint32_t *mem2 = malloc(NWORDS * sizeof(uint32_t));
    const size_t logical_sz = 68ull << 20;

    /* Producer begins (its command buffer is in flight and still live in the registry) and releases its buffer handle. */
    const uint64_t producer = begin_recording();
    nvk_buffer prod = fresh_buf(logical_sz, 1, mem1);
    void *orig_vkbuf = prod.buf;
    for (unsigned i = 0; i < NWORDS; i++) ((uint32_t *)prod.map)[i] = 0xA5A50000u ^ i;

    if (use_production_grace) nvmtl_vk_buffer_retire(&prod);
    else ungraced_retire(&prod);

    /* Next caller immediately allocates same size + placement and uploads consumer bytes BEFORE seq 10 completes! */
    nvk_buffer next;
    memset(&next, 0, sizeof next);
    if (bpark_take(logical_sz, 1, &next) != 0) {{
        next = fresh_buf(logical_sz, 1, mem2);
    }}
    for (unsigned i = 0; i < NWORDS; i++) ((uint32_t *)next.map)[i] = 0x5A5A0000u ^ i;

    /* GPU executes seq 10 reading mem1 (the physical backing bound to orig_vkbuf). Count corrupted words! */
    unsigned wrong = 0;
    for (unsigned i = 0; i < NWORDS; i++) {{
        if (mem1[i] != (0xA5A50000u ^ i)) wrong++;
    }}

    /* Now the producer's command buffer retires. */
    nvmtl_life_untrack(producer);
    nvmtl_buffer_grace_reap();

    nvk_buffer after_fence;
    memset(&after_fence, 0, sizeof after_fence);
    *reused_after_fence = (bpark_take(logical_sz, 1, &after_fence) == 0 && after_fence.buf == orig_vkbuf);

    /* Clean up parked / live test buffers so g_bpark starts clean for the next test. */
    if (after_fence.buf) nvmtl_vk_buffer_destroy(&after_fence);
    if (next.buf) nvmtl_vk_buffer_destroy(&next);
    while (g_bpark_n) {{ bpark_free(&g_bpark[--g_bpark_n]); }}
    g_bpark_bytes = 0;
    free(mem1);
    free(mem2);
    return wrong;
}}

static int idle_expiry(void) {{
    const size_t base = g_alloc_bytes;
    nvk_buffer private = fresh_buf(64 * MiB, 0, NULL);
    nvk_buffer shared = fresh_buf(8 * MiB, 1, NULL);
    nvmtl_vk_buffer_retire(&private);
    nvmtl_vk_buffer_retire(&shared);
    advance(NVMTL_BUFPARK_AGE_NS / 2);
    if (bpark_take(64 * MiB, 0, &private)) return 0;
    nvmtl_vk_buffer_retire(&private);  /* newer deadline */
    const uint64_t active = begin_recording();
    nvk_buffer inflight = fresh_buf(16 * MiB, 0, NULL);
    nvmtl_vk_buffer_retire(&inflight);
    advance(NVMTL_BUFPARK_AGE_NS / 2);
    if (g_bpark_n != 1 || g_bpark_bytes != 64 * MiB || g_bg.ncool != 1) return 0;
    advance(NVMTL_BUFPARK_AGE_NS / 2);
    if (wake || g_bpark_n || g_bpark_bytes || g_alloc_bytes != base + 16 * MiB) return 0;
    nvmtl_life_untrack(active);
    nvmtl_buffer_grace_reap();
    if (g_bpark_n != 1 || g_bg.ncool || !wake) return 0;
    advance(NVMTL_BUFPARK_AGE_NS);
    return !wake && !g_bpark_n && !g_bpark_bytes && g_alloc_bytes == base;
}}

int main(void) {{
    if (!idle_expiry()) {{ fprintf(stderr, "idle expiry failed\\n"); return 1; }}
    int neg_reused = 0, prod_reused = 0;
    unsigned neg_wrong = run_cache128_scenario(0, &neg_reused);
    unsigned prod_wrong = run_cache128_scenario(1, &prod_reused);

    /* Reset counters for 96-buffer cyclic step test (64 small Managed + 32 >=1 MiB Private res3). */
    atomic_store(&g_bpark_parked, 0);
    atomic_store(&g_bpark_reused, 0);
    atomic_store(&g_bpark_evicted, 0);

    nvk_buffer step[96];
    const uint64_t step_cb = begin_recording();
    for (unsigned i = 0; i < 96; i++) {{
        size_t sz = (i < 64) ? (256u + i * 64u) : ((1u << 20) + (i - 64) * 65536u);
        int hv = (i < 64) ? 1 : 0;
        step[i] = fresh_buf(sz, hv, NULL);
        nvmtl_vk_buffer_retire(&step[i]);
    }}
    int held_while_inflight = (g_bpark_n == 0 && g_bg.ncool == 96);
    nvmtl_life_untrack(step_cb);
    nvmtl_buffer_grace_reap();
    int parked_after_fence = (g_bpark_n == 96 && g_bg.ncool == 0 && atomic_load(&g_bpark_evicted) == 0);

    unsigned hits = 0;
    for (unsigned i = 0; i < 96; i++) {{
        size_t sz = (i < 64) ? (256u + i * 64u) : ((1u << 20) + (i - 64) * 65536u);
        int hv = (i < 64) ? 1 : 0;
        nvk_buffer got;
        if (bpark_take(sz, hv, &got) == 0) {{
            hits++;
            nvmtl_vk_buffer_destroy(&got);
        }}
    }}

    /* A command buffer that began before the app freed the buffer but is committed after it can still read the handle
       it recorded. A newer command buffer that begins after the free and submits and completes FIRST must not release
       it: the registry's low-water mark is still the older begin id, and a submit count would already have passed it. */
    const uint64_t slow = begin_recording();
    nvk_buffer begun = fresh_buf(1u << 20, 0, NULL);
    nvmtl_vk_buffer_retire(&begun);
    const int begun_held = (g_bpark_n == 0 && g_bg.ncool == 1);
    const uint64_t fast = begin_recording();
    nvmtl_life_untrack(fast);       /* begun after the free, committed and completed before the older command buffer */
    nvmtl_buffer_grace_reap();
    const int begun_still_held = (g_bpark_n == 0 && g_bg.ncool == 1);
    nvmtl_life_untrack(slow);       /* the older command buffer finally submits and completes */
    nvmtl_buffer_grace_reap();
    const int begun_parked = (g_bpark_n == 1 && g_bg.ncool == 0);
    const int begun_horizon = begun_held && begun_still_held && begun_parked;
    while (g_bpark_n) bpark_free(&g_bpark[--g_bpark_n]);
    g_bpark_bytes = 0;

    /* bind_lost buffer must NOT be parked. */
    nvk_buffer lost = fresh_buf(1u << 20, 0, NULL);
    lost.bind_lost = 1;
    nvmtl_vk_buffer_retire(&lost);
    int bind_lost_rejected = (g_bpark_n == 0);

    /* Budget cap: 5 buffers * 256 MiB = 1280 MiB > 1024 MiB -> evicts oldest so g_bpark_bytes <= 1024 MiB. */
    for (unsigned i = 0; i < 5; i++) {{
        nvk_buffer big = fresh_buf(256ull << 20, 0, NULL);
        nvmtl_vk_buffer_retire(&big);
    }}
    int budget_ok = (g_bpark_n == 4 && g_bpark_bytes == (1024ull << 20) && atomic_load(&g_bpark_evicted) == 1);
    while (g_bpark_n) bpark_free(&g_bpark[--g_bpark_n]);
    g_bpark_bytes = 0;

    nvk_buffer shared = fresh_buf(32 * MiB, 1, NULL);
    nvk_buffer spilled = fresh_buf(32 * MiB, 0, NULL);
    spilled.sysmem = 1; spilled.mtype1 = 2;
    nvk_buffer other_heap = fresh_buf(32 * MiB, 0, NULL);
    other_heap.mtype1 = 3;
    nvk_buffer oldest = fresh_buf(32 * MiB, 0, NULL);
    nvk_buffer newest = fresh_buf(64 * MiB, 0, NULL);
    VkBuffer keep[] = {{ shared.buf, spilled.buf, other_heap.buf, newest.buf }};
    nvmtl_vk_buffer_retire(&shared);
    nvmtl_vk_buffer_retire(&spilled);
    nvmtl_vk_buffer_retire(&other_heap);
    nvmtl_vk_buffer_retire(&oldest);
    nvmtl_vk_buffer_retire(&newest);
    begin_recording();   /* a still-recording command buffer holds the next buffer: the budget arms below expect that */
    nvk_buffer inflight = fresh_buf(128 * MiB, 0, NULL);
    nvmtl_vk_buffer_retire(&inflight);

    g_used = 448 * MiB;
    g_release_charge = 32 * MiB;
    unsigned freed = g_freed;
    pool_mode = IMAGE_POOL_COMPOSITOR;
    const int ws_gate = nvmtl_vk_vram_wall(64 * MiB, NULL, NULL, NULL, NULL, 1);
    if (ws_gate || trims != 1 || g_bpark_n != 5 || g_freed != freed) return 1;
    pool_mode = 0;
    g_used = 448 * MiB;
    /* The full heap cannot cover this request plus the guard. */
    if (!nvmtl_vk_vram_wall(512 * MiB, NULL, NULL, NULL, NULL, 1) || g_purges || g_pages) return 1;
    const int impossible = nvmtl_vk_vram_wall(256 * MiB, NULL, NULL, NULL, NULL, 1);
    const int retained = impossible && trims == 1 && g_bpark_n == 5 && g_freed == freed;
    g_purges = g_pages = 0;
    const int gate = nvmtl_vk_vram_wall(64 * MiB, NULL, NULL, NULL, NULL, 1);
    int admitted = !gate && g_bpark_n == 4 && g_bpark_bytes == 160 * MiB
        && g_bg.ncool == 1 && g_freed == freed + 1 && !g_purges && !g_pages;
    for (unsigned k = 0; k < sizeof keep / sizeof keep[0]; k++)
        admitted = admitted && g_bpark[k].buf == keep[k];

    VkMemoryAllocateInfo info = {{ 0, 48 * MiB }};
    VkDeviceMemory mem = NULL;
    freed = g_freed;
    g_frees_to_succeed = freed + 1;
    g_alloc_error = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    const VkResult result = {allocate};
    const int retried = result == VK_SUCCESS && mem && g_allocation_calls == 2
        && g_freed == freed + 1 && g_bpark_n == 3 && g_bg.ncool == 1;
    g_alloc_error = VK_ERROR_OUT_OF_HOST_MEMORY;
    mem = NULL;
    freed = g_freed;
    g_allocation_calls = 0;
    const VkResult host_error = {allocate};
    const int passed_host_error = host_error == VK_ERROR_OUT_OF_HOST_MEMORY && !mem
        && g_allocation_calls == 1 && g_freed == freed;

    printf("%u %u %d %d %d %u %d %d %d %d %d %d %d\\n",
           neg_wrong, prod_wrong, prod_reused, held_while_inflight, parked_after_fence, hits,
           begun_horizon, bind_lost_rejected, budget_ok, retained, admitted, retried, passed_host_error);
    return 0;
}}
'''

with tempfile.TemporaryDirectory(prefix='nvmtl-bpark-grace-') as d:
    d = pathlib.Path(d)
    src, exe = d / 't.c', d / 't'
    src.write_text(HARNESS)
    r = subprocess.run(['xcrun', 'clang', '-O1', '-Wall', '-Wextra', '-Werror=unguarded-availability-new',
                        '-mmacosx-version-min=15.0', '-o', str(exe), str(src)],
                       capture_output=True, text=True)
    check('production bpark + buffer-grace + retire slice compiles cleanly (minos 15.0)',
          r.returncode == 0, r.stderr[-800:])
    if r.returncode == 0:
        out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        check('harness exited 0', out.returncode == 0, out.stderr[-400:])
        if out.returncode == 0:
            (neg_w, prod_w, prod_reused, held96, parked96, hits96, begun_ok, lost_rej, bud_ok,
             retained, admitted, retried, host_error) = map(int, out.stdout.split())
            check('negative control (Cache128 hazard): un-graced retire corrupts in-flight producer words',
                  neg_w == 65536, f'{neg_w}/65536 corrupted')
            check('grace-gated retire prevents Cache128 in-flight overwrite (0 wrong words) and reuses after fence',
                  prod_w == 0 and prod_reused == 1, f'wrong={prod_w}, reused_after_fence={prod_reused}')
            check('96-buffer cyclic burst cools in g_bg while in flight and parks all 96 with 0 evictions after fence',
                  held96 == 1 and parked96 == 1)
            check('96-buffer second iteration achieves 96/96 reuse hits (was 0/96 with NVMTL_BUFPARK_N=32)',
                  hits96 == 96, f'{hits96}/96 hits')
            check('a begun-but-unsubmitted command buffer holds a freed buffer until it completes, even when a newer command buffer submits and finishes first',
                  begun_ok == 1)
            check('bind_lost buffer is excluded from g_bpark', lost_rej == 1)
            check('1024 MiB park byte ceiling evicts oldest buffer cleanly', bud_ok == 1)
            check('retains cached backing if it cannot cover the budget deficit', retained == 1)
            check('admits before purging or paging, preserving other heaps and in-flight backing', admitted == 1)
            check('retries an RM out-of-device-memory failure once after trimming the target heap', retried == 1)
            check('passes through out-of-host-memory without flushing the device cache', host_error == 1)

print('PASS' if not fails else f'FAILED {fails}')
sys.exit(1 if fails else 0)
