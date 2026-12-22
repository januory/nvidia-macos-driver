#!/usr/bin/env python3
"""Exercise WindowServer mip allocation, reuse and pressure relief without a GPU."""
import os
from pathlib import Path
import re
import subprocess
import tempfile

src = (Path(__file__).resolve().parents[1] / "plugin/nvmtl_vk.c").read_text()


def section(start, end):
    i = src.index(start)
    return src[i:src.index(end, i)]


def function(name):
    start = re.search(r"^static [^;\n]+\b" + name + r"\([^;\n]*\)\n\{", src, re.M).start()
    return src[start:src.index("\n}", start) + 2]


pre = r"""
#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
typedef void *VkImage, *VkDeviceMemory;
typedef struct { unsigned type; void *next; size_t size; unsigned mt; } VkMemoryAllocateInfo;
typedef struct { size_t size, alignment; unsigned memoryTypeBits; } VkMemoryRequirements;
typedef struct { void *mem; size_t size; unsigned memtype; } nvk_heap;
typedef struct { void *img, *mem, *pool; size_t alloc, poff, poollen, hz_off, hz_len; int placed, sysmem; } nvk_image;
typedef struct { void *pool; size_t poff, alloc; } nvk_buffer;
enum { VK_SUCCESS, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
#define VK_NULL_HANDLE NULL
#define MiB (1u << 20)
static const char *process;
static int vendor, measured = 1, pressure, fail_alloc, fail_bind, probes, attempts;
static size_t g_pool_live, g_pool_bytes, g_pool_blocks, g_vpool_blocks, g_bar1_bytes, g_alloc_bytes, charged;
static uint64_t now;
static int g_dev;
static struct { struct { unsigned propertyFlags; } memoryTypes[2]; } g_memp;
#define getprogname() process
#define nvmtl_vk_vendor() vendor
#define clock_gettime_nsec_np(clock) now
#define pool_take_vram(...) (abort(), (pool_block *)NULL)
#define pvkBindImageMemory(...) fail_bind
#define memtype(bits, flags) ((bits) & 1 ? 0 : -1)
#define nvmtl_vk_budget_charge(n) (charged += (n))
"""

stubs = r"""
static pthread_mutex_t g_pool_lock = PTHREAD_MUTEX_INITIALIZER;
static pool_block *compositor_pool_take(uint32_t, size_t, size_t *);
static int nvmtl_vk_vram_wall0(size_t bytes, void *a, void *b, void *c, int *m) {
    assert(!pthread_mutex_trylock(&g_pool_lock));
    pthread_mutex_unlock(&g_pool_lock);
    probes++;
    *m = measured;
    return pressure;
}
static int pvkAllocateMemory(int dev, VkMemoryAllocateInfo *info, void *p, VkDeviceMemory *out) {
    assert(!info->mt && info->size == 32 * MiB);
    attempts++;
    size_t off;
    assert(!compositor_pool_take(1, 4096, &off)); // concurrent request must fall back
    *out = &g_dev;
    return fail_alloc;
}
static void nvmtl_vk_heap_destroy(nvk_heap *heap) {
    assert(!pthread_mutex_trylock(&g_pool_lock));
    pthread_mutex_unlock(&g_pool_lock);
    assert(heap->mem == &g_dev);
    g_alloc_bytes -= heap->size;
}
"""

checks = r"""
int main(int argc, char **argv) {
    process = argv[1];
    vendor = atoi(argv[2]);
    assert(image_pool_mode() == atoi(argv[3]));
    if (image_pool_mode() != IMAGE_POOL_COMPOSITOR) return 0;

    g_memp.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    nvk_image a[5] = {0};
    VkMemoryRequirements mr = { 8 * MiB - 4095, 4096, 1 };
    #define bind(i) image_pool_bind(&a[i], &mr, IMAGE_POOL_COMPOSITOR)
    pressure = 1;
    assert(bind(0) && !attempts);
    pressure = 0;
    assert(bind(0) && probes == 1);
    now += 1000000000;
    measured = 0;
    assert(bind(0) && !attempts);
    measured = 1;
    now += 1000000000;
    fail_alloc = 1;
    assert(bind(0) && !charged && !g_image_pool);
    fail_alloc = 0;
    now += 1000000000;
    fail_bind = 1;
    assert(bind(0) && !g_pool_live && !g_pool_bytes && !a[0].pool);
    fail_bind = 0;
    for (unsigned i = 0; i < 4; ++i) {
        assert(!bind(i) && !a[i].sysmem && a[i].placed && a[i].hz_off == i * 8 * MiB);
    }
    assert(bind(4) && g_pool_blocks == 1 && attempts == 2 && charged == 32 * MiB);
    image_pool_release(&a[1]);
    assert(!compositor_pool_trim());
    mr.memoryTypeBits = 2;
    assert(bind(4));
    mr.memoryTypeBits = 1;
    assert(!bind(4) && a[4].hz_off == 8 * MiB);
    for (unsigned i = 0; i < 5; ++i) if (a[i].pool) image_pool_release(&a[i]);
    assert(!g_pool_live && !g_pool_bytes && !g_image_pool->used && !g_image_pool->nfr);
    assert(compositor_pool_trim() && !g_image_pool && !g_pool_blocks && !g_alloc_bytes);
    assert(bind(0) && attempts == 2);
    return 0;
}
"""
code = "\n".join([pre, section("#define NVMTL_POOL_BLOCK", "static _Atomic size_t g_bar1_bytes"),
                  section("enum { IMAGE_POOL_OFF", "static int image_pool_bind"),
                  section("typedef struct { size_t off, len; } pool_range;", "static pool_block **pool_head"),
                  stubs, function("pool_head"), function("pool_block_take"), function("pool_block_give"),
                  function("pool_buffer_release"), section("static uint64_t g_compositor_retry_ns", "int nvmtl_vk_image_placed_fits"),
                  checks])

with tempfile.TemporaryDirectory() as tmp:
    exe = Path(tmp) / "compositor"
    subprocess.run(["cc", "-std=c11", "-pthread", "-x", "c", "-", "-o", exe], input=code, text=True, check=True)
    for name, vendor, knob, mode in [
        ("WindowServer", 0x10DE, None, 2), ("UnrealEditor", 0x10DE, None, 0),
        ("WindowServer", 0x1002, None, 0), ("WindowServer", 0x10DE, "0", 0), ("App", 0x10DE, "1", 1)
    ]:
        env = os.environ.copy()
        env.pop("NVMTL_IMAGE_POOL", None)
        if knob is not None:
            env["NVMTL_IMAGE_POOL"] = knob
        subprocess.run([exe, name, str(vendor), str(mode)], env=env, timeout=5, check=True)
print("PASS compositor pool selection, admission, range reuse, live protection and idle trim")
