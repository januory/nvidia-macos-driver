#!/usr/bin/env python3
"""Exercise optional dedicated image memory and its fallbacks without a GPU."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

repo = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "plugin/nvmtl_vk.c"
code = source.read_text()


def definition(name):
    start = re.search(r"^static VkResult " + name + r"\([^{}]+?\n\{", code, re.M).start()
    return code[start:code.index("\n}", start) + 2]


wrapped = definition("nvmtl_alloc_opaque_image_mem")
image_arg = ", (VkImage)0x10" if "VkImage dedicated" in wrapped else ""
preamble = r"""
#include <stdint.h>
#include <stdio.h>
#include "nvmtl_residency_policy.h"

typedef int VkResult;
typedef void *VkDeviceMemory;
typedef void *VkImage;
typedef struct { uint64_t size; uint32_t memoryTypeBits; } VkMemoryRequirements;
typedef struct { int sType; const void *pNext; VkImage image; void *buffer; } VkMemoryDedicatedAllocateInfo;
typedef struct { int sType; const void *pNext; uint64_t allocationSize; uint32_t memoryTypeIndex; } VkMemoryAllocateInfo;
enum {
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT = 1,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT = 2,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 3,
    VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO = 4,
    VK_SUCCESS = 0,
    VK_ERROR_OUT_OF_DEVICE_MEMORY = -2,
};
#define VK_NULL_HANDLE NULL
#define MiB (UINT64_C(1) << 20)
static const struct {
    uint32_t memoryTypeCount;
    struct { uint32_t propertyFlags; } memoryTypes[2];
} g_memp = { 2, {{VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT}, {VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT}} };
static void *g_dev;
static uint64_t available, budget_charge, g_vram_bytes, g_sys_bytes, g_spilled;
static unsigned dedicated_calls, local_calls, sys_calls, invalid;
static uint64_t g_res2_evict_calls, g_res2_evict_won;
static int refuse_dedicated, t_in_reclaim;
static uint64_t (*nvmtl_res2_evict_hook)(uint64_t);
static void (*nvmtl_purge_report_hook)(const char *);

static void nvlog(const char *fmt, ...) { (void)fmt; }
static int memtype(uint32_t bits, uint32_t flags) { (void)bits; (void)flags; return 0; }
static int nvmtl_res2_evict_off(void) { return 0; }
static void nvmtl_vk_budget_charge(uint64_t bytes) { budget_charge += bytes; }
static uint64_t nvmtl_vk_headroom_eff(uint64_t unused_budget, int unused_measured)
{
    (void)unused_budget;
    (void)unused_measured;
    return 32 * MiB;
}
static int nvmtl_vk_vram_wall(uint64_t want, uint64_t *freev, uint64_t *bud, uint64_t *used, int *measured, int evict)
{
    (void)evict;
    *bud = 512 * MiB;
    *used = *bud - available;
    *freev = available;
    *measured = 1;
    return want > nvmtl_remaining_bytes(available, nvmtl_vk_headroom_eff(*bud, *measured));
}
static VkResult pvkAllocateMemory(void *dev, const VkMemoryAllocateInfo *info, const void *allocator, VkDeviceMemory *out)
{
    (void)dev;
    (void)allocator;
    if (info->allocationSize != 5 * MiB / 2) invalid++;
    if (info->pNext) {
        const VkMemoryDedicatedAllocateInfo *extension = info->pNext;
        if (extension->image != (VkImage)0x10 || info->memoryTypeIndex != 0) invalid++;
        dedicated_calls++;
        if (refuse_dedicated) return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    } else if (info->memoryTypeIndex == 0) local_calls++;
    else sys_calls++;
    *out = (void *)0x20;
    return VK_SUCCESS;
}
static VkResult nvmtl_vk_alloc_local_mem(const VkMemoryAllocateInfo *info, VkDeviceMemory *out)
{
    return pvkAllocateMemory(g_dev, info, NULL, out);
}
"""

checks = r"""
static int check(const char *name, uint64_t room, int refuse, unsigned dedicated,
                 unsigned local, unsigned system, uint64_t expected_charge)
{
    const VkMemoryRequirements req = { 5 * MiB / 2, 3 };
    uint32_t sysmem = 0;
    void *memory = NULL;
    available = room;
    refuse_dedicated = refuse;
    dedicated_calls = local_calls = sys_calls = invalid = 0;
    budget_charge = 0;
    const VkResult result = nvmtl_alloc_opaque_image_mem(&req, &memory, &sysmem, "colour", 1 IMAGE_ARG);
    const int ok = result == VK_SUCCESS && memory && !invalid && sysmem == system &&
        dedicated_calls == dedicated && local_calls == local && sys_calls == system && budget_charge == expected_charge;
    printf("%s %s (dedicated %u, local %u, system %u, charged %llu bytes)\n", ok ? "ok" : "FAIL", name,
           dedicated_calls, local_calls, sys_calls, (unsigned long long)budget_charge);
    return !ok;
}

int main(void)
{
    int failures = 0;
    failures += check("dedicated allocation passes the exact request and charges rounded VRAM", 64 * MiB, 0, 1, 0, 0, 4 * MiB);
    failures += check("padding pressure preserves ordinary VRAM placement", 35 * MiB, 0, 0, 1, 0, 5 * MiB / 2);
    failures += check("dedicated failure retries with ordinary VRAM", 64 * MiB, 1, 1, 1, 0, 5 * MiB / 2);
    failures += check("system fallback uses ordinary memory and takes no VRAM charge", 33 * MiB, 0, 0, 0, 1, 0);
    return failures != 0;
}
""".replace(" IMAGE_ARG", image_arg)

with tempfile.TemporaryDirectory(prefix="nvmtl-image-dedicated-") as tmp:
    probe = Path(tmp) / "probe.c"
    binary = Path(tmp) / "probe"
    probe.write_text("\n".join([preamble, definition("nvmtl_vk_alloc_image_mem"), wrapped, checks]))
    subprocess.run(["clang", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function",
                    "-I", str(repo / "plugin"), str(probe), "-o", str(binary)], check=True)
    sys.exit(subprocess.run([str(binary)]).returncode)
