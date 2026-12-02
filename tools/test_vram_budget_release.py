#!/usr/bin/env python3
"""Check VRAM admission after a free without filling the host's graphics memory."""
from pathlib import Path
import re
import subprocess
import sys
import tempfile

repo = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "plugin/nvmtl_vk.c"
text = source.read_text()


def definition(name):
    start = re.search(r"^static (?:int|uint64_t) " + name + r"\([^\n]+\)\n\{", text, re.M).start()
    end = text.index("\n}", start) + 2
    return text[start:end]


accounting = text[text.index("static pthread_mutex_t g_budget_lock"):
                  text.index("static uint64_t g_vram_bytes, g_sys_bytes, g_spilled;")]
free_call = ("nvmtl_vk_budget_note_free()" if "nvmtl_vk_budget_note_free" in accounting
             else "nvmtl_vk_budget_discharge(bytes)")

preamble = r"""
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include "nvmtl_residency_policy.h"

enum {
    VK_MEMORY_HEAP_DEVICE_LOCAL_BIT = 1,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
};
typedef void *VkPhysicalDevice;
typedef struct {
    uint64_t size;
    unsigned flags;
} VkMemoryHeap;
typedef struct {
    unsigned memoryHeapCount;
    VkMemoryHeap memoryHeaps[1];
} VkPhysicalDeviceMemoryProperties;
typedef struct {
    int sType;
    void *pNext;
    uint64_t heapBudget[1], heapUsage[1];
} VkPhysicalDeviceMemoryBudgetPropertiesEXT;
typedef struct {
    int sType;
    void *pNext;
    VkPhysicalDeviceMemoryProperties memoryProperties;
} VkPhysicalDeviceMemoryProperties2;
typedef void (*PFN_vkGetPhysicalDeviceMemoryProperties2)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2 *);

#define MiB (UINT64_C(1) << 20)
#define clock_gettime_nsec_np(clock) (now_ns)
static const VkPhysicalDeviceMemoryProperties g_memp = {
    .memoryHeapCount = 1,
    .memoryHeaps = {{.size = 8192 * MiB, .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT}},
};
static const int g_budget_ext = 1;
static VkPhysicalDevice g_pdev;
static uint64_t g_vram_bytes, now_ns, budget_now, used_now;
static unsigned queries;

static uint64_t headroom = 32 * MiB;
#define NVMTL_VRAM_HEADROOM headroom
uint64_t nvmtl_vk_vram_bytes(void) { return g_memp.memoryHeaps[0].size; }

static void get_budget(VkPhysicalDevice device, VkPhysicalDeviceMemoryProperties2 *properties)
{
    (void)device;
    VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget = properties->pNext;
    properties->memoryProperties = g_memp;
    budget->heapBudget[0] = budget_now;
    budget->heapUsage[0] = used_now;
    queries++;
}
static PFN_vkGetPhysicalDeviceMemoryProperties2 pvkGetPhysicalDeviceMemoryProperties2 = get_budget;
"""

checks = r"""
static void release(uint64_t bytes)
{
    (void)bytes;
    RELEASE_CALL;
}

static void setup(uint64_t used)
{
    now_ns += 100000000;
    budget_now = 512 * MiB;
    used_now = used * MiB;
    queries = 0;
    nvmtl_vk_vram_wall0(0, NULL, NULL, NULL, NULL);
}

static int check(const char *name, uint64_t want, int rejected, unsigned snapshots)
{
    uint64_t free_bytes;
    const int gate = nvmtl_vk_vram_wall0(want * MiB, &free_bytes, NULL, NULL, NULL);
    const int ok = gate == rejected && queries == snapshots;
    printf("%s %s (gate %d, %llu MiB free, %u snapshots)\n",
           ok ? "ok" : "FAIL", name, gate, (unsigned long long)(free_bytes / MiB), queries);
    return !ok;
}

int main(void)
{
    int failures = 0;
    setup(384);
    used_now -= 64 * MiB;
    release(64 * MiB);
    failures += check("a released heap can make the next allocation fit", 112, 0, 2);

    setup(400);
    nvmtl_vk_budget_charge(16 * MiB);
    used_now = 352 * MiB;
    budget_now = 448 * MiB;
    release(64 * MiB);
    failures += check("an old heap free cannot erase new allocation charges", 72, 1, 2);
    failures += check("a still-full budget does not query the device again", 72, 1, 2);

    setup(320);
    used_now -= 8 * MiB;
    release(8 * MiB);
    failures += check("an allocation that already fits uses the cached budget", 64, 0, 1);
    // A new process with 400 MiB physically free gets a 360 MiB NVK budget.
    // Its low usage must not collapse the headroom to just 20 MiB.
    headroom = 1024 * MiB;
    now_ns += 100000000;
    budget_now = 360 * MiB;
    used_now = 0;
    queries = 0;
    failures += check("a new client cannot take the last 324 MiB in one burst", 324, 1, 1);
    failures += check("the portion above the shared guard is usable", 132, 0, 1);
    nvmtl_vk_budget_charge(128 * MiB);
    failures += check("small allocations respect the same guard", 8, 1, 1);

    now_ns += 100000000;
    budget_now = 4320 * MiB;
    used_now = 4000 * MiB;
    queries = 0;
    failures += check("a large client's original guard is unchanged", 80, 0, 1);
    failures += check("a large client keeps its full 240 MiB guard", 81, 1, 1);
    headroom = 16 * MiB;
    failures += check("a smaller explicit guard wins", 304, 0, 1);
    headroom = 0;
    failures += check("zero still disables the guard", 320, 0, 1);
    headroom = 1024 * MiB;
    if (nvmtl_vk_headroom_eff(360 * MiB, 0) != headroom) failures++;

    now_ns += 100000000;
    budget_now = used_now = 0;
    queries = 0;
    failures += check("an exhausted measured heap cannot fall back to estimated space", 1, 1, 1);
    return failures != 0;
}
""".replace("RELEASE_CALL", free_call)

with tempfile.TemporaryDirectory(prefix="nvmtl-budget-release-") as tmp:
    probe = Path(tmp) / "probe.c"
    binary = Path(tmp) / "probe"
    heap_index = (definition("nvmtl_vk_vram_heap_index")
                  if "static int nvmtl_vk_vram_heap_index(void)\n{" in text else "")
    probe.write_text("\n".join([preamble, accounting, heap_index, definition("nvmtl_vk_headroom_eff"),
                               definition("nvmtl_vk_vram_budget_snapshot"),
                               definition("nvmtl_vk_vram_wall0"), checks]))
    subprocess.run([
        "clang", "-std=c11", "-Wall", "-Wextra", "-Werror",
        "-I", str(repo / "plugin"),
        str(probe), "-o", str(binary),
    ], check=True)
    sys.exit(subprocess.run([str(binary)]).returncode)
