#!/usr/bin/env python3
"""Adjacent visibility results need one copy per query-pool page."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1] / "plugin"
objects, backend = map(Path, sys.argv[1:]) if len(sys.argv) == 3 else (
    root / "NVMTLObjects.m", root / "nvmtl_vk.c"
)
objects = objects.read_text()
backend = backend.read_text()
record = "typedef struct {\n    uint32_t query, offset;\n} nvmtl_visibility_record;"
assert record in objects, "visibility results have no batch resolver"
start = objects.index(record)
ordered = objects[start:objects.index("- (void)nvmtlVisibilityError:", start)]
start = backend.index("typedef struct nvmtl_occlusion_page {")
pages = backend[start:backend.index("int nvmtl_vk_cmd_alloc_occlusion", start)]
start = backend.index("int nvmtl_vk_cmd_copy_occlusion(")
copy = backend[start:backend.index("int nvmtl_vk_cmd_set_depth_clip", start)]
harness = r"""
#include <assert.h>
#include <stddef.h>
#include <stdint.h>
typedef int BOOL;
typedef unsigned VkQueryPool;
typedef unsigned VkBuffer;
enum { NVMTL_OCCLUSION_PAGE = 128,
       VK_QUERY_RESULT_64_BIT = 1, VK_QUERY_RESULT_WAIT_BIT = 2 };
typedef struct {
    unsigned cb, in_rp;
    uint32_t occlusion_count;
    void *occlusion_pages;
} nvk_cmdbuf;
typedef struct { unsigned buf; size_t size; } nvk_buffer;

static struct {
    unsigned pool, first, count;
    size_t offset;
} copies[8];
static unsigned ncopies, nfills, nbarriers;

static void pvkCmdCopyQueryPoolResults(unsigned cb, VkQueryPool pool, unsigned first,
                                      unsigned count, VkBuffer dst, size_t offset,
                                      unsigned stride, unsigned flags)
{
    assert(cb == 1 && dst == 2 && stride == 8);
    assert(flags == (VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    assert(ncopies < 8);
    copies[ncopies].pool = pool;
    copies[ncopies].first = first;
    copies[ncopies].count = count;
    copies[ncopies++].offset = offset;
}
static int nvmtl_vk_cmd_fill_buffer(nvk_cmdbuf *c, nvk_buffer *dst, size_t offset,
                                    size_t size, uint8_t value)
{
    assert(c->cb == 1 && dst->buf == 2 && offset == 48 && size == 16 && value == 0);
    nfills++;
    return 0;
}
static void nvmtl_vk_cmd_barrier(nvk_cmdbuf *c)
{
    assert(c->cb == 1);
    nbarriers++;
}
""" + pages + copy + ordered + r"""
int main(void)
{
    nvmtl_occlusion_page first = { NULL, 1, 0 };
    nvmtl_occlusion_page second = { &first, 2, NVMTL_OCCLUSION_PAGE };
    nvk_cmdbuf c = { 1, 0, 132, &second };
    nvk_buffer dst = { 2, 128 };
    const nvmtl_visibility_record results[] = {
        {124, 0}, {125, 8}, {126, 16}, {127, 24}, {128, 32}, {129, 40},
        {UINT32_MAX, 48}, {UINT32_MAX, 56}, {130, 64}, {131, 80}
    };
    assert(nvmtl_visibility_resolve_ordered(&c, &dst, results,
                                           sizeof(results) / sizeof(*results)) == 0);
    assert(ncopies == 4 && nfills == 1 && nbarriers == 1);
    assert(copies[0].pool == 1 && copies[0].first == 124 &&
           copies[0].count == 4 && copies[0].offset == 0);
    assert(copies[1].pool == 2 && copies[1].first == 0 &&
           copies[1].count == 2 && copies[1].offset == 32);
    assert(copies[2].first == 2 && copies[2].count == 1 && copies[2].offset == 64);
    assert(copies[3].first == 3 && copies[3].count == 1 && copies[3].offset == 80);

    const nvmtl_visibility_record repeated[] = {{0, 0}, {1, 0}};
    const nvmtl_visibility_record unordered[] = {{0, 8}, {1, 0}};
    assert(nvmtl_visibility_resolve_ordered(&c, &dst, repeated, 2) == 1);
    assert(nvmtl_visibility_resolve_ordered(&c, &dst, unordered, 2) == 1);
    assert(nvmtl_vk_cmd_copy_occlusion(&c, 131, 2, &dst, 0) < 0);
    assert(nvmtl_vk_cmd_copy_occlusion(&c, 131, 1, &dst, 1) < 0);
    assert(nvmtl_vk_cmd_copy_occlusion(&c, 130, 2, &dst, 120) < 0);
    assert(ncopies == 4 && nfills == 1 && nbarriers == 1);
}
"""
with tempfile.TemporaryDirectory() as directory:
    test = str(Path(directory) / "visibility")
    subprocess.run(
        ["clang", "-Werror", "-Wall", "-Wextra", "-std=c11", "-xc", "-", "-o", test],
        input=harness, text=True, check=True
    )
    subprocess.run([test], check=True)
