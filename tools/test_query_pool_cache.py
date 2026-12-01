#!/usr/bin/env python3
"""Query pool reuse preserves type/count and never returns an uncertain pool."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'plugin/nvmtl_vk.c'
src = path.read_text()
start = src.find('enum {\n    NVMTL_TSPOOL_MAX')
assert start >= 0, "no shared query pool cache"
cache = src[start:src.index('// Every caller of nvmtl_vk_cmd_begin', start)]
harness = r"""
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
enum {
    VK_SUCCESS,
    VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
    VK_QUERY_TYPE_OCCLUSION,
    VK_QUERY_TYPE_TIMESTAMP
};
typedef unsigned VkQueryPool;
typedef int VkResult;
typedef struct {
    uint32_t sType;
    void *next;
    uint32_t flags, queryType, queryCount, statistics;
} VkQueryPoolCreateInfo;
static int g_dev;
static unsigned created, destroyed;
static VkQueryPoolCreateInfo shapes[32];
static void nvlog(const char *fmt, ...) { (void)fmt; }
static VkResult pvkCreateQueryPool(int dev, const VkQueryPoolCreateInfo *info, void *alloc, VkQueryPool *out)
{
    (void)dev; (void)alloc;
    *out = ++created;
    shapes[*out] = *info;
    return VK_SUCCESS;
}
static void pvkDestroyQueryPool(int dev, VkQueryPool p, void *alloc)
{
    (void)dev; (void)p; (void)alloc;
    destroyed++;
}
""" + cache + r"""
int main(void)
{
    VkQueryPool time, counter, occ, extra, hit;
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_COMMAND_TIME, &time));
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_COUNTERS, &counter));
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_OCCLUSION, &occ));
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_COUNTERS, &extra));
    assert(shapes[time].queryCount == 2 && shapes[time].queryType == VK_QUERY_TYPE_TIMESTAMP);
    assert(shapes[counter].queryCount == 64 && shapes[counter].queryType == VK_QUERY_TYPE_TIMESTAMP);
    assert(shapes[occ].queryCount == 128 && shapes[occ].queryType == VK_QUERY_TYPE_OCCLUSION);
    nvmtl_query_pool_release(NVMTL_QUERY_COMMAND_TIME, time, 1);
    nvmtl_query_pool_release(NVMTL_QUERY_COUNTERS, counter, 1);
    nvmtl_query_pool_release(NVMTL_QUERY_OCCLUSION, occ, 1);
    nvmtl_query_pool_release(NVMTL_QUERY_COUNTERS, extra, 0);
    if (getenv("NVMTL_TSPOOL_KEEP")[0] == '0') {
        assert(destroyed == 4);
        return 0;
    }
    assert(destroyed == 2 && g_query_pool_count == 2);
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_COUNTERS, &hit) && hit == counter);
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_OCCLUSION, &hit) && hit != time && hit != occ);
    assert(!nvmtl_query_pool_acquire(NVMTL_QUERY_COMMAND_TIME, &hit) && hit == time);
    assert(g_query_pool_count == 0 && created == 5);
    return 0;
}
"""
with tempfile.TemporaryDirectory() as d:
    exe = Path(d) / 'query-cache'
    subprocess.run(['clang', '-xc', '-std=c11', '-Wall', '-Wextra', '-Werror', '-pthread', '-', '-o', str(exe)],
                   input=harness, text=True, check=True)
    for cap in ('2', '0'):
        subprocess.run([str(exe)], env=dict(os.environ, NVMTL_TSPOOL_KEEP=cap), check=True)
