#!/usr/bin/env python3
"""Run the WindowServer keep cache with a controlled clock and timer."""
import pathlib
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
source = (root / 'plugin/NVMTLDevice.m').read_text()


def extract(start, end):
    pos = source.index(start)
    return source[pos:source.index(end, pos)]


fixture = r'''
#import <Foundation/Foundation.h>
#include <os/lock.h>
#include <assert.h>
#include <unistd.h>
#define nvlog(...) ((void)0)
@interface NVMTLTexture : NSObject {
@public struct { size_t alloc; } _i;
}
@end
@implementation NVMTLTexture
@end
static uint64_t now_ns;
static dispatch_block_t timer;
static void schedule(dispatch_block_t block) { assert(!timer); timer = [block copy]; }
static void fire(void) { dispatch_block_t block = timer; assert(block); timer = nil; block(); }
#define clock_gettime_nsec_np(clock) now_ns
#define dispatch_after(when, queue, block) schedule(block)
'''
cache = (extract('@interface NVMTLWskEntry', '@implementation NVMTLDevice') +
         extract('static uint64_t nvmtl_ic_env_u64(', 'static int nvmtl_ic_on(') +
         extract('#define NVMTL_WSK_SLOTS', 'static int nvmtl_surface_image_create('))
checks = r'''
static NVMTLTexture *insert(size_t size) {
    NVMTLTexture *t = [NVMTLTexture new];
    t->_i.alloc = size;
    nvmtl_wsk_put(t);
    return t;
}
int main(void) { @autoreleasepool {
    setenv("NVMTL_WS_PRIVATE_KEEP_MS", "400", 1);
    setenv("NVMTL_WS_PRIVATE_KEEP_MB", "1", 1);
    const size_t half = 512 * 1024;
    insert(half * 3);
    assert(!timer && !g_wsk_bytes);
    NVMTLTexture *first = insert(half);
    now_ns = 100 * NSEC_PER_MSEC;
    insert(half);
    now_ns = 150 * NSEC_PER_MSEC;
    nvmtl_wsk_touch(first);
    now_ns = 200 * NSEC_PER_MSEC;
    insert(half);
    assert(g_wsk_bytes == 2 * half && timer);
    assert(g_wsk[0]->backing == first);
    now_ns = 550 * NSEC_PER_MSEC;
    fire();
    assert(g_wsk_bytes == half && timer);
    now_ns = 1000 * NSEC_PER_MSEC;
    fire();
    assert(!g_wsk_bytes && !timer && !g_wsk_purge_pending);
    insert(half);
    assert(timer && g_wsk_bytes == half);
    puts("PASS: allocation budget, staggered idle eviction, timer rearming");
} }
'''
with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory)
    (path / 'test.m').write_text(fixture + cache + checks)
    subprocess.run(['clang', '-fobjc-arc', '-O1', '-framework', 'Foundation',
                    str(path / 'test.m'), '-o', str(path / 'test')], check=True)
    subprocess.run([str(path / 'test')], check=True)
