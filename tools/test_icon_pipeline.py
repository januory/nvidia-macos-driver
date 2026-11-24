#!/usr/bin/env python3
"""Exercise the production AIR checks and logging gate without requiring a GPU."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]
lib = (root / 'plugin/NVMTLLibraryLoad.m').read_text()
dev = (root / 'plugin/NVMTLDevice.m').read_text()


def section(src, start, end):
    return src[src.index(start):src.index(end, src.index(start))]


source = r'''
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#include <assert.h>
#define NVMTL_RELEASE 1
@interface NVMTLFunction : NSObject {
@public NSString *_air, *_stage, *_fname, *_specName;
}
@end
@implementation NVMTLFunction
@end
static int parses, hashes, logging;
static NSDictionary *nvmtl_air_names(NVMTLFunction *fn) {
    parses++;
    return @{@"args":@{@"buffer:5":fn->_air}, @"access":@{@"buffer:5":@"read"}};
}
static NSDictionary *nvmtl_function_reflection(id f) {
    return @{@"bindings":@[@{@"kind":@"Buffer", @"metal_index":@5, @"address_space":@2, @"access":@"ReadOnly"}]};
}
static int nvmtl_process_env_on(void) { return logging; }
static uint32_t nvmtl_function_spv_fnv(id f) { hashes++; return 9; }
static uint64_t nvmtl_function_air_key(id f) { hashes++; return 11; }
static void nvlog_every(const char *fmt, ...) {}
''' + section(lib, 'static char kNVMTLGLUniformIndex;', 'static void nvmtl_gl_uniform_inherit') + section(
    lib, 'BOOL nvmtl_air_reads_function_table(NSString *air)\n{', '// Whether a function needs linking'
) + section(dev, 'static void nvmtl_pipeline_key_log(id f,', '- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:') + r'''
int main(void) { @autoreleasepool {
    NVMTLFunction *f = [NVMTLFunction new];
    f->_stage = @"fragment"; f->_air = @"define void @primitive_image_fragment()";
    assert(nvmtl_gl_uniform_index(f) == UINT32_MAX && parses == 0);
    nvmtl_pipeline_key_log(f, "fragment", NULL);
    assert(hashes == 0);
    logging = 1;
    nvmtl_pipeline_key_log(f, "fragment", NULL);
    nvmtl_pipeline_key_log(f, "fragment", NULL);
    assert(hashes == 2);
    f->_air = @"fs_uniform_buffer";
    assert(nvmtl_gl_uniform_index(f) == 5);
    f->_stage = @"vertex";
    assert(nvmtl_gl_uniform_index(f) == UINT32_MAX);
    f->_air = @"vs_uniform_buffer";
    assert(nvmtl_gl_uniform_index(f) == 5);
    f->_air = @"prefix_vs_uniform_buffer";
    assert(nvmtl_gl_uniform_index(f) == UINT32_MAX);
    f->_air = nil;
    objc_setAssociatedObject(f, &kNVMTLGLUniformIndex, @9, OBJC_ASSOCIATION_RETAIN);
    assert(nvmtl_gl_uniform_index(f) == 9);
    assert(!nvmtl_air_reads_function_table(nil));
    assert(!nvmtl_air_reads_function_table(@"unrelated_function_table"));
    for (NSString *token in @[@"@air.get_function_pointer_visible_function_table",
            @"@air.get_size_visible_function_table", @"@air.is_null_visible_function_table",
            @"@air.get_null_intersection_function_table", @"@air.set_buffer_intersection_function_table",
            @"@air.set_intersection_function_table", @"!\"air.visible_function_table\"",
            @"!\"air.intersection_function_table\""])
        assert(nvmtl_air_reads_function_table([@"prefix " stringByAppendingString:token]));
    return 0;
}}
'''
with tempfile.TemporaryDirectory() as directory:
    test = Path(directory) / 'test'
    subprocess.run(['xcrun', 'clang', '-fobjc-arc', '-x', 'objective-c', '-', '-framework', 'Foundation',
                    '-o', test], check=True, input=source, text=True)
    subprocess.run([test], check=True)
print('PASS icon shaders skip GL parsing and disabled hashes, GL slots and function tables still recognized')
