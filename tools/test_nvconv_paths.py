#!/usr/bin/env python3
"""Exercise the production NVConv layout and staging decisions without a GPU."""
import pathlib
import re
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
# Regenerate with xcrun metal -mmacosx-version-min=15.0 -o nvconv.metallib
# plugin/nvconv.metal, then xxd -i nvconv.metallib below the header's license.
# The host SDK default can emit incompatible AIR for the embedded translator.
header = (root / 'plugin/nvconv_lib.h').read_text()
binary = bytes(int(x, 16) for x in re.findall(r'0x([0-9a-fA-F]{2})', header))
assert binary.startswith(b'MTLB') and b'apple-macosx15.' in binary
for operands in (3, 4, 5):
    assert f'nvconvm{operands}_p'.encode() in binary

for kernel in (b'nvconv_dw_dilated', b'nvconv_dw_stride2', b'nvconv_dw_tile1', b'nvconv_dw_tile2',
               b'nvconv_dw_compare', b'nvconvm4_up4', b'nvconv_block', b'nvconv_block_wide'):
    assert kernel in binary

source = (root / 'plugin/NVMTLObjects.m').read_text()
helpers = source[source.index('static BOOL nvmtl_nvconv_pointwise('):source.index('static int nvmtl_nvconv_try(')]
fixture = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
@interface NVMTLBuffer : NSObject {
@public struct { void *map; BOOL bar1, sparse; } _b;
}
@property NSUInteger length;
@end
@implementation NVMTLBuffer @end
@interface Dummy : NSObject
- (Dummy *)device;
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts;
@end
@implementation Dummy
- (Dummy *)device { return self; }
- (id)newBufferWithLength:(NSUInteger)n options:(MTLResourceOptions)opts {
    assert(opts == MTLResourceStorageModePrivate);
    NVMTLBuffer *b = [NVMTLBuffer new];
    b.length = n;
    return b;
}
@end
@interface NVMTLComputeCommandEncoder : NSObject {
@public NVMTLBuffer *_baObj[5], *_nvcStage;
    NSUInteger _baN[5], _baOff[5];
    Dummy *_cb;
}
@end
@implementation NVMTLComputeCommandEncoder @end
""" + helpers + r"""
int main(void) { @autoreleasepool {
    uint32_t cp[68] = {0}, kp[132] = {0};
    cp[34] = cp[35] = cp[37] = cp[46] = cp[47] = 1;
    cp[38] = cp[40] = 24;
    cp[39] = cp[41] = 17;
    for (int i = 0; i < 5; ++i) {
        kp[i*20+9] = 64;
        kp[i*20+10] = 24*64;
    }
    for (int n = 3; n <= 5; ++n) {
        assert(nvmtl_nvconv_pointwise(kp,cp,n));
        for (int i = 0; i < n; ++i) {
            if (i == 1 || (n >= 4 && i == 2)) continue;
            kp[i*20+10]++;
            assert(!nvmtl_nvconv_pointwise(kp,cp,n));
            kp[i*20+10]--;
        }
    }
    for (int i = 34; i <= 47; ++i) {
        if (i == 36 || i == 42 || i == 43) continue;
        cp[i]++;
        assert(!nvmtl_nvconv_pointwise(kp,cp,5));
        cp[i]--;
    }
    cp[32] = 64; cp[33] = 1024; cp[34] = cp[35] = 3; cp[36] = cp[37] = 1;
    cp[38] = cp[39] = cp[40] = cp[41] = 48;
    cp[44] = cp[45] = UINT32_MAX;
    cp[46] = cp[47] = cp[48] = cp[49] = 1;
    kp[9] = kp[69] = 64; kp[10] = 48*64; kp[70] = 192*64;
    kp[29] = 1024; kp[30] = 64*1024; kp[31] = 3*64*1024;
    assert(nvmtl_nvconv_up4(kp,cp,4,4));
    assert(!nvmtl_nvconv_up4(kp,cp,5,4) && !nvmtl_nvconv_up4(kp,cp,4,2));
    for (unsigned i = 32; i <= 49; ++i) {
        if (i == 42 || i == 43) continue;
        cp[i]++;
        assert(!nvmtl_nvconv_up4(kp,cp,4,4));
        cp[i]--;
    }
    const unsigned strides[] = {9, 10, 29, 30, 31, 69, 70};
    for (unsigned i = 0; i < sizeof strides / sizeof *strides; ++i) {
        kp[strides[i]]++;
        assert(!nvmtl_nvconv_up4(kp,cp,4,4));
        kp[strides[i]]--;
    }
    NVMTLComputeCommandEncoder *e = [NVMTLComputeCommandEncoder new];
    e->_cb = [Dummy new];
    NVMTLBuffer *b = [NVMTLBuffer new];
    e->_baObj[3] = b; e->_baN[3] = 2;
    assert(!nvmtl_nvconv_stage(e,3,8192,8192)); // private
    b->_b.map = kp;
    b->_b.bar1 = YES;
    assert(!nvmtl_nvconv_stage(e,3,8192,8192));
    b->_b.bar1 = NO; b->_b.sparse = YES;
    assert(!nvmtl_nvconv_stage(e,3,8192,8192));
    b->_b.sparse = NO;
    e->_cb = nil;
    assert(!nvmtl_nvconv_stage(e,3,8192,8192)); // allocation unavailable
    e->_cb = [Dummy new];
    assert(!nvmtl_nvconv_stage(e,3,8193,8192)); // holes in output
    assert(!nvmtl_nvconv_stage(e,3,UINT32_MAX,UINT32_MAX));
    e->_baOff[3] = 4;
    assert(!nvmtl_nvconv_stage(e,3,8192,8192));
    e->_baOff[3] = 16;
    NVMTLBuffer *stage = nvmtl_nvconv_stage(e,3,8192,8192);
    assert(stage.length == 32768 && nvmtl_nvconv_stage(e,3,4096,4096) == stage);
    assert(nvmtl_nvconv_stage(e,3,9000,9000).length == 36000);
    puts("PASS: 4x shuffle, pointwise layout, residual strides, private output staging and reuse");
} }
"""
with tempfile.TemporaryDirectory() as temp:
    path = pathlib.Path(temp)
    (path / 'test.m').write_text(fixture)
    subprocess.run(['xcrun', 'clang', '-fobjc-arc', '-O1', 'test.m', '-framework',
                    'Foundation', '-framework', 'Metal', '-o', 'test'], cwd=path, check=True)
    subprocess.run(['./test'], cwd=path, check=True)
