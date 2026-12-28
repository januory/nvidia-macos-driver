// clang -fobjc-arc -O2 tools/test_nvconv_depthwise.m -framework Metal -framework Foundation -o /tmp/test_nvconv_depthwise
// Run on NVMTL. Exercise the shipped metallib independently of the MPS pipeline matcher.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include "../plugin/nvconv_lib.h"

// Indices into the row-major 3x3 patch, in the order reduced by MPS.
// Do not contract separately rounded products on the stride-2 loop path.
static float tiled_sum(const float a[9], const float w[9], unsigned stride, unsigned row, unsigned live) {
#pragma clang fp contract(off)
    static const unsigned first[] = {4,1,7,5,2,8,3,0,6}, full[] = {3,0,6,4,1,7,5,2,8};
    static const unsigned even[] = {1,2,0,5,8,4,7,3,6}, tail[] = {1,2,0,4,5,7,8,3,6};
    float sum = 0;
    unsigned start = 0;
    const unsigned *order = row ? full : first;
    if (stride == 2) {
        bool loop = row >= 4 || live < 4;
        order = loop ? tail : even;
        if (loop || !row) {
            sum = (a[1]*w[1] + a[2]*w[2]) + a[0]*w[0];
            start = 3;
        }
    } else if (row == 2 || (row && live != 4 && live != 8)) {
        float col[3] = {0};
        for (unsigned j = 0; j < 9; j++) {
            unsigned k = row == 1 ? full[j] : j;
            col[k%3] = fmaf(a[k], w[k], col[k%3]);
        }
        return (col[1] + col[0]) + col[2];
    }
    for (unsigned j = start; j < 9; j++) {
        unsigned k = order[j];
        sum = fmaf(a[k], w[k], sum);
    }
    return sum;
}

static int check(id<MTLCommandQueue> queue, id<MTLComputePipelineState> conv, id<MTLComputePipelineState> compare,
                 unsigned w, unsigned h, unsigned c, unsigned stride, unsigned d, unsigned rows) {
    const unsigned ow = w / stride, oh = h / stride, n = ow * oh * c;
    const uint32_t params[36] = { w,h,1,c, ow,oh,1,c, stride-1,stride-1,0,0,
                                  3,3,1,0, stride,stride,1,0, d,d,1,0, [29]=1, [35]=rows };
    const unsigned counts[] = { w*h*c, 9*c, c, n, n };
    id<MTLBuffer> buffers[5];
    float *p[5];
    for (unsigned i = 0; i < 5; i++) {
        buffers[i] = [queue.device newBufferWithLength:(counts[i] + 8) * sizeof(float) options:MTLResourceStorageModeShared];
        if (!buffers[i].contents) return 1;
        p[i] = (float *)buffers[i].contents + 4;
        for (int j = -4; j < (int)counts[i] + 4; j++) p[i][j] = -999.0f;
    }
    for (unsigned i = 0; i < w*h*c; i++) p[0][i] = ((i*1111u % 113) - 48.f) / 11.f;
    for (unsigned i = 0; i < 9*c; i++) p[1][i] = ((i*41u % 241) - 106.f) / 176.f;
    for (unsigned i = 0; i < c; i++) p[2][i] = (i%17 - 5.f) / 8.f;
    for (unsigned y = 0; y < oh; y++) for (unsigned x = 0; x < ow; x++) for (unsigned k = 0; k < c; k++) {
        float sum = 0, a[9] = {0}, weights[9];
        for (unsigned r = 0; r < 3; r++) for (unsigned j = 0; j < 3; j++) {
            unsigned ix = stride * x + j * d, iy = stride * y + r * d;
            if (stride == 1) { ix -= d; iy -= d; }
            unsigned t = r*3 + j;
            weights[t] = p[1][t*c + k];
            if (ix < w && iy < h) a[t] = p[0][(iy*w + ix)*c + k];
            if (!rows) sum = fmaf(a[t], weights[t], sum);
        }
        if (rows) sum = tiled_sum(a, weights, stride, y % rows, MIN(rows, oh - y + y % rows));
        p[4][(y*ow + x)*c + k] = fminf(6, fmaxf(0, sum + p[2][k]));
    }
    const unsigned channels = c / (rows || stride == 1 ? 2 : 4), tiles = rows ? ow : ow / (stride == 1 ? 4 : 2);
    const unsigned tx = rows ? 16 : 32, ty = 128 / tx;
    id<MTLBuffer> matches = [queue.device newBufferWithLength:4 options:MTLResourceStorageModeShared];
    if (!matches.contents) return 1;
    for (unsigned corrupt = 0; corrupt <= 1; corrupt++) {
        if (corrupt) ((uint8_t *)p[4])[n * sizeof(float) - 1] ^= 1;
        *(uint32_t *)matches.contents = 0;
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:conv];
        for (unsigned i = 0; i < 4; i++) [e setBuffer:buffers[i] offset:16 atIndex:i];
        [e setBytes:params length:sizeof params atIndex:29];
        [e dispatchThreadgroups:MTLSizeMake((channels + tx-1)/tx, (tiles + ty-1)/ty, oh)
          threadsPerThreadgroup:MTLSizeMake(tx,ty,1)];
        [e setComputePipelineState:compare];
        [e setBuffer:buffers[3] offset:16 atIndex:0];
        [e setBuffer:buffers[4] offset:16 atIndex:1];
        [e setBuffer:matches offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake((n/4 + 127)/128,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted || *(uint32_t *)matches.contents != n/4 - corrupt ||
            (!corrupt && memcmp(p[3]-4, p[4]-4, buffers[3].length))) {
            NSLog(@"depthwise %ux%ux%u s%u d%u, matches %u, corrupted %u, %@", w,h,c,stride,d,
                  *(uint32_t *)matches.contents, corrupt, cb.error);
            return 1;
        }
    }
    return 0;
}

int main(void) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    NSError *error = nil;
    dispatch_data_t data = dispatch_data_create(nvconv_metallib, nvconv_metallib_len, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
    id<MTLLibrary> lib = [dev newLibraryWithData:data error:&error];
    if (!q || !lib) { NSLog(@"%@", error); return 1; }
    id<MTLComputePipelineState> ps[5];
    NSArray *names = @[@"nvconv_dw_dilated", @"nvconv_dw_stride2", @"nvconv_dw_compare",
                       @"nvconv_dw_tile1", @"nvconv_dw_tile2"];
    for (unsigned i = 0; i < names.count; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
        ps[i] = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!ps[i]) { NSLog(@"%@ %@", names[i], error); return 1; }
    }
    if (check(q,ps[0],ps[2],32,18,384,1,2,0) || check(q,ps[0],ps[2],32,18,576,1,2,0) ||
        check(q,ps[0],ps[2],32,18,960,1,4,0) || check(q,ps[1],ps[2],128,72,96,2,1,0) ||
        check(q,ps[0],ps[2],24,15,96,1,2,0) || check(q,ps[1],ps[2],44,34,96,2,1,0) ||
        check(q,ps[3],ps[2],128,72,32,1,1,6) || check(q,ps[3],ps[2],64,36,144,1,1,8) ||
        check(q,ps[3],ps[2],32,18,192,1,1,4) || check(q,ps[4],ps[2],64,36,144,2,1,4) ||
        check(q,ps[4],ps[2],160,160,144,2,1,6)) return 1;
    puts("PASS depthwise FP32, borders, offsets, partial groups and bitwise comparison");
    return 0;
} }
