// Run both embedded tensor-core tiles on a Metal device with simdgroup matrices.
// clang -fobjc-arc -O1 tools/test_nvconv_pointwise.m -framework Metal -framework Foundation -o /tmp/test_nvconv_pointwise
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include "../plugin/nvconv_lib.h"

// Exercise every vector tail, padded rows and tiles crossing the image boundary.
// Use small integral values so every product and partial sum is exact.
static int check(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps, unsigned form,
                 unsigned rows, unsigned cin, unsigned cout, unsigned kw,
                 unsigned ep, unsigned resStride, unsigned shuffle) {
    const unsigned tile = kw == 1 && shuffle == 1 ? 32 : 64;
    const unsigned sx = cin + 1, sw = cout + 3, sy = cout + 1;
    const unsigned sr = cout * resStride + 1;
    const unsigned counts[] = { rows * sx, kw * cin * sw, cout, rows * sr };
    id<MTLBuffer> buffers[5];
    float *p[5];
    for (unsigned i = 0; i < form; i++) {
        unsigned count = i == form - 1 ? rows * sy : counts[i];
        buffers[i] = [q.device newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
        p[i] = buffers[i].contents;
        if (!p[i]) return 1;
        for (unsigned j = 0; j < count; j++) p[i][j] = i == form - 1 ? -9999.0f : (int)((j * 13 + i) % 7) - 3;
    }
    uint32_t kp[132] = {0}, cp[68] = {0}, epi = ep | (shuffle << 8);
    cp[32] = cin; cp[33] = cout;
    cp[35] = cp[36] = cp[37] = cp[39] = cp[41] = cp[46] = cp[47] = cp[48] = cp[49] = 1;
    cp[34] = kw;
    cp[44] = -(kw / 2);
    cp[38] = cp[40] = rows;
    kp[8] = kp[28] = 1;
    kp[9] = sx; kp[29] = sw; kp[30] = cin * sw;
    if (form == 5) { kp[68] = resStride; kp[69] = sr; }
    const unsigned oc = cout / (shuffle * shuffle);
    kp[20 * (form - 1) + 8] = 1;
    kp[20 * (form - 1) + 9] = shuffle == 1 ? sy : oc;
    kp[20 * (form - 1) + 10] = rows * shuffle * oc;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ps];
    for (unsigned i = 0; i < form; i++) [e setBuffer:buffers[i] offset:0 atIndex:i];
    [e setBytes:kp length:sizeof kp atIndex:23];
    [e setBytes:cp length:sizeof cp atIndex:29];
    [e setBytes:&epi length:sizeof epi atIndex:30];
    [e dispatchThreadgroups:MTLSizeMake((rows + tile - 1) / tile, (cout + 31) / 32, 1)
      threadsPerThreadgroup:MTLSizeMake(tile * 4, 1, 1)];
    [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 1; }
    for (unsigned r = 0; r < rows; r++) for (unsigned c = 0; c < sy; c++) {
        float expect = -9999.0f;
        unsigned index = r * sy + c;
        if (c < cout) {
            expect = form >= 4 ? p[2][c] : 0;
            for (unsigned j = 0; j < kw; j++) {
                const unsigned x = r + j - kw / 2;
                if (x >= rows) continue;
                for (unsigned k = 0; k < cin; k++)
                    expect += p[0][x * sx + k] * p[1][(j * cin + k) * sw + c];
            }
            if (ep == 1 || ep == 2) expect = fmaxf(0, expect);
            if (ep == 2) expect = fminf(6, expect);
            if (form == 5) expect += p[3][r * sr + c * resStride];
            if (shuffle != 1) {
                unsigned sub = c / oc;
                index = ((sub / shuffle * rows + r) * shuffle + sub % shuffle) * oc + c % oc;
            }
        } else if (shuffle != 1) {
            index = rows * cout + r;
        }
        float got = p[form - 1][index];
        if (got != expect) {
            fprintf(stderr, "form %u kw%u M%u K%u N%u [%u,%u] got %g expected %g\n", form, kw, rows, cin, cout, r, c, got, expect);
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
    if (!lib || !q) { NSLog(@"%@", error); return 1; }
    for (unsigned form = 3; form <= 5; form++) {
        NSString *name = [NSString stringWithFormat:@"nvconvm%u_p", form];
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!ps) { NSLog(@"%@ %@", name, error); return 1; }
        if (check(q, ps, form, 32, 32, 64, 1, 0, 1, 1) || check(q, ps, form, 1, 1, 1, 1, 0, 1, 1)) return 1;
        for (unsigned k = 16; k < 20; k++) for (unsigned n = 32; n < 36; n++) @autoreleasepool {
            for (unsigned ep = 0; ep <= 2; ep++)
                if (check(q, ps, form, 33, k, n, 1, ep, 1, 1)) return 1;
        }
        if (form == 5 && check(q, ps, form, 35, 17, 34, 1, 2, 2, 1)) return 1;
        // The spatial variant has twice as many simdgroups. Cover the lower
        // half of its tile, both column halves, padding and partial tiles.
        name = [NSString stringWithFormat:@"nvconvm%u_s", form];
        fn = [lib newFunctionWithName:name];
        ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&error] : nil;
        if (!ps) { NSLog(@"%@ %@", name, error); return 1; }
        if (check(q, ps, form, 64, 16, 32, 3, 0, 1, 1) || check(q, ps, form, 81, 19, 49, 3, 0, 1, 1)) return 1;
        // Fused 4x depth-to-space must use the spatial output mapping even for 1x1 filters.
        if (form == 4 && check(q, ps, form, 48, 64, 1024, 1, 1, 1, 4)) return 1;
    }
    puts("PASS pointwise, activation, strided residual, spatial and depth-to-space convolutions");
    return 0;
} }
