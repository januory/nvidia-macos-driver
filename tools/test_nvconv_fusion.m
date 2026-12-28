// clang -fobjc-arc -O2 tools/test_nvconv_fusion.m -framework Metal -framework Foundation -o /tmp/test_nvconv_fusion
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../plugin/nvconv_lib.h"

static int finish(id<MTLCommandBuffer> cb, id<MTLComputeCommandEncoder> e) {
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status == MTLCommandBufferStatusCompleted) return 0;
    NSLog(@"%@", cb.error);
    return 1;
}

// Compare every output bit with three dispatches. Mixed signs, nonzero biases
// and fractional weights exercise padded edges and the two-part FP16 unpack.
static int block(id<MTLCommandQueue> q, id<MTLComputePipelineState> __strong *ps,
                 unsigned w, unsigned h, unsigned c, unsigned rows, unsigned act, BOOL wide) {
    const unsigned k = 6*c, m = w*h;
    const unsigned count[] = {m*c, c*k, k, 9*k, k, k*c, c, m*c, m*k, m*k, m*c};
    id<MTLBuffer> b[11];
    for (unsigned i = 0; i < 11; ++i) {
        b[i] = [q.device newBufferWithLength:count[i]*sizeof(float) options:MTLResourceStorageModeShared];
        if (!b[i].contents) return 1;
        float *data = b[i].contents;
        for (unsigned j = 0; j < count[i]; ++j) {
            int x = (int)((j*193487u + (j>>2)*2389567u) % 991) - 481;
            data[j] = i < 7 ? x / ((i==1 || i==3 || i==5) ? 2450.f : 210.f) : -(float)i;
        }
    }
    const uint32_t p[] = {w,h,c,k,rows,act,0}, dp[36] = {w,h,1,k,w,h,1,k,[35]=rows};
    const unsigned slots[][8] = {{0,1,2,8}, {8,3,4,9}, {9,5,6,0,7}, {0,1,2,3,4,5,6,10}};
    const unsigned nargs[] = {4,4,5,8};
    const MTLSize grid[] = {
        MTLSizeMake((m+31)/32,(k+31)/32,1), MTLSizeMake((k+31)/32,(w+7)/8,h),
        MTLSizeMake((m+31)/32,(c+31)/32,1), MTLSizeMake((w+7)/8,(h+3)/4,1)
    };
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    for (unsigned i = 0; i < 4; ++i) {
        [e setComputePipelineState:ps[i == 3 && wide ? 5 : i]];
        for (unsigned j = 0; j < nargs[i]; ++j) [e setBuffer:b[slots[i][j]] offset:0 atIndex:j];
        if (i == 3) [e setBytes:p length:sizeof p atIndex:8];
        else if (i == 1) [e setBytes:dp length:sizeof dp atIndex:29];
        else {
            const unsigned ci = i ? k : c, co = i ? c : k;
            const uint32_t kp[132] = {[8]=1,ci,ci*w,0,[28]=1,co,ci*co,0,[68]=1,co,co*w,0,[88]=1,co,co*w,0};
            const uint32_t cp[68] = {[32]=ci,co,1,1,1,1,w,h,w,h,0,0,0,0,1,1,1,1};
            const uint32_t variant = 256 | (i ? 0 : act);
            [e setBytes:kp length:sizeof kp atIndex:23];
            [e setBytes:cp length:sizeof cp atIndex:29];
            [e setBytes:&variant length:sizeof variant atIndex:30];
        }
        [e dispatchThreadgroups:grid[i] threadsPerThreadgroup:i==1 ? MTLSizeMake(16,8,1) : MTLSizeMake(i == 3 && wide ? 256 : 128,1,1)];
    }
    if (finish(cb,e)) return 1;
    if (!memcmp(b[7].contents, b[10].contents, b[7].length)) return 0;
    fprintf(stderr, "block mismatch %ux%ux%u rows %u activation %u\n", w,h,c,rows,act);
    return 1;
}

// One nonzero coefficient per output channel gives an exact CPU oracle for
// all nine taps, the 16 subpixel locations, and every padded boundary.
static int upscale(id<MTLCommandQueue> q, id<MTLComputePipelineState> ps, unsigned act) {
    const unsigned count[] = {48*48*64, 9*64*1024, 1024, 192*192*64};
    id<MTLBuffer> b[4];
    float *v[4];
    for (unsigned i = 0; i < 4; ++i) {
        b[i] = [q.device newBufferWithLength:count[i]*sizeof(float) options:MTLResourceStorageModeShared];
        if (!(v[i] = b[i].contents)) return 1;
        memset(v[i], i == 3 ? 255 : 0, b[i].length);
    }
    for (unsigned i = 0; i < count[0]; ++i) v[0][i] = (int)(i % 127) - 63;
    for (unsigned co = 0; co < 1024; ++co) {
        v[1][((co%9)*64 + (co*13)%64)*1024 + co] = 0.5f;
        v[2][co] = co / 128.f;
    }
    const uint32_t kp[112] = {[8]=1,64,48*64,0,[28]=1,1024,64*1024,3*64*1024,[68]=1,64,192*64,0};
    const uint32_t cp[68] = {[32]=64,1024,3,3,1,1,48,48,48,48,0,0,UINT32_MAX,UINT32_MAX,1,1,1,1};
    const uint32_t variant = 4*256 + act;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:ps];
    for (unsigned i = 0; i < 4; i++) [e setBuffer:b[i] offset:0 atIndex:i];
    [e setBytes:kp length:sizeof kp atIndex:23];
    [e setBytes:cp length:sizeof cp atIndex:29];
    [e setBytes:&variant length:sizeof variant atIndex:30];
    [e dispatchThreadgroups:MTLSizeMake(72,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    if (finish(cb,e)) return 1;
    for (unsigned i = 0; i < count[3]; ++i) {
        unsigned x = i/64%192, y = i/64/192;
        unsigned co = (y%4*4 + x%4)*64 + i%64;
        unsigned sx = x/4 + co%3 - 1, sy = y/4 + co%9/3 - 1;
        float expected = v[2][co];
        if (sx < 48 && sy < 48) expected += v[0][(sy*48+sx)*64 + (co*13)%64] * 0.5f;
        if (act == 2) expected = fminf(6, fmaxf(0, expected));
        if (act == 6 && co < 64) expected += v[0][(y/4*48 + x/4)*64 + co];
        if (v[3][i] != expected) {
            fprintf(stderr, "up4[%u] activation %u got %g expected %g\n", i,act,v[3][i],expected);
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
    if (!q || !lib) { NSLog(@"%@",error); return 1; }
    NSArray *names = @[@"nvconvm4_p", @"nvconv_dw_tile1", @"nvconvm5_p", @"nvconv_block", @"nvconvm4_up4", @"nvconv_block_wide"];
    id<MTLComputePipelineState> ps[6];
    for (unsigned i = 0; i < names.count; ++i) {
        id<MTLFunction> f = [lib newFunctionWithName:names[i]];
        ps[i] = f ? [dev newComputePipelineStateWithFunction:f error:&error] : nil;
        if (!ps[i]) { NSLog(@"%@ %@",names[i],error); return 1; }
    }
    for (unsigned act = 0; act < 3; ++act) @autoreleasepool {
        if (block(q,ps,64,36,24,8,act,YES) || block(q,ps,82,78,32,6,act,NO) ||
            block(q,ps,62,38,24,4,act,YES) || block(q,ps,64,64,24,6,act,NO)) return 1;
        if (upscale(q,ps[4],act == 1 ? 6 : act)) return 1;
    }
    puts("PASS fused residual blocks and 4x depth-to-space");
    return 0;
} }
