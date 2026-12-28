// clang -fobjc-arc -O2 tools/test_nvk_ampere_sweep.m -framework Foundation -framework Metal -o /tmp/test_nvk_ampere_sweep
// Check both cache policies against an independent integer stencil. Changing
// height and using an indirect grid also exercise the neutral dispatch root.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

int main(void) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError *error = nil;
    NSString *source =
        @"#include <metal_stdlib>\nusing namespace metal;\n"
         "kernel void stencil(const device uint *a [[buffer(0)]], device uint *b [[buffer(1)]],"
         " const device uint *aux [[buffer(2)]], uint2 p [[thread_position_in_grid]],"
         " uint2 grid [[threadgroups_per_grid]]) {"
         " uint i = p.y * 1024 + p.x;"
         " b[i] = (a[i]*17u ^ a[i^1u]*123u ^ a[i^1024u]*7u) + p.y*11u + p.x + grid.y + aux[i];"
         "}";
    id<MTLLibrary> lib = [dev newLibraryWithSource:source options:nil error:&error];
    if (!lib || !queue) { NSLog(@"%@", error); return 1; }
    id<MTLComputePipelineState> pipeline =
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"stencil"] error:&error];
    if (!pipeline) { NSLog(@"%@", error); return 1; }

    enum { width = 1024, rows = 544, count = rows * width, bytes = count * sizeof(uint32_t) };
    uint32_t *ref[2] = {calloc(count, sizeof(uint32_t)), calloc(count, sizeof(uint32_t))};
    if (!ref[0] || !ref[1]) return 1;
    id<MTLBuffer> field[2];
    for (unsigned k = 0; k < 2; k++) {
        for (unsigned i = 0; i < count; i++) ref[k][i] = (i * 2654435761u) ^ (k * 222u);
        field[k] = [dev newBufferWithBytes:ref[k] length:bytes options:MTLResourceStorageModeShared];
    }
    id<MTLBuffer> aux = [dev newBufferWithBytes:ref[0] length:bytes options:MTLResourceStorageModeShared];
    const unsigned heights[] = {544, 544, 544, 524, 524, 232, 524, 256, 540, 540, 540, 544};
    const uint32_t indirect[] = {width / 64, 232 / 2, 1};
    id<MTLBuffer> args = [dev newBufferWithBytes:indirect length:sizeof indirect options:MTLResourceStorageModeShared];
    if (!field[0] || !field[1] || !aux || !args) return 1;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:pipeline];
    [enc setBuffer:aux offset:0 atIndex:2];
    const MTLSize threads = MTLSizeMake(64, 2, 1);
    for (unsigned pass = 0; pass < sizeof heights / sizeof heights[0]; pass++) {
        unsigned src = pass & 1, dst = src ^ 1, h = heights[pass];
        [enc setBuffer:field[src] offset:0 atIndex:0];
        [enc setBuffer:field[dst] offset:0 atIndex:1];
        if (h == 232)
            [enc dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:threads];
        else
            [enc dispatchThreadgroups:MTLSizeMake(width / 64, h / 2, 1) threadsPerThreadgroup:threads];
        for (unsigned i = 0; i < h * width; i++) {
            const uint32_t *a = ref[src];
            ref[dst][i] = (a[i]*17u ^ a[i^1u]*123u ^ a[i^width]*7u)
                        + (i / width)*11u + (i % width) + h/2 + i*2654435761u;
        }
    }
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 1; }
    for (unsigned k = 0; k < 2; k++) {
        const uint32_t *got = field[k].contents;
        for (unsigned i = 0; i < count; i++) {
            if (got[i] == ref[k][i]) continue;
            fprintf(stderr, "field %u [%u,%u] got %u expected %u\n",
                    k, i % width, i / width, got[i], ref[k][i]);
            return 1;
        }
        free(ref[k]);
    }
    puts("PASS: direct and indirect stencil dispatches with an auxiliary field");
    return 0;
} }
