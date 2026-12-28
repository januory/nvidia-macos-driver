// clang -fobjc-arc -O2 tools/test_nvk_sm86_compute.m -framework Foundation -framework Metal -o /tmp/test_nvk_sm86_compute
// Run with NVMTL_PROCESS_ENV=1 MESA_SHADER_CACHE_DISABLE=true NAK_DEBUG=print
// to inspect the array lowering, scratch stores and non-temporal accesses.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *source =
    @"#include <metal_stdlib>\nusing namespace metal;\n"
     "kernel void table_map(const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]],"
     " const device uint *lut [[buffer(2)]], uint i [[thread_position_in_grid]]) {"
     " uint p = in[i]; uint v = 0;\n"
     " #pragma unroll\n"
     " for (uint j = 0; j < 12; ++j) v = v*33u + lut[(p >> (2*j)) & 4095u];"
     " out[i] = v; }\n"
     "kernel void private_stack(const device uint *in [[buffer(0)]], device uint *out [[buffer(1)]],"
     " const device uint *lut [[buffer(2)]], uint i [[thread_position_in_grid]]) {"
     " uint p = in[i], v = 0; uint keys[3] = {p, p ^ 17u, p + 61u}; uint stack[32];"
     " uint n = 0;\n#pragma clang loop unroll(disable)\n"
     " for (uint j = 0; j < (p & 31u) + 1; ++j) {"
     "   uint a = lut[(j + i) & 4095u]; uint k = keys[a % 3u];"
     "   if (k & 1) { stack[n] = v; v = a; } else { stack[n] = a; }"
     "   v += k; ++n;"
     " }\n#pragma clang loop unroll(disable)\n"
     " while (n) v = v*33u + stack[--n];"
     " out[i] = v; }\n";

static uint32_t reference(unsigned which, unsigned i, uint32_t p, const uint32_t *lut)
{
    uint32_t v = 0;
    if (which == 0) {
        for (unsigned j = 0; j < 12; j++)
            v = v * 33u + lut[(p >> (2*j)) & 4095u];
    } else {
        uint32_t stack[32], keys[] = {p, p ^ 17u, p + 61u};
        unsigned n = (p & 31u) + 1;
        for (unsigned j = 0; j < n; j++) {
            uint32_t a = lut[(i + j) & 4095u], k = keys[a % 3];
            stack[j] = (k & 1) ? v : a;
            v = ((k & 1) ? a : v) + k;
        }
        while (n) v = v * 33u + stack[--n];
    }
    return v;
}

int main(void) { @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source options:nil error:&error];
    if (!queue || !lib) { NSLog(@"%@", error); return 1; }

    enum { count = 65536 };
    id<MTLBuffer> in = [device newBufferWithLength:count*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [device newBufferWithLength:count*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> lut = [device newBufferWithLength:4096*4 options:MTLResourceStorageModeShared];
    if (!in || !out || !lut) return 1;
    uint32_t *p = in.contents, *values = lut.contents, *got = out.contents;
    for (unsigned i = 0; i < count; i++) p[i] = i * 2654435761u;
    for (unsigned i = 0; i < 4096; i++) values[i] = (i * 2246822519u) ^ (i >> 2);

    NSArray *names = @[@"table_map", @"private_stack"];
    for (unsigned k = 0; k < names.count; k++) {
        id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:
            [lib newFunctionWithName:names[k]] error:&error];
        if (!pipeline) { NSLog(@"%@", error); return 1; }
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:in offset:0 atIndex:0];
        [enc setBuffer:out offset:0 atIndex:1];
        [enc setBuffer:lut offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(count / 128, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 1; }
        for (unsigned i = 0; i < count; i++) {
            uint32_t expected = reference(k, i, p[i], values);
            if (got[i] != expected) {
                NSLog(@"%@[%u] got %u expected %u", names[k], i, got[i], expected);
                return 1;
            }
        }
        NSLog(@"PASS %@ on %@", names[k], device.name);
    }
    return 0;
} }
