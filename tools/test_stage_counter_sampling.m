// Does a pass descriptor's counter attachment resolve to a sane GPU timestamp?
// The device now claims MTLCounterSamplingPointAtStageBoundary, which makes UE's Metal RHI enable
// timestamp render queries. If a sample never lands, UE would wait on a query that cannot resolve,
// so the claim has to be backed by values that arrive and advance.
//
// Build and run on a supported card (needs a GPU, so run_all_tests leaves it to the build step):
//   clang -fobjc-arc -O1 -o /tmp/test_stage_counter_sampling tools/test_stage_counter_sampling.m -framework Metal -framework Foundation -framework IOKit
//   /tmp/test_stage_counter_sampling
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <stdio.h>

static NSString *src(void) {
    return @"#include <metal_stdlib>\nusing namespace metal;\n"
            "vertex float4 vs(uint v [[vertex_id]]) { float2 q = float2(float((v<<1)&2), float(v&2)); return float4(q*2.0-1.0,0,1); }\n"
            "fragment float4 fs() { float4 c = float4(0.3,0.5,0.7,1); for (int k=0;k<64;++k) c = sqrt(abs(c)+1e-4)*1.0009; return c; }\n"
            "kernel void write_value(device uint *out [[buffer(0)]]) { *out = 41; }\n";
}

static id<MTLDevice> test_device(void)
{
    const char *plugin = getenv("NM_TEST_PLUGIN");
    if (!plugin) return MTLCreateSystemDefaultDevice();
    if (!dlopen(plugin, RTLD_NOW | RTLD_LOCAL)) {
        fprintf(stderr, "%s\n", dlerror()); return nil;
    }
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
    if (!svc) return nil;
    id<MTLDevice> device = ((id(*)(id, SEL, mach_port_t))objc_msgSend)(
        [NSClassFromString(@"NVMTLDevice") alloc], NSSelectorFromString(@"initWithAcceleratorPort:"), svc);
    IOObjectRelease(svc);
    return device;
}

static int check_samples(id<MTLCounterSampleBuffer> buffer, NSUInteger start, const char *pass)
{
    NSData *resolved = [buffer resolveCounterRange:NSMakeRange(start, 2)];
    if (resolved.length != 2 * sizeof(MTLCounterResultTimestamp)) {
        printf("FAIL %s: expected two results, got %zu bytes\n", pass, (size_t)resolved.length);
        return 1;
    }
    const MTLCounterResultTimestamp *t = resolved.bytes;
    const uint64_t a = t[0].timestamp, b = t[1].timestamp;
    const BOOL ok = a != 0 && a != MTLCounterErrorValue && b != MTLCounterErrorValue && b > a;
    printf("%s %s: %llu -> %llu\n", ok ? "ok" : "FAIL", pass, (unsigned long long)a, (unsigned long long)b);
    return !ok;
}
int main(void) {
    @autoreleasepool {
        id<MTLDevice> d = test_device();
        if (!d) { fprintf(stderr, "no device\n"); return 2; }
        printf("stage boundary supported: %s\n", [d supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] ? "YES" : "no");
        printf("timestamp frequency: %llu Hz\n", (unsigned long long)d.queryTimestampFrequency);

        MTLCounterSampleBufferDescriptor *sd = [MTLCounterSampleBufferDescriptor new];
        sd.counterSet = d.counterSets.firstObject;
        sd.sampleCount = 12;
        sd.storageMode = MTLStorageModeShared;
        NSError *e = nil;
        id<MTLCounterSampleBuffer> sb = [d newCounterSampleBufferWithDescriptor:sd error:&e];
        if (!sb) { printf("FAIL sample buffer: %s\n", e.description.UTF8String ?: "?"); return 3; }

        id<MTLLibrary> l = [d newLibraryWithSource:src() options:nil error:&e];
        if (!l) { printf("FAIL library: %s\n", e.description.UTF8String ?: "?"); return 3; }
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [l newFunctionWithName:@"vs"];
        pd.fragmentFunction = [l newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> pso = [d newRenderPipelineStateWithDescriptor:pd error:&e];
        if (!pso) { printf("FAIL pipeline: %s\n", e.description.UTF8String ?: "?"); return 3; }

        MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                      width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tex = [d newTextureWithDescriptor:td];
        id<MTLCommandQueue> q = [d newCommandQueue];

        id<MTLComputePipelineState> computePSO = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"write_value"] error:&e];
        id<MTLBuffer> buffer = [d newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        if (!tex || !q || !computePSO || !buffer) return 4;

        int fails = 0;
        for (int round = 0; round < 3; round++) {
            MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            MTLRenderPassSampleBufferAttachmentDescriptor *render = rp.sampleBufferAttachments[0];
            render.sampleBuffer = sb;
            render.startOfVertexSampleIndex = 0;
            render.endOfVertexSampleIndex = MTLCounterDontSample;
            render.startOfFragmentSampleIndex = MTLCounterDontSample;
            render.endOfFragmentSampleIndex = 1;

            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
            [enc setRenderPipelineState:pso];
            for (int i = 0; i < 20; i++) [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            [enc endEncoding];

            rp.sampleBufferAttachments[0] = nil;
            render = rp.sampleBufferAttachments[3];
            render.sampleBuffer = sb;
            render.startOfVertexSampleIndex = 2;
            render.endOfVertexSampleIndex = MTLCounterDontSample;
            render.startOfFragmentSampleIndex = MTLCounterDontSample;
            render.endOfFragmentSampleIndex = 3;
            // The parallel pass is clear-only. The parent still owns stage samples and must take the end sample.
            id<MTLParallelRenderCommandEncoder> parallel = [cb parallelRenderCommandEncoderWithDescriptor:rp];
            [parallel endEncoding];

            MTLComputePassDescriptor *cp = [MTLComputePassDescriptor new];
            cp.sampleBufferAttachments[0].sampleBuffer = sb;
            cp.sampleBufferAttachments[0].startOfEncoderSampleIndex = 4;
            cp.sampleBufferAttachments[0].endOfEncoderSampleIndex = 5;
            id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoderWithDescriptor:cp];
            cp.sampleBufferAttachments[0].endOfEncoderSampleIndex = 10;
            [compute setComputePipelineState:computePSO];
            [compute setBuffer:buffer offset:0 atIndex:0];
            [compute dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
            [compute endEncoding];

            MTLBlitPassDescriptor *bp = [MTLBlitPassDescriptor new];
            bp.sampleBufferAttachments[1].sampleBuffer = sb;
            bp.sampleBufferAttachments[1].startOfEncoderSampleIndex = 6;
            bp.sampleBufferAttachments[1].endOfEncoderSampleIndex = 7;
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoderWithDescriptor:bp];
            [blit sampleCountersInBuffer:sb atSampleIndex:8 withBarrier:YES];
            [blit fillBuffer:buffer range:NSMakeRange(4, buffer.length - 4) value:0xA5];
            [blit sampleCountersInBuffer:sb atSampleIndex:9 withBarrier:YES];
            [blit endEncoding];

            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted || *(uint32_t *)buffer.contents != 41) {
                printf("FAIL command buffer: %s\n", cb.error.description.UTF8String ?: "?"); return 5;
            }
            fails += check_samples(sb, 0, "render attachment");
            fails += check_samples(sb, 2, "parallel clear attachment");
            fails += check_samples(sb, 4, "compute attachment");
            fails += check_samples(sb, 6, "blit attachment");
            fails += check_samples(sb, 8, "explicit blit samples");
        }
        printf("%s\n", fails ? "FAIL" : "PASS");
        return fails ? 1 : 0;
    }
}
