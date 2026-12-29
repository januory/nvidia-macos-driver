// clang -O2 -fobjc-arc tools/test_nvk_vertex_ssbo.m -framework Foundation -framework Metal -o /tmp/vertex_ssbo
// Run on NVMTL with robust buffer access. Repeat with NVMTL_PROCESS_ENV=1
// NVMTL_NO_WIDE_VERTEX=1 to compare against component-by-component reads.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static NSString *source(void) {
    // Enough independent constant fields to exercise the dual vertex pipeline.
    NSMutableString *s = [NSMutableString stringWithString:
        @"#include <metal_stdlib>\nusing namespace metal;\nstruct Params {"];
    for (int i = 0; i < 40; i++) [s appendFormat:@"float4 a%d; ", i];
    [s appendString:@"}; struct Records { float4 item[3]; }; struct V { float4 p [[position]]; float4 v; };\n"
        "vertex V vs(uint id [[vertex_id]], constant Params &u [[buffer(3)]],"
        " const device Records &records [[buffer(7)]]) {"
        " float4 v = records.item[uint(u.a0.x)] + records.item[uint(u.a1.x) + 1u];"];
    for (int i = 0; i < 40; i++) [s appendFormat:@"v += u.a%d;", i];
    [s appendString:@"return V{float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1), v}; }\n"
        "fragment float4 fs(V in [[stage_in]]) { return in.v; }"];
    return s;
}

int main(void) { @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (![device isKindOfClass:NSClassFromString(@"NVMTLDevice")] || getenv("NVMTL_NO_ROBUST")) {
        fprintf(stderr, "Requires NVMTL with default buffer robustness\n");
        return 77;
    }
    NSError *error = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source() options:nil error:&error];
    if (!lib) { NSLog(@"%@", error); return 1; }
    MTLRenderPipelineDescriptor *desc = [MTLRenderPipelineDescriptor new];
    desc.vertexFunction = [lib newFunctionWithName:@"vs"];
    desc.fragmentFunction = [lib newFunctionWithName:@"fs"];
    desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA32Float;
    id<MTLRenderPipelineState> pipeline = [device newRenderPipelineStateWithDescriptor:desc error:&error];
    if (!pipeline) { NSLog(@"%@", error); return 2; }

    // Both indices depend on shader inputs and share a single byte bound.
    // Leave 0..8 words after record 0, including an aligned binding offset.
    const unsigned lanes[] = {4, 1, 4, 2, 0, 3, 4, 0, 8, 5, 6, 7, 8, 0, 8, 4};
    enum { width = sizeof lanes / sizeof *lanes };
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float
                                                                      width:width height:1 mipmapped:NO];
    td.usage = MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> target = [device newTextureWithDescriptor:td];
    MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture = target;
    pass.colorAttachments[0].loadAction = MTLLoadActionClear;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
    float params[160];
    for (unsigned i = 0; i < 160; i++) params[i] = 1;
    id<MTLBuffer> u = [device newBufferWithBytes:params length:sizeof params options:0];
    id<MTLCommandQueue> queue = [device newCommandQueue];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:pass];
    [e setRenderPipelineState:pipeline];
    [e setVertexBuffer:u offset:0 atIndex:3];
    for (unsigned x = 0; x < width; x++) {
        float words[16];
        for (unsigned j = 0; j < 16; j++) words[j] = 100 * x + j + 1;
        unsigned off = (x & 2) ? 16 : 0;
        id<MTLBuffer> b = [device newBufferWithBytes:words length:off + 16 + 4 * lanes[x] options:0];
        if (!b) return 3;
        [e setViewport:(MTLViewport){x,0,1,1,0,1}];
        [e setVertexBuffer:b offset:off atIndex:7];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { NSLog(@"%@", cb.error); return 4; }
    float pixels[width][4];
    [target getBytes:pixels bytesPerRow:sizeof pixels fromRegion:MTLRegionMake2D(0,0,width,1) mipmapLevel:0];
    for (unsigned x = 0; x < width; x++) for (unsigned j = 0; j < 4; j++) {
        const unsigned first = 100 * x + ((x & 2) ? 9 : 5) + j;
        float expected = 40 + (j < lanes[x] ? first : 0) + (j + 4 < lanes[x] ? first + 4 : 0);
        if (pixels[x][j] != expected) {
            fprintf(stderr, "x=%u lane=%u expected %g got %g\n", x, j, expected, pixels[x][j]);
            return 5;
        }
    }
    puts("PASS: full and partial vertex records, zero-fill and binding offsets");
    return 0;
} }
