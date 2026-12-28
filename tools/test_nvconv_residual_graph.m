// clang -fobjc-arc -O2 tools/test_nvconv_residual_graph.m -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -o /tmp/test_nvconv_graph
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

static MPSGraphTensorData *tensor(id<MTLBuffer> buffer, NSArray *shape) {
    return [[MPSGraphTensorData alloc] initWithMTLBuffer:buffer shape:shape dataType:MPSDataTypeFloat32];
}

// The middle block is eligible for fusion when the graph can retire both
// intermediates. Request one as an extra graph output to exercise fallback.
static int check(id<MTLCommandQueue> q, unsigned width, unsigned height, unsigned c, BOOL expose) {
    unsigned k = 6*c, n = width*height*c;
    MPSGraph *g = [MPSGraph new];
    NSArray *shape = @[@1,@(height),@(width),@(c)];
    NSArray *expand = @[@1,@1,@(c),@(k)], *depth = @[@3,@3,@(k),@1], *project = @[@1,@1,@(k),@(c)];
    MPSGraphTensor *x = [g placeholderWithShape:shape dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *ew = [g placeholderWithShape:expand dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *dw = [g placeholderWithShape:depth dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *pw = [g placeholderWithShape:project dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *eb = [g placeholderWithShape:@[@(k)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphTensor *pb = [g placeholderWithShape:@[@(c)] dataType:MPSDataTypeFloat32 name:nil];
    MPSGraphConvolution2DOpDescriptor *point = [MPSGraphConvolution2DOpDescriptor
        descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1 groups:1
        paddingStyle:MPSGraphPaddingStyleTF_SAME dataLayout:MPSGraphTensorNamedDataLayoutNHWC
        weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    MPSGraphDepthwiseConvolution2DOpDescriptor *filter = [MPSGraphDepthwiseConvolution2DOpDescriptor
        descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1
        paddingLeft:0 paddingRight:0 paddingTop:0 paddingBottom:0 paddingStyle:MPSGraphPaddingStyleTF_SAME
        dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
    MPSGraphTensor *lo = [g constantWithScalar:0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *hi = [g constantWithScalar:6 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *y = x, *middle = nil;
    for (int i = 0; i < 3; i++) {
        MPSGraphTensor *shortcut = y;
        y = [g convolution2DWithSourceTensor:y weightsTensor:ew descriptor:point name:nil];
        y = [g additionWithPrimaryTensor:y secondaryTensor:eb name:nil];
        y = [g clampWithTensor:y minValueTensor:lo maxValueTensor:hi name:nil];
        y = [g depthwiseConvolution2DWithSourceTensor:y weightsTensor:dw descriptor:filter name:nil];
        y = [g additionWithPrimaryTensor:y secondaryTensor:eb name:nil];
        y = [g clampWithTensor:y minValueTensor:lo maxValueTensor:hi name:nil];
        if (i == 1) middle = y;
        y = [g convolution2DWithSourceTensor:y weightsTensor:pw descriptor:point name:nil];
        y = [g additionWithPrimaryTensor:y secondaryTensor:pb name:nil];
        y = [g additionWithPrimaryTensor:y secondaryTensor:shortcut name:nil];
    }
    // Identity filters with exactly representable bias and both clamp edges.
    const float bias = 1.f/128.f;
    id<MTLCommandBuffer> upload = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [upload blitCommandEncoder];
    id<MTLBuffer> params[4];
    const unsigned count[] = {c*k, 9*k, k*c, k};
    for (unsigned i = 0; i < 4; i++) {
        id<MTLBuffer> buf = [q.device newBufferWithLength:count[i]*sizeof(float) options:MTLResourceStorageModeShared];
        if (!buf.contents) return 1;
        float *p = buf.contents;
        memset(p,0,buf.length);
        for (unsigned j = 0; j < (i < 3 ? c : k); j++) {
            if (i == 0) p[j*k+j] = 1;
            if (i == 1) p[4*k+j] = 1;
            if (i == 2) p[j*c+j] = 1;
            if (i == 3) p[j] = bias;
        }
        params[i] = [q.device newBufferWithLength:buf.length options:MTLResourceStorageModePrivate];
        if (!params[i]) return 1;
        [blit copyFromBuffer:buf sourceOffset:0 toBuffer:params[i] destinationOffset:0 size:buf.length];
    }
    [blit endEncoding]; [upload commit]; [upload waitUntilCompleted];
    id<MTLBuffer> in = [q.device newBufferWithLength:n*sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLBuffer> out = [q.device newBufferWithLength:in.length options:MTLResourceStorageModeShared];
    id<MTLBuffer> saved = [q.device newBufferWithLength:6*in.length options:MTLResourceStorageModeShared];
    if (upload.error || !in.contents || !out.contents || !saved.contents) return 1;
    NSDictionary *feeds = @{x:tensor(in,shape), ew:tensor(params[0],expand), dw:tensor(params[1],depth),
                            pw:tensor(params[2],project), eb:tensor(params[3],@[@(k)]), pb:tensor(params[3],@[@(c)])};
    NSMutableDictionary *results = [@{y:tensor(out,shape)} mutableCopy];
    if (expose) results[middle] = tensor(saved,@[@1,@(height),@(width),@(k)]);
    for (unsigned step = 0; step < 8; step++) @autoreleasepool {
        for (unsigned j = 0; j < n; j++) ((float *)in.contents)[j] = ((int)((j+step)%113)-40)/8.f;
        if (expose) memset(saved.contents,255,saved.length);
        MPSCommandBuffer *cb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        id<MTLCommandBuffer> first = cb.rootCommandBuffer;
        [g encodeToCommandBuffer:cb feeds:feeds targetOperations:nil resultsDictionary:results executionDescriptor:nil];
        [cb commit]; [cb waitUntilCompleted];
        if (first.error || cb.error) { NSLog(@"%@",first.error ?: cb.error); return 1; }
        for (unsigned j = 0; j < n; j++) {
            float v = ((float *)in.contents)[j];
            for (unsigned i = 0; i < 3; i++) {
                float a = fminf(6,fmaxf(0,v+bias));
                float b = fminf(6,a+bias);
                if (expose && i == 1) {
                    float *row = (float *)saved.contents + (j/c)*k + j%c;
                    if (row[0] != b) return 2;
                    for (unsigned u = 1; u < 6; u++) if (row[u*c] != bias) return 3;
                }
                v += b+bias;
            }
            if (((float *)out.contents)[j] != v) return 4;
        }
    }
    return 0;
}

int main(void) { @autoreleasepool {
    id<MTLCommandQueue> q = [MTLCreateSystemDefaultDevice() newCommandQueue];
    if (!q) return 1;
    for (int expose = 0; expose < 2; expose++) @autoreleasepool {
        int rc = check(q,64,36,24,expose);
        if (!rc) rc = check(q,80,80,32,expose);
        if (rc) { fprintf(stderr,"residual graph failed (expose=%d, check=%d)\n",expose,rc); return 1; }
    }
    puts("PASS MPSGraph residual blocks with private and visible intermediate results");
    return 0;
} }
