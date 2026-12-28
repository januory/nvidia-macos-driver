/*
 * NullMoth NVIDIA driver for macOS
 * SPDX-License-Identifier: GPL-3.0-only
 */

// Included by NVMTLObjects.m. Hold at most three already verified dispatches
// in one serial compute encoder. setBuffer/setBytes can replace all bindings
// between them, so save offsets as well as buffers. The command buffer owns
// bound resources and its setBytes ring until completion.
@interface NVMTLConvBlock : NSObject {
@public
    unsigned count;
    uint32_t p[7]; // width, height, channels, expanded channels, depthwise rows, activation, zero
    NVMTLComputePipelineState *ps[3];
    MTLSize grid[3];
    nvk_dispatch_arg args[3][8];
    NVMTLBuffer *tmp[2], *src, *constants;
    size_t base;
}
@end
@implementation NVMTLConvBlock
@end

static nvk_dispatch_arg nvmtl_block_arg(NVMTLComputeCommandEncoder *e, unsigned i) {
    return (nvk_dispatch_arg){ &e->_baObj[i]->_b, e->_baOff[i], i };
}

static void nvmtl_block_save(NVMTLComputeCommandEncoder *e, NVMTLComputePipelineState *ps,
                             MTLSize grid, unsigned nar) {
    NVMTLConvBlock *b = e->_nvcBlock;
    unsigned s = b->count++;
    b->ps[s] = ps;
    b->grid[s] = grid;
    nvk_dispatch_arg *a = b->args[s];
    for (unsigned i = 0; i < nar; ++i) a[i] = nvmtl_block_arg(e, i);
    if (s != 1) a[nar++] = nvmtl_block_arg(e, 23);
    a[nar++] = nvmtl_block_arg(e, 29);
    if (s != 1) a[nar] = (nvk_dispatch_arg){ &b->constants->_b, b->base + s * 128, 30 };
    [e->_cb->_resources addObject:e->_baObj[s == 2 ? 4 : 3]];
}

static BOOL nvmtl_block_point(NVMTLComputeCommandEncoder *e, NVMTLComputePipelineState *ps,
                              MTLSize grid, int ep, unsigned nar, const uint32_t *kp, const uint32_t *cp) {
    NVMTLConvBlock *b = e->_nvcBlock;
    const uint32_t ci = cp[32], co = cp[33], w = cp[40], h = cp[41];
    if (nar != (b ? 5 : 4) || e->_baN[23] != 4 || e->_baN[29] != 4 ||
        e->_baLen[23] != e->_nvcKPLen || e->_baLen[29] != 272 ||
        kp[9] != ci || kp[29] != co || kp[69] != co || e->_cb->_stTwins.count) return NO;
    NVMTLBuffer *out = e->_baObj[nar - 1];
    if (out->_b.map || out->_b.sysmem) return NO;
    for (unsigned i = 0; i < nar; i++) {
        const nvk_buffer *v = &e->_baObj[i]->_b;
        if (e->_baN[i] != 2 || !v->buf || v->bind_lost || v->imported || (e->_baOff[i] & 15)) return NO;
    }
    if (!b) {
        // A trial immediately after the reference warms shared input in L2.
        // Loading overlapping halo tiles over PCIe can lose on a cold image.
        if (e->_baObj[0]->_b.map || e->_baObj[0]->_b.sysmem) return NO;
        const uint64_t pixels = (uint64_t)w * h;
        if ((ci != 24 && ci != 32) || co != ci * 6 || ep < 0 || ep > 2 ||
            pixels < (ci == 24 ? 2000 : 4096) || pixels > (4u << 20) / co || !out->_subHeap ||
            e->_e78Concurrent || nvmtl_hz_mode() || !nvmtl_nvconv_timed() || getenv("NVMTL_NVCONV_DUMP")) return NO;
        b = [NVMTLConvBlock new];
        b->constants = nvmtl_bytes_ring(e->_cb, 800, &b->base);
        if (!b->constants) return NO;
        uint8_t *data = (uint8_t *)b->constants->_b.map + b->base;
        *(uint32_t *)data = 256 | ep;
        *(uint32_t *)(data + 256) = 256;
        b->p[0] = w; b->p[1] = h; b->p[2] = ci; b->p[3] = co; b->p[5] = ep;
        b->src = e->_baObj[0]; b->tmp[0] = out;
        e->_nvcBlock = b;
    } else {
        if (b->count != 2 || ep || w != b->p[0] || h != b->p[1] || ci != b->p[3] || co != b->p[2] ||
            kp[68] != 1 || kp[89] != co || e->_baObj[0] != b->tmp[1] || e->_baOff[0] != b->args[1][3].offset ||
            e->_baObj[3] != b->src || e->_baOff[3] != b->args[0][0].offset) return NO;
    }
    nvmtl_block_save(e, ps, grid, nar);
    return YES;
}

static BOOL nvmtl_block_dw(NVMTLComputeCommandEncoder *e, NVMTLComputePipelineState *ps,
                           MTLSize grid, const uint32_t *p) {
    NVMTLConvBlock *b = e->_nvcBlock;
    NVMTLBuffer *out = e->_baObj[3];
    if (b->count != 1 || e->_ps->_dwMode != NVMTL_DW_TILE1 || p[0] != b->p[0] || p[1] != b->p[1] ||
        p[3] != b->p[3] || e->_baObj[0] != b->tmp[0] || e->_baOff[0] != b->args[0][3].offset ||
        !out->_subHeap || out->_b.map || out->_b.sysmem) return NO;
    b->tmp[1] = out; b->p[4] = p[35];
    nvmtl_block_save(e, ps, grid, 4);
    return YES;
}

static void nvmtl_block_issue(NVMTLComputeCommandEncoder *e, NVMTLComputePipelineState *ps, MTLSize grid,
                              unsigned tx, unsigned ty, const nvk_dispatch_arg *args, unsigned n) {
    const uint32_t threads[] = { (uint32_t)grid.width * tx, (uint32_t)grid.height * ty, (uint32_t)grid.depth };
    const uint32_t tg[] = { tx, ty, 1 };
    [e nvmtlE78Barrier:NO];
    nvmtl_dispatch_context(e->_cb, ps);
    nvmtl_vk_cmd_dispatch_buffers(&e->_cb->_c, &ps->_p, threads, tg, args, n);
}

static void nvmtl_block_replay(NVMTLComputeCommandEncoder *e, NVMTLConvBlock *b) {
    const unsigned nargs[] = {7, 5, 8};
    for (unsigned s = 0; s < b->count; s++)
        nvmtl_block_issue(e, b->ps[s], b->grid[s], s == 1 ? 16 : 128, s == 1 ? 8 : 1, b->args[s], nargs[s]);
}

static BOOL nvmtl_block_overlap(nvk_dispatch_arg a, unsigned na, nvk_dispatch_arg b, unsigned nb) {
    return a.buffer->buf == b.buffer->buf ||
           (a.buffer->mem == b.buffer->mem &&
            nvmtl_dw_overlap(a.buffer->moff + a.offset, na, b.buffer->moff + b.offset, nb));
}

static BOOL nvmtl_block_try(NVMTLComputeCommandEncoder *e, NVMTLConvBlock *b) {
    // A missing consumer or a still-live intermediate makes both intermediate
    // writes observable. The projection may reuse the retired expansion range.
    if (b->count != 3 || ![b->tmp[0] isAliasable] || ![b->tmp[1] isAliasable]) return NO;
    const uint32_t w = b->p[0], h = b->p[1], c = b->p[2], k = b->p[3], n = w*h*c, nk = w*h*k;
    nvk_dispatch_arg *x = b->args[0], *d = b->args[1], *y = b->args[2];
    nvk_dispatch_arg a[] = { x[0], x[1], x[2], d[1], d[2], y[1], y[2], y[4], { &b->constants->_b, b->base + 512, 8 } };
    const uint32_t sizes[] = { n, c*k, k, 9*k, k, k*c, c };
    uint32_t mapped = 0;
    if (nvmtl_block_overlap(d[3], nk, y[4], n)) return NO;
    for (unsigned i = 0; i < 7; i++) {
        if (nvmtl_block_overlap(x[3], nk, a[i], sizes[i]) || nvmtl_block_overlap(d[3], nk, a[i], sizes[i]) ||
            nvmtl_block_overlap(y[4], n, a[i], sizes[i])) return NO;
        if (a[i].buffer->map || a[i].buffer->sysmem) mapped |= 1u << i;
        a[i].index = i;
    }
    a[7].index = 7;
    id<MTLDevice> dev = e->_cb.device;
    // On a GA104, a grid with at most two groups per SM benefits from
    // processing two slices in parallel. Bigger grids prefer smaller groups.
    const MTLSize grid = MTLSizeMake((w+7)/8, (h+3)/4, 1);
    const BOOL wide = c == 24 && grid.width * grid.height <= 92;
    const uint32_t threads = wide ? 256 : 128;
    static NVMTLComputePipelineState *kernels[2];
    static dispatch_once_t compile[2];
    dispatch_once(&compile[wide], ^{
        id<MTLFunction> f = [g_nvc_lib newFunctionWithName:wide ? @"nvconv_block_wide" : @"nvconv_block"];
        if (f) kernels[wide] = (NVMTLComputePipelineState *)[dev newComputePipelineStateWithFunction:f error:NULL];
    });
    NVMTLComputePipelineState *kernel = kernels[wide];
    static NSMutableDictionary *results;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ results = [NSMutableDictionary new]; });
    if (!kernel) return NO;
    const uint32_t shape[] = { w, h, c, b->p[4], b->p[5], mapped };
    NSData *key = [NSData dataWithBytes:shape length:sizeof shape];
    NSNumber *decision;
    @synchronized (results) {
        decision = results[key];
        if (!decision) {
            if (results.count >= 64) return NO;
            results[key] = @NO;
        }
    }
    if (decision && !decision.boolValue) return NO;
    memcpy((uint8_t *)b->constants->_b.map + a[8].offset, b->p, sizeof b->p);
    if (decision) {
        nvmtl_block_issue(e, kernel, grid, threads, 1, a, 9);
        return YES;
    }

    // Compare against the three selected kernels, leaving the caller's output
    // intact. Only opt in on a bit-exact match and a measured win.
    MTLCounterSampleBufferDescriptor *td = NVMTL_SINCE(10.15, MTLCounterSampleBufferDescriptor *, [MTLCounterSampleBufferDescriptor new], nil);
    if (@available(macOS 10.15, *)) {
        td.counterSet = nvmtl_timestamp_counter_set(); td.sampleCount = 4; td.storageMode = MTLStorageModeShared;
    }
    id<MTLCounterSampleBuffer> times = td ? [dev newCounterSampleBufferWithDescriptor:td error:NULL] : nil;
    NVMTLBuffer *scratch = [dev newBufferWithLength:n * sizeof(float) options:MTLResourceStorageModePrivate];
    NVMTLBuffer *matches = [dev newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
    if (!times || !scratch || scratch->_b.map || scratch->_b.sysmem || !matches.contents) return NO;
    *(uint32_t *)matches.contents = 0;
    [e->_cb->_resources addObject:scratch];
    [e->_cb->_resources addObject:matches];
    // The component pipelines are already hot. Pay the fused pipeline's
    // first-use cost once outside the timed interval, on the same scratch.
    a[7].buffer = &scratch->_b; a[7].offset = 0;
    nvmtl_block_issue(e, kernel, grid, threads, 1, a, 9);
    [e sampleCountersInBuffer:times atSampleIndex:0 withBarrier:YES];
    nvmtl_block_replay(e, b);
    [e sampleCountersInBuffer:times atSampleIndex:1 withBarrier:YES];
    [e sampleCountersInBuffer:times atSampleIndex:2 withBarrier:YES];
    nvmtl_block_issue(e, kernel, grid, threads, 1, a, 9);
    [e sampleCountersInBuffer:times atSampleIndex:3 withBarrier:YES];
    uint32_t *dims = (uint32_t *)((uint8_t *)b->constants->_b.map + b->base + 768);
    dims[4] = w; dims[5] = h; dims[7] = c;
    nvk_dispatch_arg cmp[] = { { y[4].buffer, y[4].offset, 0 }, { &scratch->_b, 0, 1 }, { &matches->_b, 0, 2 },
                               { &b->constants->_b, b->base + 768, 29 } };
    nvmtl_block_issue(e, g_dw_compare, MTLSizeMake((n/4 + 127)/128, 1, 1), 128, 1, cmp, 4);
    [e->_cb addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        if (cb.status != MTLCommandBufferStatusCompleted || cb.error) return;
        NSData *ts = [times resolveCounterRange:NSMakeRange(0, 4)];
        if (ts.length != 4 * sizeof(uint64_t)) return;
        const uint64_t *t = ts.bytes;
        uint32_t same = *(const uint32_t *)matches.contents;
        BOOL use = nvmtl_dw_accept(same, n, t);
        if (use) @synchronized (results) { results[key] = @YES; }
        nvlog("nvconv: block %s %ux%ux%u %u/%u vectors, separate %llu fused %llu",
              use ? "verified" : "kept separate", w, h, c, same, n/4, t[1]-t[0], t[3]-t[2]);
    }];
    return YES;
}

static void nvmtl_block_flush(NVMTLComputeCommandEncoder *e) {
    NVMTLConvBlock *b = e->_nvcBlock;
    e->_nvcBlock = nil;
    if (!nvmtl_block_try(e, b)) nvmtl_block_replay(e, b);
}
