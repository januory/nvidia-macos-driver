// repro_vram_stutter.m - what does a frame pay when the card is full?
//
// The open-world fault hunt needed an application to reproduce a crash. This asks the performance
// question the same way: no Unreal, no editor, just the plugin's own pager under a workload whose
// memory is known exactly.
//
// The shape it reproduces is a camera turn. The pager (residency res2) moves cold private textures to
// system memory when an allocation needs VRAM, and moves them back when the renderer binds them again.
// Both moves are image copies: page-off copies run on the allocating thread inside the allocation, and
// page-on copies run from the pager queue after a bind sets the texture's want flag. So the harness
// does, in order:
//
//   pool     allocate and sample a set of textures once - the assets the camera used to look at
//   age      run empty frames until the pool is colder than the pager's cold threshold (600 ticks,
//            one tick per committed command buffer), so the pool is what LRU will evict
//   fill     allocate more textures one at a time, timing each allocation: the pressure that makes
//            the pager page the pool out to system memory
//   turn     sample the pool again, timing every frame: the page-on the camera turn pays
//
//   clang -arch x86_64 -fobjc-arc -O1 -framework Metal -framework Foundation \
//         -o /tmp/repro_vram_stutter tools/repro_vram_stutter.m
//   NVMTL_PROCESS_ENV=1 NVMTL_LOG_PATH=/tmp/stutter.log /tmp/repro_vram_stutter 4096 2048 40
//
// usage: repro_vram_stutter <pool_mb> <fill_mb> <turn_frames> [edge] [age_frames] [settle_frames] [gap_ms] [free_mb]
//
//   pool_mb      MB of RGBA8 textures in the pool (default 4096; 16 MB each at edge 2048)
//   fill_mb      MB of fresh textures allocated after the pool went cold (default 2048)
//   turn_frames  frames that sample the pool again (default 40)
//   edge         texture edge in pixels, power of two (default 2048 = 16 MB per RGBA8 texture)
//   age_frames   empty frames before the fill (default 650; the pager's cold threshold is 600 ticks)
//   settle_frames  empty frames between the fill and the turn (default 0; 650 lets the fill set go cold)
//   gap_ms       sleep between turn frames (default 0; a real game has CPU time between frames)
//   free_mb      fresh MB released after the fill (default 0; room for the page-on)
//
// Every frame line splits encode / commit / wait: a pager move that happens at bind time is charged to
// encode, and GPU work (the migration copies themselves) to wait. The plugin log says which textures
// actually moved ("residency (res2): paged ON/OFF ...").
#import <Metal/Metal.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *SRC =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct V { float4 pos [[position]]; float2 uv; };\n"
"vertex V vs(uint vid [[vertex_id]]) {\n"
"  float2 p[3] = { float2(-1,-1), float2(3,-1), float2(-1,3) };\n"
"  V o; o.pos = float4(p[vid],0,1); o.uv = p[vid]*0.5+0.5; return o;\n"
"}\n"
"fragment float4 fs(V i [[stage_in]],\n"
"  texture2d<float> t0 [[texture(0)]], texture2d<float> t1 [[texture(1)]],\n"
"  texture2d<float> t2 [[texture(2)]], texture2d<float> t3 [[texture(3)]],\n"
"  texture2d<float> t4 [[texture(4)]], texture2d<float> t5 [[texture(5)]],\n"
"  texture2d<float> t6 [[texture(6)]], texture2d<float> t7 [[texture(7)]]) {\n"
"  constexpr sampler s(filter::linear, mip_filter::linear);\n"
"  return t0.sample(s,i.uv) + t1.sample(s,i.uv)*0.5 + t2.sample(s,i.uv)*0.25 + t3.sample(s,i.uv)*0.125\n"
"       + t4.sample(s,i.uv) + t5.sample(s,i.uv)*0.5 + t6.sample(s,i.uv)*0.25 + t7.sample(s,i.uv)*0.125;\n"
"}\n";

static id<MTLDevice> gDev;
static id<MTLCommandQueue> gQ;
static id<MTLRenderPipelineState> gPS;
static id<MTLTexture> gTarget;
static NSUInteger gEdge;

static double now_us(void) { return (double)clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) / 1000.0; }
static NSUInteger tex_count(long mb) { return (NSUInteger)((long long)mb * 1024 * 1024 / (long long)(gEdge * gEdge * 4)); }

static id<MTLTexture> make_tex(void)
{
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                                 width:gEdge height:gEdge mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
    td.storageMode = MTLStorageModePrivate;
    return [gDev newTextureWithDescriptor:td];
}

// Clear a slice of the set in one command buffer. A clear is the cheapest way to make a private
// texture resident and give the pager real contents to copy, without a staging buffer per texture.
static double clear_slice(NSArray *texs, NSUInteger from, NSUInteger n, int *err)
{
    @autoreleasepool {
    const double t0 = now_us();
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    for (NSUInteger i = from; i < from + n && i < texs.count; i++) {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = texs[i];
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(1, 0, 0, 1);
        id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (err) *err = cb.error ? -1 : 0;
    return now_us() - t0;
    }
}

typedef struct { double enc, com, wait, total; } frame_t;

// One frame: sample every texture of every set, eight to a draw. The draws are trivial; what is being
// measured is what binding the textures costs and what the GPU does with the migration copies. A set
// may be the whole pool, or a slice of it (turn_target), so a page-on can be aimed at part of the pool.
static frame_t draw_frame(NSArray<NSArray *> *sets)
{
    // The command buffer and its residency set live in this pool: releasing them at the end of the
    // frame drops the set's references, which is what lets the pager find its textures idle. Without
    // this the whole run leaks its command buffers into main's pool, no texture's reference count ever
    // reaches zero, nvmtl_res2_kick is never called, and the page-on path is never exercised at all.
    @autoreleasepool {
    const double t0 = now_us();
    id<MTLCommandBuffer> cb = [gQ commandBuffer];
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = gTarget;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    [e setRenderPipelineState:gPS];
    for (NSArray *set in sets) {
        if (!set.count) continue;
        for (NSUInteger i = 0; i < set.count; i += 8) {
            for (NSUInteger k = 0; k < 8; k++)
                [e setFragmentTexture:set[i + k < set.count ? i + k : set.count - 1] atIndex:k];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        }
    }
    [e endEncoding];
    const double t1 = now_us();
    [cb commit];
    const double t2 = now_us();
    [cb waitUntilCompleted];
    const double t3 = now_us();
    return (frame_t){ t1 - t0, t2 - t1, t3 - t2, t3 - t0 };
    }
}

static int cmp_d(const void *a, const void *b) { const double x = *(const double *)a, y = *(const double *)b; return x < y ? -1 : x > y; }
static double pct(const double *v, int n, double p)
{
    if (!n) return 0;
    double *s = malloc((size_t)n * sizeof *s); memcpy(s, v, (size_t)n * sizeof *s);
    qsort(s, (size_t)n, sizeof *s, cmp_d);
    const double r = s[(int)(p * (double)(n - 1) + 0.5)];
    free(s); return r;
}

static void frame_report(const char *what, frame_t *f, int n)
{
    if (!n) return;
    double *tot = malloc((size_t)n * sizeof *tot), *enc = malloc((size_t)n * sizeof *enc), *wat = malloc((size_t)n * sizeof *wat);
    for (int i = 0; i < n; i++) { tot[i] = f[i].total; enc[i] = f[i].enc; wat[i] = f[i].wait; }
    printf("%s: %d frames  total p50 %.2f p95 %.2f p99 %.2f max %.2f ms | encode p50 %.2f max %.2f | wait p50 %.2f max %.2f\n",
           what, n, pct(tot, n, .5) / 1000, pct(tot, n, .95) / 1000, pct(tot, n, .99) / 1000, pct(tot, n, 1.0) / 1000,
           pct(enc, n, .5) / 1000, pct(enc, n, 1.0) / 1000, pct(wat, n, .5) / 1000, pct(wat, n, 1.0) / 1000);
    // the slowest frames by index, so a one-off stall (a page pass) reads differently from a rate
    int *idx = malloc((size_t)n * sizeof *idx);
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < n && i < 5; i++)
        for (int j = i + 1; j < n; j++) if (tot[idx[j]] > tot[idx[i]]) { int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
    printf("  slowest:");
    for (int i = 0; i < n && i < 5; i++)
        printf(" #%d %.2f ms (enc %.2f/wait %.2f)", idx[i], f[idx[i]].total / 1000, f[idx[i]].enc / 1000, f[idx[i]].wait / 1000);
    printf("\n");
    free(idx); free(tot); free(enc); free(wat);
}

static uint64_t dev_alloc_mb(void) { return (uint64_t)([gDev currentAllocatedSize] >> 20); }

int main(int argc, char **argv)
{
    @autoreleasepool {
        const long pool_mb = argc > 1 ? atol(argv[1]) : 4096;
        const long fill_mb = argc > 2 ? atol(argv[2]) : 2048;
        const int turn     = argc > 3 ? atoi(argv[3]) : 40;
        gEdge = argc > 4 ? (NSUInteger)atol(argv[4]) : 2048;
        const int age      = argc > 5 ? atoi(argv[5]) : 650;
        const int settle   = argc > 6 ? atoi(argv[6]) : 0;
        const int gap_ms   = argc > 7 ? atoi(argv[7]) : 0;   /* sleep between turn frames: lets the pager catch an idle moment */
        const long free_mb = argc > 8 ? atol(argv[8]) : 0;   /* fresh MB released before the turn: room for the page-on */
        if (gEdge < 16 || (gEdge & (gEdge - 1))) { fprintf(stderr, "edge must be a power of two >= 16\n"); return 2; }

        // NM_TEST_PLUGIN makes the harness load a specific plugin build itself instead of the installed
        // one, the same way tools/repro_tex_churn.m does: two builds can then be A/B'd without changing
        // what the rest of the machine runs.
        id<MTLDevice> dev = nil;
        const char *plugin = getenv("NM_TEST_PLUGIN");
        if (plugin) {
            if (!dlopen(plugin, RTLD_NOW | RTLD_LOCAL)) { fprintf(stderr, "%s\n", dlerror()); return 3; }
            io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
            if (!svc) { fprintf(stderr, "no NVAccel service\n"); return 4; }
            dev = ((id(*)(id, SEL, mach_port_t))objc_msgSend)([NSClassFromString(@"NVMTLDevice") alloc],
                                                             NSSelectorFromString(@"initWithAcceleratorPort:"), svc);
            IOObjectRelease(svc);
        } else dev = MTLCreateSystemDefaultDevice();
        gDev = dev;
        if (!gDev) { fprintf(stderr, "no Metal device\n"); return 5; }
        printf("device=%s recommendedMaxWorkingSetSize=%llu MB allocated=%llu MB edge=%lu (%.1f MB per texture)\n",
               gDev.name.UTF8String, (unsigned long long)(gDev.recommendedMaxWorkingSetSize >> 20),
               (unsigned long long)dev_alloc_mb(), (unsigned long)gEdge, (double)(gEdge * gEdge * 4) / 1048576.0);
        fflush(stdout);

        NSError *err = nil;
        id<MTLLibrary> lib = [gDev newLibraryWithSource:@(SRC) options:nil error:&err];
        if (!lib) { fprintf(stderr, "library: %s\n", err.localizedDescription.UTF8String); return 6; }
        MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
        pd.vertexFunction = [lib newFunctionWithName:@"vs"];
        pd.fragmentFunction = [lib newFunctionWithName:@"fs"];
        pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        gPS = [gDev newRenderPipelineStateWithDescriptor:pd error:&err];
        if (!gPS) { fprintf(stderr, "pipeline: %s\n", err.localizedDescription.UTF8String); return 7; }
        gQ = [gDev newCommandQueue];

        MTLTextureDescriptor *rd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                    width:256 height:256 mipmapped:NO];
        rd.usage = MTLTextureUsageRenderTarget; rd.storageMode = MTLStorageModePrivate;
        gTarget = [gDev newTextureWithDescriptor:rd];

        // pool: the old assets. Used once now; after the age phase they are the coldest thing in the
        // registry, which is exactly what the pager's LRU evicts when an allocation needs room.
        NSMutableArray *pool = [NSMutableArray new];
        {
            const NSUInteger n = tex_count(pool_mb);
            const double ta = now_us(); int bad = 0;
            for (NSUInteger i = 0; i < n; i++) { id<MTLTexture> t = make_tex(); if (!t) { bad = 1; break; } [pool addObject:t]; }
            const double alloc_us = now_us() - ta;
            double tc = 0; int e1 = 0;
            for (NSUInteger i = 0; i < pool.count; i += 32) tc += clear_slice(pool, i, 32, &e1);
            printf("== pool: %lu textures (%.0f MB), alloc %.1f ms, clear %.1f ms, allocated now %llu MB%s\n",
                   (unsigned long)pool.count, pool.count * (double)(gEdge * gEdge * 4) / 1048576.0, alloc_us / 1000, tc / 1000,
                   (unsigned long long)dev_alloc_mb(), bad ? "  (ALLOCATION REFUSED)" : (e1 ? "  (CLEAR FAILED)" : "")); fflush(stdout);
        }

        // first use of the pool: this registers every texture with the pager
        { frame_t f = draw_frame(@[ pool ]); printf("   pool first use: %.2f ms (enc %.2f / wait %.2f)\n", f.total / 1000, f.enc / 1000, f.wait / 1000); fflush(stdout); }

        // age: every committed command buffer advances the pager's tick; after `age` of them the pool is
        // colder than the 600-tick threshold, so it is evictable even by a pass that needs only a little room
        {
            const double t0 = now_us(); frame_t f = { 0 };
            for (int i = 0; i < age; i++) f = draw_frame(@[ ]);
            frame_report("== age (empty frames)", &f, 1);
            printf("   %d frames in %.0f ms, allocated now %llu MB\n", age, (now_us() - t0) / 1000, (unsigned long long)dev_alloc_mb()); fflush(stdout);
        }

        // fill: allocate one texture at a time. When VRAM runs short this is where the pager runs its
        // page-off copies, on this thread, inside newTextureWithDescriptor.
        NSMutableArray *fresh = [NSMutableArray new];
        {
            const NSUInteger n = tex_count(fill_mb);
            double *alloc = malloc((size_t)(n ? n : 1) * sizeof *alloc); int na = 0, slow = 0, failed = 0;
            const double t_all0 = now_us();
            for (NSUInteger i = 0; i < n; i++) {
                const double t0 = now_us();
                id<MTLTexture> t = make_tex();
                const double dt = now_us() - t0;
                if (!t) { failed = 1; break; }
                alloc[na++] = dt; if (dt > 20000) slow++;
                [fresh addObject:t];
            }
            printf("== fill: allocated %lu of %lu textures one at a time in %.0f ms, %d over 20 ms%s\n",
                   (unsigned long)fresh.count, (unsigned long)n, (now_us() - t_all0) / 1000, slow, failed ? "  (ALLOCATION REFUSED)" : "");
            if (na) printf("   alloc p50 %.2f p95 %.2f max %.2f ms, allocated now %llu MB\n",
                           pct(alloc, na, .5) / 1000, pct(alloc, na, .95) / 1000, pct(alloc, na, 1.0) / 1000,
                           (unsigned long long)dev_alloc_mb());
            double tc = 0; for (NSUInteger i = 0; i < fresh.count; i += 32) tc += clear_slice(fresh, i, 32, NULL);
            printf("   clear %.1f ms\n", tc / 1000); fflush(stdout);
            free(alloc);
        }

        // free: release part of the fresh set, as a game frees streaming buffers when it leaves an area.
        // Without this the card stays full of textures that are still too hot to evict, and the pager
        // has nowhere to put the textures the turn wants back - the turn then measures system-memory
        // sampling, not page-on.
        if (free_mb > 0 && fresh.count) {
            const NSUInteger n = MIN(tex_count(free_mb), fresh.count);
            [fresh removeObjectsInRange:NSMakeRange(fresh.count - n, n)];
            printf("== free: released %lu fresh textures (%lu MB), allocated now %llu MB\n",
                   (unsigned long)n, (unsigned long)(n * (gEdge * gEdge * 4) / 1048576), (unsigned long long)dev_alloc_mb());
            fflush(stdout);
        }

        // settle: empty frames between the fill and the turn. With 0, the turn happens at once and the
        // fresh textures are still hot, so the pager has nothing it may evict and the page-on of the
        // pool is blocked - the frames pay for sampling system memory instead. With 600+, the fresh
        // textures go cold and may be evicted, so the pager can move the pool back on; the turn then
        // measures the page-on copies themselves.
        if (settle > 0) {
            const double t0 = now_us();
            for (int i = 0; i < settle; i++) draw_frame(@[ ]);
            printf("== settle: %d empty frames in %.0f ms, allocated now %llu MB\n", settle, (now_us() - t0) / 1000,
                   (unsigned long long)dev_alloc_mb()); fflush(stdout);
        }

        // turn: bind the whole pool again, as a camera turn back to what it looked at before. Every
        // texture the pager moved out is wanted back, so the page-on the turn pays is all of it -
        // sampling only part of the pool can miss the evicted textures, whose LRU order among equals
        // is arbitrary.
        {
            NSArray *back = pool;
            frame_t *f = calloc((size_t)(turn > 0 ? turn : 1), sizeof *f); int n = 0;
            const double t0 = now_us();
            for (int i = 0; i < turn; i++) { f[n++] = draw_frame(@[ back ]); if (gap_ms > 0) usleep((useconds_t)gap_ms * 1000); }
            frame_report("== turn (the whole pool)", f, n);
            printf("   %d frames in %.0f ms, allocated now %llu MB\n", turn, (now_us() - t0) / 1000, (unsigned long long)dev_alloc_mb());
            fflush(stdout);
            free(f);
        }

        printf("== done\n");
    }
    return 0;
}
