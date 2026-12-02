// Exercise the real pager without filling the card. Run once per format with
// NM_TEST_PLUGIN pointing to a built NVMTLDriver and at least 2 MiB of VRAM free.
// clang -O1 -fobjc-arc tools/test_texture_view_residency.m -framework Metal -framework Foundation -framework IOKit -o /tmp/test_views
// NM_TEST_PLUGIN=/path/to/NVMTLDriver /tmp/test_views [srgb]
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <Metal/Metal.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <unistd.h>

#define CHECK(condition) do { if (!(condition)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #condition); return 1; } } while (0)

// Like metal-cpp, consume the +0 result without ARC's return-value handshake.
// The caller's autorelease pool stays open through the lifetime checks.
static void *borrowed(id texture, SEL getter)
{
    return ((void *(*)(id, SEL))objc_msgSend)(texture, getter);
}

static int check_owners(id<MTLDevice> device)
{
    __weak id weakDepth, weakBuffer;
    id<MTLTexture> stencil, alias;
    void *depthPtr, *bufferPtr;
    @autoreleasepool {
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                                                       width:64 height:64 mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        id<MTLTexture> depth = [device newTextureWithDescriptor:desc];
        stencil = [depth newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
        CHECK(stencil);
        weakDepth = depth;
        depthPtr = (__bridge void *)depth;

        id<MTLBuffer> buffer = [device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> texture = [buffer newTextureWithDescriptor:desc offset:256 bytesPerRow:256];
        alias = [texture newTextureViewWithPixelFormat:desc.pixelFormat];
        CHECK(alias && alias.bufferOffset == 256 && alias.bufferBytesPerRow == 256);
        weakBuffer = buffer;
        bufferPtr = (__bridge void *)buffer;
    }
    CHECK(!borrowed(stencil, @selector(buffer)));
    CHECK(borrowed(stencil, @selector(parentTexture)) == depthPtr);
    CHECK(borrowed(alias, @selector(buffer)) == bufferPtr);
    stencil = nil;
    alias = nil;
    CHECK(!weakDepth);
    CHECK(!weakBuffer);
    return 0;
}

static id<MTLTexture> layer(id<MTLTexture> root)
{
    return [root newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm textureType:MTLTextureType2D
                                       levels:NSMakeRange(0, 1) slices:NSMakeRange(1, 1)];
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        const char *path = getenv("NM_TEST_PLUGIN");
        CHECK(path && *path);
        // Allow the eviction hook to model a large request without allocating it.
        setenv("NVMTL_PROCESS_ENV", "1", 1);
        setenv("NVMTL_RES2_PAGE_MB", "0", 1);
        void *lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        CHECK(lib);
        void (*stats)(uint64_t *) = dlsym(lib, "nvmtl_vk_res2_stats");
        uint64_t (**evict)(uint64_t) = dlsym(lib, "nvmtl_res2_evict_hook");
        uint64_t (*free_now)(void) = dlsym(lib, "nvmtl_vk_vram_free_now");
        CHECK(stats && evict && free_now);
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
        CHECK(svc);
        id<MTLDevice> device = ((id(*)(id, SEL, mach_port_t))objc_msgSend)(
            [NSClassFromString(@"NVMTLDevice") alloc], NSSelectorFromString(@"initWithAcceleratorPort:"), svc);
        IOObjectRelease(svc);
        id<MTLCommandQueue> queue = [device newCommandQueue];
        CHECK(queue);
        CHECK(!check_owners(device));

        BOOL srgb = argc > 1 && !strcmp(argv[1], "srgb");
        MTLPixelFormat format = srgb ? MTLPixelFormatRGBA8Unorm_sRGB : MTLPixelFormatRGBA8Unorm;
        MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:512 height:512 mipmapped:NO];
        desc.textureType = MTLTextureType2DArray;
        desc.arrayLength = 2;
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
        if (srgb) desc.usage |= MTLTextureUsageShaderWrite;
        id<MTLTexture> root = [device newTextureWithDescriptor:desc];
        CHECK(root);

        // Use the allocation failure signal to request one eviction in this process.
        const uint64_t force = (1ull << 63) | 1024;
        uint64_t moves[5];
        @autoreleasepool {
            id<MTLTexture> slice = layer(root);
            CHECK(slice);
            @autoreleasepool {
                id<MTLTexture> nested = [slice newTextureViewWithPixelFormat:slice.pixelFormat];
                CHECK(nested && nested.parentTexture == slice && slice.parentTexture == root);
                MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
                pass.colorAttachments[0].texture = nested;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                pass.colorAttachments[0].clearColor = MTLClearColorMake(0, 1, 0, 1);
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                [[cb renderCommandEncoderWithDescriptor:pass] endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted);
            }
            CHECK(*evict);  // Even the first use through a nested view must register its root.
            (*evict)(force);
            stats(moves);
            CHECK(!moves[0] && slice.width == 512);
        }
        @autoreleasepool {
            // This fails after the view has taken its reference to the root.
            CHECK(![root newTextureViewWithPixelFormat:MTLPixelFormatR8Unorm]);
        }
        // Ask for all available space. The view is gone and the GPU is done,
        // but a soft budget miss should not displace a recently used texture.
        for (int i = 0; i < 5; ++i) {
            (*evict)(free_now() + (1ull << 20));
            usleep(10000);
            stats(moves);
            CHECK(!moves[0]);
        }
        // An actual allocation refusal can still fall back to hot victims.
        for (int i = 0; i < 100 && !moves[0]; ++i) {
            (*evict)(force);
            usleep(10000);
            stats(moves);
        }
        CHECK(moves[0] == 1 && !moves[1]);

        id<MTLBuffer> pixel = [device newBufferWithLength:256 options:MTLResourceStorageModeShared];
        CHECK(pixel);
        // Read exclusively through short-lived views until the asynchronous
        // page-in has finished, then check the restored image once more.
        for (int i = 0; i < 100; ++i) {
            BOOL restored = moves[1] == 1;
            @autoreleasepool {
                id<MTLTexture> view = layer(root);
                CHECK(view);
                *(uint32_t *)pixel.contents = 0;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromTexture:view sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0)
                           sourceSize:MTLSizeMake(1, 1, 1) toBuffer:pixel destinationOffset:0
               destinationBytesPerRow:256 destinationBytesPerImage:256];
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                CHECK(cb.status == MTLCommandBufferStatusCompleted && *(uint32_t *)pixel.contents == 0xff00ff00);
            }
            if (restored) {
                CHECK(!moves[4]);
                printf("PASS %s view eviction, restore and readback\n", srgb ? "sRGB" : "RGBA8");
                return 0;
            }
            usleep(10000);
            stats(moves);
        }
        fprintf(stderr, "Timed out waiting for page-in\n");
        return 1;
    }
}
