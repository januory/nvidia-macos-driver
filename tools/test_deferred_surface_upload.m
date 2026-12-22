// Build with clang -fobjc-arc -O1 -framework Foundation -framework IOSurface
// tools/test_deferred_surface_upload.m -o /tmp/test-defer
// Run /tmp/test-defer /path/to/NVMTLDriver in a fresh process for each cache policy.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#include <assert.h>
#include <dlfcn.h>
#include <stdatomic.h>
#include "../plugin/nvmtl_vk.h"

static _Atomic unsigned released;
static void freed(void *context, int deferred) { ++released; }

#define LOAD(fn) __typeof__(&nvmtl_vk_##fn) fn = dlsym(handle, "nvmtl_vk_" #fn); assert(fn)
int main(int argc, char **argv) { @autoreleasepool {
    assert(argc == 2);
    setenv("NVMTL_PROCESS_ENV", "1", 1);
    setenv("NVMTL_WS_DEFER", "all", 0);
    const int async = !strcmp(getenv("NVMTL_WS_DEFER"), "all");
    void *handle = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!handle) { fprintf(stderr, "%s\n", dlerror()); return 2; }
    LOAD(init); LOAD(queue_create); LOAD(queue_destroy); LOAD(image_create); LOAD(image_destroy);
    LOAD(host_pages_key); LOAD(host_pages_drop); LOAD(image_write_host); LOAD(image_read);
    LOAD(buffer_create); LOAD(buffer_destroy_after); LOAD(buffer_destroy); LOAD(image_create_buffer_alias);
    LOAD(image_write_region_level_layer); LOAD(image_upload_barrier);

    nvk_queue q = {};
    assert(!init() && !queue_create(&q));
    enum { w = 1024, h = 512, row = w * 4, size = row * h };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth:@(w), (id)kIOSurfaceHeight:@(h), (id)kIOSurfaceBytesPerElement:@4,
        (id)kIOSurfaceBytesPerRow:@(row), (id)kIOSurfacePixelFormat:@((uint32_t)'BGRA')});
    assert(s && IOSurfaceGetAllocSize(s) >= size);
    unsigned char *pixels = malloc(size);
    assert(pixels);
    for (unsigned i = 0; i < size; i++) pixels[i] = (i * 37 + i / row) & 255;
    assert(!IOSurfaceLock(s, 0, NULL));
    memcpy(IOSurfaceGetBaseAddress(s), pixels, size);
    assert(!IOSurfaceUnlock(s, 0, NULL));
    const int uses = IOSurfaceGetUseCount(s);
    nvk_buffer cache = {};
    nvk_image img = {};
    assert(!image_create(w, h, &img));
    #define UPLOAD(expect) do { \
        assert(!IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL)); \
        host_pages_key(IOSurfaceGetID(s), 1234); \
        assert(!image_write_host(&q, &img, IOSurfaceGetBaseAddress(s), row, size, &cache, s)); \
        host_pages_key(0, 0); \
        assert(!IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL)); \
        assert(!!img.up_token == (expect)); \
    } while (0)
    assert(!IOSurfaceLock(s, kIOSurfaceLockReadOnly, NULL));
    assert(image_write_host(&q, &img, IOSurfaceGetBaseAddress(s), row, size - 1, &cache, s));
    assert(!IOSurfaceUnlock(s, kIOSurfaceLockReadOnly, NULL));
    UPLOAD(async);
    // No readback or new submission should be needed to retire unrelated buffers.
    for (int i = 0; i < 8; i++) {
        nvk_buffer b = {};
        assert(!buffer_create(1 << 20, 1, &b));
        buffer_destroy_after(&b, freed, NULL);
    }
    for (int i = 0; i < 2000 && (released != 8 || IOSurfaceGetUseCount(s) != uses); i++) usleep(1000);
    assert(released == 8 && IOSurfaceGetUseCount(s) == uses);

    unsigned char *readback = malloc(size);
    assert(readback);
    for (unsigned i = 0; i < 64; i++) {
        UPLOAD(async);
        UPLOAD(async);
        if (i % 2) {
            nvk_image *shared_image = &img;
            dispatch_apply(8, DISPATCH_APPLY_AUTO, ^(size_t index) {
                image_upload_barrier(shared_image);
                assert(IOSurfaceGetUseCount(s) == uses);
            });
        }
        unsigned word = i + 1;
        assert(!image_write_region_level_layer(&q, &img, &word, 4, 0, 0, 1, 1, 0, 0));
        assert(!image_read(&q, &img, readback, row));
        assert(!img.up_token && !memcmp(readback, &word, 4) && !memcmp(readback + 4, pixels + 4, size - 4));
    }
    UPLOAD(async);
    image_destroy(&img);
    host_pages_drop(&cache);
    assert(IOSurfaceGetUseCount(s) == uses);

    // A small plane within a large allocation and a buffer alias both finish inline.
    assert(!image_create(w, h / 2, &img));
    UPLOAD(0);
    image_destroy(&img);
    nvk_buffer shared = {};
    assert(!buffer_create(size, 1, &shared));
    assert(!image_create_buffer_alias(w, h, 37 /* RGBA8 UNORM */, 4, 0, 0, 0, &shared, 0, row, &img));
    UPLOAD(0);
    assert(!image_read(&q, &img, readback, row) && !memcmp(readback, pixels, size));
    image_destroy(&img);
    buffer_destroy(&shared);
    host_pages_drop(&cache);
    assert(IOSurfaceGetUseCount(s) == uses);
    free(readback); free(pixels); CFRelease(s); queue_destroy(&q);
    puts("PASS surface import retirement, repeated uploads, partial overwrite, destroy, size and alias guards");
    return 0;
}}
