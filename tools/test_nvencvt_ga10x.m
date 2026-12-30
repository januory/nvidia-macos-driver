// Installed GA10x driver regression. Synthetic frames only, no screen access.
// xcrun clang -fobjc-arc -O2 tools/test_nvencvt_ga10x.m -o /tmp/test-ga10x \
//   -framework Foundation -framework Metal -framework CoreMedia -framework CoreVideo -framework VideoToolbox
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#include <stdatomic.h>

enum { frames = 33, fps = 15 };
typedef struct {
    int width, height;
    _Atomic unsigned count, errors;
    _Atomic uint64_t sync;
} Output;

static void received(void *context, void *ref, OSStatus st, VTEncodeInfoFlags flags, CMSampleBufferRef sample)
{
    Output *out = context;
    if (st || !sample || !CMSampleBufferGetNumSamples(sample)) { out->errors++; return; }
    CMVideoDimensions d = CMVideoFormatDescriptionGetDimensions(CMSampleBufferGetFormatDescription(sample));
    if (d.width != out->width || d.height != out->height) out->errors++;
    CFArrayRef a = CMSampleBufferGetSampleAttachmentsArray(sample, false);
    CFDictionaryRef dict = a && CFArrayGetCount(a) ? CFArrayGetValueAtIndex(a, 0) : NULL;
    if (!dict || CFDictionaryGetValue(dict, kCMSampleAttachmentKey_NotSync) != kCFBooleanTrue)
        atomic_fetch_or(&out->sync, UINT64_C(1) << (uintptr_t)ref);
    out->count++;
}

static bool exercise(int w, int h, bool realTime)
{
    Output out = { .width = w + (w & 1), .height = h + (h & 1) };
    NSDictionary *spec = @{ (id)kVTVideoEncoderSpecification_EncoderID: @"com.nvmtl.videoencoder.avc.nvenc",
                            (id)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES };
    NSDictionary *attrs = @{ (id)kCVPixelBufferIOSurfacePropertiesKey: @{} };
    VTCompressionSessionRef s = NULL;
    OSStatus st = VTCompressionSessionCreate(NULL, w, h, kCMVideoCodecType_H264, (__bridge CFDictionaryRef)spec,
                                             NULL, NULL, received, &out, &s);
    if (!st) st = VTSessionSetProperty(s, kVTCompressionPropertyKey_RealTime, realTime ? kCFBooleanTrue : kCFBooleanFalse);
    if (!st) st = VTSessionSetProperty(s, kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration, (__bridge CFNumberRef)@1);
    for (uintptr_t i = 0; !st && i < frames; ++i) {
        CVPixelBufferRef image = NULL;
        st = CVPixelBufferCreate(NULL, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                                 (__bridge CFDictionaryRef)attrs, &image);
        if (st) break;
        st = CVPixelBufferLockBaseAddress(image, 0);
        if (!st) {
            for (size_t p = 0; p < 2; ++p)
                memset(CVPixelBufferGetBaseAddressOfPlane(image, p), p ? 128 : 80 + i,
                       CVPixelBufferGetBytesPerRowOfPlane(image, p) * CVPixelBufferGetHeightOfPlane(image, p));
            CVPixelBufferUnlockBaseAddress(image, 0);
            NSDictionary *options = i == 8 ? @{ (id)kVTEncodeFrameOptionKey_ForceKeyFrame: @YES } : nil;
            st = VTCompressionSessionEncodeFrame(s, image, CMTimeMake(i, fps), CMTimeMake(1, fps),
                                                 (__bridge CFDictionaryRef)options, (void *)i, NULL);
        }
        CFRelease(image);
    }
    if (!st) st = VTCompressionSessionCompleteFrames(s, kCMTimeInvalid);
    if (s) { VTCompressionSessionInvalidate(s); CFRelease(s); }
    // Sample 0 may be preroll. A client-forced key at 8 restarts the one-second deadline.
    const uint64_t expected = 1 | (1 << 8) | (realTime ? (1 << 1) | (1 << (8 + fps)) : 0);
    printf("%dx%d realtime=%d status=%d samples=%u errors=%u sync=%llx\n",
           w, h, realTime, (int)st, out.count, out.errors, (unsigned long long)out.sync);
    return !st && out.count == frames && !out.errors && (out.sync & expected) == expected &&
           (realTime || !(out.sync & 2));
}

int main(void)
{
    @autoreleasepool {
        if (!MTLCreateSystemDefaultDevice()) return 2;
        bool ok = exercise(480, 270, false);
        for (int w = 480; w <= 481; ++w)
            for (int h = 270; h <= 271; ++h)
                ok &= exercise(w, h, true);
        return !ok;
    }
}
