// Adapt the bundled GA10x AVC encoder using the same CMBase interface as nvencvt.c.
// No second encoder registration. The native encoder still owns the VT session,
// the input pool declaration, frame completion and the output bitstream.
#pragma once
#include <math.h>
#include "nvencvt_nv12.h"

typedef struct {
    VTVideoEncoderRef inner;
    const CMBaseClass *base;
    const EncoderClass *encoder;
    pthread_mutex_t lock;
    CMVideoDimensions aligned;
    CVPixelBufferPoolRef padPool;
    bool realTime;
    double maxSeconds;
    unsigned startup;
    CMTime lastKey;
} GA10xSession;

static GA10xSession *ga10x_session(CMBaseObjectRef o)
{
    return CMBaseObjectGetDerivedStorage(o);
}

static OSStatus ga10x_invalidate(CMBaseObjectRef o)
{
    GA10xSession *s = ga10x_session(o);
    return s->inner ? s->base->invalidate(s->inner) : noErr;
}

static void ga10x_finalize(CMBaseObjectRef o)
{
    GA10xSession *s = ga10x_session(o);
    if (s->inner) {
        CFRelease(s->inner);
        if (s->padPool) CFRelease(s->padPool);
        pthread_mutex_destroy(&s->lock);
    }
}

static OSStatus ga10x_copy(CMBaseObjectRef o, CFStringRef key, CFAllocatorRef al, void *out)
{
    GA10xSession *s = ga10x_session(o);
    return s->base->copyProperty(s->inner, key, al, out);
}

static OSStatus ga10x_set(CMBaseObjectRef o, CFStringRef key, CFTypeRef value)
{
    GA10xSession *s = ga10x_session(o);
    OSStatus st = s->base->setProperty(s->inner, key, value);
    if (st) return st;
    if (CFEqual(key, kVTCompressionPropertyKey_RealTime)) {
        pthread_mutex_lock(&s->lock);
        s->realTime = value && CFEqual(value, kCFBooleanTrue);
        pthread_mutex_unlock(&s->lock);
    } else if (CFEqual(key, kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration)) {
        double seconds = 0;
        if (value && CFGetTypeID(value) == CFNumberGetTypeID())
            CFNumberGetValue(value, kCFNumberDoubleType, &seconds);
        pthread_mutex_lock(&s->lock);
        s->maxSeconds = isfinite(seconds) && seconds > 0 ? seconds : 0;
        pthread_mutex_unlock(&s->lock);
    }
    return noErr;
}

static CFDictionaryRef ga10x_nv12_attrs(CMVideoDimensions dim)
{
    int32_t pixel = kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange;
    CFNumberRef pf = CFNumberCreate(NULL, kCFNumberSInt32Type, &pixel);
    CFNumberRef w = CFNumberCreate(NULL, kCFNumberSInt32Type, &dim.width);
    CFNumberRef h = CFNumberCreate(NULL, kCFNumberSInt32Type, &dim.height);
    CFDictionaryRef ios = CFDictionaryCreate(NULL, NULL, NULL, 0, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
    const void *keys[] = { kCVPixelBufferPixelFormatTypeKey, kCVPixelBufferWidthKey, kCVPixelBufferHeightKey,
                           kCVPixelBufferIOSurfacePropertiesKey };
    const void *values[] = { pf, w, h, ios };
    CFDictionaryRef attrs = pf && w && h && ios ? CFDictionaryCreate(NULL, keys, values, 4,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks) : NULL;
    if (ios) CFRelease(ios);
    if (h) CFRelease(h);
    if (w) CFRelease(w);
    if (pf) CFRelease(pf);
    return attrs;
}

static OSStatus ga10x_start(VTVideoEncoderRef e, VTEncoderSessionRef session, CMVideoDimensions dim)
{
    GA10xSession *s = ga10x_session(e);
    if (dim.width <= 0 || dim.height <= 0 || dim.width == INT32_MAX || dim.height == INT32_MAX)
        return kVTParameterErr;
    if (s->padPool) { CFRelease(s->padPool); s->padPool = NULL; }
    s->aligned = (CMVideoDimensions){ dim.width + (dim.width & 1), dim.height + (dim.height & 1) };
    s->startup = 0;
    s->lastKey = kCMTimeInvalid;
    OSStatus st = s->encoder->startSession(s->inner, session, s->aligned);
    if (st || !((dim.width | dim.height) & 1)) return st;

    // Keep the original dimensions upstream of the encoder. Asking VT to
    // scale by a pixel compiles a second converter while capture buffers are
    // held. A cold start can exhaust the entire capture pool before frame 1.
    CFDictionaryRef dst = ga10x_nv12_attrs(s->aligned), src = ga10x_nv12_attrs(dim);
    if (src && dst && !CVPixelBufferPoolCreate(NULL, NULL, dst, &s->padPool))
        st = VTEncoderSessionSetPixelBufferAttributes(session, src);
    // If the private pool could not be created, VT still has the native
    // encoder's even-sized input contract. Do not pass it an undersized image.
    if (src) CFRelease(src);
    if (dst) CFRelease(dst);
    return st;
}

static OSStatus ga10x_pad(CVPixelBufferPoolRef pool, CVPixelBufferRef src, CVPixelBufferRef *out)
{
    if (CVPixelBufferGetPixelFormatType(src) != kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange ||
        CVPixelBufferGetPlaneCount(src) != 2) return kVTPixelTransferNotSupportedErr;
    CVPixelBufferRef dst = NULL;
    CVReturn st = CVPixelBufferPoolCreatePixelBuffer(NULL, pool, &dst);
    if (st) return st;
    st = CVPixelBufferLockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    if (!st) {
        st = CVPixelBufferLockBaseAddress(dst, 0);
        if (!st) {
            for (size_t p = 0; p < 2; ++p) {
                if (!nvencvt_extend_plane(CVPixelBufferGetBaseAddressOfPlane(dst, p),
                        CVPixelBufferGetBytesPerRowOfPlane(dst, p), CVPixelBufferGetWidthOfPlane(dst, p),
                        CVPixelBufferGetHeightOfPlane(dst, p), CVPixelBufferGetBaseAddressOfPlane(src, p),
                        CVPixelBufferGetBytesPerRowOfPlane(src, p), CVPixelBufferGetWidthOfPlane(src, p),
                        CVPixelBufferGetHeightOfPlane(src, p), p ? 2 : 1)) {
                    st = kVTPixelTransferNotSupportedErr;
                    break;
                }
            }
            CVPixelBufferUnlockBaseAddress(dst, 0);
        }
        CVPixelBufferUnlockBaseAddress(src, kCVPixelBufferLock_ReadOnly);
    }
    if (st) { CFRelease(dst); return st; }
    CVBufferRemoveAllAttachments(dst);
    CVBufferPropagateAttachments(src, dst);
    *out = dst;
    return noErr;
}

// AVCaptureMovieFileOutput can discard the initial sync sample as preroll.
// GA10x interprets a one-second request as 60 frames even for a 15 Hz capture.
// Provide a second sync sample at startup, then follow presentation time.
static bool ga10x_needs_key(GA10xSession *s, CMTime pts, bool requested)
{
    pthread_mutex_lock(&s->lock);
    bool force = false;
    if (s->realTime && s->maxSeconds > 0) {
        if (s->startup < 2) {
            force = s->startup == 1;
            s->startup++;
        }
        if (CMTIME_IS_NUMERIC(pts)) {
            if (CMTIME_IS_NUMERIC(s->lastKey)) {
                double delta = CMTimeGetSeconds(CMTimeSubtract(pts, s->lastKey));
                if (delta < 0 || delta >= s->maxSeconds) force = true;
            }
            if (!CMTIME_IS_NUMERIC(s->lastKey) || requested || force) s->lastKey = pts;
        }
    }
    pthread_mutex_unlock(&s->lock);
    return force && !requested;
}

static OSStatus ga10x_encode(VTVideoEncoderRef e, VTEncoderFrameRef frame, CVImageBufferRef img,
                             CMTime pts, CMTime dur, CFDictionaryRef props, VTEncodeInfoFlags *flags)
{
    GA10xSession *s = ga10x_session(e);
    if (!img) return kVTParameterErr;
    CVPixelBufferRef padded = NULL;
    if (s->padPool) {
        OSStatus st = ga10x_pad(s->padPool, img, &padded);
        if (st) return st;
        img = padded;
    } else if (CVPixelBufferGetWidth(img) < (size_t)s->aligned.width ||
               CVPixelBufferGetHeight(img) < (size_t)s->aligned.height) {
        return kVTPixelTransferNotSupportedErr;
    }
    CFStringRef key = kVTEncodeFrameOptionKey_ForceKeyFrame;
    CFTypeRef opt = props ? CFDictionaryGetValue(props, key) : NULL;
    CFMutableDictionaryRef copy = NULL;
    if (ga10x_needs_key(s, pts, opt && CFEqual(opt, kCFBooleanTrue))) {
        copy = props ? CFDictionaryCreateMutableCopy(NULL, 0, props)
                     : CFDictionaryCreateMutable(NULL, 1, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        if (copy) {
            CFDictionarySetValue(copy, key, kCFBooleanTrue);
            props = copy;
        }
    }
    OSStatus st = s->encoder->encodeFrame(s->inner, frame, img, pts, dur, props, flags);
    if (copy) CFRelease(copy);
    if (padded) CFRelease(padded);
    return st;
}

static OSStatus ga10x_complete(VTVideoEncoderRef e, CMTime t)
{
    GA10xSession *s = ga10x_session(e);
    return s->encoder->completeFrames(s->inner, t);
}

static OSStatus ga10x_supported(VTVideoEncoderRef e, CFDictionaryRef *out)
{
    GA10xSession *s = ga10x_session(e);
    return s->encoder->copySupportedPropertyDictionary(s->inner, out);
}

// Keep the pointers in both 4-byte-packed classes aligned for chained fixups.
static const struct { uint32_t pad; CMBaseClass c; } __attribute__((aligned(8))) ga10x_base = { 0, {
    .version = 1, .derivedStorageSize = sizeof(GA10xSession), .invalidate = ga10x_invalidate,
    .finalize = ga10x_finalize, .copyProperty = ga10x_copy, .setProperty = ga10x_set
} };
static const struct { uint32_t pad; EncoderClass c; } __attribute__((aligned(8))) ga10x_encoder = { 0, {
    .version = 1, .startSession = ga10x_start, .encodeFrame = ga10x_encode,
    .completeFrames = ga10x_complete, .copySupportedPropertyDictionary = ga10x_supported
} };
static const EncoderVTable ga10x_vt = { { NULL, &ga10x_base.c }, &ga10x_encoder.c };

// Consume the factory's +1 only on success. Leave an unknown ABI untouched.
__attribute__((visibility("default"))) void NVEncVT_WrapGA10xH264(CFAllocatorRef al, VTVideoEncoderRef *inOut)
{
    if (!inOut || !*inOut) return;
    const EncoderVTable *vt = (const EncoderVTable *)CMBaseObjectGetVTable(*inOut);
    const CMBaseClass *b = vt ? vt->base.baseClass : NULL;
    if (!b || b->version != 1 || !b->invalidate || !b->copyProperty || !b->setProperty) return;
    const EncoderClass *c = vt->encoderClass;
    if (!c || c->version != 1 || !c->startSession || !c->encodeFrame || !c->completeFrames ||
        !c->copySupportedPropertyDictionary) return;
    VTVideoEncoderRef obj = NULL;
    if (CMDerivedObjectCreate(al, &ga10x_vt.base, VTVideoEncoderGetClassID(), &obj)) return;
    GA10xSession *s = ga10x_session(obj);
    memset(s, 0, sizeof *s);
    if (pthread_mutex_init(&s->lock, NULL)) { CFRelease(obj); return; }
    s->inner = *inOut;
    s->base = b;
    s->encoder = c;
    *inOut = obj;
}
