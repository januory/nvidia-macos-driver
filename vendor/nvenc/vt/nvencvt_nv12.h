#pragma once
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

// Sizes are in samples. A chroma sample is an interleaved CbCr pair. CoreVideo
// normally rounds the chroma plane up already, so it needs no extension.
static inline bool nvencvt_extend_plane(uint8_t *dst, size_t pitch, size_t width, size_t height,
                                         const uint8_t *src, size_t stride, size_t w, size_t h, size_t bytes)
{
    if (!src || !dst || !w || !h || (bytes != 1 && bytes != 2) ||
        w > width || h > height || width - w > 1 || height - h > 1 ||
        w > stride / bytes || width > pitch / bytes || stride > SIZE_MAX / h || pitch > SIZE_MAX / height)
        return false;
    size_t n = w * bytes;
    for (size_t y = 0; y < h; ++y) {
        uint8_t *row = dst + y * pitch;
        memcpy(row, src + y * stride, n);
        if (width > w) memcpy(row + n, row + n - bytes, bytes);
    }
    if (height > h) memcpy(dst + h * pitch, dst + (h - 1) * pitch, width * bytes);
    return true;
}
