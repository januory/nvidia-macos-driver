/* Dense, single-image MPS depthwise convolution. See tools/test_nvmtl_depthwise.c. */
#ifndef NVMTL_DEPTHWISE_H
#define NVMTL_DEPTHWISE_H
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

enum nvmtl_dw_mode { NVMTL_DW_NONE, NVMTL_DW_DILATED, NVMTL_DW_STRIDE2, NVMTL_DW_TILE1, NVMTL_DW_TILE2 };

/* These are the complete translated MPS programs, including the input,
 * filter and bias + ReLU6 functions. A name or a matching first output
 * alone cannot distinguish different post-ops on subsequent inputs. */
static inline enum nvmtl_dw_mode nvmtl_dw_program(const uint8_t digest[32])
{
    static const uint8_t dilated[32] = {
        0x2d,0x87,0x36,0xd6,0xac,0x8a,0x77,0xfa,0x53,0x9d,0xaf,0xdc,0x3c,0x27,0x5a,0xc8,
        0x08,0x21,0xf4,0xa8,0x2e,0xb6,0x42,0x14,0x8e,0x19,0x75,0x1a,0x9b,0x8d,0x41,0x46
    };
    static const uint8_t stride2[32] = {
        0xb2,0x81,0xae,0xba,0xfd,0x04,0xeb,0xf8,0x88,0xa4,0x0d,0xd6,0x1b,0x11,0x2f,0x37,
        0xe2,0x00,0x73,0x15,0x08,0xf5,0xc1,0x42,0x12,0xd0,0x2a,0x1d,0x45,0xfa,0xb7,0xf1
    };
    // depthwiseConv_3x3 has distinct programs for the two strides and
    // two specializations of kMPSDeviceCaps (0x88 and 0xff).
    static const uint8_t tile1_88[32] = {
        0xf7,0x1a,0x12,0xa1,0x14,0x05,0xf7,0xa2,0x9d,0x5c,0x2f,0x2a,0xce,0x10,0x40,0xf9,
        0xf2,0xb8,0xde,0xb0,0x9d,0x7c,0x1a,0xc1,0xbb,0xd0,0xc5,0x56,0x70,0xec,0x19,0x5a
    };
    static const uint8_t tile1_ff[32] = {
        0x75,0x30,0xa0,0xe6,0x26,0x83,0xed,0xa9,0xfd,0xb0,0x9d,0x22,0x51,0x30,0x8c,0xb2,
        0xa1,0x0a,0x62,0x12,0x72,0xaa,0x86,0x13,0xe8,0xb1,0x0c,0xa2,0x50,0x0d,0x25,0xd3
    };
    static const uint8_t tile2_88[32] = {
        0x65,0xab,0x04,0x6f,0xd8,0x87,0x7b,0x27,0x14,0x2e,0x0d,0x13,0x2a,0xa4,0xe9,0x3b,
        0x34,0x85,0xf4,0x00,0xc7,0x24,0x67,0x68,0x4a,0x03,0xe6,0x19,0xe2,0x58,0x05,0xd5
    };
    static const uint8_t tile2_ff[32] = {
        0xec,0x5a,0xed,0xfa,0x1b,0xa5,0x6d,0x90,0x0c,0x1f,0x93,0x23,0x69,0xf9,0x23,0xbd,
        0xd1,0x7a,0x0c,0x05,0xc8,0x31,0xd8,0x18,0xc8,0x57,0x29,0x0d,0xcb,0xa1,0x0e,0x3f
    };
    if (!memcmp(digest, dilated, 32)) return NVMTL_DW_DILATED;
    if (!memcmp(digest, stride2, 32)) return NVMTL_DW_STRIDE2;
    if (!memcmp(digest, tile1_88, 32) || !memcmp(digest, tile1_ff, 32)) return NVMTL_DW_TILE1;
    if (!memcmp(digest, tile2_88, 32) || !memcmp(digest, tile2_ff, 32)) return NVMTL_DW_TILE2;
    return NVMTL_DW_NONE;
}

static inline bool nvmtl_dw_layout(enum nvmtl_dw_mode mode, const uint32_t kp[112], const uint32_t p[36],
                                   const uint64_t lengths[4], const uint64_t offsets[4])
{
    const uint32_t w = p[0], h = p[1], c = p[3], ow = p[4], oh = p[5];
    if (!w || !h || !c || w > 16384 || h > 16384 || c > 8192 || c % 16) return false;
    const bool tiled = mode == NVMTL_DW_TILE1 || mode == NVMTL_DW_TILE2;
    if (!tiled && c % 32) return false;
    uint32_t stride, offset, dilation, rows = 0;
    if (mode == NVMTL_DW_DILATED) {
        stride = 1; offset = 0; dilation = p[20];
        if ((dilation != 2 && dilation != 4) || w % (4 * dilation)) return false;
    } else if (mode == NVMTL_DW_STRIDE2) {
        stride = 2; offset = 1; dilation = 1;
        if (w % 4 || h % 2) return false;
    } else if (tiled) {
        stride = mode == NVMTL_DW_TILE1 ? 1 : 2;
        offset = stride - 1;
        dilation = 1;
        rows = p[35];
        // Only the observed even output tiles and their row tails have a
        // known reduction order. Eight-row tiles are specific to stride 1.
        if (rows != 4 && rows != 6 && !(stride == 1 && rows == 8)) return false;
        if (w % (2 * stride) || h % (2 * stride)) return false;
    } else return false;

    const uint32_t conv[36] = {
        w, h, 1, c, w / stride, h / stride, 1, c, offset, offset, 0, 0,
        3, 3, 1, 0, stride, stride, 1, 0, dilation, dilation, 1, 0,
        0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, rows
    };
    if (memcmp(p, conv, sizeof conv)) return false;

    /* Bound verification scratch and keep the vector address arithmetic in range. */
    const uint64_t elements = (uint64_t)ow * oh * c;
    if (elements < 32768 || elements > (4u << 20)) return false;
    const uint32_t widths[] = {w, 3, 1, ow}, heights[] = {h, 3, 1, oh};
    for (unsigned i = 0; i < 4; i++) {
        const uint32_t *a = kp + 20 * i;
        const uint32_t pixel = i == 2 ? 0 : c, row = pixel * widths[i];
        const uint32_t layout[20] = {
            0, 0, 0, 0, c, widths[i], heights[i], 1, 1, pixel, row, 0, 1, 0, pixel, 0, row, 0, 0, 0
        };
        if (memcmp(a, layout, sizeof layout)) return false;
        if ((offsets[i] & 15) || offsets[i] > lengths[i] ||
            (uint64_t)c * widths[i] * heights[i] > (lengths[i] - offsets[i]) / sizeof(float)) return false;
    }
    return true;
}

/* Distinct buffer views can still overlap in one Metal heap. */
static inline bool nvmtl_dw_overlap(uint64_t a, uint32_t na, uint64_t b, uint32_t nb)
{
    return a <= b ? b - a < (uint64_t)na * sizeof(float) : a - b < (uint64_t)nb * sizeof(float);
}

static inline bool nvmtl_dw_accept(uint32_t matches, uint32_t elements, const uint64_t times[4])
{
    return elements && !(elements % 4) && matches == elements / 4 &&
           times[0] && times[0] < times[1] && times[1] <= times[2] &&
           times[2] < times[3] && times[3] != UINT64_MAX &&
           (double)(times[3] - times[2]) <= 0.9 * (double)(times[1] - times[0]);
}
#endif
