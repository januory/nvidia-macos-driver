// cc -std=c11 -Wall -Wextra -Werror tools/test_nvencvt_nv12.c -o /tmp/test-nv12
#include "../vendor/nvenc/vt/nvencvt_nv12.h"
#include <assert.h>
#include <stdio.h>

int main(void)
{
    for (size_t bytes = 1; bytes <= 2; ++bytes) {
        for (size_t w = 3; w <= 4; ++w) {
            for (size_t h = 3; h <= 4; ++h) {
                uint8_t src[4 * 9], dst[4 * 11];
                for (size_t i = 0; i < sizeof src; ++i) src[i] = (uint8_t)i;
                memset(dst, 0xff, sizeof dst);
                assert(nvencvt_extend_plane(dst, 11, 4, 4, src, 9, w, h, bytes));
                for (size_t y = 0; y < 4; ++y) {
                    for (size_t x = 0; x < 4; ++x) {
                        size_t i = (y < h ? y : h - 1) * 9 + (x < w ? x : w - 1) * bytes;
                        assert(memcmp(dst + y * 11 + x * bytes, src + i, bytes) == 0);
                    }
                    for (size_t x = 4 * bytes; x < 11; ++x) assert(dst[y * 11 + x] == 0xff);
                }
            }
        }
    }
    uint8_t a[16] = {0}, b[16] = {0};
    assert(!nvencvt_extend_plane(a, 4, 4, 4, b, 3, 4, 4, 1));
    assert(!nvencvt_extend_plane(a, 4, 4, 4, b, 8, 3, 3, 2));
    assert(!nvencvt_extend_plane(a, 4, 4, 4, b, 4, 0, 4, 1));
    assert(!nvencvt_extend_plane(a, 4, 4, 4, b, 4, 4, 2, 1));
    assert(!nvencvt_extend_plane(a, 4, 4, 4, b, SIZE_MAX, 4, 4, 1));
    assert(!nvencvt_extend_plane(a, 4, 4, 4, NULL, 4, 4, 4, 1));
    puts("NV12 edge extension passed");
}
