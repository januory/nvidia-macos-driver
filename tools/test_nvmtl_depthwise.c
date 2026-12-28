/* cc -std=c11 -O2 tools/test_nvmtl_depthwise.c -o /tmp/test_nvmtl_depthwise && /tmp/test_nvmtl_depthwise */
#include "../plugin/nvmtl_depthwise.h"
#include <assert.h>
#include <stdio.h>

static void program(const char *hex, enum nvmtl_dw_mode mode)
{
    uint8_t digest[32];
    for (unsigned i = 0; i < 32; i++) assert(sscanf(hex + i * 2, "%2hhx", &digest[i]) == 1);
    assert(nvmtl_dw_program(digest) == mode);
    for (unsigned i = 0; i < 32; i++) {
        digest[i] ^= 1;
        assert(nvmtl_dw_program(digest) == NVMTL_DW_NONE);
        digest[i] ^= 1;
    }
}

static void layout_rows(unsigned w, unsigned h, unsigned c, unsigned s, unsigned d, unsigned rows, bool valid)
{
    enum nvmtl_dw_mode mode = s == 1 ? NVMTL_DW_DILATED : NVMTL_DW_STRIDE2;
    if (rows) mode = s == 1 ? NVMTL_DW_TILE1 : NVMTL_DW_TILE2;
    uint32_t p[36] = {w,h,1,c, w/s,h/s,1,c, s-1,s-1,0,0, 3,3,1,0, s,s,1,0, d,d,1,0, [29]=1, [35]=rows};
    uint32_t kp[112] = {0};
    uint64_t lengths[4], offsets[4] = {16, 32, 48, 64};
    const unsigned x[] = {w,3,1,w/s}, y[] = {h,3,1,h/s};
    for (unsigned i = 0; i < 4; i++) {
        uint32_t *a = kp + 20 * i;
        a[4] = c; a[5] = x[i]; a[6] = y[i]; a[7] = a[8] = a[12] = 1;
        if (i != 2) { a[9] = a[14] = c; a[10] = a[16] = c * x[i]; }
        lengths[i] = offsets[i] + (uint64_t)x[i] * y[i] * c * sizeof(float);
    }
    assert(nvmtl_dw_layout(mode, kp, p, lengths, offsets) == valid);
    if (!valid) return;
    assert(!nvmtl_dw_layout(NVMTL_DW_NONE, kp, p, lengths, offsets));
    assert(!nvmtl_dw_layout(s == 1 ? NVMTL_DW_STRIDE2 : NVMTL_DW_DILATED, kp, p, lengths, offsets));
    for (unsigned i = 0; i < 4; i++) {
        lengths[i]--;
        assert(!nvmtl_dw_layout(mode, kp, p, lengths, offsets));
        lengths[i]++;
        offsets[i] -= 4;
        assert(!nvmtl_dw_layout(mode, kp, p, lengths, offsets));
        uint64_t save = offsets[i];
        offsets[i] = UINT64_MAX - 15;
        assert(!nvmtl_dw_layout(mode, kp, p, lengths, offsets));
        offsets[i] = save + 4;
    }
    for (unsigned i = 0; i < 80 + 36; i++) {
        uint32_t *v = i < 80 ? kp + i : p + (i - 80);
        *v ^= 1;
        assert(!nvmtl_dw_layout(mode, kp, p, lengths, offsets));
        *v ^= 1;
    }
}

static void layout(unsigned w, unsigned h, unsigned c, unsigned s, unsigned d, bool valid)
{
    layout_rows(w, h, c, s, d, 0, valid);
}

int main(void)
{
    program("2d8736d6ac8a77fa539dafdc3c275ac80821f4a82eb642148e19751a9b8d4146", NVMTL_DW_DILATED);
    program("b281aebafd04ebf888a40dd61b112f37e200731508f5c14212d02a1d45fab7f1", NVMTL_DW_STRIDE2);
    program("f71a12a11405f7a29d5c2f2ace1040f9f2b8deb09d7c1ac1bbd0c55670ec195a", NVMTL_DW_TILE1);
    program("7530a0e62683eda9fdb09d2251308cb2a10a621272aa8613e8b10ca2500d25d3", NVMTL_DW_TILE1);
    program("65ab046fd8877b27142e0d132aa4e93b3485f400c72467684a03e619e25805d5", NVMTL_DW_TILE2);
    program("ec5aedfa1ba56d900c1f932369f923bdd17a0c05c831d818c857290dcba10e3f", NVMTL_DW_TILE2);
    layout_rows(320,320,32,1,1,8,true);
    layout_rows(128,72,32,1,1,6,true);
    layout_rows(64,36,144,1,1,8,true);
    layout_rows(64,36,144,2,1,4,true);
    layout_rows(160,160,144,2,1,6,true);
    layout_rows(64,36,144,1,2,8,false);
    layout_rows(64,36,144,1,1,5,false);
    layout_rows(64,36,144,2,1,8,false);
    layout_rows(64,38,144,2,1,4,false);
    layout_rows(64,35,144,1,1,6,false);
    layout_rows(64,36,152,1,1,4,false);
    layout_rows(64,35,144,2,1,4,false);
    layout_rows(62,36,144,2,1,4,false);
    layout(32,18,384,1,2,true);
    layout(32,18,576,1,2,true);
    layout(32,18,960,1,4,true);
    layout(128,72,96,2,1,true);
    layout(24,18,384,1,4,false);
    layout(32,18,383,1,2,false);
    layout(32,18,384,1,3,false);
    layout(126,72,96,2,1,false);
    layout(128,71,96,2,1,false);
    layout(16,16,32,1,2,false);
    layout(16384,16384,8192,1,4,false);
    assert(nvmtl_dw_overlap(48,64,48,1));
    assert(nvmtl_dw_overlap(16,12,60,4));
    assert(!nvmtl_dw_overlap(16,12,64,4));
    assert(nvmtl_dw_overlap(60,4,16,12));
    assert(!nvmtl_dw_overlap(64,4,16,12));
    uint64_t t[] = {10,110,210,300};
    assert(nvmtl_dw_accept(32,128,t));
    assert(!nvmtl_dw_accept(31,128,t));
    assert(!nvmtl_dw_accept(0,0,t));
    assert(!nvmtl_dw_accept(32,129,t));
    for (unsigned i = 0; i < 4; i++) {
        uint64_t saved = t[i];
        t[i] = UINT64_MAX;
        assert(!nvmtl_dw_accept(32,128,t));
        t[i] = 0;
        assert(!nvmtl_dw_accept(32,128,t));
        t[i] = saved;
    }
    t[3]++;
    assert(!nvmtl_dw_accept(32,128,t));
    t[3] = 210;
    assert(!nvmtl_dw_accept(32,128,t));
    t[3] = 220; t[0] = 111;
    assert(!nvmtl_dw_accept(32,128,t));
    puts("PASS depthwise program, layout, bounds and timing");
}
