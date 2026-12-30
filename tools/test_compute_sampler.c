/* cc -std=c11 -O2 tools/test_compute_sampler.c -o /tmp/test_compute_sampler && /tmp/test_compute_sampler */
#include "../plugin/nvmtl_compute_sampler.h"
#include <assert.h>
#include <stdio.h>

#define OP(n, opcode) (((n) << 16) | (opcode))

int main(void)
{
    /* Instruction subset seen after VTMTS specializes BGRA -> NV12. The
       module declares and loads a sampler but only fetches and writes. */
    uint32_t w[] = {
        0x07230203, 0x10000, 0, 64, 0,
        OP(3, 22), 1, 32,                    /* float */
        OP(9, 25), 2, 1, 1, 0, 0, 0, 1, 0,  /* float 2D */
        OP(9, 25), 3, 1, 1, 0, 0, 0, 2, 0,  /* storage */
        OP(2, 26), 4,                        /* sampler */
        OP(3, 22), 5, 16,                    /* half */
        OP(5, 54), 6, 7, 0, 8,
        OP(4, 61), 4, 9, 10,
        OP(5, 95), 11, 12, 13, 14,
        OP(4, 99), 15, 16, 12,
    };
    assert(nvmtl_compute_fetch_only(w, sizeof w));
    assert(!nvmtl_compute_fetch_only(w, sizeof w - 1));
    assert(!nvmtl_compute_fetch_only(w, sizeof w - 4));
    assert(!nvmtl_compute_fetch_only(w, sizeof w - 16));
    assert(!nvmtl_compute_fetch_only(NULL, sizeof w));
    w[28] = OP(3, 27);  /* a mixed fetch and sample kernel */
    w[30] = 2;
    assert(!nvmtl_compute_fetch_only(w, sizeof w));
    w[28] = OP(3, 22);
    w[30] = 16;
    w[10] = 5;          /* non-f32 source */
    assert(!nvmtl_compute_fetch_only(w, sizeof w));
    w[10] = 1;
    assert(nvmtl_compute_fetch_only(w, sizeof w));
    w[26] = OP(2, 19);  /* no sampler */
    assert(!nvmtl_compute_fetch_only(w, sizeof w));
    w[26] = 0;
    assert(!nvmtl_compute_fetch_only(w, sizeof w));
    puts("compute sampler specialization checks passed");
}
