/*
 * NullMoth NVIDIA driver for macOS
 * Copyright (c) 2026 NullMoth Systems.
 * SPDX-License-Identifier: GPL-3.0-only
 */

#include <metal_stdlib>
using namespace metal;

constant uint BK = 16;

template <uint BM, uint BN, uint TM, uint TN>
static inline void nvconv_body(device const float *src ,
                         device const float *wts ,
                         device float *dst , device const float *bias, device const float *res, uint epi,
                         constant uint *kp ,
                         constant uint *cp ,
                         uint3 tgp, uint lid, threadgroup float (*As)[BM + 4], threadgroup float (*Bs)[BN + 4],
                         uint nsplit = 1, device float *part = nullptr)
{
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sC = kp[8], sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCo = kp[28], wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];

    const uint M = batch * dh * dw, N = cout, K = kh * kw * cin;
    // epi's high byte is a fused depth-to-space factor r (1 = none). MPS writes Super Resolution's 48x48x64 -> 1024
    // conv straight into a 192x192x64 image: channel co = (dy*r + dx)*(cout/r^2) + c lands at (oy*r + dy, ox*r + dx, c).
    // Solved from its dump (nvcdump4 shuf), max abs error 8.9e-7 against MPS; verification still decides at run time.
    const uint shuf = max(epi >> 8, 1u), shC = cout / (shuf * shuf);
    epi &= 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const bool fast = (cin % BK) == 0;

    const uint ACNT = BK * BM / 256, akk = lid % BK, amm0 = lid / BK;
    uint am_n[ACNT]; int am_bx[ACNT], am_by[ACNT]; bool am_ok[ACNT];
    for (uint i = 0; i < ACNT; i++) {
        const uint am = m0 + amm0 + 16 * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint BCNT = BK * BN / 256, bkk = lid / (BN / BCNT), bnn = (lid % (BN / BCNT)) * BCNT;

    const uint tx = lid % 16, ty = lid / 16;
    float acc[TM][TN] = {{0}};

    // split-K: grid z picks a BK-aligned slice of the reduction; each slice writes raw sums to part[z][m][n] and
    // nvconv_reduce adds the slices and applies the epilogue. nsplit 1 = the whole reduction, epilogue here.
    const uint kChunk = ((K + nsplit - 1) / nsplit + BK - 1) / BK * BK;
    const uint kBeg = tgp.z * kChunk, kEnd = min(K, kBeg + kChunk);
    for (uint k0 = kBeg; k0 < kEnd; k0 += BK) {
        uint tci0 = 0, tix = 0, tiy = 0;
        if (fast) { tci0 = k0 % cin; const uint t = k0 / cin; tix = t % kw; tiy = t / kw; }
        {
            const uint k = k0 + akk;
            uint ci = 0, ix = 0, iy = 0;
            const bool kok = k < K;
            if (kok) {
                if (fast) { ci = tci0 + akk; ix = tix; iy = tiy; }
                else { ci = k % cin; const uint t = k / cin; ix = t % kw; iy = t / kw; }
            }
            for (uint i = 0; i < ACNT; i++) {
                float v = 0.0f;
                if (kok && am_ok[i]) {
                    const int x = am_bx[i] + int(ix * dilx), y = am_by[i] + int(iy * dily);
                    if (x >= 0 && y >= 0 && uint(x) < sw && uint(y) < sh) v = src[ci * sC + uint(x) * sW + uint(y) * sH + am_n[i] * sN];
                }
                As[akk][amm0 + 16 * i] = v;
            }
        }
        {
            const uint k = k0 + bkk;
            float v[4] = {0, 0, 0, 0};
            if (k < K) {
                uint ci, ix, iy;
                if (fast) { ci = tci0 + bkk; ix = tix; iy = tiy; }
                else { ci = k % cin; const uint t = k / cin; ix = t % kw; iy = t / kw; }
                const uint base = ci * wCi + ix * wKw + iy * wKh;
                for (uint j = 0; j < BCNT; j++) { const uint co = n0 + bnn + j; v[j] = co < N ? wts[co * wCo + base] : 0.0f; }
            }
            for (uint j = 0; j < BCNT; j++) Bs[bkk][bnn + j] = v[j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // A runtime trip count (exact: rows past K were zero-filled) keeps NIR from unrolling all 16 steps; unrolled,
        // the scheduler hoisted all 96 shared loads ahead of 256 FMAs and the kernel needed 152 registers (12 warps/SM);
        // as a loop it needs 64 (32 warps/SM).
        const uint kkN = min(BK, kEnd - k0);
        for (uint kk = 0; kk < kkN; kk++) {
            float a[TM], b[TN];
            for (uint i = 0; i < TM; i++) a[i] = As[kk][ty * TM + i];
            for (uint j = 0; j < TN; j++) b[j] = Bs[kk][tx * TN + j];
            for (uint i = 0; i < TM; i++) for (uint j = 0; j < TN; j++) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < TM; i++) {
        const uint m = m0 + ty * TM + i;
        if (m >= M) continue;
        const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
        const uint ob = ox * oW + oy * oH + n * oN;
        for (uint j = 0; j < TN; j++) {
            const uint co = n0 + tx * TN + j;
            if (co >= N) continue;
            if (part) { part[(tgp.z * M + m) * N + co] = acc[i][j]; continue; }
            float v = acc[i][j];
            if (epi == 4) { v = v > 0.0f ? v : v * (bias ? bias[co] : 0.0f); }
            else {
                v += bias ? bias[co] : 0.0f;
                if (epi == 1 || epi == 5) v = max(v, 0.0f); else if (epi == 2) v = clamp(v, 0.0f, 6.0f); else if (epi == 3) v = 1.0f / (1.0f + exp(-v));
            }
            // 5 and 6: a residual block that adds its own input back (input + ReLU(conv + bias), input + conv + bias).
            // Solved from a dumped Super Resolution layer, where MPS matched 5 to 4.5e-7 on all 147,456 outputs.
            // Only an output the same size and channel count as its input can be one; verification decides the rest.
            if ((epi == 5 || epi == 6) && co < cin && ox < sw && oy < sh) v += src[co * sC + ox * sW + oy * sH + n * sN];
            // the residual has its OWN strides (array 3, words 68..71): a concat-branch output is strided (Super
            // Resolution's 48x48 layer writes 64 of 256 channels per pixel) while its residual input stays dense, and
            // reading it with the output's strides was the whole of that layer's refusal (dump 43204-68, numpy exact)
            if (res) v += res[co * kp[68] + ox * kp[69] + oy * kp[70] + n * kp[71]];
            if (shuf > 1) {
                const uint q = co / shC, c = co % shC;
                dst[c * oC + (ox * shuf + q % shuf) * oW + (oy * shuf + q / shuf) * oH + n * oN] = v;
            } else {
                dst[co * oC + ob] = v;
            }
        }
    }
}

kernel void nvconv3_b(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]],
                      constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][128 + 4]; threadgroup float Bs[BK][64 + 4]; nvconv_body<128, 64, 8, 4>(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv3_s(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]],
                      constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][64 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<64, 32, 4, 2>(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv4_b(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][128 + 4]; threadgroup float Bs[BK][64 + 4]; nvconv_body<128, 64, 8, 4>(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv4_s(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][64 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<64, 32, 4, 2>(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv5_b(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                      constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][128 + 4]; threadgroup float Bs[BK][64 + 4]; nvconv_body<128, 64, 8, 4>(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv5_s(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                      constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][64 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<64, 32, 4, 2>(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv_cmp(device const float *a [[buffer(5)]], device const float *b [[buffer(6)]], device atomic_uint *bad [[buffer(7)]],
                       constant uint &n [[buffer(8)]], device float *sample [[buffer(9)]], uint gid [[thread_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]])
{
    // A variant that mismatches everywhere had every thread add to the same counter: 295k serialized atomics took
    // ~100 ms per compare on an RTX 5060 (14.6 s of GPU across one Geekbench run), and one add per SIMD group still
    // took 109 ms on a 9.8M-element output. The verdict only needs "any mismatch", so the count stops near 4096
    // (the log then reads it as a floor): one add per SIMD group, skipped once the counter is past the cap.
    uint m = 0;
    if (gid < n) {
        const float x = a[gid], y = b[gid];
        if (gid < 6) { sample[gid * 2] = x; sample[gid * 2 + 1] = y; }
        m = (fabs(x - y) <= 1e-3f * fabs(x) + 1e-4f) ? 0u : 1u;
    }
    const uint s = simd_sum(m);
    if (lane == 0 && s && atomic_load_explicit(bad, memory_order_relaxed) < 4096u)
        atomic_fetch_add_explicit(bad, s, memory_order_relaxed);
}
// Copies n floats from buffer 5 to buffer 6. Used only by the NVMTL_NVCONV_DUMP diagnostic, which moves a refused
// layer's input, weights and both outputs into CPU-readable buffers so its rule can be solved offline.
kernel void nvconv_copy(device const float *a [[buffer(5)]], device float *b [[buffer(6)]], constant uint &n [[buffer(8)]],
                        uint gid [[thread_position_in_grid]])
{
    if (gid < n) b[gid] = a[gid];
}
// 32x32 tiles: for small layers (e.g. a 48x48x64 -> 64 3x3 residual block) the 64x32 tiles leave only 72 threadgroups
// for a 30-SM GPU; these give 4x as many output tiles per layer.
kernel void nvconv3_t(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]],
                      constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][32 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<32, 32, 2, 2>(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv4_t(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][32 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<32, 32, 2, 2>(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, As, Bs); }
kernel void nvconv5_t(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                      constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][32 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<32, 32, 2, 2>(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, As, Bs); }

// split-K kernels: 32x32 tiles, grid z = nsplit slices of the reduction, raw sums to part (buffer 7).
kernel void nvconv4_k(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device float *dst [[buffer(3)]], device float *part [[buffer(7)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                      constant uint &epi [[buffer(30)]], constant uint &nsplit [[buffer(28)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][32 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<32, 32, 2, 2>(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, As, Bs, nsplit, part); }
kernel void nvconv5_k(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                      device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], device float *part [[buffer(7)]], constant uint *kp [[buffer(23)]],
                      constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]], constant uint &nsplit [[buffer(28)]],
                      uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]])
{ threadgroup float As[BK][32 + 4]; threadgroup float Bs[BK][32 + 4]; nvconv_body<32, 32, 2, 2>(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, As, Bs, nsplit, part); }
// Adds the split-K slices for one output and applies the same epilogue as nvconv_body (bias, activation, residual).
// form = number of arrays (4: src, wts, bias, dst; 5: + res). One thread per output element, gid = m * N + co.
kernel void nvconv_reduce(device const float *src [[buffer(0)]], device const float *bias [[buffer(2)]], device const float *res [[buffer(3)]],
                          device float *dst4 [[buffer(4)]], device float *dst3 [[buffer(5)]], device const float *part [[buffer(7)]],
                          constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                          constant uint &nsplit [[buffer(28)]], constant uint &form [[buffer(27)]], uint gid [[thread_position_in_grid]])
{
    const uint cin = cp[32], cout = cp[33], batch = cp[37], sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const uint sC = kp[8], sW = kp[9], sH = kp[10], sN = kp[11];
    const uint ob0 = form == 5 ? 80u : 60u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout;
    if (gid >= M * N) return;
    const uint m = gid / N, co = gid % N;
    const uint ep = epi & 0xffu;   // the driver sends the depth-to-space factor in the byte above (split-K never runs with one)
    float v = 0.0f;
    for (uint z = 0; z < nsplit; z++) v += part[(z * M + m) * N + co];
    const uint ox = m % dw, t2 = m / dw, oy = t2 % dh, n = t2 / dh;
    const uint ob = ox * oW + oy * oH + n * oN;
    if (ep == 4) { v = v > 0.0f ? v : v * bias[co]; }
    else {
        v += bias[co];
        if (ep == 1 || ep == 5) v = max(v, 0.0f); else if (ep == 2) v = clamp(v, 0.0f, 6.0f); else if (ep == 3) v = 1.0f / (1.0f + exp(-v));
    }
    if ((ep == 5 || ep == 6) && co < cin && ox < sw && oy < sh) v += src[co * sC + ox * sW + oy * sH + n * sN];
    if (form == 5) v += res[co * kp[68] + ox * kp[69] + oy * kp[70] + n * kp[71]];   // residual's own strides, as above
    device float *dst = form == 5 ? dst4 : dst3;
    dst[co * oC + ob] = v;
}

// Load a four-channel slice of a row, zero-padding only the last tile.
// packed_float4 also accepts a row or view starting on a four-byte boundary.
static inline float4 nvconv_load4(device const float *base, uint row, uint pitch, uint col, uint width) {
    if (col >= width) return 0.0f;
    device const float *p = base + row * pitch + col;
    const uint left = width - col;
    if (left >= 4) return *(device const packed_float4 *)p;
    return float4(p[0], left > 1 ? p[1] : 0.0f, left > 2 ? p[2] : 0.0f, 0.0f);
}

// One 16x16 output fragment. The hi/lo split and the order of the
// three products must agree between separate and fused convolutions.
template <uint A, uint B>
static inline __attribute__((always_inline)) void nvconv_mma16(thread simdgroup_float8x8 *acc,
                                threadgroup half *Ah, threadgroup half *Al,
                                threadgroup half *Bh, threadgroup half *Bl) {
    simdgroup_half8x8 ah[2][2], al[2][2];
    for (uint i = 0; i < 2; i++) {
        const uint r = i * 8 * A;
        simdgroup_load(ah[i][0], Ah + r, A); simdgroup_load(ah[i][1], Ah + r + 8, A);
        simdgroup_load(al[i][0], Al + r, A); simdgroup_load(al[i][1], Al + r + 8, A);
    }
    for (uint j = 0; j < 2; j++) {
        const uint c = j * 8;
        simdgroup_half8x8 bh0, bh1, bl0, bl1;
        simdgroup_load(bh0, Bh + c, B); simdgroup_load(bh1, Bh + 8 * B + c, B);
        simdgroup_load(bl0, Bl + c, B); simdgroup_load(bl1, Bl + 8 * B + c, B);
        for (uint i = 0; i < 2; i++) {
            const uint t = 2 * j + i;
            simdgroup_multiply_accumulate(acc[t], al[i][0], bh0, acc[t]);
            simdgroup_multiply_accumulate(acc[t], al[i][1], bh1, acc[t]);
        }
        for (uint i = 0; i < 2; i++) {
            const uint t = 2 * j + i;
            simdgroup_multiply_accumulate(acc[t], ah[i][0], bl0, acc[t]);
            simdgroup_multiply_accumulate(acc[t], ah[i][1], bl1, acc[t]);
        }
        for (uint i = 0; i < 2; i++) {
            const uint t = 2 * j + i;
            simdgroup_multiply_accumulate(acc[t], ah[i][0], bh0, acc[t]);
            simdgroup_multiply_accumulate(acc[t], ah[i][1], bh1, acc[t]);
        }
    }
}

// Tensor-core variant of nvconv_body<64, 32, 4, 2>: same operands, tiling, split-K and epilogue. Each fp32 operand is
// split into a half pair (hi = half(v), lo = half(v - hi)) and C += Ahi*Bhi + Ahi*Blo + Alo*Bhi in fp32, which keeps
// ~21 bits of each product where a single half product keeps 11; the per-layer verification against MPS still decides.
template <bool Point = false, bool Upscale = false>
static inline void nvconv_mma_body(device const float *src, device const float *wts, device float *dst,
                                   device const float *bias, device const float *res, uint epi,
                                   constant uint *kp, constant uint *cp, uint3 tgp, uint lid, uint sg,
                                   threadgroup half *Ah, threadgroup half *Al,
                                   threadgroup half *Bh, threadgroup half *Bl,
                                   threadgroup float *Cs, uint nsplit = 1, device float *part = nullptr)
{
    // Contiguous 1x1 layers are a matrix multiply. Half-sized output tiles
    // expose more parallelism on the small spatial grids of bottleneck layers.
    constexpr uint BM = Point || Upscale ? 32 : 64, BN = 32, TM = 4, TN = 2;
    constexpr uint threads = BM * BN / (TM * TN), rows = threads / BK;
    const uint cin = cp[32], cout = cp[33], kw = cp[34], kh = cp[35], batch = cp[37];
    const uint sw = cp[38], sh = cp[39], dw = cp[40], dh = cp[41];
    const int offx = as_type<int>(cp[44]), offy = as_type<int>(cp[45]);
    const uint strx = cp[46], stry = cp[47], dilx = cp[48], dily = cp[49];
    const uint sC = kp[8], sW = kp[9], sH = kp[10], sN = kp[11];
    const uint wCo = kp[28], wCi = kp[29], wKw = kp[30], wKh = kp[31];
    const uint ob0 = res ? 80u : bias ? 60u : 40u;
    const uint oC = kp[ob0 + 8], oW = kp[ob0 + 9], oH = kp[ob0 + 10], oN = kp[ob0 + 11];
    const uint M = batch * dh * dw, N = cout, K = Point ? cin : kh * kw * cin;
    const uint shuf = Point ? 1u : max(epi >> 8, 1u), shC = cout / (shuf * shuf);
    epi &= 0xffu;
    const uint m0 = tgp.x * BM, n0 = tgp.y * BN;
    const bool fast = (cin % BK) == 0;
    const uint ACNT = BK * BM / threads, akk = lid % BK, amm0 = lid / BK;
    uint am_n[ACNT]; int am_bx[ACNT], am_by[ACNT]; bool am_ok[ACNT];
    for (uint i = 0; i < ACNT; i++) {
        const uint am = m0 + amm0 + rows * i;
        am_ok[i] = am < M;
        const uint aox = am % dw, at2 = am / dw, aoy = at2 % dh;
        am_n[i] = at2 / dh; am_bx[i] = int(aox * strx) + offx; am_by[i] = int(aoy * stry) + offy;
    }
    const uint BCNT = BK * BN / threads, bkk = lid / (BN / BCNT), bnn = (lid % (BN / BCNT)) * BCNT;
    // Each simdgroup owns a 16x16 output tile.
    const uint mr = (sg / 2) * 16, nc = (sg % 2) * 16;
    simdgroup_float8x8 acc[4];
    for (uint t = 0; t < 4; t++) acc[t] = simdgroup_float8x8(0.0f);
    const uint kChunk = ((K + nsplit - 1) / nsplit + BK - 1) / BK * BK;
    const uint kBeg = tgp.z * kChunk, kEnd = min(K, kBeg + kChunk);
    for (uint k0 = kBeg; k0 < kEnd; k0 += BK) {
        if (Point || Upscale) {
            // 128 threads cover both the 32x16 input and 16x32 weights.
            const uint ar = lid / 4, ac = (lid % 4) * 4;
            const uint br = lid / 8, bc = (lid % 8) * 4;
            float4 av, bv;
            if (Upscale) {
                // Aligned NHWC 3x3, 64 inputs per tap. The 32-pixel tile
                // may cross a scanline, so pad each source pixel separately.
                const uint m = m0 + ar, x = m % 48 + (k0 / 64) % 3 - 1, y = m / 48 + k0 / 192 - 1;
                av = x < 48 && y < 48 ? *(device const packed_float4 *)(src + (y * 48 + x) * 64 + k0 % 64 + ac) : float4(0);
                bv = *(device const packed_float4 *)(wts + (k0 + br) * 1024 + n0 + bc);
            } else if (M % BM == 0 && N % BN == 0 && K % BK == 0) {
                av = *(device const packed_float4 *)(src + (m0 + ar) * sW + k0 + ac);
                bv = *(device const packed_float4 *)(wts + (k0 + br) * wCi + n0 + bc);
            } else {
                av = m0 + ar < M ? nvconv_load4(src, m0 + ar, sW, k0 + ac, K) : float4(0);
                bv = k0 + br < K ? nvconv_load4(wts, k0 + br, wCi, n0 + bc, N) : float4(0);
            }
            const half4 ah = half4(av), bh = half4(bv);
            *(threadgroup packed_half4 *)(Ah + ar * (BK + 8) + ac) = ah;
            *(threadgroup packed_half4 *)(Al + ar * (BK + 8) + ac) = half4(av - float4(ah));
            *(threadgroup packed_half4 *)(Bh + br * 40 + bc) = bh;
            *(threadgroup packed_half4 *)(Bl + br * 40 + bc) = half4(bv - float4(bh));
        } else {
            uint tci0 = 0, tix = 0, tiy = 0;
            if (fast) { tci0 = k0 % cin; const uint t = k0 / cin; tix = t % kw; tiy = t / kw; }
            {
                const uint k = k0 + akk;
                uint ci = 0, ix = 0, iy = 0;
                const bool kok = k < K;
                if (kok) {
                    if (fast) { ci = tci0 + akk; ix = tix; iy = tiy; }
                    else { ci = k % cin; const uint t = k / cin; ix = t % kw; iy = t / kw; }
                }
                for (uint i = 0; i < ACNT; i++) {
                    float v = 0.0f;
                    if (kok && am_ok[i]) {
                        const int x = am_bx[i] + int(ix * dilx), y = am_by[i] + int(iy * dily);
                        if (x >= 0 && y >= 0 && uint(x) < sw && uint(y) < sh) v = src[ci * sC + uint(x) * sW + uint(y) * sH + am_n[i] * sN];
                    }
                    const half h = half(v);
                    Ah[(amm0 + rows * i) * (BK + 8) + akk] = h; Al[(amm0 + rows * i) * (BK + 8) + akk] = half(v - float(h));
                }
            }
            {
                const uint k = k0 + bkk;
                float v[BCNT];
                for (uint j = 0; j < BCNT; j++) v[j] = 0.0f;
                if (k < K) {
                    uint ci, ix, iy;
                    if (fast) { ci = tci0 + bkk; ix = tix; iy = tiy; }
                    else { ci = k % cin; const uint t = k / cin; ix = t % kw; iy = t / kw; }
                    const uint base = ci * wCi + ix * wKw + iy * wKh;
                    for (uint j = 0; j < BCNT; j++) { const uint co = n0 + bnn + j; v[j] = co < N ? wts[co * wCo + base] : 0.0f; }
                }
                for (uint j = 0; j < BCNT; j++) { const half h = half(v[j]); Bh[bkk * 40 + bnn + j] = h; Bl[bkk * 40 + bnn + j] = half(v[j] - float(h)); }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Both 8-row halves consume the same B fragment. Issue each pair
        // before reading either result so the translator can fuse M and K.
        nvconv_mma16<BK + 8, 40>(acc, Ah + mr * (BK + 8), Al + mr * (BK + 8), Bh + nc, Bl + nc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // NVMTL keeps each lane's two adjacent FP32 results in slots 0 and 1
    // (matrix8_lane / matrix8_pack in the AIR translator). On ordinary
    // pointwise epilogues avoid staging all 1024 results through Cs.
    // This condition is uniform across the group, including boundary tiles.
    if ((Point || Upscale) && N % 2 == 0 && (!res || kp[68] == 1) && epi <= 2) {
        const uint lane = lid & 31;
        const uint row = ((lane >> 1) & 3) | ((lane >> 2) & 4);
        const uint col = ((lane & 1) << 1) | ((lane >> 1) & 4);
        for (uint j = 0; j < 2; ++j) {
            const uint co = n0 + nc + j * 8 + col;
            if (co >= N) continue;
            const float2 b = bias ? *(device const packed_float2 *)(bias + co) : float2(0);
            for (uint i = 0; i < 2; ++i) {
                const uint m = m0 + mr + i * 8 + row;
                if (m >= M) continue;
                const uint t = 2 * j + i;
                float2 v = float2(acc[t].thread_elements()[0], acc[t].thread_elements()[1]) + b;
                if (epi == 1) v = max(v, float2(0));
                if (epi == 2) v = clamp(v, float2(0), float2(6));
                if (res) v += *(device const packed_float2 *)(res + m * kp[69] + co);
                uint out = m * oW + co;
                if (Upscale) {
                    const uint q = co / 64;
                    out = ((m / 48 * 4 + q / 4) * 192 + m % 48 * 4 + q % 4) * 64 + co % 64;
                }
                *(device packed_float2 *)(dst + out) = v;
            }
        }
        return;
    }
    for (uint j = 0; j < 2; j++)
        for (uint i = 0; i < 2; i++)
            simdgroup_store(acc[2 * j + i], Cs + (mr + i * 8) * 36 + nc + j * 8, 36);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint tx = lid % 16, ty = lid / 16;
    for (uint i = 0; i < TM; i++) {
        const uint m = m0 + ty * TM + i;
        if (m >= M) continue;
        const uint ox = Point ? m : m % dw, t2 = Point ? 0 : m / dw, oy = t2 % dh, n = t2 / dh;
        const uint ob = ox * oW + oy * oH + n * oN;
        for (uint j = 0; j < TN; j++) {
            const uint co = n0 + tx * TN + j;
            if (co >= N) continue;
            float v = Cs[(ty * TM + i) * 36 + tx * TN + j];
            if (part) { part[(tgp.z * M + m) * N + co] = v; continue; }
            if (epi == 4) { v = v > 0.0f ? v : v * (bias ? bias[co] : 0.0f); }
            else {
                v += bias ? bias[co] : 0.0f;
                if (epi == 1 || epi == 5) v = max(v, 0.0f); else if (epi == 2) v = clamp(v, 0.0f, 6.0f); else if (epi == 3) v = 1.0f / (1.0f + exp(-v));
            }
            if ((epi == 5 || epi == 6) && co < cin && (Point || (ox < sw && oy < sh))) v += src[co * sC + ox * sW + oy * sH + n * sN];
            if (res) v += res[co * kp[68] + ox * kp[69] + oy * kp[70] + n * kp[71]];
            if (shuf > 1) {
                const uint q = co / shC, c = co % shC;
                dst[c * oC + (ox * shuf + q % shuf) * oW + (oy * shuf + q / shuf) * oH + n * oN] = v;
            } else dst[co * oC + ob] = v;
        }
    }
}
kernel void nvconvm3_s(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]],
                       constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                       uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[64 * (BK + 8)], Al[64 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[64 * 36];
  nvconv_mma_body(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }
kernel void nvconvm4_s(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                       device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                       uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[64 * (BK + 8)], Al[64 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[64 * 36];
  nvconv_mma_body(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }
kernel void nvconvm5_s(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                       device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                       constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[64 * (BK + 8)], Al[64 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[64 * 36];
  nvconv_mma_body(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }

// Flat 1x1 variants, 128 threads per group. The host checks the row strides.
kernel void nvconvm3_p(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device float *dst [[buffer(2)]],
                       constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                       uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[32 * (BK + 8)], Al[32 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[32 * 36];
  nvconv_mma_body<true>(src, wts, dst, nullptr, nullptr, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }
kernel void nvconvm4_p(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                       device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                       uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[32 * (BK + 8)], Al[32 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[32 * 36];
  nvconv_mma_body<true>(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }
kernel void nvconvm5_p(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                       device const float *res [[buffer(3)]], device float *dst [[buffer(4)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]],
                       constant uint &epi [[buffer(30)]], uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[32 * (BK + 8)], Al[32 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[32 * 36];
  nvconv_mma_body<true>(src, wts, dst, bias, res, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }

kernel void nvconvm4_up4(device const float *src [[buffer(0)]], device const float *wts [[buffer(1)]], device const float *bias [[buffer(2)]],
                         device float *dst [[buffer(3)]], constant uint *kp [[buffer(23)]], constant uint *cp [[buffer(29)]], constant uint &epi [[buffer(30)]],
                         uint3 tgp [[threadgroup_position_in_grid]], uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]])
{ threadgroup half Ah[32 * (BK + 8)], Al[32 * (BK + 8)], Bh[BK * 40], Bl[BK * 40]; threadgroup float Cs[32 * 36];
  nvconv_mma_body<false, true>(src, wts, dst, bias, nullptr, epi, kp, cp, tgp, lid, sg, Ah, Al, Bh, Bl, Cs); }

// MPS channel-first depthwise 3x3, dense FP32 with one filter per channel.
// For dilation D, outputs x, x+D, x+2D, x+3D share six source columns.
// For stride two, adjacent outputs share the middle of five columns.
template <typename V, uint N, bool Dilated>
static inline void nvconv_dw3(const device V *src, const device V *weights,
                              const device V *bias, device V *dst,
                              constant uint *p, uint3 tid) {
    const uint c = tid.x, y = tid.z, channels = p[3] / (sizeof(V) / sizeof(float));
    const uint d = Dilated ? p[20] : 1;
    const uint x = (tid.y / d) * (N * d) + tid.y % d;
    if (c >= channels || x >= p[4] || y >= p[5]) return;

    V sum[N];
    for (uint j = 0; j < N; j++) sum[j] = V(0);
    for (uint r = 0; r < 3; r++) {
        // Unsigned underflow at the left and top also selects zero padding.
        const uint iy = Dilated ? y + r * d - d : 2 * y + r;
        if (iy >= p[1]) continue;
        constexpr uint columns = Dilated ? N + 2 : 2 * N + 1;
        V row[columns];
        for (uint j = 0; j < columns; j++) {
            const uint ix = Dilated ? x + j * d - d : 2 * x + j;
            row[j] = ix < p[0] ? src[(iy * p[0] + ix) * channels + c] : V(0);
        }
        for (uint k = 0; k < 3; k++) {
            const V w = weights[(3 * r + k) * channels + c];
            for (uint j = 0; j < N; j++)
                sum[j] = fma(row[(Dilated ? j : 2 * j) + k], w, sum[j]);
        }
    }
    const V b = bias[c];
    for (uint j = 0; j < N; j++)
        dst[(y * p[4] + x + j * d) * channels + c] = clamp(sum[j] + b, V(0), V(6));
}

kernel void nvconv_dw_dilated(const device float2 *src [[buffer(0)]], const device float2 *weights [[buffer(1)]],
                              const device float2 *bias [[buffer(2)]], device float2 *dst [[buffer(3)]],
                              constant uint *p [[buffer(29)]], uint3 tid [[thread_position_in_grid]]) {
    nvconv_dw3<float2, 4, true>(src, weights, bias, dst, p, tid);
}

kernel void nvconv_dw_stride2(const device float4 *src [[buffer(0)]], const device float4 *weights [[buffer(1)]],
                              const device float4 *bias [[buffer(2)]], device float4 *dst [[buffer(3)]],
                              constant uint *p [[buffer(29)]], uint3 tid [[thread_position_in_grid]]) {
    nvconv_dw3<float4, 2, false>(src, weights, bias, dst, p, tid);
}

// depthwiseConv_3x3 uses a different reduction tree from cFirst. Preserve
// the column order and rounding of the full tiles and the trailing rows.
static inline float2 nvconv_dw_column(float2 top, float2 mid, float2 bot,
                                      float2 a, float2 b, float2 c, float2 sum) {
    return fma(bot, c, fma(top, a, fma(mid, b, sum)));
}

static inline __attribute__((always_inline)) float2 nvconv_tile_sum(thread float2 pixel[3][3], thread float2 w[3][3],
                                      uint row, uint rows, float2 zero) {
    float2 sum = zero;
    // MPS unrolls complete 4- and 8-row tiles. Its loop path
    // reduces the three columns independently after the first row.
    const bool loop = rows != 4 && rows != 8;
    if (row == 0) {
        #pragma unroll
        for (uint k = 0; k < 3; ++k) {
            const uint v = (k + 1) % 3;
            sum = nvconv_dw_column(pixel[0][v], pixel[1][v], pixel[2][v],
                                   w[0][v], w[1][v], w[2][v], sum);
        }
    } else if (row == 2 || loop) {
        float2 partial[3];
        #pragma unroll
        for (uint k = 0; k < 3; ++k) {
            const float2 a = pixel[0][k], b = pixel[1][k], d = pixel[2][k];
            const float2 wa = w[0][k], wb = w[1][k], wd = w[2][k];
            partial[k] = row == 1 ? nvconv_dw_column(a, b, d, wa, wb, wd, zero)
                                  : fma(d, wd, fma(b, wb, fma(a, wa, zero)));
        }
        sum = (partial[1] + partial[0]) + partial[2];
    } else {
        #pragma unroll
        for (uint k = 0; k < 3; ++k)
            sum = nvconv_dw_column(pixel[0][k], pixel[1][k], pixel[2][k],
                                   w[0][k], w[1][k], w[2][k], sum);
    }
    return sum;
}

template <uint Stride>
static inline void nvconv_dw_tile(const device float2 *src, const device float2 *weights,
                                 const device float2 *bias, device float2 *dst,
                                 constant uint *p, uint3 tid) {
    const uint channels = p[3] / 2, c = tid.x, x = tid.y, y = tid.z;
    if (c >= channels || x >= p[4] || y >= p[5]) return;
    // The layout check requires a zero z offset. Read it at runtime to keep
    // the first product rounded even when the compiler contracts multiply-adds.
    const float2 zero = float2(as_type<float>(p[11]));
    const uint height = p[35], row = y % height;
    const uint rows = min(height, p[5] - (y - row));
    float2 pixel[3][3], w[3][3];
    for (uint r = 0; r < 3; ++r) {
        const uint iy = y * Stride + r + Stride - 2;
        for (uint i = 0; i < 3; ++i) {
            const uint ix = x * Stride + i + Stride - 2;
            pixel[r][i] = ix < p[0] && iy < p[1] ? src[(iy * p[0] + ix) * channels + c] : float2(0);
        }
        for (uint k = 0; k < 3; ++k) w[r][k] = weights[(3 * r + k) * channels + c];
    }
    float2 sum = zero;
    if (Stride == 1) {
        sum = nvconv_tile_sum(pixel, w, row, rows, zero);
    } else {
        const bool loop = row >= 4 || rows < 4;
        const float2 left = pixel[0][0], mid = pixel[0][1], right = pixel[0][2];
        if (loop || !row)
            sum = (fma(mid, w[0][1], zero) + fma(right, w[0][2], zero)) + fma(left, w[0][0], zero);
        else
            sum = fma(left, w[0][0], fma(right, w[0][2], fma(mid, w[0][1], zero)));
        if (loop) {
            sum = fma(pixel[1][1], w[1][1], sum);
            sum = fma(pixel[1][2], w[1][2], sum);
            sum = fma(pixel[2][1], w[2][1], sum);
            sum = fma(pixel[2][2], w[2][2], sum);
        } else {
            for (uint k = 2; k > 0; --k) {
                sum = fma(pixel[1][k], w[1][k], sum);
                sum = fma(pixel[2][k], w[2][k], sum);
            }
        }
        sum = fma(pixel[1][0], w[1][0], sum);
        sum = fma(pixel[2][0], w[2][0], sum);
    }
    dst[(y * p[4] + x) * channels + c] = clamp(sum + bias[c], float2(0), float2(6));
}

kernel void nvconv_dw_tile1(const device float2 *src [[buffer(0)]], const device float2 *weights [[buffer(1)]],
                            const device float2 *bias [[buffer(2)]], device float2 *dst [[buffer(3)]],
                            constant uint *p [[buffer(29)]], uint3 tid [[thread_position_in_grid]]) {
    nvconv_dw_tile<1>(src, weights, bias, dst, p, tid);
}

kernel void nvconv_dw_tile2(const device float2 *src [[buffer(0)]], const device float2 *weights [[buffer(1)]],
                            const device float2 *bias [[buffer(2)]], device float2 *dst [[buffer(3)]],
                            constant uint *p [[buffer(29)]], uint3 tid [[thread_position_in_grid]]) {
    nvconv_dw_tile<2>(src, weights, bias, dst, p, tid);
}
// The layout gate guarantees whole uint4s. Count matches so a missing
// dispatch or a partial comparison cannot qualify a candidate.
kernel void nvconv_dw_compare(const device uint4 *a [[buffer(0)]], const device uint4 *b [[buffer(1)]],
                              device atomic_uint *matches [[buffer(2)]], constant uint *p [[buffer(29)]],
                              uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint n = p[4] * p[5] * (p[7] / 4);
    uint same = i < n && all(a[i] == b[i]) ? 1u : 0u;
    uint count = simd_sum(same);
    if (!lane) atomic_fetch_add_explicit(matches, count, memory_order_relaxed);
}

// Two slices in flight expose more parallelism on small 24-channel images.
// Both variants reduce 16 channels at a time in exactly the same order.
template <uint Slices>
kernel void nvconv_residual(device const float *src [[buffer(0)]], device const float *expand [[buffer(1)]],
                         device const float *eb [[buffer(2)]], device const float *dw [[buffer(3)]],
                         device const float *db [[buffer(4)]], device const float *proj [[buffer(5)]],
                         device const float *pb [[buffer(6)]], device float *dst [[buffer(7)]],
                         constant uint *p [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                         uint lid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint W = p[0], H = p[1], height = p[4], act = p[5];
    const uint C = Slices == 2 ? 24 : p[2], K = Slices == 2 ? 144 : p[3];
    constexpr uint pitch = 16 * Slices + 8;
    const uint lane = lid & 31, row = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint col = ((lane & 1) << 1) | ((lane >> 1) & 4);
    const uint x0 = tg.x * 8, y0 = tg.y * 4;
    // 8x4 output pixels need a 10x6 input patch. Keep the input resident
    // across all 16-channel slices of the expanded tensor. Each slice uses
    // 32x20 halves for weights and 64x8 float pairs for the expanded patch.
    threadgroup half Xh[64*40], Xl[64*40], Bh[Slices*640], Bl[Slices*640], Ah[32*pitch], Al[32*pitch];
    threadgroup float2 tile[Slices*512];
    simdgroup_float8x8 out[4];
    for (uint t = 0; t < 4; ++t) out[t] = simdgroup_float8x8(0.0f);
    for (uint a = lid; a < 512; a += 128*Slices) {
        const uint r = a / 8, c = a % 8 * 4;
        const uint x = x0 + r % 10 - 1, y = y0 + r / 10 - 1;
        const float4 v = x < W && y < H && c < C ? *(device const packed_float4 *)(src + (y * W + x) * C + c) : float4(0);
        const half4 h = half4(v);
        *(threadgroup packed_half4 *)(Xh + r * 40 + c) = h;
        *(threadgroup packed_half4 *)(Xl + r * 40 + c) = half4(v - float4(h));
    }
    const float2 zero = float2(as_type<float>(p[6]));
    for (uint kk = 0; kk < K; kk += 16*Slices) {
        // On the final 144-channel tile only the first slice is consumed.
        // Keep all threads at the barriers and load the last valid weights.
        const uint z = Slices == 2 ? lid / 128 : 0;
        const uint k = Slices == 2 ? min(kk + z*16, K-16) : kk;
        const uint idx = Slices == 2 ? lid % 128 : lid;
        // Reuse B storage between expansion (32x16) and projection (16x32).
        const uint r = idx / 4, c = lid % 4 * 4;
        const float4 b = r < C ? *(device const packed_float4 *)(expand + r * K + k + c) : float4(0);
        const half4 h = half4(b);
        *(threadgroup packed_half4 *)(Bh + z*640 + r * 20 + c) = h;
        *(threadgroup packed_half4 *)(Bl + z*640 + r * 20 + c) = half4(b - float4(h));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 acc[4];
        for (uint t = 0; t < 4; t++) acc[t] = simdgroup_float8x8(0.0f);
        for (uint ci = 0; ci < 32; ci += 16) {
            const uint mr = (sg % 4) * 16, nc = z*640 + ci * 20;
            nvconv_mma16<40, 20>(acc, Xh + mr * 40 + ci, Xl + mr * 40 + ci, Bh + nc, Bl + nc);
        }
        for (uint j = 0; j < 2; j++) {
            const uint co = j * 8 + col;
            const float2 bias = *(device const packed_float2 *)(eb + k + co);
            for (uint i = 0; i < 2; i++) {
                const uint m = (sg % 4) * 16 + i * 8 + row, t = 2 * j + i;
                float2 v = float2(acc[t].thread_elements()[0], acc[t].thread_elements()[1]) + bias;
                if (act == 1) v = max(v, float2(0));
                if (act == 2) v = clamp(v, float2(0), float2(6));
                // Zero the halo outside the image after applying the bias.
                tile[z*512+m*8+co/2] = x0 + m % 10 - 1 < W && y0 + m / 10 - 1 < H ? v : zero;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 w[3][3];
        for (uint i=0;i<3;i++) for (uint j=0;j<3;j++)
            w[i][j] = *(device const packed_float2 *)(dw + (3*i+j)*K + k + 2*(lid%8));
        const float2 dbv = *(device const packed_float2 *)(db + k + 2*(lid%8));
        // Both pixels owned by a thread use the same nine coefficients.
        for (uint a = idx; a < 256; a += 128) {
            const uint m = a / 8, co = a % 8, y = y0 + m / 8;
            const uint base = m / 8 * 10 + m % 8;
            float2 pixel[3][3];
            for (uint i=0;i<3;i++) for (uint j=0;j<3;j++)
                pixel[i][j] = tile[z*512+(base + i*10+j)*8 + co];
            const uint row = y % height, rows = min(height, H - (y - row));
            const float2 sum = nvconv_tile_sum(pixel, w, row, rows, zero);
            const float2 v = clamp(sum+dbv,float2(0),float2(6));
            const half2 h = half2(v);
            *(threadgroup packed_half2 *)(Ah + m*pitch + z*16 + co*2) = h;
            *(threadgroup packed_half2 *)(Al + m*pitch + z*16 + co*2) = half2(v-float2(h));
        }
        const uint pr = idx/8, pc = (lid%8)*4;
        const float4 v = pc < C ? *(device const packed_float4 *)(proj+(k+pr)*C+pc) : float4(0);
        const half4 ph = half4(v);
        *(threadgroup packed_half4 *)(Bh+z*640+pr*40+pc) = ph;
        *(threadgroup packed_half4 *)(Bl+z*640+pr*40+pc) = half4(v-float4(ph));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint mr = (sg / 2) * 16, nc = (sg % 2) * 16;
        if (Slices == 1 || sg < 4) {
            nvconv_mma16<pitch, 40>(out, Ah + mr * pitch, Al + mr * pitch, Bh + nc, Bl + nc);
            if (Slices == 2 && kk + 16 < K)
                nvconv_mma16<pitch, 40>(out, Ah + mr * pitch+16, Al + mr * pitch+16, Bh + 640 + nc, Bl + 640 + nc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (Slices == 2 && sg >= 4) return;
    // Add the original input only after applying the projection bias.
    for (uint j = 0; j < 2; j++) {
        const uint co = sg % 2 * 16 + j * 8 + col;
        if (co >= C) continue;
        const float2 bias = *(device const packed_float2 *)(pb + co);
        for (uint i = 0; i < 2; i++) {
            const uint m = sg/2*16 + i*8 + row, t = 2*j+i;
            const uint x = x0 + m%8, y = y0+m/8;
            if (x >= W || y >= H) continue;
            const uint o = (y*W+x)*C+co;
            float2 v = float2(out[t].thread_elements()[0], out[t].thread_elements()[1]) + bias;
            *(device packed_float2 *)(dst + o) = v + *(device const packed_float2 *)(src+o);
        }
    }
}

template [[host_name("nvconv_block")]] kernel void nvconv_residual<1>(
    device const float *, device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *, device float *,
    constant uint *, uint3, uint, uint);

template [[host_name("nvconv_block_wide")]] kernel void nvconv_residual<2>(
    device const float *, device const float *, device const float *, device const float *,
    device const float *, device const float *, device const float *, device float *,
    constant uint *, uint3, uint, uint);
