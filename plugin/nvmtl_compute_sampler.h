/* Sampler specialization for compute pipelines built from SPIR-V. */
#ifndef NVMTL_COMPUTE_SAMPLER_H
#define NVMTL_COMPUTE_SAMPLER_H
#include <stddef.h>
#include <stdint.h>

/* VideoToolbox binds a pixel sampler even when function constants have folded
   its conversion kernel down to integer fetches and writes. An unused sampler
   declaration and even a dead OpLoad can survive. Float sampling and gathering
   need a sampled image. Exclude integer images since the translator can also
   implement integer sampling as a fetch with sampler-dependent coordinates.
   Inspect the accepted base module once, before publishing the pipeline. */
static inline int nvmtl_compute_fetch_only(const void *bytes, size_t size)
{
    if (!bytes || (size & 3) || size < 20) return 0;
    const uint32_t *w = (const uint32_t *)bytes;
    if (w[0] != 0x07230203u || !w[3]) return 0;
    const size_t count = size / sizeof(*w);
    uint32_t f32 = 0;
    int sampler = 0, image = 0, fetch = 0, write = 0;
    for (size_t i = 5; i < count; ) {
        const uint32_t len = w[i] >> 16, op = w[i] & 0xffff;
        if (!len || len > count - i) return 0;
        if (op == 22 && len == 3 && w[i + 2] == 32) f32 = w[i + 1];  /* OpTypeFloat */
        if (op == 25) {                         /* OpTypeImage, 2D float only */
            if (len < 9 || !f32 || w[i + 2] != f32 || w[i + 3] != 1) return 0;
            image = 1;
        }
        if (op == 26 && len == 2) sampler = 1;  /* OpTypeSampler */
        if (op == 27) return 0;                 /* OpTypeSampledImage */
        if (op == 54 && !sampler) return 0;     /* OpFunction, past the types */
        if (op == 95 && len >= 5) fetch = 1;    /* OpImageFetch */
        if (op == 99 && len >= 4) write = 1;    /* OpImageWrite */
        i += len;
    }
    return sampler && image && fetch && write;
}
#endif
