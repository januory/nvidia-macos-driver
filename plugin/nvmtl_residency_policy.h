#ifndef NVMTL_RESIDENCY_POLICY_H
#define NVMTL_RESIDENCY_POLICY_H

#include <stdint.h>

static inline uint64_t nvmtl_remaining_bytes(uint64_t limit, uint64_t used)
{
    return limit > used ? limit - used : 0;
}

static inline uint64_t nvmtl_vram_available(uint64_t budget, uint64_t used, uint64_t delta)
{
    return nvmtl_remaining_bytes(nvmtl_remaining_bytes(budget, used), delta);
}

static inline int nvmtl_paging_fits(uint64_t limit, uint64_t moved, uint64_t bytes)
{
    return !limit || bytes <= nvmtl_remaining_bytes(limit, moved);
}

/* Treat reuse in another recording tick as demand for an image that already spilled. */
static inline int nvmtl_paging_reused(uint64_t now, uint64_t last, uint64_t window)
{
    return now > last && now - last <= (window ? window : 1);
}

#endif
