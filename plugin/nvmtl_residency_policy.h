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

/* A soft budget miss can reclaim warm resources sooner, but evicting
 * the hot set sends the next frame back to system memory. Only a real
 * allocation refusal overrides the hot window. Respect shorter cold
 * thresholds, including an explicit zero. */
static inline uint64_t nvmtl_paging_min_idle(uint64_t cold, uint64_t hot, int pressure, int forced)
{
    if (forced) return 0;
    return pressure && hot < cold ? hot + 1 : cold;
}

/* Treat reuse in another recording tick as demand for an image that already spilled. */
static inline int nvmtl_paging_reused(uint64_t now, uint64_t last, uint64_t window)
{
    return now > last && now - last <= (window ? window : 1);
}

#endif
