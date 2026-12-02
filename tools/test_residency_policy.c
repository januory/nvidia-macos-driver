// clang -std=c11 -Wall -Wextra -Werror tools/test_residency_policy.c -o /tmp/test_residency_policy && /tmp/test_residency_policy
#include "../plugin/nvmtl_residency_policy.h"
#include <assert.h>

int main(void)
{
    const uint64_t mib = UINT64_C(1) << 20;
    assert(nvmtl_vram_available(6089 * mib, 6060 * mib, 0) == 29 * mib);
    assert(nvmtl_vram_available(6089 * mib, 6060 * mib, 16 * mib) == 13 * mib);
    assert(nvmtl_vram_available(5417 * mib, 5409 * mib, 16 * mib) == 0);
    assert(nvmtl_vram_available(5417 * mib, 5418 * mib, UINT64_MAX) == 0);

    const uint64_t limit = 128 * mib;
    assert(nvmtl_paging_fits(limit, 64 * mib, 64 * mib));
    assert(!nvmtl_paging_fits(limit, 64 * mib, 65 * mib));
    assert(!nvmtl_paging_fits(limit, 0, 1024 * mib));
    assert(!nvmtl_paging_fits(limit, UINT64_MAX, mib));
    assert(nvmtl_paging_fits(0, 128 * mib, 1024 * mib));
    assert(!nvmtl_paging_reused(100, 100, 120));
    assert(!nvmtl_paging_reused(900, 100, 120));
    assert(nvmtl_paging_reused(100, 95, 120));
    assert(nvmtl_paging_reused(100, 99, 0));
    assert(!nvmtl_paging_reused(99, 100, 120));
    /* The map trace evicted 25 textures, all idle for at most 43 ticks. */
    const uint64_t soft = nvmtl_paging_min_idle(600, 120, 1, 0);
    assert(43 < soft && 120 < soft && 121 >= soft);
    assert(nvmtl_paging_min_idle(600, 120, 0, 0) == 600);
    assert(nvmtl_paging_min_idle(600, 120, 1, 1) == 0);
    assert(nvmtl_paging_min_idle(30, 120, 1, 0) == 30);
    assert(nvmtl_paging_min_idle(0, 120, 1, 0) == 0);
    assert(nvmtl_paging_min_idle(UINT64_MAX, UINT64_MAX, 1, 0) == UINT64_MAX);
    return 0;
}
