/* test_import_cache.c - the shared family-VRAM import cache, proven on the host without a GPU.
   Build and run anywhere:  cc -I plugin tools/test_import_cache.c -o /tmp/test_import_cache && /tmp/test_import_cache */
#include "nvmtl_import_cache.h"
#include <stdio.h>
#include <stdlib.h>

static int fails;
#define ARM(name, cond) do { const int ok = !!(cond); printf("%s  %s\n", ok ? "ok  " : "FAIL", name); if (!ok) fails++; } while (0)
typedef struct { void *buf; int tag; } H;   /* stands in for a buffer handle */

int main(void)
{
    nvmtl_ic_slot slots[NVMTL_IC_SLOTS];
    nvmtl_ic table = NVMTL_IC_INIT(slots), *c = &table;
    H h = { (void *)0x1000, 7 }, out; unsigned char gone[NVMTL_IC_PAYLOAD], ev[NVMTL_IC_PAYLOAD]; uintptr_t evid;
    ARM("a second wrapper of the same surface reuses the import instead of making one",
        nvmtl_ic_insert(c, 42, 4096, 111, (uintptr_t)h.buf, &h, sizeof h, ev, &evid) == 1 &&
        nvmtl_ic_acquire(c, 42, 4096, 111, &out, sizeof out) == 1 && out.buf == h.buf && out.tag == 7);
    ARM("the import stays after the last wrapper goes, so the next frame's wrapper finds it",
        nvmtl_ic_release(c, (uintptr_t)h.buf, 1000, gone) == 1 && nvmtl_ic_release(c, (uintptr_t)h.buf, 2000, gone) == 1 &&
        nvmtl_ic_acquire(c, 42, 4096, 111, &out, sizeof out) == 1);
    nvmtl_ic_release(c, (uintptr_t)h.buf, 3000, gone);
    ARM("a different size of the same surface does not match", nvmtl_ic_acquire(c, 42, 8192, 111, &out, sizeof out) == 0);
    ARM("a reused surface id (another cookie) never gets the old surface's VRAM",
        nvmtl_ic_acquire(c, 42, 4096, 222, &out, sizeof out) == 0 && nvmtl_ic_acquire(c, 42, 4096, 111, &out, sizeof out) == 0);
    unsigned char list[4][NVMTL_IC_PAYLOAD];
    ARM("a stale entry with no wrapper left is handed back for destruction", nvmtl_ic_expire(c, 3001, 2000000000ull, 0, list, 4) == 1);
    H a = { (void *)0x2000, 1 };
    nvmtl_ic_insert(c, 5, 64, 9, (uintptr_t)a.buf, &a, sizeof a, ev, &evid);
    nvmtl_ic_release(c, (uintptr_t)a.buf, 10, gone);
    ARM("an idle entry younger than the idle time is kept", nvmtl_ic_expire(c, 10 + 1999999999ull, 2000000000ull, 0, list, 4) == 0);
    ARM("an idle entry older than the idle time is handed back", nvmtl_ic_expire(c, 10 + 2000000001ull, 2000000000ull, 0, list, 4) == 1);
    nvmtl_ic_insert(c, 5, 64, 9, (uintptr_t)a.buf, &a, sizeof a, ev, &evid);
    ARM("an entry a wrapper still holds is never expired, even when all are asked for", nvmtl_ic_expire(c, 1ull << 60, 1, 1, list, 4) == 0);
    ARM("the cache keeps nothing it does not know: releasing an unknown import says destroy it",
        nvmtl_ic_release(c, 0xdead, 5, gone) == 0);
    /* a stale entry that a wrapper still holds goes with its last wrapper, not before */
    nvmtl_ic_acquire(c, 5, 64, 77, &out, sizeof out);   /* wrong cookie: marks the held entry stale */
    ARM("a stale entry survives while a wrapper holds it, and is destroyed by the last release",
        nvmtl_ic_release(c, (uintptr_t)a.buf, 20, gone) == 2 && ((H *)gone)->buf == a.buf);
    /* a full table gives up the idle entry unused longest; entries in use are never given up */
    table = (nvmtl_ic)NVMTL_IC_INIT(slots);
    for (uintptr_t i = 1; i <= NVMTL_IC_SLOTS; i++) { H x = { (void *)(0x10000 + i), (int)i }; nvmtl_ic_insert(c, (uint32_t)i, 64, i, (uintptr_t)x.buf, &x, sizeof x, ev, &evid); }
    H extra = { (void *)0x99999, 0 };
    ARM("a full table of busy entries caches nothing more and gives nothing up",
        nvmtl_ic_insert(c, 900, 64, 1, (uintptr_t)extra.buf, &extra, sizeof extra, ev, &evid) == 0 && evid == 0);
    nvmtl_ic_release(c, 0x10000 + 7, 500, gone); nvmtl_ic_release(c, 0x10000 + 9, 100, gone);
    ARM("a full table gives up the idle entry unused longest",
        nvmtl_ic_insert(c, 900, 64, 1, (uintptr_t)extra.buf, &extra, sizeof extra, ev, &evid) == 1 && evid == 0x10000 + 9 && ((H *)ev)->tag == 9);
    /* More live layers than idle slots. No live import may be evicted to cache another layer. */
    enum { layers = NVMTL_IC_SLOTS + 12 };
    nvmtl_ic_slot live[layers];
    table = (nvmtl_ic)NVMTL_IC_INIT(live);
    int matched = 1;
    for (uintptr_t i = 1; i <= layers; i++) {
        H x = { (void *)(0x10000 + i), (int)i };
        matched &= nvmtl_ic_insert(c, (uint32_t)i, 64, i, (uintptr_t)x.buf, &x, sizeof x, ev, &evid) && !evid;
    }
    for (int i = 1; i <= layers; i++) {
        matched &= nvmtl_ic_acquire(c, i, 64, i, &out, sizeof out) && out.tag == i;
        matched &= nvmtl_ic_release(c, 0x10000 + i, i, gone) == 1;
    }
    ARM("all active layers share their imports across a second frame", matched && c->idle == 0);
    for (int i = 1; i <= layers; i++) {
        int r = nvmtl_ic_release(c, 0x10000 + i, i, gone);
        if (i <= NVMTL_IC_SLOTS) matched &= r == 1;
        else {
            memcpy(&out, gone, sizeof out);
            matched &= r == 2 && out.tag == i - NVMTL_IC_SLOTS;
        }
    }
    ARM("only the most recently released imports stay idle", matched && c->idle == NVMTL_IC_SLOTS &&
        c->count == NVMTL_IC_SLOTS && !nvmtl_ic_acquire(c, 1, 64, 1, &out, sizeof out));
    ARM("the newest import survives compaction and becomes live again",
        nvmtl_ic_acquire(c, layers, 64, layers, &out, sizeof out) && out.tag == layers && c->idle == NVMTL_IC_SLOTS - 1);
    int expired = 0, n;
    while ((n = nvmtl_ic_expire(c, 0, 0, 1, list, 4))) expired += n;
    ARM("bounded expiry drains only the idle imports", expired == NVMTL_IC_SLOTS - 1 && !c->idle && c->count == 1 &&
        nvmtl_ic_release(c, 0x10000 + layers, 200, gone) == 1 && nvmtl_ic_expire(c, 201, 0, 0, list, 4) == 1 && !c->count);
    return fails ? 1 : 0;
}
