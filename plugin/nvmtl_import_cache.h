/* nvmtl_import_cache.h - shared, short-lived imports of a surface's family VRAM.
   CoreAnimation wraps the same few IOSurfaces in a new texture every frame. Each wrapper used to import the surface's
   VRAM again (four resource-manager calls). Wrappers of one surface now share one import, which stays for a while after
   the last wrapper is gone so the next frame's wrapper finds it.
   A surface id can be reused once the surface is freed, so an entry is only used while the surface still carries the
   cookie the import stored in it; the caller reads that cookie and passes it in.
   Pure: no locking, no clock, no VRAM. The caller holds its own lock around every call and supplies the time, and the
   handle is an opaque byte payload with an identity, so tools/test_import_cache.c proves every rule on the host. */
#ifndef NVMTL_IMPORT_CACHE_H
#define NVMTL_IMPORT_CACHE_H
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#define NVMTL_IC_SLOTS 128   /* maximum idle imports, independent of the live working set */
#define NVMTL_IC_PAYLOAD 160
typedef struct {
    uint32_t sid; size_t need; uint64_t cookie;
    uintptr_t id;                       /* identity of the handle (its nonzero buffer pointer) */
    unsigned char payload[NVMTL_IC_PAYLOAD];
    int refs, stale; uint64_t idle_since;
} nvmtl_ic_slot;
typedef struct {
    nvmtl_ic_slot *s;
    int capacity, count, idle;
} nvmtl_ic;
#define NVMTL_IC_INIT(slots) { (slots), (int)(sizeof(slots) / sizeof((slots)[0])), 0, 0 }

/* A live, unexpired entry for this surface and size whose cookie matches: its refcount goes up and its payload is copied
   out (1). An entry whose cookie no longer matches belongs to a reused surface id: it is marked stale, so it is never
   handed out again and goes when its last wrapper does. 0 = nothing usable. */
static inline int nvmtl_ic_acquire(nvmtl_ic *c, uint32_t sid, size_t need, uint64_t cookie, void *payload, size_t n)
{
    for (int i = 0; i < c->count; i++) {
        nvmtl_ic_slot *e = &c->s[i];
        if (e->sid != sid || e->need != need || e->stale) continue;
        if (e->cookie != cookie) { e->stale = 1; continue; }
        if (!e->refs) c->idle--;
        e->refs++; memcpy(payload, e->payload, n < NVMTL_IC_PAYLOAD ? n : NVMTL_IC_PAYLOAD);
        return 1;
    }
    return 0;
}
static inline int nvmtl_ic_oldest_idle(const nvmtl_ic *c)
{
    int slot = -1;
    for (int i = 0; i < c->count; i++)
        if (!c->s[i].refs && (slot < 0 || c->s[i].idle_since < c->s[slot].idle_since)) slot = i;
    return slot;
}
/* Slot indices never escape the lock. Keep the table dense so scans cost only the current working set. */
static inline void nvmtl_ic_remove_idle(nvmtl_ic *c, int i, void *gone)
{
    memcpy(gone, c->s[i].payload, NVMTL_IC_PAYLOAD);
    c->idle--;
    c->count--;
    if (i != c->count) c->s[i] = c->s[c->count];
}
/* Adds a fresh import with one wrapper holding it. A full table gives up the idle entry unused for longest, which is
   copied to `evicted` (its id is returned through *evicted_id, non-zero) for the caller to destroy outside its lock.
   Returns 1 when the import is cached; 0 when every slot is in use, and the caller owns the import as before. */
static inline int nvmtl_ic_insert(nvmtl_ic *c, uint32_t sid, size_t need, uint64_t cookie, uintptr_t id,
                                  const void *payload, size_t n, void *evicted, uintptr_t *evicted_id)
{
    *evicted_id = 0;
    if (!id || !c->capacity) return 0;
    if (c->count == c->capacity) {
        const int slot = nvmtl_ic_oldest_idle(c);
        if (slot < 0) return 0;
        *evicted_id = c->s[slot].id;
        nvmtl_ic_remove_idle(c, slot, evicted);
    }
    nvmtl_ic_slot *e = &c->s[c->count++];
    memset(e, 0, sizeof *e);
    e->sid = sid; e->need = need; e->cookie = cookie; e->id = id; e->refs = 1;
    memcpy(e->payload, payload, n < NVMTL_IC_PAYLOAD ? n : NVMTL_IC_PAYLOAD);
    return 1;
}
/* A wrapper lets go of the import with identity `id`. 0 = the cache does not know it (the caller destroys it).
   1 = handled. 2 = handled and the caller must destroy the idle handle in gone (possibly another import). */
static inline int nvmtl_ic_release(nvmtl_ic *c, uintptr_t id, uint64_t now, void *gone)
{
    for (int i = 0; i < c->count; i++) {
        nvmtl_ic_slot *e = &c->s[i];
        if (e->id != id) continue;
        if (!e->refs || --e->refs) return 1;
        e->idle_since = now;
        c->idle++;
        if (!e->stale && c->idle <= NVMTL_IC_SLOTS) return 1;
        nvmtl_ic_remove_idle(c, e->stale ? i : nvmtl_ic_oldest_idle(c), gone);
        return 2;
    }
    return 0;
}
/* Entries with no wrapper that have been idle longer than idle_ns (every idle one when `all`, and every stale one) are
   removed; their payloads go to out[0..max) for the caller to destroy outside its lock. Returns how many. */
static inline int nvmtl_ic_expire(nvmtl_ic *c, uint64_t now, uint64_t idle_ns, int all, unsigned char (*out)[NVMTL_IC_PAYLOAD], int max)
{
    int n = 0;
    for (int i = c->count - 1; i >= 0 && c->idle && n < max; i--) {
        nvmtl_ic_slot *e = &c->s[i];
        if (e->refs) continue;
        if (!(all || e->stale || (now >= e->idle_since && now - e->idle_since > idle_ns))) continue;
        nvmtl_ic_remove_idle(c, i, out[n++]);
    }
    return n;
}
#endif
