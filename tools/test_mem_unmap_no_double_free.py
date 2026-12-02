"""nvkmd_nvrm_mem_unmap must drop the mapping from dev->mappings before freeing it.

Reported and validated on a TU104 (RTX 2070 Super) by Exop63: the unmap freed the NvRmApiMapping but never
removed its entry from dev->mappings, so a second unmap of the same address looked the entry up again and freed
the same pointer twice. When nvk_CreateDevice failed (e.g. an OS33 system-memory map returning 0x56) the device
teardown walked the still-populated table and corrupted the heap; every process that enumerated Metal devices then
aborted in malloc (SafariPlatformSupport.Helper, System Information).

This extracts nvkmd_nvrm_mem_unmap from the patched backend, compiles it with a tiny hash table and a free()
that aborts on a double free, and unmaps the same address twice. The fixed function (with
_mesa_hash_table_remove) frees once; the pre-fix function (that line removed) is the negative control and
double-frees. Also simulate reuse of the same address before the RM unmap returns.
"""
import pathlib
import re
import subprocess
import sys
import tempfile

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
name = 'src/nouveau/vulkan/nvkmd/nvrm/nvkmd_nvrm_mem.c'


def file_patch(stem):
    text = (root / 'nvk' / (stem + '.patch')).read_text()
    start = text.index('--- a/' + name)
    return re.split(r'\n(?:--- a/|diff )', text[start:], maxsplit=1)[0].rstrip('\n') + '\n'


with tempfile.TemporaryDirectory() as d:
    target = pathlib.Path(d) / name
    target.parent.mkdir(parents=True)
    for overlay in ('nvk-macos', 'nvk-fixes-after-def16', 'nvk-mapping-lock'):
        subprocess.run(['patch', '-s', '-p1'], input=file_patch(overlay), cwd=d, text=True, check=True)
    src = target.read_text()

m = re.search(r'\nnvkmd_nvrm_mem_unmap\(struct nvkmd_mem \*_mem,.*?\n\}\n', src, re.S)
assert m, 'nvkmd_nvrm_mem_unmap not found in patch'
unmap = 'static void\n' + m.group(0).strip() + '\n'
remove = '_mesa_hash_table_remove(dev->mappings, ent);'
assert remove in unmap
unmap_old = unmap.replace(remove, '(void)ent;')
# Also check that insertion is serialized with the detach on the same device.
assert re.search(r'simple_mtx_lock\(&dev->mappings_mutex\);[^;]*_mesa_hash_table_insert\(dev->mappings,[^;]+;\s*'
                 r'simple_mtx_unlock\(&dev->mappings_mutex\);', src)

HARNESS = r'''
#include <assert.h>
#include <stdint.h>
static int locked;
static void simple_mtx_lock(int *mutex) { assert(!locked); locked = 1; }
static void simple_mtx_unlock(int *mutex) { assert(locked); locked = 0; }
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* free() that aborts on a double free, so the bug is a hard, detectable failure */
#define MAXP 64
static void *freed[MAXP]; static int nfreed;
static void tracked_free(void *p) {
    if (!p) return;
    for (int i = 0; i < nfreed; i++) if (freed[i] == p) { fprintf(stderr, "DOUBLE FREE %p\n", p); abort(); }
    freed[nfreed++] = p; free(p);
}
#define free(p) tracked_free(p)

/* minimal mesa hash table: search / insert / remove by key pointer */
struct hash_entry { const void *key; void *data; };
struct hash_table { struct hash_entry e[MAXP]; int n; };
static struct hash_entry *_mesa_hash_table_search(struct hash_table *t, const void *key) {
    assert(locked);
    for (int i = 0; i < t->n; i++) if (t->e[i].key == key && t->e[i].data) return &t->e[i];
    return NULL;
}
static struct hash_entry *_mesa_hash_table_insert(struct hash_table *t, const void *key, void *data) {
    t->e[t->n].key = key; t->e[t->n].data = data; return &t->e[t->n++];
}
static void _mesa_hash_table_remove(struct hash_table *t, struct hash_entry *ent) { assert(locked); ent->key = NULL; ent->data = NULL; }

/* the slice of NVK types the function touches */
typedef int NV_STATUS; enum { NV_OK = 0 };
enum nvkmd_mem_map_flags { MF = 0 };
struct NvRmApi { int _; };
typedef struct { void *address; } NvRmApiMapping;
struct nvkmd_nvrm_pdev { int hSubdevice; };
struct nvkmd_nvrm_dev { struct { struct nvkmd_nvrm_pdev *pdev; } base; struct hash_table *mappings; int mappings_mutex; };
struct nvkmd_mem { struct nvkmd_nvrm_dev *dev; };
struct nvkmd_nvrm_mem { struct { struct nvkmd_mem *_self; } base; void *hostPtr; int hMemoryPhys; struct nvkmd_mem m; };
static struct nvkmd_nvrm_mem *nvkmd_nvrm_mem(struct nvkmd_mem *m) { return (struct nvkmd_nvrm_mem *)((char *)m - __builtin_offsetof(struct nvkmd_nvrm_mem, m)); }
static struct nvkmd_nvrm_dev *nvkmd_nvrm_dev(struct nvkmd_nvrm_dev *d) { return d; }
static struct nvkmd_nvrm_pdev *nvkmd_nvrm_pdev(struct nvkmd_nvrm_pdev *p) { return p; }
static void nvkmd_nvrm_dev_api_ctl(struct nvkmd_nvrm_pdev *p, struct NvRmApi *rm) { (void)p; (void)rm; }
static struct hash_table *reuse;
static NvRmApiMapping replacement;
static NV_STATUS nvRmApiUnmapMemory(struct NvRmApi *rm, int sub, int phys, int off, NvRmApiMapping *map) {
    assert(!locked);
    if (reuse) {
        simple_mtx_lock(NULL);
        assert(!_mesa_hash_table_search(reuse, map->address));
        replacement.address = map->address;
        _mesa_hash_table_insert(reuse, map->address, &replacement);
        simple_mtx_unlock(NULL);
    }
    return NV_OK;
}
'''

MAIN = r'''
int main(int argc, char **argv) {
    struct nvkmd_nvrm_pdev pdev = { .hSubdevice = 1 };
    struct hash_table tbl = {0};
    struct nvkmd_nvrm_dev dev = { .base = { .pdev = &pdev }, .mappings = &tbl };
    struct nvkmd_nvrm_mem mem = {0};
    mem.m.dev = &dev; mem.hMemoryPhys = 7; mem.hostPtr = NULL;

    /* Use distinct allocations even if malloc would recycle a freed pointer. */
    NvRmApiMapping *second = calloc(1, sizeof *second);
    NvRmApiMapping *mapping = calloc(1, sizeof *mapping);
    void *A = (void *)0x4000;
    mapping->address = A;
    _mesa_hash_table_insert(&tbl, A, mapping);

    nvkmd_nvrm_mem_unmap(&mem.m, MF, A);   /* first unmap */
    nvkmd_nvrm_mem_unmap(&mem.m, MF, A);   /* second unmap of the same address */
    assert(!locked && nfreed == 1);
    second->address = A;
    _mesa_hash_table_insert(&tbl, A, second);
    reuse = &tbl;
    nvkmd_nvrm_mem_unmap(&mem.m, MF, A);
    simple_mtx_lock(&dev.mappings_mutex);
    struct hash_entry *entry = _mesa_hash_table_search(&tbl, A);
    assert(entry && entry->data == &replacement && nfreed == 2);
    simple_mtx_unlock(&dev.mappings_mutex);
    puts("OK");
    return 0;
}
'''

fails = 0
with tempfile.TemporaryDirectory() as d:
    tmp = pathlib.Path(d)
    for name, fn in (('newv', unmap), ('oldv', unmap_old)):
        (tmp / (name + '.c')).write_text(HARNESS + fn + MAIN)
        subprocess.run(['clang', '-std=c11', str(tmp / (name + '.c')), '-o', str(tmp / name)], check=True)
    r_new = subprocess.run([str(tmp / 'newv')], capture_output=True, text=True)
    ok_new = r_new.returncode == 0 and r_new.stdout.strip() == 'OK'
    print(('ok   ' if ok_new else 'FAIL ') + f'unmap frees once and preserves a replacement at the same address (rc={r_new.returncode})')
    fails += not ok_new
    r_old = subprocess.run([str(tmp / 'oldv')], capture_output=True, text=True)
    ok_old = r_old.returncode != 0 and 'DOUBLE FREE' in r_old.stderr
    print(('ok   ' if ok_old else 'FAIL ') + f'NEGATIVE CONTROL: pre-fix unmap double-frees the mapping (rc={r_old.returncode})')
    fails += not ok_old

print('PASS' if not fails else f'{fails} FAILED')
sys.exit(1 if fails else 0)
