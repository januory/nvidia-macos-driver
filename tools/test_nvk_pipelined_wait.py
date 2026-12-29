#!/usr/bin/env python3
"""Run the patched NVK fence loop against a controllable channel and event."""
import pathlib
import re
import subprocess
import tempfile

root = pathlib.Path(__file__).resolve().parents[1]
build = (root / 'build/build_nvk.sh').read_text()
chain = next(line.split('"')[1] for line in build.splitlines()
             if line.strip().startswith('CHAIN="') and 'nvk-pipelined-wait' in line)
backend = 'src/nouveau/vulkan/nvkmd/nvrm'


def backend_sources(folder):
    d = folder / backend
    d.mkdir(parents=True)
    names = ['nvkmd_nvrm_ctx.c', 'nvkmd_nvrm_sync.c']
    for stem in chain.replace('@FIXES', 'nvk-fixes-after-def16').split():
        patch = (root / 'nvk' / (stem + '.patch')).read_text()
        for name in names:
            marker = '--- a/' + backend + '/' + name
            if marker in patch:
                section = re.split(r'\n(?:--- a/|diff )', patch[patch.index(marker):], 1)[0]
                subprocess.run(['patch', '-s', '-p1'], cwd=folder, input=section.rstrip('\n') + '\n',
                               text=True, check=True)
    ctx, sync = [(d / name).read_text() for name in names]
    return (ctx[ctx.index('static bool\nnvrm_evwait_pending('):
                ctx.index('\n}', ctx.index('void\nnvkmd_nvrm_wait_block(')) + 2] +
            '\n' + sync[sync.index('static VkResult\nnvrm_gsub_wait('):
                        sync.index('\n}', sync.index('static VkResult\nnvrm_gsub_wait(')) + 2])


fixture = r'''
#include <assert.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
typedef int VkResult;
enum vk_sync_wait_flags { VK_SYNC_WAIT_ANY=1, VK_SYNC_WAIT_PENDING=2 };
enum { VK_SUCCESS, VK_TIMEOUT };
struct vk_object_base;
struct nvkmd_nvrm_sync {
   unsigned value, pending, npend;
   struct { unsigned value, slot, gen, seq; } pend[1];
};
struct vk_sync_wait { struct nvkmd_nvrm_sync *sync; unsigned wait_value; };
struct Dev { int osEvent; };
struct Ctx { bool ceOnly; };
struct nvkmd_nvrm_slot { struct Ctx *ctx; struct Dev *dev; uint32_t gen; uint64_t *sem, flushed; };
static uint64_t sem;
static struct Dev dev = {7};
static struct Ctx ctx;
static struct nvkmd_nvrm_slot nvkmd_nvrm_slots[] = {{&ctx, &dev, 3, &sem, 9}};
static pthread_mutex_t nvkmd_nvrm_gsub_mtx = PTHREAD_MUTEX_INITIALIZER;
static const char *setting, *process = "test";
static int probes, slept, backed_off, race, unsupported, timeline;
static int64_t now, step = 50000;
#define getprogname() process
#define nvmtl_cfg_getenv(key) setting
#define nvkmd_nvrm_dev(d) (d)
#define vk_sync_as_nvkmd_nvrm_sync(s) (s)
#define nvrm_gsub_is_binary(s) (!timeline)
#define nvrm_gsub_reap(s) ((s)->value = sem >= 8)
#define nvkmd_nvrm_flush_timeout_ms() 5000
#define nvkmd_nvrm_gsub_count(x) ((void)0)
#define nvkmd_nvrm_reap_deferred() ((void)0)
#define nvkmd_nvrm_diag_on() false
#define nvkmd_nvrm_diag_dump(x,y) ((void)0)
#define nvkmd_nvrm_slot_health(...) VK_SUCCESS
#define nvkmd_nvrm_slot_stalled(...) VK_SUCCESS
#define ARRAY_SIZE(a) (sizeof(a)/sizeof((a)[0]))
static int64_t os_time_get_nano(void) { now += step; return now; }
static void nvkmd_nvrm_wait_backoff(int64_t elapsed) { backed_off++; sem = 8; }
static int64_t nvrm_xnu_wait_event(int fd, uint32_t seen, uint32_t us) {
   assert(fd == 7 && !pthread_mutex_trylock(&nvkmd_nvrm_gsub_mtx));
   pthread_mutex_unlock(&nvkmd_nvrm_gsub_mtx);
   if (!us) {
      probes++;
      if (race) sem = 8;
      return unsupported ? -1 : 13;
   }
   assert(seen == 13 && !slept);
   slept = us;
   sem = 8;
   return 14;
}
'''

checks = r'''
int main(int argc, char **argv) {
   assert(argc == 2);
#define CASE(s) (!strcmp(argv[1], s))
   struct nvkmd_nvrm_sync sync = {.npend=1, .pend={{1,0,3,8}}};
   struct vk_sync_wait waits[] = {{&sync,1},{&sync,1}};
   if (CASE("last") || CASE("forced")) nvkmd_nvrm_slots[0].flushed = 8;
   if (CASE("stale")) nvkmd_nvrm_slots[0].gen++;
   if (CASE("copy")) ctx.ceOnly = true;
   if (CASE("brief")) step = 1000;
   if (CASE("off")) setting = "0";
   if (CASE("forced")) setting = "1";
   if (CASE("ws")) process = "WindowServer";
   timeline = CASE("timeline");
   race = CASE("race");
   unsupported = CASE("unsupported");
   const uint64_t deadline = CASE("deadline") ? 180000 : 1000000;
   assert(nvrm_gsub_wait(CASE("many") ? 2 : 1, waits, 0, deadline, NULL) == VK_SUCCESS);
   int expected = CASE("covered") ? 150 : (CASE("forced") || CASE("ws")) ? 2000 : 0;
   assert(slept == expected && probes == (expected || race || unsupported));
   assert(backed_off == (!expected && !race));
}
'''

with tempfile.TemporaryDirectory() as tmp:
    d = pathlib.Path(tmp)
    (d / 'wait.c').write_text(fixture + backend_sources(d) + '\n' + checks)
    subprocess.run(['cc', '-std=c11', '-O2', '-pthread', 'wait.c', '-o', 'wait'], cwd=d, check=True)
    for case in 'covered last stale copy many timeline deadline brief off forced ws race unsupported'.split():
        subprocess.run([str(d / 'wait'), case], timeout=5, check=True)
print('PASS: NVK queued and last fence policies, event recheck, fallback and overrides')
