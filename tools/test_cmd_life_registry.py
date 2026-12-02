#!/usr/bin/env python3
"""Resource grace protects work that could have captured a resource before it was freed.

Compiles the production begin-id registry straight from plugin/nvmtl_vk.c and checks:
  1. An idle command buffer does not hold the release mark. The first encoder registers a fresh id,
     and holds the release mark even if the recording has not been submitted.
  2. Command buffers committed out of order are handled: a newer command buffer that submits and completes FIRST
     does not advance the mark past an older command buffer that is still recording. This is the case a
     submitted-plus-pending count gets wrong.
  3. A resource stamped while several command buffers were live is released only once all of them have retired, and
     not before.
  4. Ids that were never tracked (an unregistered append, a double retire) are ignored, and the registry grows past
     its first allocation without losing an id.
  5. A failed growth does not disable release: the ids it could not store are held by a fixed range, the mark recovers
     as soon as they retire even while allocation keeps failing, and the next successful begin is tracked again.
  6. The wiring ships: nvk_cmdbuf carries the id, resource recording registers it, cmd_retire untracks it, and
     retirement reaps the grace lists after the untrack so the last command buffer releases without another submit."""
import pathlib
import re
import subprocess
import sys
import tempfile

root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
vk_h = (root / 'plugin/nvmtl_vk.h').read_text()
vk_c = (root / 'plugin/nvmtl_vk.c').read_text()
objects = (root / 'plugin/NVMTLObjects.m').read_text()
events = (root / 'plugin/NVMTLEventSync.m').read_text()
fails = 0


def check(name, ok, detail=''):
    global fails
    print(('ok   ' if ok else 'FAIL ') + name + (f' ({detail})' if detail else ''))
    fails += not ok


check('nvk_cmdbuf carries the 64-bit begin id the registry tracks',
      re.search(r'uint64_t\s+life_id;', vk_h) is not None)
idle_begin = vk_c[vk_c.index('int nvmtl_vk_cmd_begin_idle('):vk_c.index('void nvmtl_vk_cmd_track_resources(')]
check('beginning an idle command buffer records a diagnostic ordinal and leaves the registry alone',
      'out->begin_id = (uint32_t)++g_cmd_begun;' in idle_begin and
      'nvmtl_life_begin(' not in idle_begin and 'nvmtl_vk_cmd_track_resources(' not in idle_begin)
check('Metal starts idle and takes the residency epoch before render and compute encoding',
      'nvmtl_vk_cmd_begin_idle(&_q, &cb->_c)' in objects and
      all(re.search(rf'{re.escape(head)}[^\n]*\n\s*nvmtl_cb_track_resources\(self\);', objects)
          for head in ('renderCommandEncoderWithDescriptor:', 'computeCommandEncoder {')) and
      re.search(r'static void nvmtl_cb_track_resources\(.*?nvmtl_ep_enter\(cb\).*?nvmtl_vk_cmd_track_resources\(', objects, re.S))
check('an event restarts resource tracking only for a segment that already had it',
      re.search(r'if \(restart && nvmtl_vk_cmd_begin_idle\(.*?else if \(restart && part->commands.life_id\) \{\s*(?://[^\n]*\n\s*)?nvmtl_cb_track_resources\(self\);',
                events, re.S) is not None)
check('nvmtl_cmd_retire untracks the command buffer before tearing it down',
      re.search(r'nvmtl_life_untrack\(c->life_id\);\s*c->life_id = 0;', vk_c) is not None)
check('the grace horizon is the highest resource recording id',
      re.search(r'static uint64_t nvmtl_grace_horizon\(void\)\s*\{\s*return atomic_load\(&g_life_last\);', vk_c) is not None)
check('the buffer grace releases against the registry low-water mark',
      vk_c.count('nvmtl_grace_drained()') >= 5)
retire = vk_c[vk_c.index('static void nvmtl_cmd_retire(nvk_cmdbuf *c)'):vk_c.index('\nint nvmtl_vk_cmd_abandon(')]
check('retirement reaps the grace lists after it untracks the command buffer',
      retire.rstrip().endswith('nvmtl_grace_retire_kick();\n}') and 'nvmtl_life_untrack(c->life_id)' in retire)
kick = vk_c[vk_c.index('static void nvmtl_grace_retire_kick(void)'):vk_c.index('static void nvmtl_cmd_retire(nvk_cmdbuf *c)')]
check('the retire kick runs the image, buffer and slot-drop reaps',
      all(f'{fn}();' in kick for fn in ('nvmtl_image_grace_reap', 'nvmtl_buffer_grace_reap', 'nvmtl_slot_drop_reap')))
check('the async upload token releases its begin id at submission (the token owns the wait, not the registry)',
      re.search(r'nvmtl_vk_submit_begin_at\(c, &au->infl, "tex upload async"\);.*?nvmtl_life_untrack\(c->life_id\)',
                vk_c, re.S) is not None)
check('the async upload submission carries no prologue that only the token would retire',
      re.search(r'const int pro = !t_pre_skip && nvmtl_prologue_on\(\);', vk_c) is not None and
      re.search(r't_pre_skip = 1;.*?nvmtl_vk_submit_begin_at\(c, &au->infl', vk_c, re.S) is not None)
check('the async upload submit also skips the presubmit hook, so the pending upload set is not drained outside the submit lock',
      'if (!pro && !t_pre_skip && nvmtl_pre_submit_hook)' in vk_c)
check('the async upload hands the token over after its untrack, then kicks the grace reaps',
      re.search(r'nvmtl_life_untrack\(c->life_id\); c->life_id = 0;.*?nvmtl_asyncup_store\(img, .*?nvmtl_grace_retire_kick\(\);',
                vk_c, re.S) is not None)
check('the image grace reaper walks the unordered list instead of stopping at the first blocking entry',
      'nvmtl_grace_img **pp = &g_grace_head' in vk_c and
      'while (g_grace_head && g_grace_head->seq <= drained)' not in vk_c)
check('the queue-locked graces read the mark only after taking their enqueue lock',
      all(re.search(rf'pthread_mutex_lock\(&{lock}\);\s*(?://[^\n]*\n\s*)*const uint64_t drained = nvmtl_grace_drained\(\);', vk_c)
          for lock in ('g_bg_lock', 'g_sd_lock')))
check('the image grace reads the mark under its own lock', vk_c.count('nvmtl_grace_drained_locked()') >= 4)

registry = vk_c[vk_c.index('/* Live command-buffer registry:'):vk_c.index('static void nvmtl_vk_texel_view_destroy_now')]
track = vk_c[vk_c.index('void nvmtl_vk_cmd_track_resources('):vk_c.index('\nint nvmtl_vk_cmd_begin(')]

HARNESS = f'''
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static _Atomic uint64_t g_cmd_begun, g_cmd_submitted, g_cmd_abandoned;
typedef struct {{ void *cb; uint64_t life_id; int dead; }} nvk_cmdbuf;
static pthread_mutex_t g_grace_lock = PTHREAD_MUTEX_INITIALIZER;
static void nvlog(const char *fmt, ...) {{ (void)fmt; }}
/* Fail the registry's growth on demand, the way an allocation failure would. */
static int g_fail_alloc;
static void *test_realloc(void *p, size_t n) {{ return g_fail_alloc ? NULL : realloc(p, n); }}
#define realloc test_realloc
{registry}
#undef realloc
{track}

static uint64_t begin_recording(void) {{
    uint64_t id = 0;
    nvmtl_life_begin(&id);
    return id;
}}

static void *track_recording(void *arg) {{
    nvmtl_vk_cmd_track_resources(arg);
    return NULL;
}}

int main(void) {{
    int bad = 0;
    /* 1. A command buffer made and kept idle only gets a diagnostic ordinal. The first encoder
       in a different command buffer registers it before it can capture a resource. */
    nvk_cmdbuf idle = {{.cb = (void *)1}}, active = {{.cb = (void *)2}};
    ++g_cmd_begun;
    bad += nvmtl_grace_horizon() != 0 || nvmtl_grace_drained() != 0;
    pthread_t peer;
    if (pthread_create(&peer, NULL, track_recording, &active)) return 1;
    nvmtl_vk_cmd_track_resources(&active);
    if (pthread_join(peer, NULL)) return 1;
    const uint64_t a = active.life_id;
    bad += a != 1;
    nvmtl_vk_cmd_track_resources(&active);   /* a second encoder on this recording keeps the first id */
    bad += active.life_id != a;
    bad += nvmtl_grace_horizon() != a;
    bad += nvmtl_grace_drained() != a - 1;

    /* 2. Out of order: the newer command buffer begins and retires before the older one is submitted. The mark must
       stay below the older command buffer, not advance to the newer command buffer's id. */
    const uint64_t b = begin_recording();
    nvmtl_life_untrack(b);
    bad += nvmtl_grace_drained() != a - 1;

    nvmtl_life_untrack(a);
    bad += nvmtl_grace_drained() != b;   /* the idle command buffer is still alive */
    nvmtl_vk_cmd_track_resources(&idle);
    bad += idle.life_id <= b || nvmtl_grace_drained() != b;
    nvmtl_life_untrack(idle.life_id);

    /* 3. A resource stamped while three command buffers were live outlives the two that retire first. */
    const uint64_t c = begin_recording(), d = begin_recording(), e = begin_recording();
    const uint64_t stamp = nvmtl_grace_horizon();
    nvmtl_life_untrack(d);
    nvmtl_life_untrack(c);
    bad += stamp <= nvmtl_grace_drained();   /* e still lives: must not be released */
    nvmtl_life_untrack(e);
    bad += stamp > nvmtl_grace_drained();    /* all three retired: may be released */

    /* 4. Unknown ids are ignored; double-untrack is harmless; the array grows past its first 64 entries. */
    nvmtl_life_untrack(9999);
    nvmtl_life_untrack(e);
    bad += nvmtl_grace_drained() != nvmtl_grace_horizon();
    enum {{ N = 300 }};
    uint64_t ids[N];
    for (unsigned i = 0; i < N; i++) ids[i] = begin_recording();
    bad += nvmtl_grace_drained() != ids[0] - 1;
    bad += nvmtl_grace_horizon() != ids[N - 1];
    for (unsigned i = 0; i < N; i++) nvmtl_life_untrack(ids[i]);
    bad += nvmtl_grace_drained() != ids[N - 1];

    /* 5. A failed growth must not disable release. The array holds 512 ids after the growth above; fill it and make
       the next four begins fail to register. Those ids are held by their range, the mark recovers once they retire
       (even while allocation still fails), and the next successful begin is tracked in the array again. */
    enum {{ F = 512 }};
    uint64_t fill[F];
    for (unsigned i = 0; i < F; i++) fill[i] = begin_recording();
    bad += nvmtl_grace_drained() != fill[0] - 1;
    g_fail_alloc = 1;
    uint64_t lost[4];
    for (unsigned i = 0; i < 4; i++) lost[i] = begin_recording();   /* 513..516 live: none can be stored */
    bad += nvmtl_grace_drained() != fill[0] - 1;
    for (unsigned i = 0; i < F; i++) nvmtl_life_untrack(fill[i]);
    bad += nvmtl_grace_drained() != lost[0] - 1;   /* the lost range now holds the mark */
    nvmtl_life_untrack(lost[1]); nvmtl_life_untrack(lost[3]); nvmtl_life_untrack(lost[2]);
    bad += nvmtl_grace_drained() != lost[0] - 1;   /* still the first lost id, retirement order does not matter */
    nvmtl_life_untrack(lost[0]);
    bad += nvmtl_grace_drained() != nvmtl_grace_horizon();   /* recovered although growth still fails */
    const uint64_t after_lost = nvmtl_grace_drained();
    nvmtl_life_untrack(lost[0]);                             /* a second untrack must not move the mark */
    bad += nvmtl_grace_drained() != after_lost;
    g_fail_alloc = 0;
    const uint64_t resumed = begin_recording();             /* growth retried and succeeded: tracked again */
    bad += nvmtl_grace_drained() != resumed - 1;
    nvmtl_life_untrack(resumed);
    bad += nvmtl_grace_drained() != resumed;

    /* Counters used by the production slice but not by the registry. */
    nvmtl_life_abandon();
    (void)nvmtl_life_submit();

    printf("%d\\n", bad);
    return bad ? 1 : 0;
}}
'''

with tempfile.TemporaryDirectory(prefix='nvmtl-life-registry-') as d:
    d = pathlib.Path(d)
    src, exe = d / 't.c', d / 't'
    src.write_text(HARNESS)
    r = subprocess.run(['xcrun', 'clang', '-O1', '-Wall', '-Wextra', '-Werror=unguarded-availability-new',
                        '-mmacosx-version-min=15.0', '-o', str(exe), str(src)],
                       capture_output=True, text=True)
    check('production begin-id registry slice compiles cleanly (minos 15.0)', r.returncode == 0, r.stderr[-800:])
    if r.returncode == 0:
        out = subprocess.run([str(exe)], capture_output=True, text=True, timeout=30)
        check('idle buffers release grace, encoders track, out-of-order retirement and registry growth hold',
              out.returncode == 0 and out.stdout.strip() == '0', out.stderr[-400:] or out.stdout[-400:])

print('PASS' if not fails else f'FAILED {fails}')
sys.exit(1 if fails else 0)
