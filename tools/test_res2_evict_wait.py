#!/usr/bin/env python3
"""Exercise the real foreground eviction loop with a simulated budget and clock."""
from pathlib import Path
import subprocess
import sys
import tempfile

repo = Path(__file__).resolve().parents[1]
source = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / "plugin/NVMTLObjects.m"
text = source.read_text()
start = text.index("static uint64_t nvmtl_res2_evict(uint64_t want) {")
end = text.index("\nstatic void nvmtl_res2_kick(int scan) {", start)

harness = r"""
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include "nvmtl_residency_policy.h"

#define MiB (UINT64_C(1) << 20)
static int gRes2On = 1, gRes2InPass, gRes2PassLock, gRes2Force;
static _Atomic int gRes2Scan;
static _Atomic uint64_t gRes2Want, gGraveVram;
static uint64_t gRes2Page = 128 * MiB, gRes2EvictCalls, gRes2EvictBytes;
static uint64_t now_ns, free_bytes, remaining, gain;
static unsigned release_at, sleeps, timeouts;

static int os_unfair_lock_trylock(int *lock)
{
    (void)lock;
    return 1;
}

static uint64_t nvmtl_res2_pass_locked(void) { return 8 * MiB; }
static uint64_t nvmtl_vk_vram_free_now(void) { return free_bytes; }
__attribute__((unused)) static uint64_t nvmtl_vk_vram_headroom(void) { return 16 * MiB; }

static void nvmtl_res2_reap(void)
{
    if (sleeps == release_at) {
        gGraveVram = remaining;
        free_bytes += gain;
    }
}

static void advance_clock(unsigned delay_us)
{
    now_ns += (uint64_t)delay_us * 1000;
    sleeps++;
}

#define clock_gettime_nsec_np(clock) (now_ns)
#define usleep(delay_us) advance_clock(delay_us)
#define nvlog(...) (timeouts++)
"""

checks = r"""
static void setup(uint64_t pending, unsigned release, uint64_t left, uint64_t increase)
{
    now_ns += UINT64_C(1000000000);
    gRes2Want = 0;
    gGraveVram = pending * MiB;
    free_bytes = 32 * MiB;
    remaining = left * MiB;
    gain = increase * MiB;
    release_at = release;
    sleeps = timeouts = 0;
}

static int check(const char *name, uint64_t request, unsigned polls, uint64_t freed_mib, unsigned logs)
{
    const uint64_t freed = nvmtl_res2_evict(request);
    const int ok = sleeps == polls && freed == freed_mib * MiB && timeouts == logs;
    printf("%s %s (%u polls, %llu MiB freed, %u timeouts)\n",
           ok ? "ok" : "FAIL", name, sleeps, (unsigned long long)(freed / MiB), timeouts);
    return !ok;
}

int main(void)
{
    const uint64_t request = 64 * MiB;
    int failures = 0;

    setup(32, 0, 0, 0);
    failures += check("pending bytes cannot satisfy request plus headroom", request, 0, 0, 0);

    setup(48, 1, 0, 0);
    failures += check("queue drains without budget progress", request, 1, 0, 0);

    setup(64, 1, 8, 0);
    failures += check("remaining queue can no longer satisfy the request", request, 1, 0, 0);

    setup(48, 2, 0, 48);
    failures += check("enough pending bytes make the allocation fit", request, 2, 48, 0);

    setup(2, 1, 0, 2);
    failures += check("forced allocation retry waits for any progress", request | (UINT64_C(1) << 63), 1, 2, 0);

    setup(48, 0, 0, 0);
    failures += check("a viable queue that never drains still times out", request, 16, 0, 1);
    sleeps = timeouts = 0;
    failures += check("timeout cooldown avoids a second wait", request, 0, 0, 0);

    return failures != 0;
}
"""

with tempfile.TemporaryDirectory(prefix="nvmtl-evict-wait-") as tmp:
    probe = Path(tmp) / "probe.m"
    binary = Path(tmp) / "probe"
    probe.write_text(harness + text[start:end] + checks)
    subprocess.run([
        "clang", "-fobjc-arc", "-Wall", "-Wextra", "-Werror",
        "-I", str(repo / "plugin"), "-framework", "Foundation",
        str(probe), "-o", str(binary),
    ], check=True)
    sys.exit(subprocess.run([str(binary)]).returncode)
