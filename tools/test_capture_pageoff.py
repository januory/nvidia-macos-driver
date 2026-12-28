#!/usr/bin/env python3
"""Exercise NVAccel's real pending-mark loop and page-off gate with a deterministic GPU clock."""
from pathlib import Path
import subprocess
import tempfile

source = (Path(__file__).resolve().parents[1] / 'kexts/NVRM/accel/nvrm-accel.cpp').read_text()


def section(start, end):
    i = source.index(start)
    return source[i:source.index(end, i)]


wait = source[source.index('static int gSurfGpuOn ='):source.index('\n}', source.index('static bool nvSurfIsPending(')) + 2]
gate = section('    struct NVHold {', '    IOMemoryDescriptor *md =')
fixture = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
using SInt64 = int64_t;
using IOLock = int;
static int lock;
static IOLock *IOLockAlloc() { return &lock; }
static void IOLockFree(IOLock *) {}
static bool OSCompareAndSwapPtr(void *, IOLock *l, void *volatile *p) { *p=l; return true; }
static void IOLockLock(IOLock *p) { assert(!(*p)); *p=1; }
static void IOLockUnlock(IOLock *p) { assert(*p); *p=0; }
static void IOLockWakeup(IOLock *, void *, bool) {}
static void OSAddAtomic64(int n,SInt64 *p) { *p+=n; }
static uint64_t now, finish;
static uint64_t mach_absolute_time() { return now; }
static void clock_interval_to_deadline(unsigned ms,int,uint64_t *d) { *d=now+ms; }
static void absolutetime_to_nanoseconds(uint64_t ms,uint64_t *ns) { *ns=ms*1000000; }
enum { kMillisecondScale, THREAD_UNINT };
static void IOLockSleepDeadline(IOLock *,void *,uint64_t,int);
''' + wait + r'''
static void IOLockSleepDeadline(IOLock *l,void *,uint64_t deadline,int) {
    assert(deadline>now);
    if(finish>deadline) { now=deadline; return; }
    now=finish;
    IOLockUnlock(l); nvSurfMark(7,false); IOLockLock(l);
}
struct OSObject { int refs=1; void retain(){++refs;} void release(){--refs;} };
struct NVAccel : OSObject {
    bool owned=true;
    static NVAccel *resolve(NVAccel *a) { return a; }
    bool mayRelease() { return owned; }
};
struct Memory {
    unsigned fAllocationCookie=11;
    int fRmHandle=1, fScanout=0, fBytes=4096;
} memory;
static int gPoUnlocked, gPoUnlockedMaxUs, gNVSVPageoffFail, copies, relockAction;
static SInt64 gCntPoUnlocked, gCntPoNotOwner;
static bool locked=true;
static void nvFamUnlock(NVAccel *a) { assert(locked && a->refs==2 && a->owned); locked=false; }
static void nvFamLock(NVAccel *a,bool) {
    assert(!locked && a->refs==2); locked=true;
    if(relockAction==1) ++memory.fAllocationCookie;
    if(relockAction==2) nvSurfMark(7,true);
}
static unsigned _ZNK9IOSurface12getSurfaceIDEv(void *surf) { return *(unsigned *)surf; }
static Memory *nvres_vidmem(void *) { return &memory; }
static bool nvAccelRmHandles(NVAccel *,int *) { return true; }
#define NV_FAM_PAGEOFF(...) assert(false)
struct Resource : OSObject {
    NVAccel accel;
    void pageoff(bool *out) {
        unsigned id=7;
        struct Cache { uint64_t unused[2]; void *surf; } body={{},&id};
        struct Fields { void *cache; unsigned char type; } fields={&body,0xc0};
        constexpr int kNvResType=sizeof(void*), kNvResCache=0;
        auto *r=(unsigned char *)&fields;
        void *surf=&id, *cache=&body;
        NVAccel *fAccel=&accel;
        auto *vm=&memory;
        int h=0;
''' + gate + r'''
        assert(locked && !nvSurfIsPending(id));
        ++copies; *out=true;
    }
};
static void run(int ms, bool success, int releases, bool owner=true, int action=0) {
    Resource res;
    res.accel.owned=owner; relockAction=action;
    now=0; finish=ms; nvSurfMark(7,true);
    const int before=copies, failures=gNVSVPageoffFail, unlocks=gCntPoUnlocked;
    bool out=true;
    res.pageoff(&out);
    assert(out==success && copies==before+success && gNVSVPageoffFail==failures+!success);
    assert(locked && res.refs==1 && res.accel.refs==1 && gCntPoUnlocked==unlocks+releases);
    assert(now<=500);
    if(ms>500 || action==2 || (!owner && !success)) assert(nvSurfIsPending(7));
    nvSurfMark(7,false);
}
int main() {
    // A display timeout cannot acknowledge another thread's in-flight screenshot.
    finish=145; nvSurfMark(7,true);
    assert(!nvSurfWaitReady(7) && now==100 && nvSurfIsPending(7));
    Resource res; bool out=false;
    res.pageoff(&out); assert(out && now==145 && !nvSurfIsPending(7));
    run(5,true,0); run(145,true,1); run(499,true,1);
    run(800,false,1); run(200,false,0,false);
    run(120,false,1,true,1); // backing replaced during wait
    run(120,false,1,true,2); // another write before lock reacquisition
    gPoUnlocked=1;
    run(5,true,1); run(145,true,1); run(800,false,1); run(5,true,0,false);
    puts("PASS: display deadline, late readback, stalled writer, lock ownership, backing and writer changes");
}
'''
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / 'capture.cpp'
    path.write_text(fixture)
    exe = path.with_suffix('')
    subprocess.run(['clang++', '-std=c++17', str(path), '-o', str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=5)
