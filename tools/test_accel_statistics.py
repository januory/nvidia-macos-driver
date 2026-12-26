#!/usr/bin/env python3
"""Run the driver's video memory transitions and utilization cutoffs with fake hardware."""
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1] / 'kexts/NVRM'
accel = (root / 'accel/nvrm-accel.cpp').read_text()
rm = (root / 'NVRM.cpp').read_text()


def section(src, begin, end):
    start = src.index(begin)
    return src[start:src.index(end, start)]


fixture = r'''
#include <cassert>
#include <cstdio>
#include <cstdint>
using SInt64 = int64_t;
using SInt32 = int32_t;
using IOReturn = int;
constexpr int kIOReturnSuccess = 0, NVRM_VRAM_ABI_VERSION = 1, kNvVidMemPhysOff = 0xc8;
#define ALOG(...) ((void)0)
#define ALOGV(...) ((void)0)
#define LOG(...) ((void)0)
static int gVmSticky = 1;
static volatile SInt64 gCntVmAlloc, gCntVmAllocBytes, gCntVmDealloc, gCntVmDeallocBytes,
    gCntVmParked, gCntVmUnparked, gCntVmParkReleased, gCntVmRefused;
static SInt64 OSAddAtomic64(SInt64 n, volatile SInt64 *v) { return __atomic_fetch_add(v,n,__ATOMIC_RELAXED); }
static bool OSCompareAndSwap(int, int, volatile SInt32 *) { return false; }
struct NVRMVramRequest {
    unsigned version;
    unsigned long long size, actualSize, allocationCookie, phys, mappedTotal;
    void *handle, *kva;
};
struct NVAccel {
    bool refuse = false;
    static NVAccel *resolve(NVAccel *a) { return a; }
    IOReturn askFramebufferForVram(NVRMVramRequest *r, bool alloc) {
        if (!alloc) return 0;
        if (refuse) return 1;
        r->handle = this;
        r->phys = 1;
        r->actualSize = (r->size + 4095) & ~4095ull;
        return 0;
    }
'''
fixture += '\n'.join(line for line in accel.splitlines() if 'volatile SInt64' in line and 'fVmInUse' in line)
fixture += '\n    SInt64 used() {\n' + section(accel, 'const SInt64 inUse =', 'if (inUse > 0)') + 'return inUse; }\n};\n'
fixture += r'''
struct IOAccelVidMemory { void free() {} };
struct NVVidMemory : IOAccelVidMemory {
    unsigned long long storage[32] = {};
    NVAccel *fAccel;
    void *fRmHandle = nullptr, *fParkHandle = nullptr, *fParkKva = nullptr, *fKva = nullptr;
    unsigned long long fBytes = 0, fParkBytes = 0, fPhys = 0, fParkPhys = 0;
    unsigned long long fAllocationCookie = 0, fParkCookie = 0;
    bool fScanout = false;
    bool allocPhysical();
    void deallocPhysical();
    void free();
    void releaseParked();
    void releaseVram(void *, void *, unsigned long long, unsigned long long);
    NVVidMemory(NVAccel *owner) : fAccel(owner) { storage[0x40/8] = 4095; }
};
'''
fixture += section(accel, 'bool NVVidMemory::allocPhysical()', '\n#if defined(NM_ERA)')
fixture += section(rm, 'static const uint64_t kUtilHangNs', 'extern "C"')
fixture += '''
struct Sampler {
    unsigned fUtilSlowReads = 0;
    bool fUtilizationStopping = false;
    bool stops(uint64_t utilNs, bool ready = true) {
''' + section(rm, 'if (ready && utilNs > kUtilHangNs)', 'IOLockUnlock(fUtilizationLock);') + r'''
        return fUtilizationStopping;
    }
};
int main() {
    Sampler a, b;
    assert(!a.stops(680000000) && !a.stops(2000000000));
    assert(!a.stops(500000000) && !a.stops(500000001));
    assert(!a.stops(0, false) && !a.stops(600000000) && a.stops(700000000));
    assert(b.stops(2000000001));
    puts("PASS utilization boundaries, fast recovery and skipped reads");
    NVAccel first, second;
    NVVidMemory x(&first), y(&second);
    assert(x.allocPhysical() && first.used() == 4096);
    x.deallocPhysical();
    assert(!first.used());
    assert(x.allocPhysical() && first.used() == 4096);
    assert(y.allocPhysical() && first.used() == 4096 && second.used() == 4096);
    y.free();
    assert(!second.used());
    x.deallocPhysical();
    first.refuse = true;
    x.storage[0x40/8] = 8192;
    assert(!x.allocPhysical() && !first.used());
    first.refuse = false;
    assert(x.allocPhysical() && first.used() == 8192);
    gVmSticky = 0;
    x.deallocPhysical();
    x.free();
    assert(!first.used());
    NVVidMemory scan(&first);
    scan.fScanout = true; scan.fBytes = 8192; scan.fPhys = 1;
    assert(scan.allocPhysical() && !first.used());
    scan.deallocPhysical();
    assert(!first.used());
    puts("PASS per-GPU live bytes, park, reuse, direct free, refusal, resize and scanout");
}
'''
with tempfile.TemporaryDirectory() as tmp:
    binary = Path(tmp) / 'statistics'
    subprocess.run(['clang++', '-std=c++17', '-O2', '-x', 'c++', '-', '-o', binary],
                   input=fixture, text=True, check=True)
    subprocess.run([binary], check=True)
