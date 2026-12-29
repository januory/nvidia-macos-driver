#!/usr/bin/env python3
"""#150 (Unity 6 hanging on its first frame): an app may hold @synchronized(commandBuffer) or @synchronized(queue) around
-waitUntilCompleted, and the execution queue that completes the buffer must never take either lock or both wait forever.
Capacity release is atomic and the queue creates the semaphore before publication.
Check that neither relies on locking an application-visible object. The control
reintroduces both monitor acquisitions. Run test_command_buffer_waits.m on a GPU
for the concurrent producer and application-lock cases.

usage: test_unity_no_object_lock.py [repo root]"""
import pathlib, re, sys
root = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1])
src = (root / 'plugin/NVMTLObjects.m').read_text()
device = (root / 'plugin/NVMTLDevice.m').read_text()
F = []
def arm(n, ok, d=''):
    print(('ok   ' if ok else 'FAIL ') + n + (f' ({d})' if d else ''))
    if not ok: F.append(n)

def problems(text):
    p = []
    m = re.search(r'- \(void\)nvmtlReleaseCapacity \{(.*?)\n\}', text, re.S)
    if not m: return ['nvmtlReleaseCapacity not found']
    body = m.group(1)
    if '@synchronized' in body: p.append('release takes an object lock')
    if '__atomic_exchange_n(&_capacityHeld' not in body: p.append('release is not an atomic exchange')
    queue = text.partition('@implementation NVMTLCommandQueue\n')[2].partition('@end')[0]
    m = re.search(r'- \(id<MTLCommandBuffer>\)commandBuffer \{(.*?)\n\}', queue, re.S)
    if not m: return p + ['commandBuffer not found']
    if '@synchronized' in m.group(1) or 'dispatch_semaphore_create' in m.group(1):
        p.append('commandBuffer performs locked or lazy capacity setup')
    return p

arm('release is atomic and slot acquisition takes no object lock', not problems(src), ', '.join(problems(src)))
ctor = device.split('newCommandQueueWithMaxCommandBufferCount:(NSUInteger)n {', 1)[1].split('return q;', 1)[0]
arm('the semaphore is ready before the queue escapes', 'q->_capacity = dispatch_semaphore_create(q->_capacityCount)' in ctor)
old = src.replace('if (__atomic_exchange_n(&_capacityHeld, NO, __ATOMIC_ACQ_REL)) dispatch_semaphore_signal(_queue->_capacity);',
                  '@synchronized (self) {\n        if (_capacityHeld) { _capacityHeld = NO; dispatch_semaphore_signal(_queue->_capacity); }\n    }')
old = old.replace('if (cap) dispatch_semaphore_wait(cap, DISPATCH_TIME_FOREVER);',
                  '@synchronized (self) { if (cap) dispatch_semaphore_wait(cap, DISPATCH_TIME_FOREVER); }')
issues = problems(old)
arm('the control detects both object locks',
    'release takes an object lock' in issues and 'commandBuffer performs locked or lazy capacity setup' in issues,
    str(issues))
arm('nothing in the capacity path locks the command buffer or the queue object', 'synchronized (_queue)' not in src.split('nvmtlReleaseCapacity')[1][:400])
print('FAILED' if F else 'all ok'); sys.exit(1 if F else 0)
