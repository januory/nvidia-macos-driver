// clang -fobjc-arc -O2 tools/test_command_buffer_waits.m -framework Foundation -framework Metal -framework IOKit -o /tmp/test-waits
// Run with the absolute path of a local NVMTLDriver executable.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOKit/IOKitLib.h>
#import <objc/message.h>
#include <dlfcn.h>
#include <unistd.h>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "line %d failed: %s\n", __LINE__, #x); exit(1); } } while (0)

static void take(dispatch_semaphore_t sem) {
    CHECK(!dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
}

static dispatch_group_t waiters(id<MTLCommandBuffer> cb, BOOL scheduled) {
    dispatch_group_t group = dispatch_group_create();
    dispatch_semaphore_t started = dispatch_semaphore_create(0);
    for (unsigned i = 0; i < 3; ++i) {
        dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
            dispatch_semaphore_signal(started);
            if (scheduled) [cb waitUntilScheduled];
            else [cb waitUntilCompleted];
        });
    }
    for (unsigned i = 0; i < 3; ++i) take(started);
    return group;
}

static void check_callbacks(id<MTLCommandQueue> queue) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    dispatch_semaphore_t entered = dispatch_semaphore_create(0), resume = dispatch_semaphore_create(0);
    __block unsigned step = 0;
    [cb addScheduledHandler:^(id<MTLCommandBuffer> b) {
        CHECK(step++ == 0);
        dispatch_semaphore_signal(entered);
        take(resume);
    }];
    [cb addScheduledHandler:^(id<MTLCommandBuffer> b) { CHECK(step++ == 1); }];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        CHECK(step++ == 2 && b.status == MTLCommandBufferStatusCompleted);
        dispatch_semaphore_signal(entered);
        take(resume);
    }];
    [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { CHECK(step++ == 3); }];
    [cb commit];
    take(entered);
    dispatch_group_t scheduled = waiters(cb, YES);
    dispatch_group_t completed = waiters(cb, NO);
    CHECK(dispatch_group_wait(scheduled, DISPATCH_TIME_NOW));
    CHECK(dispatch_group_wait(completed, DISPATCH_TIME_NOW));
    dispatch_semaphore_signal(resume);
    take(entered);
    CHECK(!dispatch_group_wait(scheduled, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)));
    CHECK(dispatch_group_wait(completed, DISPATCH_TIME_NOW));
    dispatch_semaphore_signal(resume);
    CHECK(!dispatch_group_wait(completed, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC)));
    [cb waitUntilScheduled];
    [cb waitUntilCompleted];
    CHECK(step == 4);
}

static void check_callback_target(id<MTLCommandQueue> queue) {
    static char key;
    dispatch_queue_t custom = dispatch_queue_create("test.callback.target", DISPATCH_QUEUE_SERIAL);
    dispatch_queue_set_specific(custom, &key, &key, NULL);
    SEL set = NSSelectorFromString(@"setCompletionQueue:");
    ((void (*)(id, SEL, id))objc_msgSend)(queue, set, custom);
    CHECK(((id (*)(id, SEL))objc_msgSend)(queue, NSSelectorFromString(@"completionQueue")) == custom);
    dispatch_semaphore_t entered = dispatch_semaphore_create(0), resume = dispatch_semaphore_create(0);
    id<MTLCommandBuffer> a = [queue commandBuffer];
    __block unsigned step = 0;
    [a addCompletedHandler:^(id<MTLCommandBuffer> b) {
        CHECK(dispatch_get_specific(&key) == &key);
        dispatch_semaphore_signal(entered);
        take(resume);
        CHECK(step++ == 0);
    }];
    [a commit];
    take(entered);
    ((void (*)(id, SEL, id))objc_msgSend)(queue, set, nil);
    id<MTLCommandBuffer> b = [queue commandBuffer];
    [b addCompletedHandler:^(id<MTLCommandBuffer> done) {
        CHECK(!dispatch_get_specific(&key) && step++ == 1);
    }];
    [b commit];
    [b waitUntilScheduled];
    // Another queue can drain while this queue still has a blocked callback.
    id<MTLCommandBuffer> other = [[queue.device newCommandQueue] commandBuffer];
    [other addCompletedHandler:^(id<MTLCommandBuffer> done) { dispatch_semaphore_signal(entered); }];
    [other commit];
    take(entered);
    dispatch_semaphore_signal(resume);
    [b waitUntilCompleted];
    [a waitUntilCompleted];
    CHECK(step == 2);
}

// Draining the scheduled handlers must not open the completion group while
// the device is still waiting for the rest of this buffer.
static void check_split(id<MTLCommandQueue> queue) {
    id<MTLDevice> device = queue.device;
    id<MTLSharedEvent> event = [device newSharedEvent];
    id<MTLBuffer> buffer = [device newBufferWithLength:4096 options:0];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit fillBuffer:buffer range:NSMakeRange(0, 4096) value:7];
    [blit endEncoding];
    [cb encodeWaitForEvent:event value:1];
    __block BOOL ran = NO;
    [cb addScheduledHandler:^(id<MTLCommandBuffer> b) { ran = YES; }];
    [cb commit];
    [cb waitUntilScheduled];
    CHECK(ran);
    dispatch_group_t completed = waiters(cb, NO);
    CHECK(dispatch_group_wait(completed, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_MSEC)));
    event.signaledValue = 1;
    CHECK(!dispatch_group_wait(completed, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    CHECK(((uint8_t *)buffer.contents)[0] == 7);
}

// The command behind an uncommitted reservation must resume on abandonment.
// An encoding error must also release pre-existing scheduling waiters.
static void check_reservation(id<MTLCommandQueue> queue, BOOL error) {
    id<MTLCommandBuffer> cb;
    dispatch_group_t scheduled, completed;
    @autoreleasepool {
        __attribute__((objc_precise_lifetime)) id<MTLCommandBuffer> held = [queue commandBuffer];
        [held enqueue];
        cb = [queue commandBuffer];
        if (error) {
            NSError *failure = [NSError errorWithDomain:MTLCommandBufferErrorDomain code:1 userInfo:nil];
            ((void(*)(id, SEL, id))objc_msgSend)(cb, NSSelectorFromString(@"nvmtlRecordEncodingError:"), failure);
        } else {
            // The pending list is empty, but the earlier reservation still owns the queue.
            [[cb computeCommandEncoder] endEncoding];
        }
        [cb commit];
        scheduled = waiters(cb, YES);
        completed = waiters(cb, NO);
        CHECK(dispatch_group_wait(scheduled, DISPATCH_TIME_NOW));
        CHECK(dispatch_group_wait(completed, DISPATCH_TIME_NOW));
    }
    CHECK(!dispatch_group_wait(scheduled, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
    CHECK(!dispatch_group_wait(completed, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)));
    CHECK(cb.status == (error ? MTLCommandBufferStatusError : MTLCommandBufferStatusCompleted));
    [cb waitUntilScheduled];
    [cb waitUntilCompleted];
}

static void check_events(id<MTLDevice> device, id<MTLCommandQueue> queue) {
    id<MTLCommandQueue> other = [device newCommandQueue];
    id<MTLSharedEvent> event = [device newSharedEvent];
    for (unsigned i = 1; i <= 128; ++i) @autoreleasepool {
        id<MTLCommandBuffer> reader = [queue commandBuffer], writer = [other commandBuffer];
        [reader encodeWaitForEvent:event value:i];
        [reader commit];
        event.signaledValue = i - 1;
        event.signaledValue = 0;
        CHECK(event.signaledValue == i - 1);
        CHECK(reader.status != MTLCommandBufferStatusCompleted);
        [writer encodeSignalEvent:event value:i];
        [writer commit];
        [reader waitUntilCompleted];
        [writer waitUntilCompleted];
        CHECK(event.signaledValue == i);
        CHECK(reader.status == MTLCommandBufferStatusCompleted && writer.status == MTLCommandBufferStatusCompleted);
    }
}

// With async capacity enforcement a producer must block until the only
// slot is returned. An uncommitted buffer returns its slot on destruction.
static void check_capacity(id<MTLDevice> device) {
    id<MTLCommandQueue> queue = [device newCommandQueueWithMaxCommandBufferCount:1];
    CHECK(queue);
    if ([(id)queue maxCommandBufferCount] != 1) return; // Synchronous mode.
    dispatch_semaphore_t started = dispatch_semaphore_create(0);
    dispatch_semaphore_t acquired = dispatch_semaphore_create(0);
    @autoreleasepool {
        __attribute__((objc_precise_lifetime)) id<MTLCommandBuffer> held = [queue commandBuffer];
        CHECK(held);
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
            dispatch_semaphore_signal(started);
            id<MTLCommandBuffer> next = [queue commandBuffer];
            CHECK(next);
            dispatch_semaphore_signal(acquired);
        });
        take(started);
        CHECK(dispatch_semaphore_wait(acquired, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_MSEC)));
    }
    take(acquired);
}

// Multiple producers share the same capacity semaphore. Every handoff must
// make progress and publish the correct producer's data before callbacks finish.
static void check_producers(id<MTLDevice> device, NSUInteger slots, id<MTLComputePipelineState> increment) {
    id<MTLCommandQueue> queue = [device newCommandQueueWithMaxCommandBufferCount:slots];
    CHECK(queue);
    dispatch_group_t group = dispatch_group_create();
    for (unsigned i = 0; i < 4; ++i) {
        dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_DEFAULT, 0), ^{
            id<MTLBuffer> buf = [device newBufferWithLength:4096 options:MTLResourceStorageModeShared];
            CHECK(buf);
            if (increment) memset(buf.contents, 0, buf.length);
            for (unsigned j = 0; j < 24; ++j) @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                CHECK(cb);
                uint8_t value = 1 + i * 24 + j;
                if (increment) {
                    id<MTLComputeCommandEncoder> compute = [cb computeCommandEncoder];
                    [compute setComputePipelineState:increment];
                    [compute setBuffer:buf offset:0 atIndex:0];
                    [compute dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [compute endEncoding];
                } else {
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit fillBuffer:buf range:NSMakeRange(0, 4096) value:value];
                    [blit endEncoding];
                }
                __block unsigned step = 0;
                [cb addScheduledHandler:^(id<MTLCommandBuffer> b) { CHECK(step++ == 0); }];
                [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
                    CHECK(step++ == 1 && b.status == MTLCommandBufferStatusCompleted);
                    if (increment) {
                        // A duplicate or missed submission changes the result of the next dispatch.
                        uint32_t *p = buf.contents;
                        for (unsigned k = 0; k < 1024; ++k) CHECK(p[k] == j + 1);
                    } else {
                        CHECK(((uint8_t *)buf.contents)[4095] == value);
                    }
                }];
                // Clients can hold the buffer's monitor across a blocking wait.
                @synchronized (cb) {
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                CHECK(step == 2);
            }
        });
    }
    CHECK(!dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, 10 * NSEC_PER_SEC)));
}

int main(int argc, char **argv) { @autoreleasepool {
    alarm(60);
    CHECK(argc == 2 && dlopen(argv[1], RTLD_NOW | RTLD_LOCAL));
    io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("NVAccel"));
    CHECK(svc);
    id<MTLDevice> device = ((id(*)(id, SEL, mach_port_t))objc_msgSend)(
        [NSClassFromString(@"NVMTLDevice") alloc], NSSelectorFromString(@"initWithAcceleratorPort:"), svc);
    IOObjectRelease(svc);
    id<MTLCommandQueue> queue = [device newCommandQueue];
    CHECK(queue);
    Dl_info info;
    CHECK(dladdr((void *)[NSClassFromString(@"NVMTLCommandBuffer") instanceMethodForSelector:@selector(waitUntilCompleted)], &info));
    CHECK(!strcmp(argv[1], info.dli_fname));
    @synchronized (queue) {
        @synchronized ([(id)queue class]) { check_callbacks(queue); }
    }
    check_callback_target(queue);
    check_capacity(device);
    check_producers(device, 1, nil);
    check_producers(device, 3, nil);
    NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                     "kernel void increment(device uint *p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i]++; }";
    id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:nil];
    CHECK(lib);
    id<MTLComputePipelineState> increment =
        [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"increment"] error:nil];
    CHECK(increment);
    check_producers(device, 1, increment);
    check_producers(device, 3, increment);
    check_split(queue);
    check_reservation(queue, NO);
    check_reservation(queue, YES);
    check_events(device, queue);
    puts("command buffer waits passed");
    return 0;
} }
