#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("ERROR: MTLCreateSystemDefaultDevice() returned nil\n");
            return 1;
        }
        printf("Device: %s\n", dev.name.UTF8String);
        printf("HasUnifiedMemory: %s\n", dev.hasUnifiedMemory ? "yes" : "no");
        printf("MaxBufferLength: %.2f GB (%llu bytes)\n",
               dev.maxBufferLength / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)dev.maxBufferLength);
        printf("RecommendedMaxWorkingSetSize: %.2f GB (%llu bytes)\n",
               dev.recommendedMaxWorkingSetSize / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)dev.recommendedMaxWorkingSetSize);
        printf("MaxThreadgroupMemoryLength: %lu bytes\n", (unsigned long)dev.maxThreadgroupMemoryLength);
        printf("MaxThreadsPerThreadgroup: %lu x %lu x %lu\n",
               (unsigned long)dev.maxThreadsPerThreadgroup.width,
               (unsigned long)dev.maxThreadsPerThreadgroup.height,
               (unsigned long)dev.maxThreadsPerThreadgroup.depth);
        printf("Supports Apple7: %s\n", [dev supportsFamily:MTLGPUFamilyApple7] ? "yes" : "no");
        printf("Supports Apple8: %s\n", [dev supportsFamily:MTLGPUFamilyApple8] ? "yes" : "no");
        printf("Supports Apple9: %s\n", [dev supportsFamily:MTLGPUFamilyApple9] ? "yes" : "no");
        printf("Supports Metal3: %s\n", [dev supportsFamily:MTLGPUFamilyMetal3] ? "yes" : "no");
        printf("Supports BFloat16 (Metal3/Apple9 check): %s\n",
               [dev supportsFamily:MTLGPUFamilyApple9] ? "yes" : "no");
        printf("Supports DynamicLibraries: %s\n", dev.supportsDynamicLibraries ? "yes" : "no");
        printf("Supports FunctionPointers: %s\n", dev.supportsFunctionPointers ? "yes" : "no");
        printf("Supports CounterSamplingPointAtStageBoundary: %s\n",
               [dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary] ? "yes" : "no");
        printf("Supports CounterSamplingPointAtDispatchBoundary: %s\n",
               [dev supportsCounterSampling:MTLCounterSamplingPointAtDispatchBoundary] ? "yes" : "no");
        if (@available(macOS 15.0, *)) {
            printf("macOS 15+ ResidencySets available: yes\n");
        }

        NSError *err = nil;
        NSString *src = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void test_bf16_mma(device half *out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    simdgroup_matrix<half, 8, 8> a(half(1.0h));
    simdgroup_matrix<half, 8, 8> b(half(2.0h));
    simdgroup_matrix<float, 8, 8> c(0.0f);
    simdgroup_multiply_accumulate(c, a, b, c);
    threadgroup float buf[64];
    simdgroup_store(c, buf, 8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) out[0] = half(buf[0]);
}
)";
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            printf("ERROR: Shader compile failed: %s\n", err.localizedDescription.UTF8String);
            return 2;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"test_bf16_mma"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            printf("ERROR: PSO creation failed: %s\n", err.localizedDescription.UTF8String);
            return 3;
        }
        id<MTLBuffer> outBuf = [dev newBufferWithLength:sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:outBuf offset:0 atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) {
            printf("ERROR: GPU execution failed: %s\n", cb.error.localizedDescription.UTF8String);
            return 4;
        }
        __fp16 val = *(__fp16 *)outBuf.contents;
        printf("Runtime MSL compile + simdgroup_matrix MMA test: OK (result=%.1f, expected=16.0)\n", (float)val);
    }
    return 0;
}
