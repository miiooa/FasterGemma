#pragma once

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "metal_runtime.hpp"

#include <string>
#include <unordered_map>

namespace gemma {

struct MetalRuntime::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pso_cache;

    id<MTLComputePipelineState> get_pso(const std::string& fn_name,
                                        std::string* err_out = nullptr,
                                        MTLFunctionConstantValues* fcv = nil,
                                        const std::string& cache_suffix = "") {
        const std::string key = cache_suffix.empty() ? fn_name : (fn_name + "#" + cache_suffix);
        auto it = pso_cache.find(key);
        if (it != pso_cache.end()) {
            return it->second;
        }
        if (!library) {
            if (err_out) *err_out = "Metal library not compiled";
            return nil;
        }
        NSString* ns_name = [NSString stringWithUTF8String:fn_name.c_str()];
        NSError* err = nil;
        id<MTLFunction> fn = nil;
        if (fcv) {
            fn = [library newFunctionWithName:ns_name constantValues:fcv error:&err];
            if (!fn) {
                if (err_out) {
                    *err_out = "Metal function not found (fcv): " + fn_name +
                               (err ? (std::string(": ") + err.localizedDescription.UTF8String) : "");
                }
                return nil;
            }
        } else {
            fn = [library newFunctionWithName:ns_name];
            if (!fn) {
                if (err_out) *err_out = "Metal function not found: " + fn_name;
                return nil;
            }
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            if (err_out) {
                *err_out = "Failed to create PSO for " + fn_name + ": " +
                           (err ? err.localizedDescription.UTF8String : "unknown error");
            }
            return nil;
        }
        pso_cache[key] = pso;
        return pso;
    }

    id<MTLBuffer> create_shared_buffer(size_t bytes) {
        if (bytes == 0) bytes = 16;
        return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    }

    id<MTLBuffer> create_private_buffer(size_t bytes) {
        if (bytes == 0) bytes = 16;
        return [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    }

    id<MTLBuffer> wrap_nocopy_buffer(void* ptr, size_t page_aligned_bytes) {
        return [device newBufferWithBytesNoCopy:ptr
                                         length:page_aligned_bytes
                                        options:MTLResourceStorageModeShared
                                    deallocator:nil];
    }
};

} // namespace gemma
