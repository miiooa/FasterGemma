#include "metal_internal.h"

#include <cstdio>
#include <fstream>
#include <sstream>

namespace gemma {

MetalRuntime::MetalRuntime() : impl_(std::make_unique<Impl>()) {}
MetalRuntime::~MetalRuntime() = default;

bool MetalRuntime::init(bool enable_profile, std::string* err_out) {
    profile_enabled_ = enable_profile;
    @autoreleasepool {
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            if (err_out) *err_out = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            if (err_out) *err_out = "Failed to create MTLCommandQueue";
            return false;
        }
    }
    return true;
}

bool MetalRuntime::compile_library_from_file(const std::string& path, std::string* err_out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        if (err_out) *err_out = "Failed to open Metal shader file: " + path;
        return false;
    }
    std::stringstream ss;
    ss << ifs.rdbuf();
    return compile_library_from_source(ss.str(), err_out);
}

bool MetalRuntime::compile_library_from_source(const std::string& source, std::string* err_out) {
    @autoreleasepool {
        if (!impl_->device) {
            if (err_out) *err_out = "Metal device not initialized";
            return false;
        }
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        NSString* ns_src = [NSString stringWithUTF8String:source.c_str()];
        if (!ns_src) {
            if (err_out) *err_out = "Shader source is not valid UTF-8";
            return false;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [impl_->device newLibraryWithSource:ns_src options:opts error:&err];
        if (!lib) {
            if (err_out) {
                *err_out = std::string("Metal shader compilation failed:\n") +
                           (err ? err.localizedDescription.UTF8String : "unknown error");
            }
            return false;
        }
        if (err) {
            std::fprintf(stderr, "[Metal] Compiler warnings:\n%s\n", err.localizedDescription.UTF8String);
        }
        impl_->library = lib;
        impl_->pso_cache.clear();
    }
    return true;
}

std::string MetalRuntime::device_name() const {
    if (!impl_->device) return "";
    return impl_->device.name.UTF8String;
}

size_t MetalRuntime::recommended_max_working_set_size() const {
    if (!impl_->device) return 0;
    return static_cast<size_t>(impl_->device.recommendedMaxWorkingSetSize);
}

size_t MetalRuntime::max_buffer_length() const {
    if (!impl_->device) return 0;
    return static_cast<size_t>(impl_->device.maxBufferLength);
}

void MetalRuntime::reset_profile() {
    profile_stats_.clear();
}

void MetalRuntime::record_profile(const std::string& tag, double ms) {
    auto& st = profile_stats_[tag];
    st.total_ms += ms;
    st.calls += 1;
}

void MetalRuntime::print_profile(const std::string& header) const {
    double grand_total = 0.0;
    for (const auto& kv : profile_stats_) {
        grand_total += kv.second.total_ms;
    }
    std::fprintf(stderr, "\n=== %s (total GPU: %.3f ms) ===\n", header.c_str(), grand_total);
    std::fprintf(stderr, "%-28s %10s %8s %10s %7s\n", "Stage", "Total(ms)", "Calls", "Avg(ms)", "Pct");
    for (const auto& kv : profile_stats_) {
        double avg = kv.second.calls ? (kv.second.total_ms / kv.second.calls) : 0.0;
        double pct = grand_total > 0.0 ? (100.0 * kv.second.total_ms / grand_total) : 0.0;
        std::fprintf(stderr, "%-28s %10.3f %8llu %10.4f %6.2f%%\n",
                     kv.first.c_str(), kv.second.total_ms,
                     static_cast<unsigned long long>(kv.second.calls), avg, pct);
    }
    std::fprintf(stderr, "==========================================\n");
    std::fflush(stderr);
}

} // namespace gemma
