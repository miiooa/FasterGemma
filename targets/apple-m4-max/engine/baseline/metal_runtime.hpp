#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace gemma {

struct ProfileStat {
    double total_ms = 0.0;
    uint64_t calls = 0;
};

class MetalRuntime {
public:
    MetalRuntime();
    ~MetalRuntime();

    MetalRuntime(const MetalRuntime&) = delete;
    MetalRuntime& operator=(const MetalRuntime&) = delete;

    bool init(bool enable_profile = false, std::string* err_out = nullptr);
    bool compile_library_from_file(const std::string& path, std::string* err_out = nullptr);
    bool compile_library_from_source(const std::string& source, std::string* err_out = nullptr);

    std::string device_name() const;
    size_t recommended_max_working_set_size() const;
    size_t max_buffer_length() const;
    bool profile_enabled() const { return profile_enabled_; }
    void set_profile_enabled(bool enabled) { profile_enabled_ = enabled; }

    // Profiling stats
    void reset_profile();
    void record_profile(const std::string& tag, double ms);
    void print_profile(const std::string& header = "GPU Profile") const;
    const std::map<std::string, ProfileStat>& profile_stats() const { return profile_stats_; }

    // Internal Obj-C handle access (only used by .mm files)
    struct Impl;
    Impl* impl() const { return impl_.get(); }

private:
    std::unique_ptr<Impl> impl_;
    bool profile_enabled_ = false;
    std::map<std::string, ProfileStat> profile_stats_;
};

} // namespace gemma
