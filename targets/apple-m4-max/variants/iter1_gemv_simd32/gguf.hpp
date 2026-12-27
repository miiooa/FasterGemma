#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace gemma {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

const char* ggml_type_name(GGMLType type);
size_t ggml_type_block_size(GGMLType type);
size_t ggml_type_byte_size(GGMLType type);

enum class GGUFValueType : uint32_t {
    UINT8   = 0,
    INT8    = 1,
    UINT16  = 2,
    INT16   = 3,
    UINT32  = 4,
    INT32   = 5,
    FLOAT32 = 6,
    BOOL    = 7,
    STRING  = 8,
    ARRAY   = 9,
    UINT64  = 10,
    INT64   = 11,
    FLOAT64 = 12,
};

struct GGUFArray {
    GGUFValueType elem_type = GGUFValueType::UINT32;
    std::vector<uint8_t>     u8;
    std::vector<int8_t>      i8;
    std::vector<uint16_t>    u16;
    std::vector<int16_t>     i16;
    std::vector<uint32_t>    u32;
    std::vector<int32_t>     i32;
    std::vector<uint64_t>    u64;
    std::vector<int64_t>     i64;
    std::vector<float>       f32;
    std::vector<double>      f64;
    std::vector<bool>        b;
    std::vector<std::string> str;
};

struct GGUFValue {
    GGUFValueType type = GGUFValueType::UINT32;
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    GGUFArray arr;

    uint32_t as_u32() const;
    int32_t  as_i32() const;
    uint64_t as_u64() const;
    float    as_f32() const;
    bool     as_bool() const;
    const std::string& as_string() const { return str; }
};

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1}; // GGML order: ne[0] is contiguous inner dim
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;             // offset relative to tensor_data_offset
    uint64_t file_offset = 0;        // absolute byte offset in mmap'd file
    size_t   n_bytes = 0;

    uint64_t num_elements() const {
        uint64_t n = 1;
        for (uint32_t i = 0; i < n_dims; ++i) n *= dims[i];
        return n;
    }
};

class GGUFFile {
public:
    GGUFFile() = default;
    ~GGUFFile();

    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    bool load(const std::string& path, std::string* err_out = nullptr);
    void close();

    uint32_t version() const { return version_; }
    size_t file_size() const { return file_size_; }
    size_t mapped_size() const { return mapped_size_; }
    const uint8_t* data() const { return mapped_data_; }
    uint8_t* mutable_data() const { return mapped_data_; }
    uint64_t tensor_data_offset() const { return tensor_data_offset_; }

    bool has_kv(const std::string& key) const;
    const GGUFValue* get_kv(const std::string& key) const;
    uint32_t get_u32(const std::string& key, uint32_t default_val = 0) const;
    int32_t  get_i32(const std::string& key, int32_t default_val = 0) const;
    float    get_f32(const std::string& key, float default_val = 0.0f) const;
    bool     get_bool(const std::string& key, bool default_val = false) const;
    std::string get_string(const std::string& key, const std::string& default_val = "") const;

    const GGUFTensorInfo* get_tensor(const std::string& name) const;
    const std::vector<GGUFTensorInfo>& tensors() const { return tensors_; }
    const uint8_t* tensor_data(const GGUFTensorInfo& t) const {
        return mapped_data_ + t.file_offset;
    }

private:
    int fd_ = -1;
    uint8_t* mapped_data_ = nullptr;
    size_t file_size_ = 0;
    size_t mapped_size_ = 0;

    uint32_t version_ = 0;
    uint64_t tensor_data_offset_ = 0;
    uint64_t alignment_ = 32;

    std::unordered_map<std::string, GGUFValue> kv_;
    std::vector<GGUFTensorInfo> tensors_;
    std::unordered_map<std::string, size_t> tensor_index_;
};

} // namespace gemma
