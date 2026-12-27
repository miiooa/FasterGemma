#include "gguf.hpp"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gemma {

const char* ggml_type_name(GGMLType type) {
    switch (type) {
        case GGMLType::F32: return "F32";
        case GGMLType::F16: return "F16";
        case GGMLType::Q4_0: return "Q4_0";
        case GGMLType::Q4_1: return "Q4_1";
        case GGMLType::Q5_0: return "Q5_0";
        case GGMLType::Q5_1: return "Q5_1";
        case GGMLType::Q8_0: return "Q8_0";
        case GGMLType::Q8_1: return "Q8_1";
        case GGMLType::Q2_K: return "Q2_K";
        case GGMLType::Q3_K: return "Q3_K";
        case GGMLType::Q4_K: return "Q4_K";
        case GGMLType::Q5_K: return "Q5_K";
        case GGMLType::Q6_K: return "Q6_K";
        case GGMLType::Q8_K: return "Q8_K";
        case GGMLType::IQ4_NL: return "IQ4_NL";
        case GGMLType::IQ4_XS: return "IQ4_XS";
        case GGMLType::BF16: return "BF16";
        default: return "UNKNOWN";
    }
}

size_t ggml_type_block_size(GGMLType type) {
    switch (type) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::I8:
        case GGMLType::I16:
        case GGMLType::I32:
        case GGMLType::I64:
        case GGMLType::F64:
            return 1;
        case GGMLType::Q4_0:
        case GGMLType::Q4_1:
        case GGMLType::Q5_0:
        case GGMLType::Q5_1:
        case GGMLType::Q8_0:
        case GGMLType::Q8_1:
        case GGMLType::IQ4_NL:
            return 32;
        case GGMLType::Q2_K:
        case GGMLType::Q3_K:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::Q8_K:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ1_S:
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ4_XS:
        case GGMLType::IQ1_M:
            return 256;
        default:
            return 1;
    }
}

size_t ggml_type_byte_size(GGMLType type) {
    switch (type) {
        case GGMLType::F32:  return 4;
        case GGMLType::F16:  return 2;
        case GGMLType::BF16: return 2;
        case GGMLType::I8:   return 1;
        case GGMLType::I16:  return 2;
        case GGMLType::I32:  return 4;
        case GGMLType::I64:  return 8;
        case GGMLType::F64:  return 8;
        case GGMLType::Q4_0: return 18;  // 2 (fp16 scale) + 16 (32 x 4-bit)
        case GGMLType::Q4_1: return 20;  // 2 (d) + 2 (m) + 16
        case GGMLType::Q5_0: return 22;  // 2 (d) + 4 (qh) + 16 (qs)
        case GGMLType::Q5_1: return 24;  // 2 (d) + 2 (m) + 4 (qh) + 16 (qs)
        case GGMLType::Q8_0: return 34;  // 2 (fp16 scale) + 32 (int8)
        case GGMLType::Q8_1: return 36;  // 4 (d, s) + 32
        case GGMLType::Q2_K: return 84;
        case GGMLType::Q3_K: return 110;
        case GGMLType::Q4_K: return 144; // 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs)
        case GGMLType::Q5_K: return 176; // 2 (d) + 2 (dmin) + 12 (scales) + 32 (qh) + 128 (qs)
        case GGMLType::Q6_K: return 210; // 128 (ql) + 64 (qh) + 16 (scales) + 2 (d)
        case GGMLType::Q8_K: return 292;
        case GGMLType::IQ4_NL: return 18;
        case GGMLType::IQ4_XS: return 136;
        default: return 0;
    }
}

uint32_t GGUFValue::as_u32() const {
    switch (type) {
        case GGUFValueType::UINT8:
        case GGUFValueType::UINT16:
        case GGUFValueType::UINT32:
        case GGUFValueType::UINT64:
            return static_cast<uint32_t>(u64);
        case GGUFValueType::INT8:
        case GGUFValueType::INT16:
        case GGUFValueType::INT32:
        case GGUFValueType::INT64:
            return static_cast<uint32_t>(i64);
        case GGUFValueType::BOOL:
            return b ? 1u : 0u;
        default:
            return 0;
    }
}

int32_t GGUFValue::as_i32() const {
    switch (type) {
        case GGUFValueType::INT8:
        case GGUFValueType::INT16:
        case GGUFValueType::INT32:
        case GGUFValueType::INT64:
            return static_cast<int32_t>(i64);
        case GGUFValueType::UINT8:
        case GGUFValueType::UINT16:
        case GGUFValueType::UINT32:
        case GGUFValueType::UINT64:
            return static_cast<int32_t>(u64);
        case GGUFValueType::BOOL:
            return b ? 1 : 0;
        default:
            return 0;
    }
}

uint64_t GGUFValue::as_u64() const {
    switch (type) {
        case GGUFValueType::UINT8:
        case GGUFValueType::UINT16:
        case GGUFValueType::UINT32:
        case GGUFValueType::UINT64:
            return u64;
        case GGUFValueType::INT8:
        case GGUFValueType::INT16:
        case GGUFValueType::INT32:
        case GGUFValueType::INT64:
            return static_cast<uint64_t>(i64);
        default:
            return 0;
    }
}

float GGUFValue::as_f32() const {
    switch (type) {
        case GGUFValueType::FLOAT32:
        case GGUFValueType::FLOAT64:
            return static_cast<float>(f64);
        case GGUFValueType::UINT8:
        case GGUFValueType::UINT16:
        case GGUFValueType::UINT32:
        case GGUFValueType::UINT64:
            return static_cast<float>(u64);
        case GGUFValueType::INT8:
        case GGUFValueType::INT16:
        case GGUFValueType::INT32:
        case GGUFValueType::INT64:
            return static_cast<float>(i64);
        default:
            return 0.0f;
    }
}

bool GGUFValue::as_bool() const {
    if (type == GGUFValueType::BOOL) return b;
    return as_u64() != 0;
}

namespace {

struct Cursor {
    const uint8_t* base;
    size_t size;
    size_t pos = 0;

    bool can_read(size_t n) const {
        return pos <= size && n <= (size - pos);
    }

    template <typename T>
    bool read(T& out) {
        if (!can_read(sizeof(T))) return false;
        std::memcpy(&out, base + pos, sizeof(T));
        pos += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len)) return false;
        if (!can_read(len)) return false;
        out.assign(reinterpret_cast<const char*>(base + pos), static_cast<size_t>(len));
        pos += static_cast<size_t>(len);
        return true;
    }

    bool read_value(GGUFValueType vtype, GGUFValue& val) {
        val.type = vtype;
        switch (vtype) {
            case GGUFValueType::UINT8:   { uint8_t x;  if (!read(x)) return false; val.u64 = x; return true; }
            case GGUFValueType::INT8:    { int8_t x;   if (!read(x)) return false; val.i64 = x; return true; }
            case GGUFValueType::UINT16:  { uint16_t x; if (!read(x)) return false; val.u64 = x; return true; }
            case GGUFValueType::INT16:   { int16_t x;  if (!read(x)) return false; val.i64 = x; return true; }
            case GGUFValueType::UINT32:  { uint32_t x; if (!read(x)) return false; val.u64 = x; return true; }
            case GGUFValueType::INT32:   { int32_t x;  if (!read(x)) return false; val.i64 = x; return true; }
            case GGUFValueType::UINT64:  { uint64_t x; if (!read(x)) return false; val.u64 = x; return true; }
            case GGUFValueType::INT64:   { int64_t x;  if (!read(x)) return false; val.i64 = x; return true; }
            case GGUFValueType::FLOAT32: { float x;    if (!read(x)) return false; val.f64 = x; return true; }
            case GGUFValueType::FLOAT64: { double x;   if (!read(x)) return false; val.f64 = x; return true; }
            case GGUFValueType::BOOL:    { uint8_t x;  if (!read(x)) return false; val.b = (x != 0); return true; }
            case GGUFValueType::STRING:  { return read_string(val.str); }
            case GGUFValueType::ARRAY: {
                uint32_t et = 0;
                uint64_t count = 0;
                if (!read(et) || !read(count)) return false;
                val.arr.elem_type = static_cast<GGUFValueType>(et);
                switch (val.arr.elem_type) {
                    case GGUFValueType::UINT8:
                        if (!can_read(count)) return false;
                        val.arr.u8.resize(count);
                        std::memcpy(val.arr.u8.data(), base + pos, count);
                        pos += count;
                        return true;
                    case GGUFValueType::INT8:
                        if (!can_read(count)) return false;
                        val.arr.i8.resize(count);
                        std::memcpy(val.arr.i8.data(), base + pos, count);
                        pos += count;
                        return true;
                    case GGUFValueType::UINT16:
                        if (!can_read(count * 2)) return false;
                        val.arr.u16.resize(count);
                        std::memcpy(val.arr.u16.data(), base + pos, count * 2);
                        pos += count * 2;
                        return true;
                    case GGUFValueType::INT16:
                        if (!can_read(count * 2)) return false;
                        val.arr.i16.resize(count);
                        std::memcpy(val.arr.i16.data(), base + pos, count * 2);
                        pos += count * 2;
                        return true;
                    case GGUFValueType::UINT32:
                        if (!can_read(count * 4)) return false;
                        val.arr.u32.resize(count);
                        std::memcpy(val.arr.u32.data(), base + pos, count * 4);
                        pos += count * 4;
                        return true;
                    case GGUFValueType::INT32:
                        if (!can_read(count * 4)) return false;
                        val.arr.i32.resize(count);
                        std::memcpy(val.arr.i32.data(), base + pos, count * 4);
                        pos += count * 4;
                        return true;
                    case GGUFValueType::UINT64:
                        if (!can_read(count * 8)) return false;
                        val.arr.u64.resize(count);
                        std::memcpy(val.arr.u64.data(), base + pos, count * 8);
                        pos += count * 8;
                        return true;
                    case GGUFValueType::INT64:
                        if (!can_read(count * 8)) return false;
                        val.arr.i64.resize(count);
                        std::memcpy(val.arr.i64.data(), base + pos, count * 8);
                        pos += count * 8;
                        return true;
                    case GGUFValueType::FLOAT32:
                        if (!can_read(count * 4)) return false;
                        val.arr.f32.resize(count);
                        std::memcpy(val.arr.f32.data(), base + pos, count * 4);
                        pos += count * 4;
                        return true;
                    case GGUFValueType::FLOAT64:
                        if (!can_read(count * 8)) return false;
                        val.arr.f64.resize(count);
                        std::memcpy(val.arr.f64.data(), base + pos, count * 8);
                        pos += count * 8;
                        return true;
                    case GGUFValueType::BOOL:
                        if (!can_read(count)) return false;
                        val.arr.b.resize(count);
                        for (uint64_t i = 0; i < count; ++i) val.arr.b[i] = (base[pos + i] != 0);
                        pos += count;
                        return true;
                    case GGUFValueType::STRING:
                        val.arr.str.resize(count);
                        for (uint64_t i = 0; i < count; ++i) {
                            if (!read_string(val.arr.str[i])) return false;
                        }
                        return true;
                    default:
                        return false;
                }
            }
            default:
                return false;
        }
    }
};

} // namespace

GGUFFile::~GGUFFile() {
    close();
}

void GGUFFile::close() {
    if (mapped_data_ && mapped_data_ != MAP_FAILED) {
        munmap(mapped_data_, mapped_size_);
    }
    mapped_data_ = nullptr;
    mapped_size_ = 0;
    file_size_ = 0;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    kv_.clear();
    tensors_.clear();
    tensor_index_.clear();
}

bool GGUFFile::load(const std::string& path, std::string* err_out) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        if (err_out) *err_out = "Failed to open GGUF file: " + path;
        return false;
    }

    struct stat st{};
    if (fstat(fd_, &st) != 0 || st.st_size <= 0) {
        if (err_out) *err_out = "Failed to stat GGUF file: " + path;
        close();
        return false;
    }

    file_size_ = static_cast<size_t>(st.st_size);
    size_t page_sz = static_cast<size_t>(getpagesize());
    mapped_size_ = (file_size_ + page_sz - 1) & ~(page_sz - 1);

    void* ptr = mmap(nullptr, mapped_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        if (err_out) *err_out = "mmap failed for GGUF file: " + path;
        close();
        return false;
    }
    mapped_data_ = static_cast<uint8_t*>(ptr);

    Cursor cur{mapped_data_, file_size_, 0};

    char magic[4];
    if (!cur.read(magic) || std::memcmp(magic, "GGUF", 4) != 0) {
        if (err_out) *err_out = "Invalid GGUF magic";
        close();
        return false;
    }

    uint64_t n_tensors = 0;
    uint64_t n_kv = 0;
    if (!cur.read(version_) || !cur.read(n_tensors) || !cur.read(n_kv)) {
        if (err_out) *err_out = "Truncated GGUF header";
        close();
        return false;
    }
    if (version_ < 2 || version_ > 3) {
        if (err_out) *err_out = "Unsupported GGUF version: " + std::to_string(version_);
        close();
        return false;
    }

    kv_.reserve(static_cast<size_t>(n_kv));
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype_raw = 0;
        if (!cur.read_string(key) || !cur.read(vtype_raw)) {
            if (err_out) *err_out = "Truncated GGUF KV key/type at index " + std::to_string(i);
            close();
            return false;
        }
        GGUFValue val;
        if (!cur.read_value(static_cast<GGUFValueType>(vtype_raw), val)) {
            if (err_out) *err_out = "Failed to parse GGUF KV value for key: " + key;
            close();
            return false;
        }
        kv_.emplace(std::move(key), std::move(val));
    }

    alignment_ = get_u32("general.alignment", 32);
    if (alignment_ == 0) alignment_ = 32;

    tensors_.reserve(static_cast<size_t>(n_tensors));
    tensor_index_.reserve(static_cast<size_t>(n_tensors));
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo info;
        if (!cur.read_string(info.name) || !cur.read(info.n_dims)) {
            if (err_out) *err_out = "Truncated GGUF tensor header at index " + std::to_string(i);
            close();
            return false;
        }
        if (info.n_dims > 4) {
            if (err_out) *err_out = "Tensor has >4 dims: " + info.name;
            close();
            return false;
        }
        for (uint32_t d = 0; d < info.n_dims; ++d) {
            if (!cur.read(info.dims[d])) {
                if (err_out) *err_out = "Truncated GGUF tensor dims: " + info.name;
                close();
                return false;
            }
        }
        uint32_t type_raw = 0;
        if (!cur.read(type_raw) || !cur.read(info.offset)) {
            if (err_out) *err_out = "Truncated GGUF tensor type/offset: " + info.name;
            close();
            return false;
        }
        info.type = static_cast<GGMLType>(type_raw);
        size_t bs = ggml_type_block_size(info.type);
        size_t bsz = ggml_type_byte_size(info.type);
        uint64_t ne0 = info.dims[0];
        uint64_t n_rows = info.num_elements() / (ne0 ? ne0 : 1);
        info.n_bytes = static_cast<size_t>(n_rows * ((ne0 + bs - 1) / bs) * bsz);

        tensor_index_[info.name] = tensors_.size();
        tensors_.push_back(std::move(info));
    }

    tensor_data_offset_ = (cur.pos + alignment_ - 1) / alignment_ * alignment_;
    for (auto& t : tensors_) {
        t.file_offset = tensor_data_offset_ + t.offset;
        if (t.file_offset + t.n_bytes > file_size_) {
            if (err_out) *err_out = "Tensor out of file bounds: " + t.name;
            close();
            return false;
        }
    }

    return true;
}

bool GGUFFile::has_kv(const std::string& key) const {
    return kv_.find(key) != kv_.end();
}

const GGUFValue* GGUFFile::get_kv(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

uint32_t GGUFFile::get_u32(const std::string& key, uint32_t default_val) const {
    const auto* v = get_kv(key);
    return v ? v->as_u32() : default_val;
}

int32_t GGUFFile::get_i32(const std::string& key, int32_t default_val) const {
    const auto* v = get_kv(key);
    return v ? v->as_i32() : default_val;
}

float GGUFFile::get_f32(const std::string& key, float default_val) const {
    const auto* v = get_kv(key);
    return v ? v->as_f32() : default_val;
}

bool GGUFFile::get_bool(const std::string& key, bool default_val) const {
    const auto* v = get_kv(key);
    return v ? v->as_bool() : default_val;
}

std::string GGUFFile::get_string(const std::string& key, const std::string& default_val) const {
    const auto* v = get_kv(key);
    return (v && v->type == GGUFValueType::STRING) ? v->str : default_val;
}

const GGUFTensorInfo* GGUFFile::get_tensor(const std::string& name) const {
    auto it = tensor_index_.find(name);
    return it == tensor_index_.end() ? nullptr : &tensors_[it->second];
}

} // namespace gemma
