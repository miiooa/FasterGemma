#pragma once

#include "gguf.hpp"
#include "metal_runtime.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace gemma {

enum class KVQuantType {
    FP16 = 0,
    Q8_0 = 1,
};

struct Gemma3Config {
    int n_layers = 34;
    int hidden_size = 2560;
    int intermediate_size = 10240;
    int n_heads = 8;
    int n_kv_heads = 4;
    int head_dim = 256;
    int vocab_size = 262208;
    int sliding_window = 1024;
    int sliding_window_pattern = 6; // every 6th layer (5, 11, 17, 23, 29) is global
    float rms_norm_eps = 1e-6f;
    float attn_scale = 0.0625f;     // 1.0f / sqrt(256.0f)
    float rope_freq_base_local = 10000.0f;
    float rope_freq_base_global = 1000000.0f;
    float rope_freq_scale_global = 0.125f; // 1.0f / 8.0f
    float final_logit_softcapping = 0.0f;
    bool norm_add_one = false;      // checked against GGUF weights / GEMMA3_SPEC.md

    bool is_global_layer(int layer) const {
        return ((layer + 1) % sliding_window_pattern) == 0;
    }
};

class Gemma3Model {
public:
    Gemma3Model();
    ~Gemma3Model();

    Gemma3Model(const Gemma3Model&) = delete;
    Gemma3Model& operator=(const Gemma3Model&) = delete;

    bool load(const GGUFFile& gguf,
              MetalRuntime& runtime,
              int max_ctx,
              std::string* err_out = nullptr,
              KVQuantType kv_quant = KVQuantType::FP16);

    // Run prefill on tokens[0..N-1], optionally reusing KV prefix from previous call.
    // When greedy_only is true, uses fused LM-head argmax (skipping 1.05 MiB logit DRAM write!).
    // Returns pointer to shared-memory float[vocab_size] logits for the last token (non-null on success).
    const float* prefill(const std::vector<int32_t>& tokens,
                         bool cache_prompt,
                         int* reused_prefix_out = nullptr,
                         bool greedy_only = false,
                         int32_t forbid_eog0 = -1,
                         int32_t forbid_eog1 = -1);

    // Run single-token decode at position `pos`.
    // When greedy_only is true, uses fused LM-head argmax (skipping 1.05 MiB logit DRAM write!).
    const float* decode_step(int32_t token_id, int pos,
                             bool greedy_only = false,
                             int32_t forbid_eog0 = -1,
                             int32_t forbid_eog1 = -1);

    // Async pipelined decode: submit GPU work immediately (returns without waiting)
    // so CPU text decoding / SSE streaming overlaps with GPU execution of next token!
    bool decode_step_submit(int32_t token_id, int pos,
                            bool greedy_only = false,
                            int32_t forbid_eog0 = -1,
                            int32_t forbid_eog1 = -1);
    const float* decode_step_wait();
    void wait_pending();

    // Fast GPU-accelerated greedy argmax over the most recently computed logits.
    // Returns token id (or -1 if unavailable).
    int32_t greedy_argmax() const;

    uint32_t last_decode_dispatches() const;
    uint32_t last_prefill_dispatches() const;

    void reset_kv_cache();

    const Gemma3Config& config() const { return cfg_; }
    int vocab_size() const { return cfg_.vocab_size; }
    int max_ctx() const { return max_ctx_; }

private:
    Gemma3Config cfg_;
    int max_ctx_ = 8192;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gemma
