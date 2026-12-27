#include "gemma3_model.hpp"
#include "metal_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace gemma {

namespace {

constexpr int kPrefillChunk = 512;

struct EmbedParams {
    uint32_t n_tok;
    uint32_t K;
    float scale;
};

struct RMSNormParams {
    uint32_t D;
    float eps;
};

struct RopeParams {
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t head_dim;
    float freq_base;
    float freq_scale;
};

struct KVStoreParams {
    uint32_t start_pos;
    uint32_t n_tok;
    uint32_t kv_dim;
};

struct AttnParams {
    uint32_t start_pos;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    float scale;
};

struct MatmulParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
};

struct WeightRef {
    id<MTLBuffer> buf = nil;
    size_t offset = 0;
    GGMLType type = GGMLType::F32;
    uint64_t ne0 = 0;
    uint64_t ne1 = 0;
};

struct LayerWeights {
    WeightRef attn_norm;
    WeightRef attn_q;
    WeightRef attn_k;
    WeightRef attn_v;
    WeightRef attn_q_norm;
    WeightRef attn_k_norm;
    WeightRef attn_output;
    WeightRef post_attn_norm;
    WeightRef ffn_norm;
    WeightRef ffn_gate;
    WeightRef ffn_up;
    WeightRef ffn_down;
    WeightRef post_ffw_norm;
};

} // namespace

struct Gemma3Model::Impl {
    MetalRuntime* runtime = nil;
    id<MTLBuffer> mmap_weights_buf = nil;
    std::vector<id<MTLBuffer>> fallback_weight_bufs;

    WeightRef token_embd;
    WeightRef output_norm;
    WeightRef output_weight; // tied to token_embd if absent
    std::vector<LayerWeights> layers;

    // Precompiled PSOs
    id<MTLComputePipelineState> pso_embed_q6_k = nil;
    id<MTLComputePipelineState> pso_embed_q8_0 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_add = nil;
    id<MTLComputePipelineState> pso_rope_neox = nil;
    id<MTLComputePipelineState> pso_kv_store = nil;
    id<MTLComputePipelineState> pso_attn_gqa = nil;
    id<MTLComputePipelineState> pso_geglu = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0 = nil;
    id<MTLComputePipelineState> pso_matmul_q4_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q6_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q8_0_m8 = nil;

    // Scratch buffers (sized for kPrefillChunk tokens)
    id<MTLBuffer> tokens_buf = nil;
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> q_buf = nil;
    id<MTLBuffer> k_buf = nil;
    id<MTLBuffer> v_buf = nil;
    id<MTLBuffer> attn_out_buf = nil;
    id<MTLBuffer> proj_buf = nil;
    id<MTLBuffer> gate_buf = nil;
    id<MTLBuffer> up_buf = nil;
    id<MTLBuffer> logits_buf = nil;

    // KV Cache per layer (FP16, [max_ctx, n_kv_heads, head_dim])
    std::vector<id<MTLBuffer>> k_cache;
    std::vector<id<MTLBuffer>> v_cache;

    // Prefix cache tracking
    std::vector<int32_t> cached_tokens;

    id<MTLComputePipelineState> matmul_pso(GGMLType t, uint32_t M) const {
        if (M == 1) {
            switch (t) {
                case GGMLType::Q4_K: return pso_matvec_q4_k;
                case GGMLType::Q6_K: return pso_matvec_q6_k;
                case GGMLType::Q8_0: return pso_matvec_q8_0;
                default: return nil;
            }
        } else {
            switch (t) {
                case GGMLType::Q4_K: return pso_matmul_q4_k_m8;
                case GGMLType::Q6_K: return pso_matmul_q6_k_m8;
                case GGMLType::Q8_0: return pso_matmul_q8_0_m8;
                default: return nil;
            }
        }
    }

    bool bind_tensor(const GGUFFile& gguf, const std::string& name, WeightRef& out,
                     bool required, std::string* err_out) {
        const auto* info = gguf.get_tensor(name);
        if (!info) {
            if (required && err_out) *err_out = "Missing required GGUF tensor: " + name;
            return !required;
        }
        out.type = info->type;
        out.ne0 = info->dims[0];
        out.ne1 = (info->n_dims >= 2) ? info->dims[1] : 1;
        if (mmap_weights_buf) {
            out.buf = mmap_weights_buf;
            out.offset = static_cast<size_t>(info->file_offset);
        } else {
            id<MTLBuffer> b = runtime->impl()->create_shared_buffer(info->n_bytes);
            std::memcpy(b.contents, gguf.tensor_data(*info), info->n_bytes);
            fallback_weight_bufs.push_back(b);
            out.buf = b;
            out.offset = 0;
        }
        return true;
    }

    void encode_matmul(id<MTLComputeCommandEncoder> enc,
                       const WeightRef& w,
                       id<MTLBuffer> x_b, size_t x_off,
                       id<MTLBuffer> y_b, size_t y_off,
                       uint32_t M) {
        id<MTLComputePipelineState> pso = matmul_pso(w.type, M);
        MatmulParams mp{M, static_cast<uint32_t>(w.ne1), static_cast<uint32_t>(w.ne0)};
        [enc setComputePipelineState:pso];
        [enc setBuffer:w.buf offset:w.offset atIndex:0];
        [enc setBuffer:x_b offset:x_off atIndex:1];
        [enc setBuffer:y_b offset:y_off atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        if (M == 1) {
            [enc dispatchThreadgroups:MTLSizeMake((mp.N + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((mp.N + 3) / 4, (M + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    // Run a single forward chunk [start_pos .. start_pos + n_tok - 1].
    // If compute_logits is true, computes output_norm + lm_head on the LAST token in the chunk.
    bool run_chunk(const Gemma3Config& cfg,
                   const int32_t* tok_ids,
                   uint32_t n_tok,
                   uint32_t start_pos,
                   bool compute_logits) {
        @autoreleasepool {
            std::memcpy(tokens_buf.contents, tok_ids, n_tok * sizeof(int32_t));

            const bool prof = runtime->profile_enabled();
            id<MTLCommandQueue> queue = runtime->impl()->queue;
            id<MTLCommandBuffer> cb = nil;
            id<MTLComputeCommandEncoder> enc = nil;

            auto begin_stage = [&]() {
                if (prof || !cb) {
                    cb = [queue commandBuffer];
                    enc = [cb computeCommandEncoder];
                }
            };
            auto end_stage = [&](const char* tag) {
                if (prof) {
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms < 0.0) ms = 0.0;
                    runtime->record_profile(tag, ms);
                    cb = nil;
                    enc = nil;
                }
            };

            const uint32_t H = static_cast<uint32_t>(cfg.hidden_size);
            const uint32_t FF = static_cast<uint32_t>(cfg.intermediate_size);
            const uint32_t NH = static_cast<uint32_t>(cfg.n_heads);
            const uint32_t NKV = static_cast<uint32_t>(cfg.n_kv_heads);
            const uint32_t HD = static_cast<uint32_t>(cfg.head_dim);

            // 1. Token Embedding Lookup + Scale
            begin_stage();
            {
                EmbedParams ep{n_tok, H, std::sqrt(static_cast<float>(H))};
                if (token_embd.type == GGMLType::Q6_K) {
                    [enc setComputePipelineState:pso_embed_q6_k];
                    [enc setBuffer:token_embd.buf offset:token_embd.offset atIndex:0];
                    [enc setBuffer:tokens_buf offset:0 atIndex:1];
                    [enc setBuffer:x_buf offset:0 atIndex:2];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(H / 256, n_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_embed_q8_0];
                    [enc setBuffer:token_embd.buf offset:token_embd.offset atIndex:0];
                    [enc setBuffer:tokens_buf offset:0 atIndex:1];
                    [enc setBuffer:x_buf offset:0 atIndex:2];
                    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(H / 32, n_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
            }
            end_stage("01_embed");

            // 2. Transformer Layers
            for (int il = 0; il < cfg.n_layers; ++il) {
                const auto& lw = layers[il];
                const bool is_global = cfg.is_global_layer(il);

                // 2a. Pre-Attention RMSNorm
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:x_buf offset:0 atIndex:0];
                    [enc setBuffer:lw.attn_norm.buf offset:lw.attn_norm.offset atIndex:1];
                    [enc setBuffer:norm_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("02_attn_norm");

                // 2b. Q, K, V Projections
                begin_stage();
                encode_matmul(enc, lw.attn_q, norm_buf, 0, q_buf, 0, n_tok);
                end_stage("03_q_proj");

                begin_stage();
                encode_matmul(enc, lw.attn_k, norm_buf, 0, k_buf, 0, n_tok);
                end_stage("04_k_proj");

                begin_stage();
                encode_matmul(enc, lw.attn_v, norm_buf, 0, v_buf, 0, n_tok);
                end_stage("05_v_proj");

                // 2c. Per-Head QK-Norm (in-place, BEFORE RoPE)
                begin_stage();
                {
                    RMSNormParams np{HD, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:q_buf offset:0 atIndex:0];
                    [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.offset atIndex:1];
                    [enc setBuffer:q_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tok * NH, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:k_buf offset:0 atIndex:0];
                    [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.offset atIndex:1];
                    [enc setBuffer:k_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tok * NKV, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("06_qk_norm");

                // 2d. NeoX RoPE (in-place, AFTER QK-Norm)
                begin_stage();
                {
                    float freq_base = is_global ? cfg.rope_freq_base_global : cfg.rope_freq_base_local;
                    float freq_scale = is_global ? cfg.rope_freq_scale_global : 1.0f;

                    RopeParams rpq{start_pos, NH, HD, freq_base, freq_scale};
                    [enc setComputePipelineState:pso_rope_neox];
                    [enc setBuffer:q_buf offset:0 atIndex:0];
                    [enc setBytes:&rpq length:sizeof(rpq) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, n_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD / 2, 1, 1)];

                    RopeParams rpk{start_pos, NKV, HD, freq_base, freq_scale};
                    [enc setBuffer:k_buf offset:0 atIndex:0];
                    [enc setBytes:&rpk length:sizeof(rpk) atIndex:1];
                    [enc dispatchThreadgroups:MTLSizeMake(NKV, n_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD / 2, 1, 1)];
                }
                end_stage("07_rope_neox");

                // 2e. Store K, V into FP16 KV Cache
                begin_stage();
                {
                    uint32_t kv_dim = NKV * HD;
                    KVStoreParams kvp{start_pos, n_tok, kv_dim};
                    [enc setComputePipelineState:pso_kv_store];
                    [enc setBuffer:k_buf offset:0 atIndex:0];
                    [enc setBuffer:v_buf offset:0 atIndex:1];
                    [enc setBuffer:k_cache[il] offset:0 atIndex:2];
                    [enc setBuffer:v_cache[il] offset:0 atIndex:3];
                    [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
                    [enc dispatchThreads:MTLSizeMake(kv_dim, n_tok, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("08_kv_store");

                // 2f. Scaled Dot-Product GQA Attention
                begin_stage();
                {
                    uint32_t swa = is_global ? 0u : static_cast<uint32_t>(cfg.sliding_window);
                    AttnParams ap{start_pos, n_tok, NH, NKV, HD, swa, cfg.attn_scale};
                    [enc setComputePipelineState:pso_attn_gqa];
                    [enc setBuffer:q_buf offset:0 atIndex:0];
                    [enc setBuffer:k_cache[il] offset:0 atIndex:1];
                    [enc setBuffer:v_cache[il] offset:0 atIndex:2];
                    [enc setBuffer:attn_out_buf offset:0 atIndex:3];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(NH, n_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("09_attention");

                // Optimization on final layer when computing logits only for the last token:
                // KV cache for layer n_layers-1 is already written above; we only need
                // O-proj + FFN for the last token if compute_logits && n_tok > 1!
                const bool last_layer_trim = compute_logits && (il == cfg.n_layers - 1) && (n_tok > 1);
                const uint32_t eff_tok = last_layer_trim ? 1u : n_tok;
                const size_t attn_off = last_layer_trim ? (size_t(n_tok - 1) * NH * HD * sizeof(float)) : 0;
                const size_t x_off    = last_layer_trim ? (size_t(n_tok - 1) * H * sizeof(float)) : 0;

                // 2g. Attention Output Projection
                begin_stage();
                encode_matmul(enc, lw.attn_output, attn_out_buf, attn_off, proj_buf, 0, eff_tok);
                end_stage("10_o_proj");

                // 2h. Post-Attention Norm + Residual Add (x += RMSNorm(proj))
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:proj_buf offset:0 atIndex:0];
                    [enc setBuffer:lw.post_attn_norm.buf offset:lw.post_attn_norm.offset atIndex:1];
                    [enc setBuffer:proj_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(eff_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    uint32_t total_elems = eff_tok * H;
                    [enc setComputePipelineState:pso_add];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:proj_buf offset:0 atIndex:1];
                    [enc setBuffer:x_buf offset:x_off atIndex:2];
                    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(total_elems, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("11_post_attn_norm_add");

                // 2i. Pre-FFN RMSNorm
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:lw.ffn_norm.buf offset:lw.ffn_norm.offset atIndex:1];
                    [enc setBuffer:norm_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(eff_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("12_ffn_norm");

                // 2j. FFN Gate & Up Projections
                begin_stage();
                encode_matmul(enc, lw.ffn_gate, norm_buf, 0, gate_buf, 0, eff_tok);
                end_stage("13_ffn_gate");

                begin_stage();
                encode_matmul(enc, lw.ffn_up, norm_buf, 0, up_buf, 0, eff_tok);
                end_stage("14_ffn_up");

                // 2k. GeGLU Activation
                begin_stage();
                {
                    uint32_t total_ff = eff_tok * FF;
                    [enc setComputePipelineState:pso_geglu];
                    [enc setBuffer:gate_buf offset:0 atIndex:0];
                    [enc setBuffer:up_buf offset:0 atIndex:1];
                    [enc setBuffer:gate_buf offset:0 atIndex:2];
                    [enc setBytes:&total_ff length:sizeof(total_ff) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(total_ff, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("15_geglu");

                // 2l. FFN Down Projection
                begin_stage();
                encode_matmul(enc, lw.ffn_down, gate_buf, 0, proj_buf, 0, eff_tok);
                end_stage("16_ffn_down");

                // 2m. Post-FFN Norm + Residual Add
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:proj_buf offset:0 atIndex:0];
                    [enc setBuffer:lw.post_ffw_norm.buf offset:lw.post_ffw_norm.offset atIndex:1];
                    [enc setBuffer:proj_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(eff_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    uint32_t total_elems = eff_tok * H;
                    [enc setComputePipelineState:pso_add];
                    [enc setBuffer:x_buf offset:x_off atIndex:0];
                    [enc setBuffer:proj_buf offset:0 atIndex:1];
                    [enc setBuffer:x_buf offset:x_off atIndex:2];
                    [enc setBytes:&total_elems length:sizeof(total_elems) atIndex:3];
                    [enc dispatchThreads:MTLSizeMake(total_elems, 1, 1)
                   threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("17_post_ffn_norm_add");
            }

            // 3. Final Output RMSNorm + Tied LM Head (only on the last token!)
            if (compute_logits) {
                const size_t last_x_off = static_cast<size_t>(n_tok - 1) * H * sizeof(float);

                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:x_buf offset:last_x_off atIndex:0];
                    [enc setBuffer:output_norm.buf offset:output_norm.offset atIndex:1];
                    [enc setBuffer:norm_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("18_output_norm");

                begin_stage();
                encode_matmul(enc, output_weight, norm_buf, 0, logits_buf, 0, 1);
                end_stage("19_lm_head");
            }

            if (!prof && cb) {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.error) {
                    std::fprintf(stderr, "[Metal Error] CommandBuffer failed: %s\n",
                                 cb.error.localizedDescription.UTF8String);
                    return false;
                }
            }
            return true;
        }
    }
};

Gemma3Model::Gemma3Model() : impl_(std::make_unique<Impl>()) {}
Gemma3Model::~Gemma3Model() = default;

bool Gemma3Model::load(const GGUFFile& gguf,
                       MetalRuntime& runtime,
                       int max_ctx,
                       std::string* err_out) {
    max_ctx_ = max_ctx;
    impl_->runtime = &runtime;

    // Parse hyperparameters from GGUF KV metadata (exact keys from GEMMA3_SPEC.md)
    cfg_.n_layers = static_cast<int>(gguf.get_u32("gemma3.block_count", 34));
    cfg_.hidden_size = static_cast<int>(gguf.get_u32("gemma3.embedding_length", 2560));
    cfg_.intermediate_size = static_cast<int>(gguf.get_u32("gemma3.feed_forward_length", 10240));
    cfg_.n_heads = static_cast<int>(gguf.get_u32("gemma3.attention.head_count", 8));
    cfg_.n_kv_heads = static_cast<int>(gguf.get_u32("gemma3.attention.head_count_kv", 4));
    cfg_.head_dim = static_cast<int>(gguf.get_u32("gemma3.attention.key_length", 256));
    cfg_.sliding_window = static_cast<int>(gguf.get_u32("gemma3.attention.sliding_window", 1024));
    cfg_.sliding_window_pattern = 6;
    cfg_.rms_norm_eps = gguf.get_f32("gemma3.attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg_.head_dim));
    cfg_.rope_freq_base_global = gguf.get_f32("gemma3.rope.freq_base", 1000000.0f);
    cfg_.rope_freq_base_local = gguf.get_f32("gemma3.rope.freq_base_swa", 10000.0f);
    float rope_scale_factor = gguf.get_f32("gemma3.rope.scaling.factor", 8.0f);
    cfg_.rope_freq_scale_global = (rope_scale_factor > 0.0f) ? (1.0f / rope_scale_factor) : 1.0f;
    cfg_.final_logit_softcapping = gguf.get_f32("gemma3.final_logit_softcapping", 0.0f);
    cfg_.norm_add_one = false;

    @autoreleasepool {
        auto* rt = runtime.impl();

        // Precompile all pipeline state objects
        auto load_pso = [&](const char* name, __strong id<MTLComputePipelineState>& out) -> bool {
            out = rt->get_pso(name, err_out);
            return out != nil;
        };
        if (!load_pso("embed_q6_k", impl_->pso_embed_q6_k) ||
            !load_pso("embed_q8_0", impl_->pso_embed_q8_0) ||
            !load_pso("rmsnorm_f32", impl_->pso_rmsnorm) ||
            !load_pso("add_f32", impl_->pso_add) ||
            !load_pso("rope_neox_f32", impl_->pso_rope_neox) ||
            !load_pso("kv_cache_store_f16", impl_->pso_kv_store) ||
            !load_pso("attention_gqa_f32", impl_->pso_attn_gqa) ||
            !load_pso("geglu_f32", impl_->pso_geglu) ||
            !load_pso("matvec_q4_k", impl_->pso_matvec_q4_k) ||
            !load_pso("matvec_q6_k", impl_->pso_matvec_q6_k) ||
            !load_pso("matvec_q8_0", impl_->pso_matvec_q8_0) ||
            !load_pso("matmul_q4_k_m8", impl_->pso_matmul_q4_k_m8) ||
            !load_pso("matmul_q6_k_m8", impl_->pso_matmul_q6_k_m8) ||
            !load_pso("matmul_q8_0_m8", impl_->pso_matmul_q8_0_m8)) {
            return false;
        }

        // Wrap entire mmap'd GGUF file in a single zero-copy Metal buffer
        impl_->mmap_weights_buf = rt->wrap_nocopy_buffer(gguf.mutable_data(), gguf.mapped_size());
        if (impl_->mmap_weights_buf) {
            std::fprintf(stderr, "[Model] Zero-copy mmap MTLBuffer created (%.2f GiB)\n",
                         gguf.mapped_size() / (1024.0 * 1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[Model] NoCopy buffer unavailable, falling back to shared tensor copies\n");
        }

        // Bind global tensors
        if (!impl_->bind_tensor(gguf, "token_embd.weight", impl_->token_embd, true, err_out)) return false;
        if (!impl_->bind_tensor(gguf, "output_norm.weight", impl_->output_norm, true, err_out)) return false;
        if (!impl_->bind_tensor(gguf, "output.weight", impl_->output_weight, false, err_out)) return false;
        if (!impl_->output_weight.buf) {
            impl_->output_weight = impl_->token_embd; // tied LM head
        }

        // Authoritative vocab_size from token_embd.weight ne[1] (262144 for Gemma 3 GGUF)
        cfg_.vocab_size = static_cast<int>(impl_->token_embd.ne1);

        // Bind per-layer tensors
        impl_->layers.resize(cfg_.n_layers);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            auto& lw = impl_->layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            if (!impl_->bind_tensor(gguf, p + "attn_norm.weight", lw.attn_norm, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "attn_q.weight", lw.attn_q, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "attn_k.weight", lw.attn_k, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "attn_v.weight", lw.attn_v, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "attn_q_norm.weight", lw.attn_q_norm, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "attn_k_norm.weight", lw.attn_k_norm, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "attn_output.weight", lw.attn_output, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "post_attention_norm.weight", lw.post_attn_norm, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "ffn_norm.weight", lw.ffn_norm, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "ffn_gate.weight", lw.ffn_gate, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "ffn_up.weight", lw.ffn_up, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "ffn_down.weight", lw.ffn_down, true, err_out) ||
                !impl_->bind_tensor(gguf, p + "post_ffw_norm.weight", lw.post_ffw_norm, true, err_out)) {
                return false;
            }
        }

        // Allocate scratch buffers
        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t FF = static_cast<size_t>(cfg_.intermediate_size);
        const size_t QDIM = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
        const size_t KVDIM = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

        impl_->tokens_buf   = rt->create_shared_buffer(kPrefillChunk * sizeof(int32_t));
        impl_->x_buf        = rt->create_shared_buffer(kPrefillChunk * H * sizeof(float));
        impl_->norm_buf     = rt->create_shared_buffer(kPrefillChunk * H * sizeof(float));
        impl_->q_buf        = rt->create_shared_buffer(kPrefillChunk * QDIM * sizeof(float));
        impl_->k_buf        = rt->create_shared_buffer(kPrefillChunk * KVDIM * sizeof(float));
        impl_->v_buf        = rt->create_shared_buffer(kPrefillChunk * KVDIM * sizeof(float));
        impl_->attn_out_buf = rt->create_shared_buffer(kPrefillChunk * QDIM * sizeof(float));
        impl_->proj_buf     = rt->create_shared_buffer(kPrefillChunk * H * sizeof(float));
        impl_->gate_buf     = rt->create_shared_buffer(kPrefillChunk * FF * sizeof(float));
        impl_->up_buf       = rt->create_shared_buffer(kPrefillChunk * FF * sizeof(float));
        impl_->logits_buf   = rt->create_shared_buffer(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));

        // Allocate FP16 KV caches
        const size_t kv_bytes_per_layer = static_cast<size_t>(max_ctx_) * KVDIM * sizeof(uint16_t);
        impl_->k_cache.resize(cfg_.n_layers);
        impl_->v_cache.resize(cfg_.n_layers);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            impl_->k_cache[il] = rt->create_shared_buffer(kv_bytes_per_layer);
            impl_->v_cache[il] = rt->create_shared_buffer(kv_bytes_per_layer);
        }
        std::fprintf(stderr, "[Model] Allocated FP16 KV cache: %.2f MiB (%d layers x ctx=%d)\n",
                     (2.0 * cfg_.n_layers * kv_bytes_per_layer) / (1024.0 * 1024.0),
                     cfg_.n_layers, max_ctx_);
    }

    return true;
}

void Gemma3Model::reset_kv_cache() {
    impl_->cached_tokens.clear();
}

const float* Gemma3Model::prefill(const std::vector<int32_t>& tokens,
                                  bool cache_prompt,
                                  int* reused_prefix_out) {
    if (tokens.empty() || static_cast<int>(tokens.size()) > max_ctx_) {
        return nullptr;
    }

    size_t common = 0;
    if (cache_prompt && !impl_->cached_tokens.empty()) {
        size_t lim = std::min(tokens.size(), impl_->cached_tokens.size());
        while (common < lim && tokens[common] == impl_->cached_tokens[common]) {
            ++common;
        }
        // Always evaluate at least the last token so logits are freshly computed
        if (common == tokens.size()) {
            common = tokens.size() - 1;
        }
    }

    if (reused_prefix_out) {
        *reused_prefix_out = static_cast<int>(common);
    }

    size_t pos = common;
    const size_t total = tokens.size();
    while (pos < total) {
        size_t chunk_len = std::min(static_cast<size_t>(kPrefillChunk), total - pos);
        bool is_last_chunk = (pos + chunk_len == total);
        if (!impl_->run_chunk(cfg_, tokens.data() + pos,
                              static_cast<uint32_t>(chunk_len),
                              static_cast<uint32_t>(pos),
                              is_last_chunk)) {
            impl_->cached_tokens.clear();
            return nullptr;
        }
        pos += chunk_len;
    }

    impl_->cached_tokens = tokens;
    return static_cast<const float*>(impl_->logits_buf.contents);
}

const float* Gemma3Model::decode_step(int32_t token_id, int pos) {
    if (pos < 0 || pos >= max_ctx_) return nullptr;

    if (!impl_->run_chunk(cfg_, &token_id, 1, static_cast<uint32_t>(pos), true)) {
        impl_->cached_tokens.clear();
        return nullptr;
    }

    if (static_cast<size_t>(pos) == impl_->cached_tokens.size()) {
        impl_->cached_tokens.push_back(token_id);
    } else if (static_cast<size_t>(pos) < impl_->cached_tokens.size()) {
        impl_->cached_tokens.resize(static_cast<size_t>(pos));
        impl_->cached_tokens.push_back(token_id);
    }

    return static_cast<const float*>(impl_->logits_buf.contents);
}

} // namespace gemma
