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

constexpr int kPrefillChunk = 2048;
constexpr uint32_t kMaxAttnSplits = 64;

struct EmbedParams {
    uint32_t n_tok;
    uint32_t K;
    float scale;
};

struct RMSNormParams {
    uint32_t D;
    float eps;
};

struct QKNormRopeKVParams {
    uint32_t start_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    float eps;
};

struct AttnSplitParams {
    uint32_t q_pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t n_splits;
    float scale;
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

struct QKVParams {
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t K;
};

struct QKVPrefillParams {
    uint32_t M;
    uint32_t Nq;
    uint32_t Nk;
    uint32_t Nv;
    uint32_t K;
};

struct ArgmaxPair {
    float val;
    int32_t idx;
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
    id<MTLComputePipelineState> pso_rmsnorm_f16 = nil;
    id<MTLComputePipelineState> pso_post_norm_add = nil;
    id<MTLComputePipelineState> pso_post_norm_add_pre_norm = nil;
    id<MTLComputePipelineState> pso_post_norm_add_pre_norm_f16 = nil;
    id<MTLComputePipelineState> pso_qk_norm_rope_kv = nil;
    id<MTLComputePipelineState> pso_attn_decode_splitk = nil;
    id<MTLComputePipelineState> pso_attn_decode_combine = nil;
    id<MTLComputePipelineState> pso_attn_prefill_gqa2 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_gqa2_f16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_mma_f16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_mma_f32 = nil;
    id<MTLComputePipelineState> pso_geglu = nil;
    id<MTLComputePipelineState> pso_geglu_f16 = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0 = nil;
    id<MTLComputePipelineState> pso_matvec_qkv_q4_k = nil;
    id<MTLComputePipelineState> pso_matvec_qkv_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_matvec_qkv_q8_0 = nil;
    id<MTLComputePipelineState> pso_matvec_gate_up_q4_k = nil;
    id<MTLComputePipelineState> pso_matvec_gate_up_q6_k = nil;
    id<MTLComputePipelineState> pso_matvec_gate_up_q8_0 = nil;
    id<MTLComputePipelineState> pso_matmul_q4_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q6_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q8_0_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q4_k_mma = nil;
    id<MTLComputePipelineState> pso_matmul_q6_k_mma = nil;
    id<MTLComputePipelineState> pso_matmul_q8_0_mma = nil;
    id<MTLComputePipelineState> pso_matmul_qkv_q4_k_mma = nil;
    id<MTLComputePipelineState> pso_matmul_qkv_q4k_q6k_mma = nil;
    id<MTLComputePipelineState> pso_matmul_qkv_q8_0_mma = nil;
    id<MTLComputePipelineState> pso_matmul_gate_up_geglu_q4_k_mma = nil;
    id<MTLComputePipelineState> pso_matmul_gate_up_geglu_q8_0_mma = nil;
    id<MTLComputePipelineState> pso_argmax_stage1 = nil;

    // Precomputed RoPE inv_freq * freq_scale buffers (128 floats each)
    id<MTLBuffer> rope_inv_freq_local_buf = nil;
    id<MTLBuffer> rope_inv_freq_global_buf = nil;

    // Scratch buffers (sized for kPrefillChunk tokens)
    id<MTLBuffer> tokens_buf = nil;
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> norm_half_buf = nil;
    id<MTLBuffer> q_buf = nil;
    id<MTLBuffer> k_buf = nil;
    id<MTLBuffer> v_buf = nil;
    id<MTLBuffer> attn_out_buf = nil;
    id<MTLBuffer> attn_out_half_buf = nil;
    id<MTLBuffer> attn_partial_o_buf = nil;
    id<MTLBuffer> attn_partial_ml_buf = nil;
    id<MTLBuffer> proj_buf = nil;
    id<MTLBuffer> gate_buf = nil;
    id<MTLBuffer> gate_half_buf = nil;
    id<MTLBuffer> up_buf = nil;
    id<MTLBuffer> logits_buf = nil;
    id<MTLBuffer> argmax_partial_buf = nil;
    bool has_argmax = false;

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

    id<MTLComputePipelineState> gate_up_geglu_pso(GGMLType t) const {
        switch (t) {
            case GGMLType::Q4_K: return pso_matvec_gate_up_q4_k;
            case GGMLType::Q6_K: return pso_matvec_gate_up_q6_k;
            case GGMLType::Q8_0: return pso_matvec_gate_up_q8_0;
            default: return nil;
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

    id<MTLComputePipelineState> matmul_mma_pso(GGMLType t) const {
        switch (t) {
            case GGMLType::Q4_K: return pso_matmul_q4_k_mma;
            case GGMLType::Q6_K: return pso_matmul_q6_k_mma;
            case GGMLType::Q8_0: return pso_matmul_q8_0_mma;
            default: return nil;
        }
    }

    void encode_matmul_mma(id<MTLComputeCommandEncoder> enc,
                           const WeightRef& w,
                           id<MTLBuffer> x_half_b, size_t x_off,
                           id<MTLBuffer> y_b, size_t y_off,
                           uint32_t M) {
        const uint32_t N = static_cast<uint32_t>(w.ne1);
        const uint32_t K = static_cast<uint32_t>(w.ne0);
        MatmulParams mp{M, N, K};
        id<MTLComputePipelineState> pso = matmul_mma_pso(w.type);
        [enc setComputePipelineState:pso];
        [enc setBuffer:w.buf offset:w.offset atIndex:0];
        [enc setBuffer:x_half_b offset:x_off atIndex:1];
        [enc setBuffer:y_b offset:y_off atIndex:2];
        [enc setBytes:&mp length:sizeof(mp) atIndex:3];
        // L2-friendly grid: x = M tiles, y = N tiles (consecutive cores share W tiles!)
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    bool encode_fused_qkv_prefill_mma(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t M) {
        id<MTLComputePipelineState> pso = nil;
        if (lw.attn_q.type == GGMLType::Q4_K &&
            lw.attn_k.type == GGMLType::Q4_K &&
            lw.attn_v.type == GGMLType::Q4_K) {
            pso = pso_matmul_qkv_q4_k_mma;
        } else if (lw.attn_q.type == GGMLType::Q4_K &&
                   lw.attn_k.type == GGMLType::Q4_K &&
                   lw.attn_v.type == GGMLType::Q6_K) {
            pso = pso_matmul_qkv_q4k_q6k_mma;
        } else if (lw.attn_q.type == GGMLType::Q8_0 &&
                   lw.attn_k.type == GGMLType::Q8_0 &&
                   lw.attn_v.type == GGMLType::Q8_0) {
            pso = pso_matmul_qkv_q8_0_mma;
        } else {
            return false;
        }
        const uint32_t Nq = static_cast<uint32_t>(lw.attn_q.ne1);
        const uint32_t Nk = static_cast<uint32_t>(lw.attn_k.ne1);
        const uint32_t Nv = static_cast<uint32_t>(lw.attn_v.ne1);
        const uint32_t K  = static_cast<uint32_t>(lw.attn_q.ne0);
        if ((Nq % 64) != 0 || (Nk % 64) != 0 || (Nv % 64) != 0) return false;

        QKVPrefillParams qp{M, Nq, Nk, Nv, K};
        [enc setComputePipelineState:pso];
        [enc setBuffer:lw.attn_q.buf offset:lw.attn_q.offset atIndex:0];
        [enc setBuffer:lw.attn_k.buf offset:lw.attn_k.offset atIndex:1];
        [enc setBuffer:lw.attn_v.buf offset:lw.attn_v.offset atIndex:2];
        [enc setBuffer:norm_half_buf offset:0 atIndex:3];
        [enc setBuffer:q_buf offset:0 atIndex:4];
        [enc setBuffer:k_buf offset:0 atIndex:5];
        [enc setBuffer:v_buf offset:0 atIndex:6];
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (Nq + Nk + Nv + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        return true;
    }

    bool encode_fused_gate_up_geglu_prefill_mma(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw, uint32_t M) {
        if (lw.ffn_gate.type != lw.ffn_up.type) return false;
        id<MTLComputePipelineState> pso = nil;
        if (lw.ffn_gate.type == GGMLType::Q4_K) {
            pso = pso_matmul_gate_up_geglu_q4_k_mma;
        } else if (lw.ffn_gate.type == GGMLType::Q8_0) {
            pso = pso_matmul_gate_up_geglu_q8_0_mma;
        } else {
            return false;
        }
        const uint32_t N = static_cast<uint32_t>(lw.ffn_gate.ne1);
        const uint32_t K = static_cast<uint32_t>(lw.ffn_gate.ne0);
        if ((N % 64) != 0) return false;

        MatmulParams mp{M, N, K};
        [enc setComputePipelineState:pso];
        [enc setBuffer:lw.ffn_gate.buf offset:lw.ffn_gate.offset atIndex:0];
        [enc setBuffer:lw.ffn_up.buf offset:lw.ffn_up.offset atIndex:1];
        [enc setBuffer:norm_half_buf offset:0 atIndex:2];
        [enc setBuffer:gate_half_buf offset:0 atIndex:3];
        [enc setBytes:&mp length:sizeof(mp) atIndex:4];
        // 8 simdgroups (256 threads/TG): 4 SGs gate + 4 SGs up sharing sX!
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (N + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }

    void encode_matmul(id<MTLComputeCommandEncoder> enc,
                       const WeightRef& w,
                       id<MTLBuffer> x_b, size_t x_off,
                       id<MTLBuffer> y_b, size_t y_off,
                       uint32_t M) {
        const uint32_t N = static_cast<uint32_t>(w.ne1);
        const uint32_t K = static_cast<uint32_t>(w.ne0);
        MatmulParams mp{M, N, K};
        if (M == 1) {
            // NSG=1, NR=4 -> 4 rows/TG, 32 threads/TG, zero barriers!
            id<MTLComputePipelineState> pso = matmul_pso(w.type, 1);
            [enc setComputePipelineState:pso];
            [enc setBuffer:w.buf offset:w.offset atIndex:0];
            [enc setBuffer:x_b offset:x_off atIndex:1];
            [enc setBuffer:y_b offset:y_off atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            id<MTLComputePipelineState> pso = matmul_pso(w.type, M);
            [enc setComputePipelineState:pso];
            [enc setBuffer:w.buf offset:w.offset atIndex:0];
            [enc setBuffer:x_b offset:x_off atIndex:1];
            [enc setBuffer:y_b offset:y_off atIndex:2];
            [enc setBytes:&mp length:sizeof(mp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3) / 4, (M + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    bool encode_fused_qkv_decode(id<MTLComputeCommandEncoder> enc, const LayerWeights& lw) {
        id<MTLComputePipelineState> pso = nil;
        if (lw.attn_q.type == GGMLType::Q4_K &&
            lw.attn_k.type == GGMLType::Q4_K &&
            lw.attn_v.type == GGMLType::Q4_K) {
            pso = pso_matvec_qkv_q4_k;
        } else if (lw.attn_q.type == GGMLType::Q4_K &&
                   lw.attn_k.type == GGMLType::Q4_K &&
                   lw.attn_v.type == GGMLType::Q6_K) {
            pso = pso_matvec_qkv_q4k_q6k;
        } else if (lw.attn_q.type == GGMLType::Q8_0 &&
                   lw.attn_k.type == GGMLType::Q8_0 &&
                   lw.attn_v.type == GGMLType::Q8_0) {
            pso = pso_matvec_qkv_q8_0;
        } else {
            return false;
        }

        const uint32_t Nq = static_cast<uint32_t>(lw.attn_q.ne1);
        const uint32_t Nk = static_cast<uint32_t>(lw.attn_k.ne1);
        const uint32_t Nv = static_cast<uint32_t>(lw.attn_v.ne1);
        const uint32_t K  = static_cast<uint32_t>(lw.attn_q.ne0);
        if ((Nq % 8) != 0 || (Nk % 8) != 0 || (Nv % 8) != 0) return false;

        QKVParams qp{Nq, Nk, Nv, K};
        [enc setComputePipelineState:pso];
        [enc setBuffer:lw.attn_q.buf offset:lw.attn_q.offset atIndex:0];
        [enc setBuffer:lw.attn_k.buf offset:lw.attn_k.offset atIndex:1];
        [enc setBuffer:lw.attn_v.buf offset:lw.attn_v.offset atIndex:2];
        [enc setBuffer:norm_buf offset:0 atIndex:3];
        [enc setBuffer:q_buf offset:0 atIndex:4];
        [enc setBuffer:k_buf offset:0 atIndex:5];
        [enc setBuffer:v_buf offset:0 atIndex:6];
        [enc setBytes:&qp length:sizeof(qp) atIndex:7];
        // NSG = 1, NR = 4 -> 4 rows/TG, 32 threads/TG
        [enc dispatchThreadgroups:MTLSizeMake((Nq + Nk + Nv + 3) / 4, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        return true;
    }

    // Run a single forward chunk [start_pos .. start_pos + n_tok - 1].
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

            // 1b. Layer 0 Pre-Attention RMSNorm (subsequent layers fused with previous post-FFN norm+add!)
            begin_stage();
            {
                RMSNormParams np{H, cfg.rms_norm_eps};
                if (n_tok == 1) {
                    [enc setComputePipelineState:pso_rmsnorm];
                    [enc setBuffer:x_buf offset:0 atIndex:0];
                    [enc setBuffer:layers[0].attn_norm.buf offset:layers[0].attn_norm.offset atIndex:1];
                    [enc setBuffer:norm_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:pso_rmsnorm_f16];
                    [enc setBuffer:x_buf offset:0 atIndex:0];
                    [enc setBuffer:layers[0].attn_norm.buf offset:layers[0].attn_norm.offset atIndex:1];
                    [enc setBuffer:norm_half_buf offset:0 atIndex:2];
                    [enc setBytes:&np length:sizeof(np) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(n_tok, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }
            end_stage("02_attn_norm_0");

            // 2. Transformer Layers
            for (int il = 0; il < cfg.n_layers; ++il) {
                const auto& lw = layers[il];
                const bool is_global = cfg.is_global_layer(il);

                // 2a. Q, K, V Projections
                if (n_tok == 1) {
                    begin_stage();
                    if (!encode_fused_qkv_decode(enc, lw)) {
                        encode_matmul(enc, lw.attn_q, norm_buf, 0, q_buf, 0, 1);
                        encode_matmul(enc, lw.attn_k, norm_buf, 0, k_buf, 0, 1);
                        encode_matmul(enc, lw.attn_v, norm_buf, 0, v_buf, 0, 1);
                    }
                    end_stage("03_qkv_proj");
                } else {
                    begin_stage();
                    if (!encode_fused_qkv_prefill_mma(enc, lw, n_tok)) {
                        encode_matmul_mma(enc, lw.attn_q, norm_half_buf, 0, q_buf, 0, n_tok);
                        encode_matmul_mma(enc, lw.attn_k, norm_half_buf, 0, k_buf, 0, n_tok);
                        encode_matmul_mma(enc, lw.attn_v, norm_half_buf, 0, v_buf, 0, n_tok);
                    }
                    end_stage("03_qkv_proj");
                }

                // 2b. Fused QK-Norm + NeoX RoPE (precomputed inv_freq!) + FP16 KV Cache Store
                begin_stage();
                {
                    id<MTLBuffer> inv_freq_buf = is_global ? rope_inv_freq_global_buf : rope_inv_freq_local_buf;
                    QKNormRopeKVParams qkp{start_pos, NH, NKV, HD, cfg.rms_norm_eps};
                    [enc setComputePipelineState:pso_qk_norm_rope_kv];
                    [enc setBuffer:q_buf offset:0 atIndex:0];
                    [enc setBuffer:k_buf offset:0 atIndex:1];
                    [enc setBuffer:v_buf offset:0 atIndex:2];
                    [enc setBuffer:lw.attn_q_norm.buf offset:lw.attn_q_norm.offset atIndex:3];
                    [enc setBuffer:lw.attn_k_norm.buf offset:lw.attn_k_norm.offset atIndex:4];
                    [enc setBuffer:k_cache[il] offset:0 atIndex:5];
                    [enc setBuffer:v_cache[il] offset:0 atIndex:6];
                    [enc setBuffer:inv_freq_buf offset:0 atIndex:7];
                    [enc setBytes:&qkp length:sizeof(qkp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(NH + NKV, n_tok, 1)
                        threadsPerThreadgroup:MTLSizeMake(HD / 2, 1, 1)];
                }
                end_stage("06_qk_norm_rope_kv");

                // Optimization on final layer when computing logits only for the last token
                const bool last_layer_trim = compute_logits && (il == cfg.n_layers - 1) && (n_tok > 1);
                const uint32_t eff_tok = last_layer_trim ? 1u : n_tok;
                const size_t x_off    = last_layer_trim ? (size_t(n_tok - 1) * H * sizeof(float)) : 0;

                // 2c. Scaled Dot-Product GQA Attention
                begin_stage();
                {
                    uint32_t swa = is_global ? 0u : static_cast<uint32_t>(cfg.sliding_window);
                    if (n_tok == 1 || last_layer_trim) {
                        const uint32_t q_pos = start_pos + (n_tok - 1u);
                        const size_t q_off   = last_layer_trim ? (size_t(n_tok - 1) * NH * HD * sizeof(float)) : 0;
                        const uint32_t k_start = (swa > 0 && q_pos >= swa) ? (q_pos - swa + 1) : 0;
                        const uint32_t k_len = q_pos - k_start + 1;
                        uint32_t n_splits = 1;
                        if (k_len > 64) {
                            const uint32_t max_sp = (k_len >= 2048) ? kMaxAttnSplits : 32u;
                            n_splits = std::min<uint32_t>(max_sp, (k_len + 15u) / 16u);
                        }

                        AttnSplitParams sp{q_pos, NH, NKV, HD, swa, n_splits, cfg.attn_scale};
                        [enc setComputePipelineState:pso_attn_decode_splitk];
                        [enc setBuffer:q_buf offset:q_off atIndex:0];
                        [enc setBuffer:k_cache[il] offset:0 atIndex:1];
                        [enc setBuffer:v_cache[il] offset:0 atIndex:2];
                        [enc setBuffer:attn_out_buf offset:0 atIndex:3];
                        [enc setBuffer:attn_partial_o_buf offset:0 atIndex:4];
                        [enc setBuffer:attn_partial_ml_buf offset:0 atIndex:5];
                        [enc setBytes:&sp length:sizeof(sp) atIndex:6];
                        // High-occupancy 4-simdgroup Split-K!
                        [enc dispatchThreadgroups:MTLSizeMake(NKV, n_splits, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (n_splits > 1) {
                            [enc setComputePipelineState:pso_attn_decode_combine];
                            [enc setBuffer:attn_partial_o_buf offset:0 atIndex:0];
                            [enc setBuffer:attn_partial_ml_buf offset:0 atIndex:1];
                            [enc setBuffer:attn_out_buf offset:0 atIndex:2];
                            [enc setBytes:&sp length:sizeof(sp) atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(NH, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        }
                    } else {
                        AttnParams ap{start_pos, n_tok, NH, NKV, HD, swa, cfg.attn_scale};
                        [enc setComputePipelineState:pso_attn_prefill_mma_f16];
                        [enc setBuffer:q_buf offset:0 atIndex:0];
                        [enc setBuffer:k_cache[il] offset:0 atIndex:1];
                        [enc setBuffer:v_cache[il] offset:0 atIndex:2];
                        [enc setBuffer:attn_out_half_buf offset:0 atIndex:3];
                        [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(NKV, (n_tok + 7) / 8, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                end_stage("09_attention");

                // 2d. Attention Output Projection
                begin_stage();
                if (eff_tok == 1) {
                    encode_matmul(enc, lw.attn_output, attn_out_buf, 0, proj_buf, 0, 1);
                } else {
                    encode_matmul_mma(enc, lw.attn_output, attn_out_half_buf, 0, proj_buf, 0, eff_tok);
                }
                end_stage("10_o_proj");

                // 2e. Fused Post-Attention Norm + Residual Add + Pre-FFN RMSNorm
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    if (eff_tok == 1) {
                        [enc setComputePipelineState:pso_post_norm_add_pre_norm];
                        [enc setBuffer:proj_buf offset:0 atIndex:0];
                        [enc setBuffer:lw.post_attn_norm.buf offset:lw.post_attn_norm.offset atIndex:1];
                        [enc setBuffer:x_buf offset:x_off atIndex:2];
                        [enc setBuffer:lw.ffn_norm.buf offset:lw.ffn_norm.offset atIndex:3];
                        [enc setBuffer:norm_buf offset:0 atIndex:4];
                        [enc setBytes:&np length:sizeof(np) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_post_norm_add_pre_norm_f16];
                        [enc setBuffer:proj_buf offset:0 atIndex:0];
                        [enc setBuffer:lw.post_attn_norm.buf offset:lw.post_attn_norm.offset atIndex:1];
                        [enc setBuffer:x_buf offset:x_off atIndex:2];
                        [enc setBuffer:lw.ffn_norm.buf offset:lw.ffn_norm.offset atIndex:3];
                        [enc setBuffer:norm_half_buf offset:0 atIndex:4];
                        [enc setBytes:&np length:sizeof(np) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(eff_tok, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                end_stage("11_post_attn_ffn_norm");

                // 2f. FFN Gate + Up + GeGLU (single fused dispatch for decode!)
                if (eff_tok == 1 && lw.ffn_gate.type == lw.ffn_up.type) {
                    begin_stage();
                    id<MTLComputePipelineState> pso = gate_up_geglu_pso(lw.ffn_gate.type);
                    MatmulParams mp{1, FF, H};
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:lw.ffn_gate.buf offset:lw.ffn_gate.offset atIndex:0];
                    [enc setBuffer:lw.ffn_up.buf offset:lw.ffn_up.offset atIndex:1];
                    [enc setBuffer:norm_buf offset:0 atIndex:2];
                    [enc setBuffer:gate_buf offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    // NSG = 1, NR = 2 pairs (= 4 rows/sg) -> 2 output rows/TG, 32 threads/TG -> 5120 TGs!
                    [enc dispatchThreadgroups:MTLSizeMake((FF + 1) / 2, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    end_stage("13_ffn_gate_up_geglu");
                } else if (eff_tok == 1) {
                    begin_stage();
                    encode_matmul(enc, lw.ffn_gate, norm_buf, 0, gate_buf, 0, 1);
                    end_stage("13_ffn_gate");

                    begin_stage();
                    encode_matmul(enc, lw.ffn_up, norm_buf, 0, up_buf, 0, 1);
                    end_stage("14_ffn_up");

                    begin_stage();
                    {
                        uint32_t total_ff = FF;
                        [enc setComputePipelineState:pso_geglu];
                        [enc setBuffer:gate_buf offset:0 atIndex:0];
                        [enc setBuffer:up_buf offset:0 atIndex:1];
                        [enc setBuffer:gate_buf offset:0 atIndex:2];
                        [enc setBytes:&total_ff length:sizeof(total_ff) atIndex:3];
                        [enc dispatchThreads:MTLSizeMake(total_ff, 1, 1)
                       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    end_stage("15_geglu");
                } else {
                    begin_stage();
                    if (encode_fused_gate_up_geglu_prefill_mma(enc, lw, eff_tok)) {
                        end_stage("13_ffn_gate_up_geglu");
                    } else {
                        encode_matmul_mma(enc, lw.ffn_gate, norm_half_buf, 0, gate_buf, 0, eff_tok);
                        end_stage("13_ffn_gate");

                        begin_stage();
                        encode_matmul_mma(enc, lw.ffn_up, norm_half_buf, 0, up_buf, 0, eff_tok);
                        end_stage("14_ffn_up");

                        begin_stage();
                        {
                            uint32_t total_ff4 = (eff_tok * FF) / 4u;
                            [enc setComputePipelineState:pso_geglu_f16];
                            [enc setBuffer:gate_buf offset:0 atIndex:0];
                            [enc setBuffer:up_buf offset:0 atIndex:1];
                            [enc setBuffer:gate_half_buf offset:0 atIndex:2];
                            [enc setBytes:&total_ff4 length:sizeof(total_ff4) atIndex:3];
                            [enc dispatchThreads:MTLSizeMake(total_ff4, 1, 1)
                           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        end_stage("15_geglu");
                    }
                }

                // 2g. FFN Down Projection
                begin_stage();
                if (eff_tok == 1) {
                    encode_matmul(enc, lw.ffn_down, gate_buf, 0, proj_buf, 0, 1);
                } else {
                    encode_matmul_mma(enc, lw.ffn_down, gate_half_buf, 0, proj_buf, 0, eff_tok);
                }
                end_stage("16_ffn_down");

                // 2h. Fused Post-FFN Norm + Residual Add + Next Pre-Attn Norm (or Output Norm on last layer!)
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    if (il + 1 < cfg.n_layers) {
                        const auto& next_w = layers[il + 1].attn_norm;
                        if (eff_tok == 1) {
                            [enc setComputePipelineState:pso_post_norm_add_pre_norm];
                            [enc setBuffer:proj_buf offset:0 atIndex:0];
                            [enc setBuffer:lw.post_ffw_norm.buf offset:lw.post_ffw_norm.offset atIndex:1];
                            [enc setBuffer:x_buf offset:x_off atIndex:2];
                            [enc setBuffer:next_w.buf offset:next_w.offset atIndex:3];
                            [enc setBuffer:norm_buf offset:0 atIndex:4];
                            [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_post_norm_add_pre_norm_f16];
                            [enc setBuffer:proj_buf offset:0 atIndex:0];
                            [enc setBuffer:lw.post_ffw_norm.buf offset:lw.post_ffw_norm.offset atIndex:1];
                            [enc setBuffer:x_buf offset:x_off atIndex:2];
                            [enc setBuffer:next_w.buf offset:next_w.offset atIndex:3];
                            [enc setBuffer:norm_half_buf offset:0 atIndex:4];
                            [enc setBytes:&np length:sizeof(np) atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(eff_tok, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else if (compute_logits) {
                        [enc setComputePipelineState:pso_post_norm_add_pre_norm];
                        [enc setBuffer:proj_buf offset:0 atIndex:0];
                        [enc setBuffer:lw.post_ffw_norm.buf offset:lw.post_ffw_norm.offset atIndex:1];
                        [enc setBuffer:x_buf offset:x_off atIndex:2];
                        [enc setBuffer:output_norm.buf offset:output_norm.offset atIndex:3];
                        [enc setBuffer:norm_buf offset:0 atIndex:4];
                        [enc setBytes:&np length:sizeof(np) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_post_norm_add];
                        [enc setBuffer:proj_buf offset:0 atIndex:0];
                        [enc setBuffer:lw.post_ffw_norm.buf offset:lw.post_ffw_norm.offset atIndex:1];
                        [enc setBuffer:x_buf offset:x_off atIndex:2];
                        [enc setBytes:&np length:sizeof(np) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(eff_tok, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                end_stage("17_post_ffn_next_norm");
            }

            // 3. Tied LM Head + GPU Argmax stage 1
            if (compute_logits) {
                begin_stage();
                encode_matmul(enc, output_weight, norm_buf, 0, logits_buf, 0, 1);
                end_stage("19_lm_head");

                begin_stage();
                {
                    uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
                    [enc setComputePipelineState:pso_argmax_stage1];
                    [enc setBuffer:logits_buf offset:0 atIndex:0];
                    [enc setBuffer:argmax_partial_buf offset:0 atIndex:1];
                    [enc setBytes:&V length:sizeof(V) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                end_stage("20_argmax");
                has_argmax = true;
            } else {
                has_argmax = false;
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

        auto load_pso = [&](const char* name, __strong id<MTLComputePipelineState>& out) -> bool {
            out = rt->get_pso(name, err_out);
            return out != nil;
        };
        if (!load_pso("embed_q6_k", impl_->pso_embed_q6_k) ||
            !load_pso("embed_q8_0", impl_->pso_embed_q8_0) ||
            !load_pso("rmsnorm_f32", impl_->pso_rmsnorm) ||
            !load_pso("rmsnorm_f32_to_f16", impl_->pso_rmsnorm_f16) ||
            !load_pso("post_norm_add_f32", impl_->pso_post_norm_add) ||
            !load_pso("post_norm_add_pre_norm_f32", impl_->pso_post_norm_add_pre_norm) ||
            !load_pso("post_norm_add_pre_norm_f32_to_f16", impl_->pso_post_norm_add_pre_norm_f16) ||
            !load_pso("qk_norm_rope_kv_store_f32", impl_->pso_qk_norm_rope_kv) ||
            !load_pso("attention_decode_splitk_f32", impl_->pso_attn_decode_splitk) ||
            !load_pso("attention_decode_combine_f32", impl_->pso_attn_decode_combine) ||
            !load_pso("attention_prefill_gqa2_f32", impl_->pso_attn_prefill_gqa2) ||
            !load_pso("attention_prefill_gqa2_f16out", impl_->pso_attn_prefill_gqa2_f16) ||
            !load_pso("attention_prefill_mma_f16out", impl_->pso_attn_prefill_mma_f16) ||
            !load_pso("attention_prefill_mma_f32out", impl_->pso_attn_prefill_mma_f32) ||
            !load_pso("geglu_f32", impl_->pso_geglu) ||
            !load_pso("geglu_f32_to_f16", impl_->pso_geglu_f16) ||
            !load_pso("matvec_q4_k", impl_->pso_matvec_q4_k) ||
            !load_pso("matvec_q6_k", impl_->pso_matvec_q6_k) ||
            !load_pso("matvec_q8_0", impl_->pso_matvec_q8_0) ||
            !load_pso("matvec_qkv_q4_k", impl_->pso_matvec_qkv_q4_k) ||
            !load_pso("matvec_qkv_q4k_q6k", impl_->pso_matvec_qkv_q4k_q6k) ||
            !load_pso("matvec_qkv_q8_0", impl_->pso_matvec_qkv_q8_0) ||
            !load_pso("matvec_gate_up_geglu_q4_k", impl_->pso_matvec_gate_up_q4_k) ||
            !load_pso("matvec_gate_up_geglu_q6_k", impl_->pso_matvec_gate_up_q6_k) ||
            !load_pso("matvec_gate_up_geglu_q8_0", impl_->pso_matvec_gate_up_q8_0) ||
            !load_pso("matmul_q4_k_m8", impl_->pso_matmul_q4_k_m8) ||
            !load_pso("matmul_q6_k_m8", impl_->pso_matmul_q6_k_m8) ||
            !load_pso("matmul_q8_0_m8", impl_->pso_matmul_q8_0_m8) ||
            !load_pso("matmul_q4_k_mma", impl_->pso_matmul_q4_k_mma) ||
            !load_pso("matmul_q6_k_mma", impl_->pso_matmul_q6_k_mma) ||
            !load_pso("matmul_q8_0_mma", impl_->pso_matmul_q8_0_mma) ||
            !load_pso("matmul_qkv_q4_k_mma", impl_->pso_matmul_qkv_q4_k_mma) ||
            !load_pso("matmul_qkv_q4k_q6k_mma", impl_->pso_matmul_qkv_q4k_q6k_mma) ||
            !load_pso("matmul_qkv_q8_0_mma", impl_->pso_matmul_qkv_q8_0_mma) ||
            !load_pso("matmul_gate_up_geglu_q4_k_mma", impl_->pso_matmul_gate_up_geglu_q4_k_mma) ||
            !load_pso("matmul_gate_up_geglu_q8_0_mma", impl_->pso_matmul_gate_up_geglu_q8_0_mma) ||
            !load_pso("argmax_stage1_f32", impl_->pso_argmax_stage1)) {
            return false;
        }

        // Precompute RoPE inv_freq * freq_scale tables in FP64 -> FP32
        const int half_dim = cfg_.head_dim / 2;
        impl_->rope_inv_freq_local_buf  = rt->create_shared_buffer(static_cast<size_t>(half_dim) * sizeof(float));
        impl_->rope_inv_freq_global_buf = rt->create_shared_buffer(static_cast<size_t>(half_dim) * sizeof(float));
        float* f_loc = static_cast<float*>(impl_->rope_inv_freq_local_buf.contents);
        float* f_glb = static_cast<float*>(impl_->rope_inv_freq_global_buf.contents);
        for (int i = 0; i < half_dim; ++i) {
            double exp_arg = -static_cast<double>(2 * i) / static_cast<double>(cfg_.head_dim);
            f_loc[i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_freq_base_local), exp_arg));
            f_glb[i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_freq_base_global), exp_arg)
                                          * static_cast<double>(cfg_.rope_freq_scale_global));
        }

        impl_->mmap_weights_buf = rt->wrap_nocopy_buffer(gguf.mutable_data(), gguf.mapped_size());
        if (impl_->mmap_weights_buf) {
            std::fprintf(stderr, "[Model] Zero-copy mmap MTLBuffer created (%.2f GiB)\n",
                         gguf.mapped_size() / (1024.0 * 1024.0 * 1024.0));
        } else {
            std::fprintf(stderr, "[Model] NoCopy buffer unavailable, falling back to shared tensor copies\n");
        }

        if (!impl_->bind_tensor(gguf, "token_embd.weight", impl_->token_embd, true, err_out)) return false;
        if (!impl_->bind_tensor(gguf, "output_norm.weight", impl_->output_norm, true, err_out)) return false;
        if (!impl_->bind_tensor(gguf, "output.weight", impl_->output_weight, false, err_out)) return false;
        if (!impl_->output_weight.buf) {
            impl_->output_weight = impl_->token_embd;
        }

        cfg_.vocab_size = static_cast<int>(impl_->token_embd.ne1);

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

        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t FF = static_cast<size_t>(cfg_.intermediate_size);
        const size_t QDIM = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
        const size_t KVDIM = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

        impl_->tokens_buf          = rt->create_shared_buffer(kPrefillChunk * sizeof(int32_t));
        impl_->x_buf               = rt->create_shared_buffer(kPrefillChunk * H * sizeof(float));
        impl_->norm_buf            = rt->create_shared_buffer(kPrefillChunk * H * sizeof(float));
        impl_->norm_half_buf       = rt->create_shared_buffer(kPrefillChunk * H * sizeof(uint16_t));
        impl_->q_buf               = rt->create_shared_buffer(kPrefillChunk * QDIM * sizeof(float));
        impl_->k_buf               = rt->create_shared_buffer(kPrefillChunk * KVDIM * sizeof(float));
        impl_->v_buf               = rt->create_shared_buffer(kPrefillChunk * KVDIM * sizeof(float));
        impl_->attn_out_buf        = rt->create_shared_buffer(kPrefillChunk * QDIM * sizeof(float));
        impl_->attn_out_half_buf   = rt->create_shared_buffer(kPrefillChunk * QDIM * sizeof(uint16_t));
        impl_->attn_partial_o_buf  = rt->create_shared_buffer(QDIM * kMaxAttnSplits * sizeof(float));
        impl_->attn_partial_ml_buf = rt->create_shared_buffer(static_cast<size_t>(cfg_.n_heads) * kMaxAttnSplits * 2 * sizeof(float));
        impl_->proj_buf            = rt->create_shared_buffer(kPrefillChunk * H * sizeof(float));
        impl_->gate_buf            = rt->create_shared_buffer(kPrefillChunk * FF * sizeof(float));
        impl_->gate_half_buf       = rt->create_shared_buffer(kPrefillChunk * FF * sizeof(uint16_t));
        impl_->up_buf              = rt->create_shared_buffer(kPrefillChunk * FF * sizeof(float));
        impl_->logits_buf          = rt->create_shared_buffer(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        impl_->argmax_partial_buf  = rt->create_shared_buffer(256 * sizeof(ArgmaxPair));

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
    impl_->has_argmax = false;
}

bool Gemma3Model::fast_argmax(int32_t* best_id_out, float* max_val_out) const {
    if (!impl_->has_argmax || !impl_->argmax_partial_buf) return false;
    const auto* pairs = static_cast<const ArgmaxPair*>(impl_->argmax_partial_buf.contents);
    float best_v = -3.402823466e38f;
    int32_t best_i = 0;
    for (int i = 0; i < 256; ++i) {
        if (pairs[i].val > best_v || (pairs[i].val == best_v && pairs[i].idx < best_i)) {
            best_v = pairs[i].val;
            best_i = pairs[i].idx;
        }
    }
    if (best_id_out) *best_id_out = best_i;
    if (max_val_out) *max_val_out = best_v;
    return true;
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
