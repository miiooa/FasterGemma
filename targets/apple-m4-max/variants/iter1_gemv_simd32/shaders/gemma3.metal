#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Quantization Block Layouts (exact match to GGML / GEMMA3_SPEC.md)
// ============================================================================

struct block_q8_0 {
    half d;
    int8_t qs[32];
};

struct block_q4_K {
    half d;
    half dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};

struct block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};

static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 bytes");
static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 bytes");

static inline float gelu_tanh(float x) {
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    constexpr float GELU_COEF_A    = 0.044715f;
    const float inner = clamp(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

// ============================================================================
// 1. Token Embedding Lookup + Scaling by sqrt(hidden_size)
// ============================================================================

struct EmbedParams {
    uint n_tok;
    uint K;       // hidden_size = 2560
    float scale;  // sqrt(2560.0f)
};

kernel void embed_q6_k(
    device const block_q6_K* W [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint ib = tgpig.x;
    const uint m  = tgpig.y;
    const uint nb = p.K / 256;
    const uint tok_id = uint(tokens[m]);
    device const block_q6_K& b = W[tok_id * nb + ib];

    const float d = float(b.d) * p.scale;
    const uint is = tid >> 4;
    device float* dst = out + m * p.K + ib * 256;

    for (uint h = 0; h < 2; ++h) {
        device const uint8_t* ql = b.ql + 64 * h;
        device const uint8_t* qh = b.qh + 32 * h;
        device const int8_t*  sc = b.scales + 8 * h;

        const uint8_t ql0 = ql[tid];
        const uint8_t ql1 = ql[tid + 32];
        const uint8_t qhv = qh[tid];

        const int q1 = int((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
        const int q2 = int((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
        const int q3 = int((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
        const int q4 = int((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;

        dst[128 * h + tid +  0] = d * float(sc[is + 0]) * float(q1);
        dst[128 * h + tid + 32] = d * float(sc[is + 2]) * float(q2);
        dst[128 * h + tid + 64] = d * float(sc[is + 4]) * float(q3);
        dst[128 * h + tid + 96] = d * float(sc[is + 6]) * float(q4);
    }
}

kernel void embed_q8_0(
    device const block_q8_0* W [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint ib = tgpig.x;
    const uint m  = tgpig.y;
    const uint nb = p.K / 32;
    const uint tok_id = uint(tokens[m]);
    device const block_q8_0& b = W[tok_id * nb + ib];

    out[m * p.K + ib * 32 + tid] = float(b.d) * float(b.qs[tid]) * p.scale;
}

// ============================================================================
// 2. Vectorized RMSNorm & Fused Post-Norm + Residual Add + Next Pre-Norm
// ============================================================================

struct RMSNormParams {
    uint D;
    float eps;
};

// Grid: (n_rows, 1, 1), TG: (128, 1, 1) — float4 vectorized!
kernel void rmsnorm_f32(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RMSNormParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint D4 = p.D >> 2;
    device const float4* row_in = (device const float4*)(x + tgpig * p.D);
    device const float4* w4     = (device const float4*)w;
    device float4* row_out      = (device float4*)(out + tgpig * p.D);

    float sum_sq = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 v = row_in[i];
        sum_sq += dot(v, v);
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[4];
    if (simd_lane == 0) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = shared[0] + shared[1] + shared[2] + shared[3];
    const float inv_rms = rsqrt(total / float(p.D) + p.eps);

    for (uint i = tid; i < D4; i += 128) {
        row_out[i] = (row_in[i] * inv_rms) * w4[i];
    }
}

// Fused: x[m] += RMSNorm(proj[m], w_post)
kernel void post_norm_add_f32(
    device const float* proj [[buffer(0)]],
    device const float* w_post [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant RMSNormParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint D4 = p.D >> 2;
    device const float4* p_row = (device const float4*)(proj + tgpig * p.D);
    device const float4* wp4   = (device const float4*)w_post;
    device float4* x_row       = (device float4*)(x + tgpig * p.D);

    float sum_sq = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 v = p_row[i];
        sum_sq += dot(v, v);
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[4];
    if (simd_lane == 0) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = shared[0] + shared[1] + shared[2] + shared[3];
    const float inv_rms = rsqrt(total / float(p.D) + p.eps);

    for (uint i = tid; i < D4; i += 128) {
        x_row[i] = x_row[i] + (p_row[i] * inv_rms) * wp4[i];
    }
}

// Fused: x[m] += RMSNorm(proj[m], w_post); norm_out[m] = RMSNorm(x[m], w_next)
// Grid: (n_tok, 1, 1), TG: (128, 1, 1) — float4 vectorized, 5 float4s/thread for D=2560!
kernel void post_norm_add_pre_norm_f32(
    device const float* proj [[buffer(0)]],
    device const float* w_post [[buffer(1)]],
    device float* x [[buffer(2)]],
    device const float* w_next [[buffer(3)]],
    device float* norm_out [[buffer(4)]],
    constant RMSNormParams& p [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* p_row = (device const float4*)(proj + tgpig * p.D);
    device const float4* wp4   = (device const float4*)w_post;
    device float4* x_row       = (device float4*)(x + tgpig * p.D);
    device const float4* wn4   = (device const float4*)w_next;
    device float4* n_row       = (device float4*)(norm_out + tgpig * p.D);

    threadgroup float shared_p[4];
    threadgroup float shared_x[4];

    if (p.D == 2560) {
        float4 vals[5];
        float sum_sq_p = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 5; ++k) {
            float4 v = p_row[tid + k * 128];
            vals[k] = v;
            sum_sq_p += dot(v, v);
        }
        sum_sq_p = simd_sum(sum_sq_p);
        if (simd_lane == 0) shared_p[simd_id] = sum_sq_p;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_p = shared_p[0] + shared_p[1] + shared_p[2] + shared_p[3];
        const float inv_rms_p = rsqrt(total_p / 2560.0f + p.eps);

        float sum_sq_x = 0.0f;
        #pragma unroll
        for (uint k = 0; k < 5; ++k) {
            uint idx = tid + k * 128;
            float4 xn = x_row[idx] + (vals[k] * inv_rms_p) * wp4[idx];
            x_row[idx] = xn;
            vals[k] = xn;
            sum_sq_x += dot(xn, xn);
        }
        sum_sq_x = simd_sum(sum_sq_x);
        if (simd_lane == 0) shared_x[simd_id] = sum_sq_x;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float total_x = shared_x[0] + shared_x[1] + shared_x[2] + shared_x[3];
        const float inv_rms_x = rsqrt(total_x / 2560.0f + p.eps);

        #pragma unroll
        for (uint k = 0; k < 5; ++k) {
            uint idx = tid + k * 128;
            n_row[idx] = (vals[k] * inv_rms_x) * wn4[idx];
        }
        return;
    }

    const uint D4 = p.D >> 2;
    float sum_sq_p = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 v = p_row[i];
        sum_sq_p += dot(v, v);
    }
    sum_sq_p = simd_sum(sum_sq_p);
    if (simd_lane == 0) shared_p[simd_id] = sum_sq_p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_p = rsqrt((shared_p[0] + shared_p[1] + shared_p[2] + shared_p[3]) / float(p.D) + p.eps);

    float sum_sq_x = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 xn = x_row[i] + (p_row[i] * inv_rms_p) * wp4[i];
        x_row[i] = xn;
        sum_sq_x += dot(xn, xn);
    }
    sum_sq_x = simd_sum(sum_sq_x);
    if (simd_lane == 0) shared_x[simd_id] = sum_sq_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_x = rsqrt((shared_x[0] + shared_x[1] + shared_x[2] + shared_x[3]) / float(p.D) + p.eps);

    for (uint i = tid; i < D4; i += 128) {
        n_row[i] = (x_row[i] * inv_rms_x) * wn4[i];
    }
}

// ============================================================================
// 3. Fused QK-Norm + NeoX RoPE + FP16 KV Cache Store (precomputed inv_freq!)
// ============================================================================

struct QKNormRopeKVParams {
    uint start_pos;
    uint n_heads;    // 8
    uint n_kv_heads; // 4
    uint head_dim;   // 256
    float eps;
};

// Grid: (n_heads + n_kv_heads, n_tok, 1), TG: (128, 1, 1)
kernel void qk_norm_rope_kv_store_f32(
    device float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* w_q [[buffer(3)]],
    device const float* w_k [[buffer(4)]],
    device half* K_cache [[buffer(5)]],
    device half* V_cache [[buffer(6)]],
    device const float* rope_inv_freq [[buffer(7)]],
    constant QKNormRopeKVParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint h = tgpig.x;
    const uint m = tgpig.y;
    const bool is_q = (h < p.n_heads);
    const uint pos = p.start_pos + m;

    float x0, x1, w0, w1;
    if (is_q) {
        device const float* q_ptr = Q + (m * p.n_heads + h) * 256;
        x0 = q_ptr[tid];
        x1 = q_ptr[tid + 128];
        w0 = w_q[tid];
        w1 = w_q[tid + 128];
    } else {
        const uint hk = h - p.n_heads;
        device const float* k_ptr = K + (m * p.n_kv_heads + hk) * 256;
        x0 = k_ptr[tid];
        x1 = k_ptr[tid + 128];
        w0 = w_k[tid];
        w1 = w_k[tid + 128];
    }

    float ss = simd_sum(x0 * x0 + x1 * x1);
    threadgroup float tg_ss[4];
    if (simd_lane == 0) tg_ss[simd_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float total = tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3];
    const float inv_rms = rsqrt(total / 256.0f + p.eps);

    x0 = (x0 * inv_rms) * w0;
    x1 = (x1 * inv_rms) * w1;

    const float theta = float(pos) * rope_inv_freq[tid];
    const float c = precise::cos(theta);
    const float s = precise::sin(theta);

    const float r0 = x0 * c - x1 * s;
    const float r1 = x0 * s + x1 * c;

    if (is_q) {
        device float* q_ptr = Q + (m * p.n_heads + h) * 256;
        q_ptr[tid]       = r0;
        q_ptr[tid + 128] = r1;
    } else {
        const uint hk = h - p.n_heads;
        const uint kv_dst = (pos * p.n_kv_heads + hk) * 256;
        K_cache[kv_dst + tid]       = half(r0);
        K_cache[kv_dst + tid + 128] = half(r1);

        const uint v_src = (m * p.n_kv_heads + hk) * 256;
        V_cache[kv_dst + tid]       = half(V[v_src + tid]);
        V_cache[kv_dst + tid + 128] = half(V[v_src + tid + 128]);
    }
}

// ============================================================================
// 4. High-Occupancy 4-Simdgroup Split-K FlashDecoding Attention (GQA-2, HD=256)
//    - Pairs 2 query heads per KV head -> 2x lower KV cache bandwidth
//    - 4 simdgroups/TG (128 threads/TG) parallelize KV positions with ZERO barriers in loop!
//    - 16-byte coalesced half4 loads across head_dim=256
//    - Float4 vectorized combine kernel (TG=64)
// ============================================================================

struct AttnSplitParams {
    uint q_pos;
    uint n_heads;        // 8
    uint n_kv_heads;     // 4
    uint head_dim;       // 256
    uint sliding_window; // 1024 for local, 0 for global
    uint n_splits;       // 1..64
    float scale;         // 0.0625f
};

// Grid: (n_kv_heads, n_splits, 1), TG: (128, 1, 1)
kernel void attention_decode_splitk_f32(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    device float* partial_O [[buffer(4)]],
    device float2* partial_ML [[buffer(5)]],
    constant AttnSplitParams& p [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint hk = tgpig.x;
    const uint split_id = tgpig.y;
    const uint h0 = 2 * hk;
    const uint h1 = 2 * hk + 1;

    const uint k_start = (p.sliding_window > 0 && p.q_pos >= p.sliding_window)
                         ? (p.q_pos - p.sliding_window + 1)
                         : 0;
    const uint k_len = p.q_pos - k_start + 1;

    const uint chunk = (k_len + p.n_splits - 1) / p.n_splits;
    const uint rel_begin = split_id * chunk;
    const uint rel_end = min(rel_begin + chunk, k_len);

    if (rel_begin >= k_len) {
        if (tid == 0 && p.n_splits > 1) {
            partial_ML[h0 * p.n_splits + split_id] = float2(-3.402823466e38f, 0.0f);
            partial_ML[h1 * p.n_splits + split_id] = float2(-3.402823466e38f, 0.0f);
        }
        return;
    }

    constexpr float LOG2E = 1.44269504088896340736f;
    const uint d0 = simd_lane * 8;
    const float q_scale = p.scale * LOG2E;
    const float4 q0_a = *(device const float4*)(Q + h0 * 256 + d0)     * q_scale;
    const float4 q0_b = *(device const float4*)(Q + h0 * 256 + d0 + 4) * q_scale;
    const float4 q1_a = *(device const float4*)(Q + h1 * 256 + d0)     * q_scale;
    const float4 q1_b = *(device const float4*)(Q + h1 * 256 + d0 + 4) * q_scale;

    float m0 = -3.402823466e38f, l0 = 0.0f;
    float m1 = -3.402823466e38f, l1 = 0.0f;
    float4 o0_a = float4(0.0f), o0_b = float4(0.0f);
    float4 o1_a = float4(0.0f), o1_b = float4(0.0f);

    const uint kv_stride = p.n_kv_heads * 256;
    const uint hk_off = hk * 256 + d0;
    const uint pos_end = k_start + rel_end;

    for (uint pos = k_start + rel_begin + simd_id; pos < pos_end; pos += 4) {
        const uint kv_idx = pos * kv_stride + hk_off;
        const half4 k_a = *(device const half4*)(K_cache + kv_idx);
        const half4 k_b = *(device const half4*)(K_cache + kv_idx + 4);

        const float s0 = simd_sum(dot(q0_a, float4(k_a)) + dot(q0_b, float4(k_b)));
        const float s1 = simd_sum(dot(q1_a, float4(k_a)) + dot(q1_b, float4(k_b)));

        const half4 v_a = *(device const half4*)(V_cache + kv_idx);
        const half4 v_b = *(device const half4*)(V_cache + kv_idx + 4);
        const float4 vf_a = float4(v_a);
        const float4 vf_b = float4(v_b);

        // Uniform across all 32 lanes -> zero warp divergence, 1 exp2/head, skips ~95% of rescales!
        if (l0 == 0.0f) {
            m0 = s0;
            l0 = 1.0f;
            o0_a = vf_a;
            o0_b = vf_b;
        } else if (s0 > m0) {
            const float r0 = exp2(m0 - s0);
            l0 = l0 * r0 + 1.0f;
            o0_a = o0_a * r0 + vf_a;
            o0_b = o0_b * r0 + vf_b;
            m0 = s0;
        } else {
            const float w0 = exp2(s0 - m0);
            l0 += w0;
            o0_a += w0 * vf_a;
            o0_b += w0 * vf_b;
        }

        if (l1 == 0.0f) {
            m1 = s1;
            l1 = 1.0f;
            o1_a = vf_a;
            o1_b = vf_b;
        } else if (s1 > m1) {
            const float r1 = exp2(m1 - s1);
            l1 = l1 * r1 + 1.0f;
            o1_a = o1_a * r1 + vf_a;
            o1_b = o1_b * r1 + vf_b;
            m1 = s1;
        } else {
            const float w1 = exp2(s1 - m1);
            l1 += w1;
            o1_a += w1 * vf_a;
            o1_b += w1 * vf_b;
        }
    }

    threadgroup float2 tg_ml[4];
    threadgroup float  tg_o[4][256];

    // --- Head h0 ---
    if (simd_lane == 0) tg_ml[simd_id] = float2(m0, l0);
    *(threadgroup float4*)(&tg_o[simd_id][d0])     = o0_a;
    *(threadgroup float4*)(&tg_o[simd_id][d0 + 4]) = o0_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float max_m = -3.402823466e38f;
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            if (tg_ml[s].y > 0.0f) max_m = max(max_m, tg_ml[s].x);
        }
        float total_l = 0.0f;
        float val_lo = 0.0f;
        float val_hi = 0.0f;
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            if (tg_ml[s].y > 0.0f) {
                float a = exp2(tg_ml[s].x - max_m);
                total_l += tg_ml[s].y * a;
                val_lo += tg_o[s][tid]       * a;
                val_hi += tg_o[s][tid + 128] * a;
            }
        }
        if (p.n_splits == 1) {
            const float inv_l = 1.0f / total_l;
            O[h0 * 256 + tid]       = val_lo * inv_l;
            O[h0 * 256 + tid + 128] = val_hi * inv_l;
        } else {
            const uint po_off = (h0 * p.n_splits + split_id) * 256;
            partial_O[po_off + tid]       = val_lo;
            partial_O[po_off + tid + 128] = val_hi;
            if (tid == 0) {
                partial_ML[h0 * p.n_splits + split_id] = float2(max_m, total_l);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // --- Head h1 ---
    if (simd_lane == 0) tg_ml[simd_id] = float2(m1, l1);
    *(threadgroup float4*)(&tg_o[simd_id][d0])     = o1_a;
    *(threadgroup float4*)(&tg_o[simd_id][d0 + 4]) = o1_b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float max_m = -3.402823466e38f;
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            if (tg_ml[s].y > 0.0f) max_m = max(max_m, tg_ml[s].x);
        }
        float total_l = 0.0f;
        float val_lo = 0.0f;
        float val_hi = 0.0f;
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            if (tg_ml[s].y > 0.0f) {
                float a = exp2(tg_ml[s].x - max_m);
                total_l += tg_ml[s].y * a;
                val_lo += tg_o[s][tid]       * a;
                val_hi += tg_o[s][tid + 128] * a;
            }
        }
        if (p.n_splits == 1) {
            const float inv_l = 1.0f / total_l;
            O[h1 * 256 + tid]       = val_lo * inv_l;
            O[h1 * 256 + tid + 128] = val_hi * inv_l;
        } else {
            const uint po_off = (h1 * p.n_splits + split_id) * 256;
            partial_O[po_off + tid]       = val_lo;
            partial_O[po_off + tid + 128] = val_hi;
            if (tid == 0) {
                partial_ML[h1 * p.n_splits + split_id] = float2(max_m, total_l);
            }
        }
    }
}

// Grid: (n_heads, 1, 1), TG: (64, 1, 1) — float4 vectorized combine!
kernel void attention_decode_combine_f32(
    device const float* partial_O [[buffer(0)]],
    device const float2* partial_ML [[buffer(1)]],
    device float* O [[buffer(2)]],
    constant AttnSplitParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint hq = tgpig.x;
    threadgroup float tg_scale[64];

    if (simd_id == 0) {
        const uint s0 = simd_lane;
        const uint s1 = simd_lane + 32;
        const float2 ml0 = (s0 < p.n_splits) ? partial_ML[hq * p.n_splits + s0] : float2(-3.402823466e38f, 0.0f);
        const float2 ml1 = (s1 < p.n_splits) ? partial_ML[hq * p.n_splits + s1] : float2(-3.402823466e38f, 0.0f);

        float m_loc = -3.402823466e38f;
        if (ml0.y > 0.0f) m_loc = max(m_loc, ml0.x);
        if (ml1.y > 0.0f) m_loc = max(m_loc, ml1.x);
        const float max_m = simd_max(m_loc);

        const float a0 = (ml0.y > 0.0f) ? exp2(ml0.x - max_m) : 0.0f;
        const float a1 = (ml1.y > 0.0f) ? exp2(ml1.x - max_m) : 0.0f;
        const float total_l = simd_sum(ml0.y * a0 + ml1.y * a1);
        const float inv_l = 1.0f / total_l;

        if (s0 < p.n_splits) tg_scale[s0] = a0 * inv_l;
        if (s1 < p.n_splits) tg_scale[s1] = a1 * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc = float4(0.0f);
    device const float4* po4 = (device const float4*)(partial_O + hq * p.n_splits * 256) + tid;
    for (uint s = 0; s < p.n_splits; ++s) {
        acc += tg_scale[s] * po4[s * 64];
    }
    ((device float4*)(O + hq * 256))[tid] = acc;
}

// ============================================================================
// 5. Fast Barrier-Free GQA-2 Prefill Attention (4 tokens/TG, 16B half4 loads)
// ============================================================================

struct AttnParams {
    uint start_pos;
    uint n_tok;
    uint n_heads;
    uint n_kv_heads;
    uint head_dim;       // 256
    uint sliding_window; // 1024 for local, 0 for global
    float scale;         // 0.0625f
};

kernel void attention_prefill_gqa2_f32(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint hk = tgpig.x;
    const uint m  = tgpig.y * 4 + simd_id;
    if (m >= p.n_tok) return;

    const uint h0 = 2 * hk;
    const uint h1 = 2 * hk + 1;
    const uint q_pos = p.start_pos + m;

    const uint k_start = (p.sliding_window > 0 && q_pos >= p.sliding_window)
                         ? (q_pos - p.sliding_window + 1)
                         : 0;
    const uint k_end = q_pos;

    constexpr float LOG2E = 1.44269504088896340736f;
    const uint d0 = simd_lane * 8;
    const uint q_base0 = (m * p.n_heads + h0) * 256 + d0;
    const uint q_base1 = (m * p.n_heads + h1) * 256 + d0;
    const float q_scale = p.scale * LOG2E;
    const float4 q0_a = *(device const float4*)(Q + q_base0)     * q_scale;
    const float4 q0_b = *(device const float4*)(Q + q_base0 + 4) * q_scale;
    const float4 q1_a = *(device const float4*)(Q + q_base1)     * q_scale;
    const float4 q1_b = *(device const float4*)(Q + q_base1 + 4) * q_scale;

    float m0 = -3.402823466e38f, l0 = 0.0f;
    float m1 = -3.402823466e38f, l1 = 0.0f;
    float4 o0_a = float4(0.0f), o0_b = float4(0.0f);
    float4 o1_a = float4(0.0f), o1_b = float4(0.0f);

    const uint kv_stride = p.n_kv_heads * 256;
    const uint hk_off = hk * 256 + d0;

    for (uint pos = k_start; pos <= k_end; ++pos) {
        const uint kv_idx = pos * kv_stride + hk_off;
        const half4 k_a = *(device const half4*)(K_cache + kv_idx);
        const half4 k_b = *(device const half4*)(K_cache + kv_idx + 4);

        const float s0 = simd_sum(dot(q0_a, float4(k_a)) + dot(q0_b, float4(k_b)));
        const float s1 = simd_sum(dot(q1_a, float4(k_a)) + dot(q1_b, float4(k_b)));

        const half4 v_a = *(device const half4*)(V_cache + kv_idx);
        const half4 v_b = *(device const half4*)(V_cache + kv_idx + 4);
        const float4 vf_a = float4(v_a);
        const float4 vf_b = float4(v_b);

        if (pos == k_start) {
            m0 = s0; l0 = 1.0f; o0_a = vf_a; o0_b = vf_b;
            m1 = s1; l1 = 1.0f; o1_a = vf_a; o1_b = vf_b;
        } else {
            if (s0 > m0) {
                const float r0 = exp2(m0 - s0);
                l0 = l0 * r0 + 1.0f;
                o0_a = o0_a * r0 + vf_a;
                o0_b = o0_b * r0 + vf_b;
                m0 = s0;
            } else {
                const float w0 = exp2(s0 - m0);
                l0 += w0;
                o0_a += w0 * vf_a;
                o0_b += w0 * vf_b;
            }
            if (s1 > m1) {
                const float r1 = exp2(m1 - s1);
                l1 = l1 * r1 + 1.0f;
                o1_a = o1_a * r1 + vf_a;
                o1_b = o1_b * r1 + vf_b;
                m1 = s1;
            } else {
                const float w1 = exp2(s1 - m1);
                l1 += w1;
                o1_a += w1 * vf_a;
                o1_b += w1 * vf_b;
            }
        }
    }

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    *(device float4*)(O + q_base0)     = o0_a * inv_l0;
    *(device float4*)(O + q_base0 + 4) = o0_b * inv_l0;
    *(device float4*)(O + q_base1)     = o1_a * inv_l1;
    *(device float4*)(O + q_base1 + 4) = o1_b * inv_l1;
}

// ============================================================================
// 6. GeGLU Activation (used for prefill; decode uses fused Gate+Up+GeGLU!)
// ============================================================================

kernel void geglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    out[gid] = gelu_tanh(gate[gid]) * up[gid];
}

// ============================================================================
// 7. High-Bandwidth Multi-Row SIMD-32 Quantized GEMV Kernels (Decode M == 1)
//    - Zero weight repacking: direct zero-copy mmap GGUF block streaming
//    - Zero threadgroup barriers (pure simd_sum reduction!)
//    - Register-pure Q4_K scale unpacking (zero thread-local array aliasing)
//    - NR = 4 rows/simdgroup, NSG = 2 (64 threads/TG = 8 rows/TG) for standalone & QKV
//    - NR = 2 pairs (= 4 rows/simdgroup), NSG = 4 (128 threads/TG = 8 rows/TG) for Gate+Up+GeGLU
// ============================================================================

struct MatmulParams {
    uint M; // batch/seq tokens
    uint N; // output features (rows of W)
    uint K; // input features (cols of W, multiple of 256)
};

struct QKVParams {
    uint Nq; // 2048
    uint Nk; // 1024
    uint Nv; // 1024
    uint K;  // 2560
};

static inline float q4_k_block_dot(
    device const block_q4_K& b,
    uint iq,
    uint ir,
    float4 yl0, float4 yl1, float4 yh0, float4 yh1,
    float4 sumy)
{
    device const uint16_t* sc = (device const uint16_t*)b.scales + iq;
    const uint sc0_u = sc[0];
    const uint sc2_u = sc[2];
    const uint sc4_u = sc[4];

    const uint s01 = sc0_u & 0x3f3fu;
    const uint m01 = sc2_u & 0x3f3fu;
    const uint s45 = (sc4_u & 0x0f0fu) | ((sc0_u & 0xc0c0u) >> 2);
    const uint m45 = ((sc4_u >> 4) & 0x0f0fu) | ((sc2_u & 0xc0c0u) >> 2);

    const ushort2 q1 = *(device const ushort2*)(b.qs + 32 * iq + 4 * ir);
    const ushort2 q2 = *(device const ushort2*)(b.qs + 64 + 32 * iq + 4 * ir);

    const float a1_0 = yl0.x * float(q1.x & 0x000Fu) + yl0.z * float(q1.y & 0x000Fu);
    const float a1_1 = yl0.y * float(q1.x & 0x0F00u) + yl0.w * float(q1.y & 0x0F00u);
    const float a1_2 = yl1.x * float(q1.x & 0x00F0u) + yl1.z * float(q1.y & 0x00F0u);
    const float a1_3 = yl1.y * float(q1.x & 0xF000u) + yl1.w * float(q1.y & 0xF000u);

    const float a2_0 = yh0.x * float(q2.x & 0x000Fu) + yh0.z * float(q2.y & 0x000Fu);
    const float a2_1 = yh0.y * float(q2.x & 0x0F00u) + yh0.w * float(q2.y & 0x0F00u);
    const float a2_2 = yh1.x * float(q2.x & 0x00F0u) + yh1.z * float(q2.y & 0x00F0u);
    const float a2_3 = yh1.y * float(q2.x & 0xF000u) + yh1.w * float(q2.y & 0xF000u);

    const half2 dd = *(device const half2*)&b.d;
    return float(dd.x) * ((a1_0 + (1.0f / 256.0f) * a1_1) * float(s01 & 0xFFu) +
                          (a1_2 + (1.0f / 256.0f) * a1_3) * float(s01 >> 8) * (1.0f / 16.0f) +
                          (a2_0 + (1.0f / 256.0f) * a2_1) * float(s45 & 0xFFu) +
                          (a2_2 + (1.0f / 256.0f) * a2_3) * float(s45 >> 8) * (1.0f / 16.0f))
         - float(dd.y) * (sumy.x * float(m01 & 0xFFu) + sumy.y * float(m01 >> 8) +
                          sumy.z * float(m45 & 0xFFu) + sumy.w * float(m45 >> 8));
}

static inline float q6_k_block_dot(
    device const block_q6_K& b,
    uint ip,
    uint l0,
    uint is,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float4 sx)
{
    const ushort2 u_q1 = *(device const packed_ushort2*)(b.ql + 64 * ip + l0);
    const ushort2 u_q2 = *(device const packed_ushort2*)(b.ql + 64 * ip + 32 + l0);
    const ushort2 u_qh = *(device const packed_ushort2*)(b.qh + 32 * ip + l0);

    const uchar4 q1 = as_type<uchar4>(u_q1);
    const uchar4 q2 = as_type<uchar4>(u_q2);
    const uchar4 qh = as_type<uchar4>(u_qh);

    const uchar4 v0 = (q1 & 0x0Fu) | ((qh & 0x03u) << 4);
    const uchar4 v1 = (q2 & 0x0Fu) | ((qh & 0x0Cu) << 2);
    const uchar4 v2 = (q1 >> 4)    |  (qh & 0x30u);
    const uchar4 v3 = (q2 >> 4)    | ((qh & 0xC0u) >> 2);

    const float s0 = dot(float4(v0), x0) - 32.0f * sx.x;
    const float s1 = dot(float4(v1), x1) - 32.0f * sx.y;
    const float s2 = dot(float4(v2), x2) - 32.0f * sx.z;
    const float s3 = dot(float4(v3), x3) - 32.0f * sx.w;

    device const int8_t* sc = b.scales + is;
    return float(b.d) * (s0 * float(sc[0]) + s1 * float(sc[2]) + s2 * float(sc[4]) + s3 * float(sc[6]));
}

static inline float q8_0_block_dot(
    device const block_q8_0& b,
    uint il,
    float4 x0, float4 x1)
{
    const ushort4 uq = *(device const packed_ushort4*)(b.qs + 8 * il);
    const char4 q0 = as_type<char4>(uq.xy);
    const char4 q1 = as_type<char4>(uq.zw);
    return float(b.d) * (dot(float4(q0), x0) + dot(float4(q1), x1));
}

template<int NR>
static inline void matvec_q4_k_rows(
    device const block_q4_K* W,
    device const float* X,
    device float* Y,
    uint first_row,
    uint N,
    uint K,
    uint simd_lane)
{
    if (first_row >= N) return;

    const uint nb = K / 256;
    const uint ix = simd_lane >> 4;
    const uint it = simd_lane & 15;
    const uint iq = it >> 3;
    const uint ir = it & 7;

    device const block_q4_K* w_row[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        w_row[r] = W + min(first_row + uint(r), N - 1) * nb;
    }

    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    const uint x_lane_off = 64 * iq + 4 * ir;
    for (uint ib = ix; ib < nb; ib += 2) {
        device const float* xp = X + ib * 256 + x_lane_off;
        const float4 yl0 = *(device const float4*)(xp +   0);
        const float4 yl1 = *(device const float4*)(xp +  32);
        const float4 yh0 = *(device const float4*)(xp + 128);
        const float4 yh1 = *(device const float4*)(xp + 160);
        const float4 sumy = float4(
            yl0.x + yl0.y + yl0.z + yl0.w,
            yl1.x + yl1.y + yl1.z + yl1.w,
            yh0.x + yh0.y + yh0.z + yh0.w,
            yh1.x + yh1.y + yh1.z + yh1.w
        );

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r] += q4_k_block_dot(w_row[r][ib], iq, ir, yl0, yl1, yh0, yh1, sumy);
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (simd_lane == 0 && first_row + uint(r) < N) {
            Y[first_row + uint(r)] = s;
        }
    }
}

template<int NR>
static inline void matvec_q6_k_rows(
    device const block_q6_K* W,
    device const float* X,
    device float* Y,
    uint first_row,
    uint N,
    uint K,
    uint simd_lane)
{
    if (first_row >= N) return;

    const uint nb = K / 256;
    const uint ix  = simd_lane >> 4;
    const uint tid = simd_lane & 15;
    const uint ip  = tid >> 3;
    const uint il  = tid & 7;
    const uint l0  = 4 * il;
    const uint is  = 8 * ip + (il >> 2);

    device const block_q6_K* w_row[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        w_row[r] = W + min(first_row + uint(r), N - 1) * nb;
    }

    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    const uint x_lane_off = 128 * ip + l0;
    for (uint ib = ix; ib < nb; ib += 2) {
        device const float* xp = X + ib * 256 + x_lane_off;
        const float4 x0 = *(device const float4*)(xp +  0);
        const float4 x1 = *(device const float4*)(xp + 32);
        const float4 x2 = *(device const float4*)(xp + 64);
        const float4 x3 = *(device const float4*)(xp + 96);
        const float4 sx = float4(
            x0.x + x0.y + x0.z + x0.w,
            x1.x + x1.y + x1.z + x1.w,
            x2.x + x2.y + x2.z + x2.w,
            x3.x + x3.y + x3.z + x3.w
        );

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r] += q6_k_block_dot(w_row[r][ib], ip, l0, is, x0, x1, x2, x3, sx);
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (simd_lane == 0 && first_row + uint(r) < N) {
            Y[first_row + uint(r)] = s;
        }
    }
}

template<int NR>
static inline void matvec_q8_0_rows(
    device const block_q8_0* W,
    device const float* X,
    device float* Y,
    uint first_row,
    uint N,
    uint K,
    uint simd_lane)
{
    if (first_row >= N) return;

    const uint nb = K / 32;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3;

    device const block_q8_0* w_row[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        w_row[r] = W + min(first_row + uint(r), N - 1) * nb;
    }

    float acc[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) acc[r] = 0.0f;

    const uint x_lane_off = 8 * il;
    for (uint ib = ix; ib < nb; ib += 8) {
        device const float* xp = X + ib * 32 + x_lane_off;
        const float4 x0 = *(device const float4*)(xp + 0);
        const float4 x1 = *(device const float4*)(xp + 4);

        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            acc[r] += q8_0_block_dot(w_row[r][ib], il, x0, x1);
        }
    }

    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        const float s = simd_sum(acc[r]);
        if (simd_lane == 0 && first_row + uint(r) < N) {
            Y[first_row + uint(r)] = s;
        }
    }
}

// Standalone Decode GEMV: NSG = 1, NR = 4 -> 4 rows/TG, 32 threads/TG
// Grid: ((N + 3) / 4, 1, 1), TG: (32, 1, 1)
kernel void matvec_q4_k(
    device const block_q4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint first_row = tgpig * 4;
    matvec_q4_k_rows<4>(W, X, Y, first_row, p.N, p.K, simd_lane);
}

kernel void matvec_q6_k(
    device const block_q6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint first_row = tgpig * 4;
    matvec_q6_k_rows<4>(W, X, Y, first_row, p.N, p.K, simd_lane);
}

kernel void matvec_q8_0(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint first_row = tgpig * 4;
    matvec_q8_0_rows<4>(W, X, Y, first_row, p.N, p.K, simd_lane);
}

// ============================================================================
// 7B. Fused Decode Q+K+V Projections (NSG = 1, NR = 4 -> 4 rows/TG, 32 threads/TG)
// ============================================================================

kernel void matvec_qkv_q4_k(
    device const block_q4_K* Wq [[buffer(0)]],
    device const block_q4_K* Wk [[buffer(1)]],
    device const block_q4_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant QKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint row_g = tgpig * 4;
    if (row_g < p.Nq) {
        matvec_q4_k_rows<4>(Wq, X, Q, row_g, p.Nq, p.K, simd_lane);
    } else if (row_g < p.Nq + p.Nk) {
        matvec_q4_k_rows<4>(Wk, X, K_out, row_g - p.Nq, p.Nk, p.K, simd_lane);
    } else {
        matvec_q4_k_rows<4>(Wv, X, V_out, row_g - p.Nq - p.Nk, p.Nv, p.K, simd_lane);
    }
}

kernel void matvec_qkv_q4k_q6k(
    device const block_q4_K* Wq [[buffer(0)]],
    device const block_q4_K* Wk [[buffer(1)]],
    device const block_q6_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant QKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint row_g = tgpig * 4;
    if (row_g < p.Nq) {
        matvec_q4_k_rows<4>(Wq, X, Q, row_g, p.Nq, p.K, simd_lane);
    } else if (row_g < p.Nq + p.Nk) {
        matvec_q4_k_rows<4>(Wk, X, K_out, row_g - p.Nq, p.Nk, p.K, simd_lane);
    } else {
        matvec_q6_k_rows<4>(Wv, X, V_out, row_g - p.Nq - p.Nk, p.Nv, p.K, simd_lane);
    }
}

kernel void matvec_qkv_q8_0(
    device const block_q8_0* Wq [[buffer(0)]],
    device const block_q8_0* Wk [[buffer(1)]],
    device const block_q8_0* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant QKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint row_g = tgpig * 4;
    if (row_g < p.Nq) {
        matvec_q8_0_rows<4>(Wq, X, Q, row_g, p.Nq, p.K, simd_lane);
    } else if (row_g < p.Nq + p.Nk) {
        matvec_q8_0_rows<4>(Wk, X, K_out, row_g - p.Nq, p.Nk, p.K, simd_lane);
    } else {
        matvec_q8_0_rows<4>(Wv, X, V_out, row_g - p.Nq - p.Nk, p.Nv, p.K, simd_lane);
    }
}

// ============================================================================
// 7C. Fused Decode Gate + Up + GeGLU GEMV (NSG = 1, NR = 2 pairs = 4 rows/sg)
//     Grid: ((N + 1) / 2, 1, 1), TG: (32, 1, 1) -> 5120 TGs!
// ============================================================================

kernel void matvec_gate_up_geglu_q4_k(
    device const block_q4_K* W_gate [[buffer(0)]],
    device const block_q4_K* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant MatmulParams& p [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint first_row = tgpig * 2;
    if (first_row >= p.N) return;

    const uint nb = p.K / 256;
    const uint ix = simd_lane >> 4;
    const uint it = simd_lane & 15;
    const uint iq = it >> 3;
    const uint ir = it & 7;

    const uint r0 = first_row;
    const uint r1 = min(first_row + 1, p.N - 1);
    device const block_q4_K* wg0 = W_gate + r0 * nb;
    device const block_q4_K* wg1 = W_gate + r1 * nb;
    device const block_q4_K* wu0 = W_up   + r0 * nb;
    device const block_q4_K* wu1 = W_up   + r1 * nb;

    float ag0 = 0.0f, ag1 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f;

    const uint x_lane_off = 64 * iq + 4 * ir;
    for (uint ib = ix; ib < nb; ib += 2) {
        device const float* xp = X + ib * 256 + x_lane_off;
        const float4 yl0 = *(device const float4*)(xp +   0);
        const float4 yl1 = *(device const float4*)(xp +  32);
        const float4 yh0 = *(device const float4*)(xp + 128);
        const float4 yh1 = *(device const float4*)(xp + 160);
        const float4 sumy = float4(
            yl0.x + yl0.y + yl0.z + yl0.w,
            yl1.x + yl1.y + yl1.z + yl1.w,
            yh0.x + yh0.y + yh0.z + yh0.w,
            yh1.x + yh1.y + yh1.z + yh1.w
        );

        ag0 += q4_k_block_dot(wg0[ib], iq, ir, yl0, yl1, yh0, yh1, sumy);
        au0 += q4_k_block_dot(wu0[ib], iq, ir, yl0, yl1, yh0, yh1, sumy);
        ag1 += q4_k_block_dot(wg1[ib], iq, ir, yl0, yl1, yh0, yh1, sumy);
        au1 += q4_k_block_dot(wu1[ib], iq, ir, yl0, yl1, yh0, yh1, sumy);
    }

    const float g0 = simd_sum(ag0);
    const float u0 = simd_sum(au0);
    const float g1 = simd_sum(ag1);
    const float u1 = simd_sum(au1);

    if (simd_lane == 0) {
        Y[r0] = gelu_tanh(g0) * u0;
        if (first_row + 1 < p.N) {
            Y[first_row + 1] = gelu_tanh(g1) * u1;
        }
    }
}

kernel void matvec_gate_up_geglu_q8_0(
    device const block_q8_0* W_gate [[buffer(0)]],
    device const block_q8_0* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant MatmulParams& p [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint first_row = tgpig * 2;
    if (first_row >= p.N) return;

    const uint nb = p.K / 32;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3;

    const uint r0 = first_row;
    const uint r1 = min(first_row + 1, p.N - 1);
    device const block_q8_0* wg0 = W_gate + r0 * nb;
    device const block_q8_0* wg1 = W_gate + r1 * nb;
    device const block_q8_0* wu0 = W_up   + r0 * nb;
    device const block_q8_0* wu1 = W_up   + r1 * nb;

    float ag0 = 0.0f, ag1 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f;

    const uint x_lane_off = 8 * il;
    for (uint ib = ix; ib < nb; ib += 8) {
        device const float* xp = X + ib * 32 + x_lane_off;
        const float4 x0 = *(device const float4*)(xp + 0);
        const float4 x1 = *(device const float4*)(xp + 4);

        ag0 += q8_0_block_dot(wg0[ib], il, x0, x1);
        au0 += q8_0_block_dot(wu0[ib], il, x0, x1);
        ag1 += q8_0_block_dot(wg1[ib], il, x0, x1);
        au1 += q8_0_block_dot(wu1[ib], il, x0, x1);
    }

    const float g0 = simd_sum(ag0);
    const float u0 = simd_sum(au0);
    const float g1 = simd_sum(ag1);
    const float u1 = simd_sum(au1);

    if (simd_lane == 0) {
        Y[r0] = gelu_tanh(g0) * u0;
        if (first_row + 1 < p.N) {
            Y[first_row + 1] = gelu_tanh(g1) * u1;
        }
    }
}

kernel void matvec_gate_up_geglu_q6_k(
    device const block_q6_K* W_gate [[buffer(0)]],
    device const block_q6_K* W_up [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant MatmulParams& p [[buffer(4)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]])
{
    const uint first_row = tgpig * 2;
    if (first_row >= p.N) return;

    const uint nb = p.K / 256;
    const uint ix  = simd_lane >> 4;
    const uint tid = simd_lane & 15;
    const uint ip  = tid >> 3;
    const uint il  = tid & 7;
    const uint l0  = 4 * il;
    const uint is  = 8 * ip + (il >> 2);

    const uint r0 = first_row;
    const uint r1 = min(first_row + 1, p.N - 1);
    device const block_q6_K* wg0 = W_gate + r0 * nb;
    device const block_q6_K* wg1 = W_gate + r1 * nb;
    device const block_q6_K* wu0 = W_up   + r0 * nb;
    device const block_q6_K* wu1 = W_up   + r1 * nb;

    float ag0 = 0.0f, ag1 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f;

    const uint x_lane_off = 128 * ip + l0;
    for (uint ib = ix; ib < nb; ib += 2) {
        device const float* xp = X + ib * 256 + x_lane_off;
        const float4 x0 = *(device const float4*)(xp +  0);
        const float4 x1 = *(device const float4*)(xp + 32);
        const float4 x2 = *(device const float4*)(xp + 64);
        const float4 x3 = *(device const float4*)(xp + 96);
        const float4 sx = float4(
            x0.x + x0.y + x0.z + x0.w,
            x1.x + x1.y + x1.z + x1.w,
            x2.x + x2.y + x2.z + x2.w,
            x3.x + x3.y + x3.z + x3.w
        );

        ag0 += q6_k_block_dot(wg0[ib], ip, l0, is, x0, x1, x2, x3, sx);
        au0 += q6_k_block_dot(wu0[ib], ip, l0, is, x0, x1, x2, x3, sx);
        ag1 += q6_k_block_dot(wg1[ib], ip, l0, is, x0, x1, x2, x3, sx);
        au1 += q6_k_block_dot(wu1[ib], ip, l0, is, x0, x1, x2, x3, sx);
    }

    const float g0 = simd_sum(ag0);
    const float u0 = simd_sum(au0);
    const float g1 = simd_sum(ag1);
    const float u1 = simd_sum(au1);

    if (simd_lane == 0) {
        Y[r0] = gelu_tanh(g0) * u0;
        if (first_row + 1 < p.N) {
            Y[first_row + 1] = gelu_tanh(g1) * u1;
        }
    }
}

// ============================================================================
// 8. Batched Prefill GEMM Kernels (M > 1) — Vectorized Block Decoding
// ============================================================================

kernel void matmul_q4_k_m8(
    device const block_q4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig.x * 4 + simd_id;
    if (row >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    const uint nb = p.K / 256;
    const uint ix = simd_lane >> 4;
    const uint it = simd_lane & 15;
    const uint iq = it >> 3;
    const uint ir = it & 7;

    device const block_q4_K* w_row = W + row * nb;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint x_lane_off = 64 * iq + 4 * ir;

    for (uint ib = ix; ib < nb; ib += 2) {
        device const block_q4_K& b = w_row[ib];
        device const uint16_t* sc = (device const uint16_t*)b.scales + iq;
        const uint sc0_u = sc[0];
        const uint sc2_u = sc[2];
        const uint sc4_u = sc[4];
        const uint s01 = sc0_u & 0x3f3fu;
        const uint m01 = sc2_u & 0x3f3fu;
        const uint s45 = (sc4_u & 0x0f0fu) | ((sc0_u & 0xc0c0u) >> 2);
        const uint m45 = ((sc4_u >> 4) & 0x0f0fu) | ((sc2_u & 0xc0c0u) >> 2);

        const half2 dd = *(device const half2*)&b.d;
        const float d0 = float(dd.x) * float(s01 & 0xFFu);
        const float m0_s = float(dd.y) * float(m01 & 0xFFu);
        const float d1 = float(dd.x) * float(s01 >> 8);
        const float m1_s = float(dd.y) * float(m01 >> 8);
        const float d2 = float(dd.x) * float(s45 & 0xFFu);
        const float m2_s = float(dd.y) * float(m45 & 0xFFu);
        const float d3 = float(dd.x) * float(s45 >> 8);
        const float m3_s = float(dd.y) * float(m45 >> 8);

        const ushort2 q1 = *(device const ushort2*)(b.qs + 32 * iq + 4 * ir);
        const ushort2 q2 = *(device const ushort2*)(b.qs + 64 + 32 * iq + 4 * ir);
        const uchar4 qb1 = as_type<uchar4>(q1);
        const uchar4 qb2 = as_type<uchar4>(q2);

        const float4 wl0 = d0 * float4(qb1 & 0x0Fu) - m0_s;
        const float4 wl1 = d1 * float4(qb1 >> 4)    - m1_s;
        const float4 wh0 = d2 * float4(qb2 & 0x0Fu) - m2_s;
        const float4 wh1 = d3 * float4(qb2 >> 4)    - m3_s;

        const uint x_col = ib * 256 + x_lane_off;
        for (uint t = 0; t < m_cnt; ++t) {
            device const float* xp = X + (m0 + t) * p.K + x_col;
            acc[t] += dot(wl0, *(device const float4*)(xp +   0))
                    + dot(wl1, *(device const float4*)(xp +  32))
                    + dot(wh0, *(device const float4*)(xp + 128))
                    + dot(wh1, *(device const float4*)(xp + 160));
        }
    }

    for (uint t = 0; t < m_cnt; ++t) {
        const float sum = simd_sum(acc[t]);
        if (simd_lane == 0) {
            Y[(m0 + t) * p.N + row] = sum;
        }
    }
}

kernel void matmul_q6_k_m8(
    device const block_q6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig.x * 4 + simd_id;
    if (row >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    const uint nb = p.K / 256;
    const uint ix  = simd_lane >> 4;
    const uint tid = simd_lane & 15;
    const uint ip  = tid >> 3;
    const uint il  = tid & 7;
    const uint l0  = 4 * il;
    const uint is  = 8 * ip + (il >> 2);

    device const block_q6_K* w_row = W + row * nb;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint x_lane_off = 128 * ip + l0;

    for (uint ib = ix; ib < nb; ib += 2) {
        device const block_q6_K& b = w_row[ib];
        const ushort2 u_q1 = *(device const packed_ushort2*)(b.ql + 64 * ip + l0);
        const ushort2 u_q2 = *(device const packed_ushort2*)(b.ql + 64 * ip + 32 + l0);
        const ushort2 u_qh = *(device const packed_ushort2*)(b.qh + 32 * ip + l0);

        const uchar4 q1 = as_type<uchar4>(u_q1);
        const uchar4 q2 = as_type<uchar4>(u_q2);
        const uchar4 qh = as_type<uchar4>(u_qh);

        const float d = float(b.d);
        device const int8_t* sc = b.scales + is;
        const float4 w0 = (d * float(sc[0])) * (float4((q1 & 0x0Fu) | ((qh & 0x03u) << 4)) - 32.0f);
        const float4 w1 = (d * float(sc[2])) * (float4((q2 & 0x0Fu) | ((qh & 0x0Cu) << 2)) - 32.0f);
        const float4 w2 = (d * float(sc[4])) * (float4((q1 >> 4)    |  (qh & 0x30u))       - 32.0f);
        const float4 w3 = (d * float(sc[6])) * (float4((q2 >> 4)    | ((qh & 0xC0u) >> 2)) - 32.0f);

        const uint x_col = ib * 256 + x_lane_off;
        for (uint t = 0; t < m_cnt; ++t) {
            device const float* xp = X + (m0 + t) * p.K + x_col;
            acc[t] += dot(w0, *(device const float4*)(xp +  0))
                    + dot(w1, *(device const float4*)(xp + 32))
                    + dot(w2, *(device const float4*)(xp + 64))
                    + dot(w3, *(device const float4*)(xp + 96));
        }
    }

    for (uint t = 0; t < m_cnt; ++t) {
        const float sum = simd_sum(acc[t]);
        if (simd_lane == 0) {
            Y[(m0 + t) * p.N + row] = sum;
        }
    }
}

kernel void matmul_q8_0_m8(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig.x * 4 + simd_id;
    if (row >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    const uint nb = p.K / 32;
    const uint ix = simd_lane >> 2;
    const uint il = simd_lane & 3;

    device const block_q8_0* w_row = W + row * nb;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint x_lane_off = 8 * il;

    for (uint ib = ix; ib < nb; ib += 8) {
        device const block_q8_0& b = w_row[ib];
        const ushort4 uq = *(device const packed_ushort4*)(b.qs + 8 * il);
        const float d = float(b.d);
        const float4 w0 = d * float4(as_type<char4>(uq.xy));
        const float4 w1 = d * float4(as_type<char4>(uq.zw));

        const uint x_col = ib * 32 + x_lane_off;
        for (uint t = 0; t < m_cnt; ++t) {
            device const float* xp = X + (m0 + t) * p.K + x_col;
            acc[t] += dot(w0, *(device const float4*)(xp + 0))
                    + dot(w1, *(device const float4*)(xp + 4));
        }
    }

    for (uint t = 0; t < m_cnt; ++t) {
        const float sum = simd_sum(acc[t]);
        if (simd_lane == 0) {
            Y[(m0 + t) * p.N + row] = sum;
        }
    }
}

// ============================================================================
// 9. Fast GPU Argmax Stage 1 (262144 logits -> 256 (val, idx) pairs in ~15 us)
//    Grid: (256, 1, 1), TG: (256, 1, 1)
// ============================================================================

struct ArgmaxPair {
    float val;
    int32_t idx;
};

kernel void argmax_stage1_f32(
    device const float* logits [[buffer(0)]],
    device ArgmaxPair* partial [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint chunk = (N + 255u) / 256u;
    const uint start = tgpig * chunk;
    const uint end = min(start + chunk, N);

    float best_v = -3.402823466e38f;
    uint best_i = 0xFFFFFFFFu;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    const float sg_max = simd_max(best_v);
    const uint cand_i = (best_v == sg_max) ? best_i : 0xFFFFFFFFu;
    const uint sg_idx = simd_min(cand_i);

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (simd_lane == 0) {
        tg_v[simd_id] = sg_max;
        tg_i[simd_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float v = (simd_lane < 8u) ? tg_v[simd_lane] : -3.402823466e38f;
        const uint  idx = (simd_lane < 8u) ? tg_i[simd_lane] : 0xFFFFFFFFu;
        const float final_max = simd_max(v);
        const uint  final_idx = simd_min((v == final_max) ? idx : 0xFFFFFFFFu);
        if (simd_lane == 0) {
            partial[tgpig].val = final_max;
            partial[tgpig].idx = int32_t(final_idx);
        }
    }
}
