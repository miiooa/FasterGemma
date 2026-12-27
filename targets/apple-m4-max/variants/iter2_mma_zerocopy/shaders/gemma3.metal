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

static inline float4 gelu_tanh4(float4 x) {
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    constexpr float GELU_COEF_A    = 0.044715f;
    const float4 inner = clamp(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x), -10.0f, 10.0f);
    return 0.5f * x * (1.0f + tanh(inner));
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

// Prefill FP16-output RMSNorm: reads float4, writes half4 directly!
kernel void rmsnorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant RMSNormParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint D4 = p.D >> 2;
    device const float4* row_in = (device const float4*)(x + tgpig * p.D);
    device const float4* w4     = (device const float4*)w;
    device half4* row_out       = (device half4*)(out + tgpig * p.D);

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
        row_out[i] = half4((row_in[i] * inv_rms) * w4[i]);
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

// Prefill Fused: x[m] += RMSNorm(proj[m], w_post) [FP32]; norm_out_h[m] = half(RMSNorm(x[m], w_next)) [FP16]
kernel void post_norm_add_pre_norm_f32_to_f16(
    device const float* proj [[buffer(0)]],
    device const float* w_post [[buffer(1)]],
    device float* x [[buffer(2)]],
    device const float* w_next [[buffer(3)]],
    device half* norm_out [[buffer(4)]],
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
    device half4* n_row        = (device half4*)(norm_out + tgpig * p.D);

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
            n_row[idx] = half4((vals[k] * inv_rms_x) * wn4[idx]);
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
        n_row[i] = half4((x_row[i] * inv_rms_x) * wn4[i]);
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

kernel void attention_prefill_gqa2_f16out(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device half* O [[buffer(3)]],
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
    *(device half4*)(O + q_base0)     = half4(o0_a * inv_l0);
    *(device half4*)(O + q_base0 + 4) = half4(o0_b * inv_l0);
    *(device half4*)(O + q_base1)     = half4(o1_a * inv_l1);
    *(device half4*)(O + q_base1 + 4) = half4(o1_b * inv_l1);
}

// ============================================================================
// 5B. Hardware simdgroup_matrix<half, 8, 8> FlashAttention-2 Prefill (GQA-2, HD=256)
//     - Tile: BQ = 16 query rows (8 tokens x 2 GQA heads), BKV = 32 keys, BD = 64
//     - Total TG memory = 15552 B (<= 16384 B -> 2 TGs/core = 8 SGs/core on M4 Max!)
//     - 16x fewer KV cache reads than per-token prefill attention
//     - Full FP32 online softmax & FP32 simdgroup_float8x8 accumulators (zero spill)
//     - Exact causal + SWA=1024 masking + arbitrary n_tok tail safety
// ============================================================================

template<typename OutT, typename Out4T>
static inline void attention_prefill_mma_impl(
    device const float* Q,
    device const half* K_cache,
    device const half* V_cache,
    device OutT* O,
    constant AttnParams& p,
    threadgroup uint4* sh_q,
    threadgroup uint4* sh_kv,
    threadgroup uint4* sh_p,
    threadgroup float* sDiag,
    threadgroup float* sM,
    threadgroup float* sL,
    threadgroup float* sRescale,
    uint3 tgpig,
    uint tid,
    uint simd_lane,
    uint sgitg)
{
    const uint hk = tgpig.x;
    const uint m_base = tgpig.y * 8u;
    if (m_base >= p.n_tok) return;

    constexpr uint STRIDE_Q  = 264u; // 256 + 8 halfs (16B aligned) -> 8448 B
    constexpr uint STRIDE_KV = 72u;  // 64 + 8 halfs  (16B aligned) -> 4608 B
    constexpr uint STRIDE_P  = 40u;  // 32 + 8 halfs  (16B aligned) -> 1280 B
    constexpr float LOG2E    = 1.44269504088896340736f;

    threadgroup half*  sQ  = (threadgroup half*)sh_q;
    threadgroup half*  sKV = (threadgroup half*)sh_kv;
    threadgroup float* sS  = (threadgroup float*)sh_kv; // 16*32 floats = 2048 B <= 4608 B
    threadgroup half*  sP  = (threadgroup half*)sh_p;

    // 1. Load Q tile [16 rows x 256 dims] into sQ (128 threads -> 32 elements/thread)
    {
        const uint qr    = tid >> 3;         // 0..15
        const uint lane8 = tid & 7u;         // 0..7
        const uint d0    = lane8 * 32u;      // 0, 32, ..., 224
        const uint tok   = min(m_base + (qr >> 1), p.n_tok - 1u);
        const uint hq    = 2u * hk + (qr & 1u);
        device const float4* q_src = (device const float4*)(Q + (uint64_t(tok) * p.n_heads + hq) * 256u + d0);
        threadgroup half4*   q_dst = (threadgroup half4*)(sQ + qr * STRIDE_Q + d0);
        #pragma unroll
        for (uint k = 0; k < 8u; ++k) {
            q_dst[k] = half4(q_src[k]);
        }
        if (tid < 16u) {
            sM[tid] = -3.402823466e38f;
            sL[tid] = 0.0f;
            sRescale[tid] = 1.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_q = sgitg >> 1; // 0 or 1 (rows sg_q*8 .. +7)
    const uint sg_d = sgitg & 1u; // 0 or 1 (cols sg_d*32 .. +31 inside each 64-dim pass)

    // mo[pass*4 + j]: pass in 0..3 (64 dims each), j in 0..3 (32 dims owned by sg_d)
    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint i = 0; i < 16u; ++i) {
        mo[i] = simdgroup_float8x8(0.0f);
    }

    const uint q_pos_min = p.start_pos + m_base;
    const uint q_pos_max = p.start_pos + min(m_base + 7u, p.n_tok - 1u);
    const uint kv_min = (p.sliding_window > 0u && q_pos_min >= p.sliding_window)
                        ? (q_pos_min - p.sliding_window + 1u)
                        : 0u;
    const uint kv_max = q_pos_max;

    const uint kv_stride = p.n_kv_heads * 256u;
    const uint hk_base   = hk * 256u;
    const float q_scale  = p.scale * LOG2E;

    // Cooperative KV loader for [32 keys x 64 dims]: 128 threads -> 16 halfs/thread (2 uint4s!)
    const uint kv_r  = tid >> 2;          // 0..31
    const uint d_sub = (tid & 3u) * 16u;  // 0, 16, 32, 48

    // Softmax coordinates: 128 threads -> 16 rows x 32 keys (4 keys/thread, 8 threads/row)
    const uint sm_r     = tid >> 3;       // 0..15
    const uint sm_lane8 = tid & 7u;       // 0..7
    const uint sm_c0    = sm_lane8 * 4u;  // 0, 4, ..., 28
    const uint sm_m     = m_base + (sm_r >> 1);
    const uint sm_q_pos = p.start_pos + sm_m;
    const uint sm_k_start = (p.sliding_window > 0u && sm_q_pos >= p.sliding_window)
                            ? (sm_q_pos - p.sliding_window + 1u)
                            : 0u;

    for (uint kv0 = kv_min; kv0 <= kv_max; kv0 += 32u) {
        const uint kv_pos_clamped = min(kv0 + kv_r, kv_max);
        const uint64_t kv_row_off = uint64_t(kv_pos_clamped) * kv_stride + hk_base;

        // 2. Compute S = Q @ K^T [16 x 32] across 4 chunks of D=64
        simdgroup_float8x8 ms0 = simdgroup_float8x8(0.0f);
        simdgroup_float8x8 ms1 = simdgroup_float8x8(0.0f);

        #pragma unroll
        for (uint pass = 0; pass < 4u; ++pass) {
            const uint d_chunk = pass * 64u;
            device const uint4* k_src = (device const uint4*)(K_cache + kv_row_off + d_chunk + d_sub);
            threadgroup uint4*  k_dst = (threadgroup uint4*)(sKV + kv_r * STRIDE_KV + d_sub);
            k_dst[0] = k_src[0];
            k_dst[1] = k_src[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half* sq_ptr = sQ  + sg_q * 8u * STRIDE_Q + d_chunk;
            threadgroup const half* sk0    = sKV + (sg_d * 16u + 0u) * STRIDE_KV;
            threadgroup const half* sk1    = sKV + (sg_d * 16u + 8u) * STRIDE_KV;

            #pragma unroll
            for (uint ik = 0; ik < 8u; ++ik) {
                const uint k_off = ik * 8u;
                simdgroup_half8x8 mq, mk0, mk1;
                simdgroup_load(mq,  sq_ptr + k_off, STRIDE_Q,  ulong2(0, 0), false);
                simdgroup_load(mk0, sk0    + k_off, STRIDE_KV, ulong2(0, 0), true);
                simdgroup_load(mk1, sk1    + k_off, STRIDE_KV, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(ms0, mq, mk0, ms0);
                simdgroup_multiply_accumulate(ms1, mq, mk1, ms1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store S [16 x 32] into sS (reusing sh_kv)
        simdgroup_store(ms0, sS + sg_q * 8u * 32u + sg_d * 16u + 0u, 32u, ulong2(0, 0), false);
        simdgroup_store(ms1, sS + sg_q * 8u * 32u + sg_d * 16u + 8u, 32u, ulong2(0, 0), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online Softmax in FP32 (8 threads/row, fast path for unmasked interior tiles!)
        {
            float4 sv = *(threadgroup float4*)(sS + sm_r * 32u + sm_c0) * q_scale;
            const bool m_ok = (sm_m < p.n_tok);
            const bool all_valid = m_ok && (kv0 >= sm_k_start) && (kv0 + 31u <= sm_q_pos);

            if (all_valid) {
                float rmax = max(max(sv.x, sv.y), max(sv.z, sv.w));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 2));
                rmax = max(rmax, simd_shuffle_xor(rmax, 4));

                const float m_old = sM[sm_r];
                const float l_old = sL[sm_r];
                const float m_new = max(m_old, rmax);
                const float rescale = (l_old > 0.0f) ? exp2(m_old - m_new) : 0.0f;

                const float4 pv = exp2(sv - m_new);
                float rsum = (pv.x + pv.y) + (pv.z + pv.w);
                rsum += simd_shuffle_xor(rsum, 1);
                rsum += simd_shuffle_xor(rsum, 2);
                rsum += simd_shuffle_xor(rsum, 4);

                *(threadgroup half4*)(sP + sm_r * STRIDE_P + sm_c0) = half4(pv);
                if (sm_lane8 == 0u) {
                    sM[sm_r] = m_new;
                    sL[sm_r] = l_old * rescale + rsum;
                    sRescale[sm_r] = rescale;
                }
            } else {
                const uint k0 = kv0 + sm_c0 + 0u;
                const uint k1 = kv0 + sm_c0 + 1u;
                const uint k2 = kv0 + sm_c0 + 2u;
                const uint k3 = kv0 + sm_c0 + 3u;
                const bool v0 = m_ok && (k0 >= sm_k_start) && (k0 <= sm_q_pos);
                const bool v1 = m_ok && (k1 >= sm_k_start) && (k1 <= sm_q_pos);
                const bool v2 = m_ok && (k2 >= sm_k_start) && (k2 <= sm_q_pos);
                const bool v3 = m_ok && (k3 >= sm_k_start) && (k3 <= sm_q_pos);

                sv.x = v0 ? sv.x : -3.402823466e38f;
                sv.y = v1 ? sv.y : -3.402823466e38f;
                sv.z = v2 ? sv.z : -3.402823466e38f;
                sv.w = v3 ? sv.w : -3.402823466e38f;

                float rmax = max(max(sv.x, sv.y), max(sv.z, sv.w));
                rmax = max(rmax, simd_shuffle_xor(rmax, 1));
                rmax = max(rmax, simd_shuffle_xor(rmax, 2));
                rmax = max(rmax, simd_shuffle_xor(rmax, 4));

                if (rmax < -1e37f) {
                    *(threadgroup half4*)(sP + sm_r * STRIDE_P + sm_c0) = half4(0.0h);
                    if (sm_lane8 == 0u) sRescale[sm_r] = 1.0f;
                } else {
                    const float m_old = sM[sm_r];
                    const float l_old = sL[sm_r];
                    const float m_new = max(m_old, rmax);
                    const float rescale = (l_old > 0.0f) ? exp2(m_old - m_new) : 0.0f;

                    float4 pv;
                    pv.x = v0 ? exp2(sv.x - m_new) : 0.0f;
                    pv.y = v1 ? exp2(sv.y - m_new) : 0.0f;
                    pv.z = v2 ? exp2(sv.z - m_new) : 0.0f;
                    pv.w = v3 ? exp2(sv.w - m_new) : 0.0f;

                    float rsum = (pv.x + pv.y) + (pv.z + pv.w);
                    rsum += simd_shuffle_xor(rsum, 1);
                    rsum += simd_shuffle_xor(rsum, 2);
                    rsum += simd_shuffle_xor(rsum, 4);

                    *(threadgroup half4*)(sP + sm_r * STRIDE_P + sm_c0) = half4(pv);
                    if (sm_lane8 == 0u) {
                        sM[sm_r] = m_new;
                        sL[sm_r] = l_old * rescale + rsum;
                        sRescale[sm_r] = rescale;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Rescale O accumulators if any row in this SG updated its running max
        {
            bool need_rescale = false;
            #pragma unroll
            for (uint rr = 0; rr < 8u; ++rr) {
                if (sRescale[sg_q * 8u + rr] != 1.0f) need_rescale = true;
            }
            if (need_rescale) {
                threadgroup float* dg = sDiag + sgitg * 64u;
                const uint i0 = simd_lane;
                const uint i1 = simd_lane + 32u;
                dg[i0] = ((i0 >> 3) == (i0 & 7u)) ? sRescale[sg_q * 8u + (i0 >> 3)] : 0.0f;
                dg[i1] = ((i1 >> 3) == (i1 & 7u)) ? sRescale[sg_q * 8u + (i1 >> 3)] : 0.0f;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 m_diag;
                simdgroup_load(m_diag, dg, 8u, ulong2(0, 0), false);
                #pragma unroll
                for (uint d = 0; d < 16u; ++d) {
                    simdgroup_float8x8 tmp;
                    simdgroup_multiply(tmp, m_diag, mo[d]);
                    mo[d] = tmp;
                }
            }
        }

        // 5. Accumulate O += P @ V across 4 chunks of D=64
        #pragma unroll
        for (uint pass = 0; pass < 4u; ++pass) {
            const uint d_chunk = pass * 64u;
            device const uint4* v_src = (device const uint4*)(V_cache + kv_row_off + d_chunk + d_sub);
            threadgroup uint4*  v_dst = (threadgroup uint4*)(sKV + kv_r * STRIDE_KV + d_sub);
            v_dst[0] = v_src[0];
            v_dst[1] = v_src[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup const half* sp_ptr = sP + sg_q * 8u * STRIDE_P;
            const uint d_sg_off = sg_d * 32u;
            const uint o_base   = pass * 4u;

            #pragma unroll
            for (uint ik = 0; ik < 4u; ++ik) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, sp_ptr + ik * 8u, STRIDE_P, ulong2(0, 0), false);
                threadgroup const half* sv_row = sKV + (ik * 8u) * STRIDE_KV + d_sg_off;
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, sv_row + j * 8u, STRIDE_KV, ulong2(0, 0), false);
                    simdgroup_multiply_accumulate(mo[o_base + j], mp, mv, mo[o_base + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 6. Final 1/L normalization + 2-pass coalesced store (reusing dead sh_q [8448 B] for 16x128 float sO [8192 B]!)
    {
        threadgroup float* dg = sDiag + sgitg * 64u;
        const uint i0 = simd_lane;
        const uint i1 = simd_lane + 32u;
        const float l0 = sL[sg_q * 8u + (i0 >> 3)];
        const float l1 = sL[sg_q * 8u + (i1 >> 3)];
        dg[i0] = ((i0 >> 3) == (i0 & 7u)) ? (l0 > 0.0f ? (1.0f / l0) : 0.0f) : 0.0f;
        dg[i1] = ((i1 >> 3) == (i1 & 7u)) ? (l1 > 0.0f ? (1.0f / l1) : 0.0f) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 m_inv_l;
        simdgroup_load(m_inv_l, dg, 8u, ulong2(0, 0), false);
        #pragma unroll
        for (uint d = 0; d < 16u; ++d) {
            simdgroup_float8x8 tmp;
            simdgroup_multiply(tmp, m_inv_l, mo[d]);
            mo[d] = tmp;
        }
    }

    threadgroup float* sO = (threadgroup float*)sh_q; // 16 * 128 floats = 8192 B <= 8448 B
    const uint out_r     = tid >> 3;         // 0..15
    const uint out_d_loc = (tid & 7u) * 16u; // 0, 16, ..., 112
    const uint out_m     = m_base + (out_r >> 1);
    const uint out_hq    = 2u * hk + (out_r & 1u);

    #pragma unroll
    for (uint half_d = 0; half_d < 2u; ++half_d) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // half_d=0 covers pass 0 (0..63) and pass 1 (64..127); half_d=1 covers pass 2 & 3
        const uint p0 = half_d * 2u;
        const uint p1 = p0 + 1u;
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_store(mo[p0 * 4u + j], sO + sg_q * 8u * 128u + (0u  + sg_d * 32u + j * 8u), 128u, ulong2(0, 0), false);
            simdgroup_store(mo[p1 * 4u + j], sO + sg_q * 8u * 128u + (64u + sg_d * 32u + j * 8u), 128u, ulong2(0, 0), false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (out_m < p.n_tok) {
            const uint d_chunk = half_d * 128u;
            device Out4T* dst4 = (device Out4T*)(O + (uint64_t(out_m) * p.n_heads + out_hq) * 256u + d_chunk + out_d_loc);
            threadgroup const float4* src4 = (threadgroup const float4*)(sO + out_r * 128u + out_d_loc);
            dst4[0] = Out4T(src4[0]);
            dst4[1] = Out4T(src4[1]);
            dst4[2] = Out4T(src4[2]);
            dst4[3] = Out4T(src4[3]);
        }
    }
}

// Grid: (n_kv_heads, (n_tok + 7) / 8, 1), TG: (128, 1, 1) — 15552 B TG mem -> 2 TGs/core!
kernel void attention_prefill_mma_f16out(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device half* O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sh_q[528];   // 8448 B
    threadgroup uint4 sh_kv[288];  // 4608 B (32 * 72 halfs)
    threadgroup uint4 sh_p[80];    // 1280 B
    threadgroup float sDiag[256];  // 1024 B
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sRescale[16];
    attention_prefill_mma_impl<half, half4>(Q, K_cache, V_cache, O, p, sh_q, sh_kv, sh_p, sDiag, sM, sL, sRescale, tgpig, tid, simd_lane, sgitg);
}

kernel void attention_prefill_mma_f32out(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint4 sh_q[528];
    threadgroup uint4 sh_kv[288];
    threadgroup uint4 sh_p[80];
    threadgroup float sDiag[256];
    threadgroup float sM[16];
    threadgroup float sL[16];
    threadgroup float sRescale[16];
    attention_prefill_mma_impl<float, float4>(Q, K_cache, V_cache, O, p, sh_q, sh_kv, sh_p, sDiag, sM, sL, sRescale, tgpig, tid, simd_lane, sgitg);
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

// Vectorized float4 -> half4 GeGLU for prefill (4 elements/thread)
kernel void geglu_f32_to_f16(
    device const float4* gate [[buffer(0)]],
    device const float4* up [[buffer(1)]],
    device half4* out [[buffer(2)]],
    constant uint& N4 [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N4) return;
    out[gid] = half4(gelu_tanh4(gate[gid]) * up[gid]);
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

struct QKVPrefillParams {
    uint M;
    uint Nq;
    uint Nk;
    uint Nv;
    uint K;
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
// 8B. Hardware simdgroup_matrix<half, 8, 8> Zero-Copy Quantized GEMM (Prefill)
//     - Tile: BM = 64 (M/tokens), BN = 64 (N/weights), BK = 32
//     - Zero-bank-conflict 8x8 blocked TG memory layout (4096 B/matrix, 0 padding!)
//     - Double-buffered TG memory: 2 x 8192 B = 16384 B (2 TGs/core = 8 SGs/core!)
//     - ONLY ONE threadgroup_barrier per BK=32 step + full load/dequant/MMA overlap!
//     - Direct zero-copy mmap block_q4_K / block_q6_K / block_q8_0, zero redundant reads
//     - Fused Q+K+V prefill MMA (eliminates wave-quantization idle time on K/V!)
//     - Fused 8-SG (256 threads) Gate+Up+GeGLU MMA (shared sX, zero DRAM gate/up!)
// ============================================================================

static inline void swizzle_mn(uint3 tgpig, uint3 gp, thread uint& tm, thread uint& tn) {
    const uint gm = gp.x;
    const uint gn = gp.y;
    const uint lin = tgpig.y * gm + tgpig.x;
    constexpr uint grp_m = 8u;
    const uint m_grp  = lin / (gn * grp_m);
    const uint rem    = lin - m_grp * (gn * grp_m);
    const uint m_span = min(grp_m, gm - m_grp * grp_m);
    tn = rem / m_span;
    tm = m_grp * grp_m + (rem - tn * m_span);
}

static inline void mma_compute_blocked_64x64x32(
    threadgroup const half* sX,
    threadgroup const half* sW,
    uint sg_m, uint sg_n,
    thread simdgroup_float8x8* mc)
{
    simdgroup_half8x8 mx[4];
    simdgroup_half8x8 mw[4];
    threadgroup const half* sx_base = sX + (sg_m * 4u) * 64u;
    threadgroup const half* sw_base = sW + (sg_n * 4u) * 64u;

    #pragma unroll
    for (uint ik = 0; ik < 4u; ++ik) {
        threadgroup const half* sx_k = sx_base + ik * 512u;
        threadgroup const half* sw_k = sw_base + ik * 512u;
        simdgroup_barrier(mem_flags::mem_none);
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            simdgroup_load(mx[i], sx_k + i * 64u, 8u, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_none);
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            simdgroup_load(mw[j], sw_k + j * 64u, 8u, ulong2(0, 0), true);
        }
        simdgroup_barrier(mem_flags::mem_none);
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_multiply_accumulate(mc[i * 4u + j], mx[i], mw[j], mc[i * 4u + j]);
            }
        }
    }
}

static inline void mma_store_tile_64x64(
    thread simdgroup_float8x8* mc,
    threadgroup uint4* shmem,
    device float* Y,
    uint m0, uint n0, uint M, uint N,
    uint sg_m, uint sg_n, uint tid)
{
    if (m0 + 64u <= M && n0 + 64u <= N) {
        device float* C = Y + uint64_t(m0 + sg_m * 32u) * N + (n0 + sg_n * 32u);
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(mc[i * 4u + j], C + uint64_t(i * 8u) * N + j * 8u, N, ulong2(0, 0), false);
            }
        }
    } else {
        // 16384 B shmem holds entire 64x64 float tile directly!
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* stage = (threadgroup float*)shmem;
        #pragma unroll
        for (uint i = 0; i < 4u; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4u; ++j) {
                simdgroup_store(mc[i * 4u + j], stage + (sg_m * 32u + i * 8u) * 64u + sg_n * 32u + j * 8u, 64u, ulong2(0, 0), false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < 4096u; idx += 128u) {
            const uint r = idx >> 6;
            const uint c = idx & 63u;
            if (m0 + r < M && n0 + c < N) {
                Y[uint64_t(m0 + r) * N + (n0 + c)] = stage[idx];
            }
        }
    }
}

// Helper: unpack Q4_K super-block scales + mins in pure registers
struct Q4KScales {
    float d_f;
    float dmin_f;
    uint32_t s_lo;
    uint32_t m_lo;
    uint32_t s_hi;
    uint32_t m_hi;
};

static inline Q4KScales load_q4k_scales(device const block_q4_K& b) {
    Q4KScales out;
    const half2 dd = *(device const half2*)&b.d;
    out.d_f    = float(dd.x);
    out.dmin_f = float(dd.y);
    const uint32_t sc0 = *(device const uint32_t*)(b.scales + 0);
    const uint32_t sc1 = *(device const uint32_t*)(b.scales + 4);
    const uint32_t sc2 = *(device const uint32_t*)(b.scales + 8);
    out.s_lo = sc0 & 0x3F3F3F3Fu;
    out.m_lo = sc1 & 0x3F3F3F3Fu;
    out.s_hi = (sc2 & 0x0F0F0F0Fu) | ((sc0 & 0xC0C0C0C0u) >> 2);
    out.m_hi = ((sc2 >> 4) & 0x0F0F0F0Fu) | ((sc1 & 0xC0C0C0C0u) >> 2);
    return out;
}

static inline void q4k_chunk_params(
    const Q4KScales sc, uint g,
    thread half& dl0, thread half& ml0,
    thread half& dl1, thread half& ml1)
{
    const uint32_t s_pair = (g < 2u) ? (sc.s_lo >> (16u * g)) : (sc.s_hi >> (16u * (g - 2u)));
    const uint32_t m_pair = (g < 2u) ? (sc.m_lo >> (16u * g)) : (sc.m_hi >> (16u * (g - 2u)));
    dl0 = half(sc.d_f    * float(s_pair & 0xFFu));
    ml0 = half(sc.dmin_f * float(m_pair & 0xFFu));
    dl1 = half(sc.d_f    * float((s_pair >> 8) & 0xFFu));
    ml1 = half(sc.dmin_f * float((m_pair >> 8) & 0xFFu));
}

static inline void matmul_q4_k_mma_body(
    device const block_q4_K* W,
    device const half* X,
    device float* Y,
    uint M, uint N, uint K,
    uint m0, uint n0,
    threadgroup uint4* shmem,
    uint tid, uint sgitg)
{
    threadgroup half* sW0 = (threadgroup half*)shmem;
    threadgroup half* sX0 = sW0 + 2048u;
    threadgroup half* sW1 = sW0 + 4096u;
    threadgroup half* sX1 = sW1 + 2048u;

    const uint row     = tid >> 1;   // 0..63
    const uint half_id = tid & 1u;   // 0 or 1
    const uint col_off = half_id * 16u;
    const uint tr      = row >> 3;   // 0..7
    const uint r_in    = row & 7u;   // 0..7
    const uint dst0    = ((half_id * 2u) * 8u + tr) * 64u + r_in * 8u;
    const uint dst1    = dst0 + 512u;

    const uint n_idx = min(n0 + row, N - 1u);
    const uint m_idx = min(m0 + row, M - 1u);
    const uint nb    = K / 256u;
    const uint n_chunks = nb * 4u;

    device const block_q4_K* w_row = W + uint64_t(n_idx) * nb;
    device const half*       x_row = X + uint64_t(m_idx) * K + col_off;

    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            mc[i * 4u + j] = simdgroup_float8x8(0.0f);
        }
    }

    // Prologue: load chunk 0 (ib=0, g=0) Phase 0 into buf 0
    Q4KScales sc = load_q4k_scales(w_row[0]);
    half dl0, ml0, dl1, ml1;
    q4k_chunk_params(sc, 0u, dl0, ml0, dl1, ml1);
    uint4 qv = *(device const uint4*)(w_row[0].qs + col_off);
    {
        const uint4 xv0 = *(device const uint4*)(x_row + 0u);
        const uint4 xv1 = *(device const uint4*)(x_row + 8u);
        *(threadgroup half4*)(sW0 + dst0 + 0u) = fma(half4(as_type<uchar4>(qv.x) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup half4*)(sW0 + dst0 + 4u) = fma(half4(as_type<uchar4>(qv.y) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup half4*)(sW0 + dst1 + 0u) = fma(half4(as_type<uchar4>(qv.z) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup half4*)(sW0 + dst1 + 4u) = fma(half4(as_type<uchar4>(qv.w) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup uint4*)(sX0 + dst0)      = xv0;
        *(threadgroup uint4*)(sX0 + dst1)      = xv1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint k_base = c * 64u;

        // Stage Phase 1 (high nibbles, ZERO device reads for W!) into buf 1 while buf 0 runs MMA
        {
            const uint4 xv2 = *(device const uint4*)(x_row + k_base + 32u);
            const uint4 xv3 = *(device const uint4*)(x_row + k_base + 40u);
            *(threadgroup half4*)(sW1 + dst0 + 0u) = fma(half4(as_type<uchar4>(qv.x) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup half4*)(sW1 + dst0 + 4u) = fma(half4(as_type<uchar4>(qv.y) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup half4*)(sW1 + dst1 + 0u) = fma(half4(as_type<uchar4>(qv.z) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup half4*)(sW1 + dst1 + 4u) = fma(half4(as_type<uchar4>(qv.w) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup uint4*)(sX1 + dst0)      = xv2;
            *(threadgroup uint4*)(sX1 + dst1)      = xv3;
        }

        mma_compute_blocked_64x64x32(sX0, sW0, sg_m, sg_n, mc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage next chunk's Phase 0 into buf 0 while buf 1 runs MMA
        if (c + 1u < n_chunks) {
            const uint cn = c + 1u;
            const uint ib_n = cn >> 2;
            const uint g_n  = cn & 3u;
            if (g_n == 0u) {
                sc = load_q4k_scales(w_row[ib_n]);
            }
            q4k_chunk_params(sc, g_n, dl0, ml0, dl1, ml1);
            qv = *(device const uint4*)(w_row[ib_n].qs + 32u * g_n + col_off);
            const uint kn = cn * 64u;
            const uint4 xv0 = *(device const uint4*)(x_row + kn);
            const uint4 xv1 = *(device const uint4*)(x_row + kn + 8u);
            *(threadgroup half4*)(sW0 + dst0 + 0u) = fma(half4(as_type<uchar4>(qv.x) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup half4*)(sW0 + dst0 + 4u) = fma(half4(as_type<uchar4>(qv.y) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup half4*)(sW0 + dst1 + 0u) = fma(half4(as_type<uchar4>(qv.z) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup half4*)(sW0 + dst1 + 4u) = fma(half4(as_type<uchar4>(qv.w) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup uint4*)(sX0 + dst0)      = xv0;
            *(threadgroup uint4*)(sX0 + dst1)      = xv1;
        }

        mma_compute_blocked_64x64x32(sX1, sW1, sg_m, sg_n, mc);
        if (c + 1u < n_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mma_store_tile_64x64(mc, shmem, Y, m0, n0, M, N, sg_m, sg_n, tid);
}

struct Q6KHalfData {
    half dl0, ml0, dl1, ml1, dl2, ml2, dl3, ml3;
    uchar4 l0_0, l0_1, l0_2, l0_3;
    uchar4 l1_0, l1_1, l1_2, l1_3;
    uchar4 h_0,  h_1,  h_2,  h_3;
};

static inline Q6KHalfData load_q6k_half(device const block_q6_K& b, uint h, uint half_id) {
    Q6KHalfData d;
    const float d_f = float(b.d);
    device const int8_t* sc = b.scales + 8u * h + half_id;
    const float f0 = d_f * float(sc[0]);
    const float f1 = d_f * float(sc[2]);
    const float f2 = d_f * float(sc[4]);
    const float f3 = d_f * float(sc[6]);
    d.dl0 = half(f0); d.ml0 = half(f0 * 32.0f);
    d.dl1 = half(f1); d.ml1 = half(f1 * 32.0f);
    d.dl2 = half(f2); d.ml2 = half(f2 * 32.0f);
    d.dl3 = half(f3); d.ml3 = half(f3 * 32.0f);

    const uint col_off = half_id * 16u;
    const ushort4 ql0_a = *(device const packed_ushort4*)(b.ql + 64u * h + col_off + 0u);
    const ushort4 ql0_b = *(device const packed_ushort4*)(b.ql + 64u * h + col_off + 8u);
    const ushort4 ql1_a = *(device const packed_ushort4*)(b.ql + 64u * h + 32u + col_off + 0u);
    const ushort4 ql1_b = *(device const packed_ushort4*)(b.ql + 64u * h + 32u + col_off + 8u);
    const ushort4 qh_a  = *(device const packed_ushort4*)(b.qh + 32u * h + col_off + 0u);
    const ushort4 qh_b  = *(device const packed_ushort4*)(b.qh + 32u * h + col_off + 8u);

    d.l0_0 = as_type<uchar4>(ql0_a.xy); d.l0_1 = as_type<uchar4>(ql0_a.zw);
    d.l0_2 = as_type<uchar4>(ql0_b.xy); d.l0_3 = as_type<uchar4>(ql0_b.zw);
    d.l1_0 = as_type<uchar4>(ql1_a.xy); d.l1_1 = as_type<uchar4>(ql1_a.zw);
    d.l1_2 = as_type<uchar4>(ql1_b.xy); d.l1_3 = as_type<uchar4>(ql1_b.zw);
    d.h_0  = as_type<uchar4>(qh_a.xy);  d.h_1  = as_type<uchar4>(qh_a.zw);
    d.h_2  = as_type<uchar4>(qh_b.xy);  d.h_3  = as_type<uchar4>(qh_b.zw);
    return d;
}

static inline void matmul_q6_k_mma_body(
    device const block_q6_K* W,
    device const half* X,
    device float* Y,
    uint M, uint N, uint K,
    uint m0, uint n0,
    threadgroup uint4* shmem,
    uint tid, uint sgitg)
{
    threadgroup half* sW0 = (threadgroup half*)shmem;
    threadgroup half* sX0 = sW0 + 2048u;
    threadgroup half* sW1 = sW0 + 4096u;
    threadgroup half* sX1 = sW1 + 2048u;

    const uint row     = tid >> 1;
    const uint half_id = tid & 1u;
    const uint col_off = half_id * 16u;
    const uint tr      = row >> 3;
    const uint r_in    = row & 7u;
    const uint dst0    = ((half_id * 2u) * 8u + tr) * 64u + r_in * 8u;
    const uint dst1    = dst0 + 512u;

    const uint n_idx = min(n0 + row, N - 1u);
    const uint m_idx = min(m0 + row, M - 1u);
    const uint nb    = K / 256u;
    const uint n_halves = nb * 2u;

    device const block_q6_K* w_row = W + uint64_t(n_idx) * nb;
    device const half*       x_row = X + uint64_t(m_idx) * K + col_off;

    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            mc[i * 4u + j] = simdgroup_float8x8(0.0f);
        }
    }

    // Prologue: load half 0, Quarter 0 -> buf 0
    Q6KHalfData qd = load_q6k_half(w_row[0], 0u, half_id);
    {
        const uint4 xv0 = *(device const uint4*)(x_row + 0u);
        const uint4 xv1 = *(device const uint4*)(x_row + 8u);
        *(threadgroup half4*)(sW0 + dst0 + 0u) = fma(half4((qd.l0_0 & 0x0Fu) | ((qd.h_0 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
        *(threadgroup half4*)(sW0 + dst0 + 4u) = fma(half4((qd.l0_1 & 0x0Fu) | ((qd.h_1 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
        *(threadgroup half4*)(sW0 + dst1 + 0u) = fma(half4((qd.l0_2 & 0x0Fu) | ((qd.h_2 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
        *(threadgroup half4*)(sW0 + dst1 + 4u) = fma(half4((qd.l0_3 & 0x0Fu) | ((qd.h_3 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
        *(threadgroup uint4*)(sX0 + dst0)      = xv0;
        *(threadgroup uint4*)(sX0 + dst1)      = xv1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < n_halves; ++c) {
        const uint k_base = c * 128u;

        // Stage Q1 -> buf 1, run MMA on Q0 (buf 0)
        {
            const uint4 xv0 = *(device const uint4*)(x_row + k_base + 32u);
            const uint4 xv1 = *(device const uint4*)(x_row + k_base + 40u);
            *(threadgroup half4*)(sW1 + dst0 + 0u) = fma(half4((qd.l1_0 & 0x0Fu) | ((qd.h_0 & 0x0Cu) << 2)), half4(qd.dl1), half4(-qd.ml1));
            *(threadgroup half4*)(sW1 + dst0 + 4u) = fma(half4((qd.l1_1 & 0x0Fu) | ((qd.h_1 & 0x0Cu) << 2)), half4(qd.dl1), half4(-qd.ml1));
            *(threadgroup half4*)(sW1 + dst1 + 0u) = fma(half4((qd.l1_2 & 0x0Fu) | ((qd.h_2 & 0x0Cu) << 2)), half4(qd.dl1), half4(-qd.ml1));
            *(threadgroup half4*)(sW1 + dst1 + 4u) = fma(half4((qd.l1_3 & 0x0Fu) | ((qd.h_3 & 0x0Cu) << 2)), half4(qd.dl1), half4(-qd.ml1));
            *(threadgroup uint4*)(sX1 + dst0)      = xv0;
            *(threadgroup uint4*)(sX1 + dst1)      = xv1;
        }
        mma_compute_blocked_64x64x32(sX0, sW0, sg_m, sg_n, mc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage Q2 -> buf 0, run MMA on Q1 (buf 1)
        {
            const uint4 xv0 = *(device const uint4*)(x_row + k_base + 64u);
            const uint4 xv1 = *(device const uint4*)(x_row + k_base + 72u);
            *(threadgroup half4*)(sW0 + dst0 + 0u) = fma(half4((qd.l0_0 >> 4) | (qd.h_0 & 0x30u)), half4(qd.dl2), half4(-qd.ml2));
            *(threadgroup half4*)(sW0 + dst0 + 4u) = fma(half4((qd.l0_1 >> 4) | (qd.h_1 & 0x30u)), half4(qd.dl2), half4(-qd.ml2));
            *(threadgroup half4*)(sW0 + dst1 + 0u) = fma(half4((qd.l0_2 >> 4) | (qd.h_2 & 0x30u)), half4(qd.dl2), half4(-qd.ml2));
            *(threadgroup half4*)(sW0 + dst1 + 4u) = fma(half4((qd.l0_3 >> 4) | (qd.h_3 & 0x30u)), half4(qd.dl2), half4(-qd.ml2));
            *(threadgroup uint4*)(sX0 + dst0)      = xv0;
            *(threadgroup uint4*)(sX0 + dst1)      = xv1;
        }
        mma_compute_blocked_64x64x32(sX1, sW1, sg_m, sg_n, mc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage Q3 -> buf 1, run MMA on Q2 (buf 0)
        {
            const uint4 xv0 = *(device const uint4*)(x_row + k_base + 96u);
            const uint4 xv1 = *(device const uint4*)(x_row + k_base + 104u);
            *(threadgroup half4*)(sW1 + dst0 + 0u) = fma(half4((qd.l1_0 >> 4) | ((qd.h_0 & 0xC0u) >> 2)), half4(qd.dl3), half4(-qd.ml3));
            *(threadgroup half4*)(sW1 + dst0 + 4u) = fma(half4((qd.l1_1 >> 4) | ((qd.h_1 & 0xC0u) >> 2)), half4(qd.dl3), half4(-qd.ml3));
            *(threadgroup half4*)(sW1 + dst1 + 0u) = fma(half4((qd.l1_2 >> 4) | ((qd.h_2 & 0xC0u) >> 2)), half4(qd.dl3), half4(-qd.ml3));
            *(threadgroup half4*)(sW1 + dst1 + 4u) = fma(half4((qd.l1_3 >> 4) | ((qd.h_3 & 0xC0u) >> 2)), half4(qd.dl3), half4(-qd.ml3));
            *(threadgroup uint4*)(sX1 + dst0)      = xv0;
            *(threadgroup uint4*)(sX1 + dst1)      = xv1;
        }
        mma_compute_blocked_64x64x32(sX0, sW0, sg_m, sg_n, mc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Stage next half's Q0 -> buf 0, run MMA on Q3 (buf 1)
        if (c + 1u < n_halves) {
            const uint cn = c + 1u;
            qd = load_q6k_half(w_row[cn >> 1], cn & 1u, half_id);
            const uint kn = cn * 128u;
            const uint4 xv0 = *(device const uint4*)(x_row + kn);
            const uint4 xv1 = *(device const uint4*)(x_row + kn + 8u);
            *(threadgroup half4*)(sW0 + dst0 + 0u) = fma(half4((qd.l0_0 & 0x0Fu) | ((qd.h_0 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
            *(threadgroup half4*)(sW0 + dst0 + 4u) = fma(half4((qd.l0_1 & 0x0Fu) | ((qd.h_1 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
            *(threadgroup half4*)(sW0 + dst1 + 0u) = fma(half4((qd.l0_2 & 0x0Fu) | ((qd.h_2 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
            *(threadgroup half4*)(sW0 + dst1 + 4u) = fma(half4((qd.l0_3 & 0x0Fu) | ((qd.h_3 & 0x03u) << 4)), half4(qd.dl0), half4(-qd.ml0));
            *(threadgroup uint4*)(sX0 + dst0)      = xv0;
            *(threadgroup uint4*)(sX0 + dst1)      = xv1;
        }
        mma_compute_blocked_64x64x32(sX1, sW1, sg_m, sg_n, mc);
        if (c + 1u < n_halves) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mma_store_tile_64x64(mc, shmem, Y, m0, n0, M, N, sg_m, sg_n, tid);
}

static inline void matmul_q8_0_mma_body(
    device const block_q8_0* W,
    device const half* X,
    device float* Y,
    uint M, uint N, uint K,
    uint m0, uint n0,
    threadgroup uint4* shmem,
    uint tid, uint sgitg)
{
    threadgroup half* sBase = (threadgroup half*)shmem;

    const uint row     = tid >> 1;
    const uint half_id = tid & 1u;
    const uint col_off = half_id * 16u;
    const uint tr      = row >> 3;
    const uint r_in    = row & 7u;
    const uint dst0    = ((half_id * 2u) * 8u + tr) * 64u + r_in * 8u;
    const uint dst1    = dst0 + 512u;

    const uint n_idx = min(n0 + row, N - 1u);
    const uint m_idx = min(m0 + row, M - 1u);
    const uint nb    = K / 32u;

    device const block_q8_0* w_row = W + uint64_t(n_idx) * nb;
    device const half*       x_row = X + uint64_t(m_idx) * K + col_off;

    const uint sg_m = sgitg >> 1;
    const uint sg_n = sgitg & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            mc[i * 4u + j] = simdgroup_float8x8(0.0f);
        }
    }

    // Prologue: load block 0 into buf 0
    {
        device const block_q8_0& b = w_row[0];
        const half d = b.d;
        const ushort4 u0 = *(device const packed_ushort4*)(b.qs + col_off + 0u);
        const ushort4 u1 = *(device const packed_ushort4*)(b.qs + col_off + 8u);
        const uint4 xv0 = *(device const uint4*)(x_row + 0u);
        const uint4 xv1 = *(device const uint4*)(x_row + 8u);
        *(threadgroup half4*)(sBase + dst0 + 0u)        = half4(as_type<char4>(u0.xy)) * d;
        *(threadgroup half4*)(sBase + dst0 + 4u)        = half4(as_type<char4>(u0.zw)) * d;
        *(threadgroup half4*)(sBase + dst1 + 0u)        = half4(as_type<char4>(u1.xy)) * d;
        *(threadgroup half4*)(sBase + dst1 + 4u)        = half4(as_type<char4>(u1.zw)) * d;
        *(threadgroup uint4*)(sBase + 2048u + dst0)     = xv0;
        *(threadgroup uint4*)(sBase + 2048u + dst1)     = xv1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ib = 0u; ib < nb; ++ib) {
        const uint cur = ib & 1u;
        const uint nxt = cur ^ 1u;
        threadgroup half* sW_cur = sBase + cur * 4096u;
        threadgroup half* sX_cur = sW_cur + 2048u;

        if (ib + 1u < nb) {
            threadgroup half* sW_nxt = sBase + nxt * 4096u;
            threadgroup half* sX_nxt = sW_nxt + 2048u;
            device const block_q8_0& b = w_row[ib + 1u];
            const half d = b.d;
            const ushort4 u0 = *(device const packed_ushort4*)(b.qs + col_off + 0u);
            const ushort4 u1 = *(device const packed_ushort4*)(b.qs + col_off + 8u);
            const uint kn = (ib + 1u) * 32u;
            const uint4 xv0 = *(device const uint4*)(x_row + kn);
            const uint4 xv1 = *(device const uint4*)(x_row + kn + 8u);
            *(threadgroup half4*)(sW_nxt + dst0 + 0u) = half4(as_type<char4>(u0.xy)) * d;
            *(threadgroup half4*)(sW_nxt + dst0 + 4u) = half4(as_type<char4>(u0.zw)) * d;
            *(threadgroup half4*)(sW_nxt + dst1 + 0u) = half4(as_type<char4>(u1.xy)) * d;
            *(threadgroup half4*)(sW_nxt + dst1 + 4u) = half4(as_type<char4>(u1.zw)) * d;
            *(threadgroup uint4*)(sX_nxt + dst0)      = xv0;
            *(threadgroup uint4*)(sX_nxt + dst1)      = xv1;
        }

        mma_compute_blocked_64x64x32(sX_cur, sW_cur, sg_m, sg_n, mc);

        if (ib + 1u < nb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mma_store_tile_64x64(mc, shmem, Y, m0, n0, M, N, sg_m, sg_n, tid);
}

// Standalone MMA GEMM: Grid ((M+63)/64, (N+63)/64, 1), TG (128, 1, 1)
kernel void matmul_q4_k_mma(
    device const block_q4_K* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n0 = tn * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup uint4 shmem[1024]; // 16384 B exact (2 stages x 8192 B)
    matmul_q4_k_mma_body(W, X, Y, p.M, p.N, p.K, m0, n0, shmem, tid, sgitg);
}

kernel void matmul_q6_k_mma(
    device const block_q6_K* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n0 = tn * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup uint4 shmem[1024]; // 16384 B exact
    matmul_q6_k_mma_body(W, X, Y, p.M, p.N, p.K, m0, n0, shmem, tid, sgitg);
}

kernel void matmul_q8_0_mma(
    device const block_q8_0* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n0 = tn * 64u;
    if (m0 >= p.M || n0 >= p.N) return;
    threadgroup uint4 shmem[1024]; // 16384 B exact
    matmul_q8_0_mma_body(W, X, Y, p.M, p.N, p.K, m0, n0, shmem, tid, sgitg);
}

// ============================================================================
// 8C. Fused Prefill Q + K + V MMA Projections (eliminates K/V wave under-fill!)
//     Grid: ((M + 63) / 64, (Nq + Nk + Nv + 63) / 64, 1), TG: (128, 1, 1)
// ============================================================================

kernel void matmul_qkv_q4_k_mma(
    device const block_q4_K* Wq [[buffer(0)]],
    device const block_q4_K* Wk [[buffer(1)]],
    device const block_q4_K* Wv [[buffer(2)]],
    device const half* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant QKVPrefillParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n_g = tn * 64u;
    if (m0 >= p.M) return;
    threadgroup uint4 shmem[1024];
    if (n_g < p.Nq) {
        matmul_q4_k_mma_body(Wq, X, Q, p.M, p.Nq, p.K, m0, n_g, shmem, tid, sgitg);
    } else if (n_g < p.Nq + p.Nk) {
        matmul_q4_k_mma_body(Wk, X, K_out, p.M, p.Nk, p.K, m0, n_g - p.Nq, shmem, tid, sgitg);
    } else if (n_g < p.Nq + p.Nk + p.Nv) {
        matmul_q4_k_mma_body(Wv, X, V_out, p.M, p.Nv, p.K, m0, n_g - p.Nq - p.Nk, shmem, tid, sgitg);
    }
}

kernel void matmul_qkv_q4k_q6k_mma(
    device const block_q4_K* Wq [[buffer(0)]],
    device const block_q4_K* Wk [[buffer(1)]],
    device const block_q6_K* Wv [[buffer(2)]],
    device const half* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant QKVPrefillParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n_g = tn * 64u;
    if (m0 >= p.M) return;
    threadgroup uint4 shmem[1024];
    if (n_g < p.Nq) {
        matmul_q4_k_mma_body(Wq, X, Q, p.M, p.Nq, p.K, m0, n_g, shmem, tid, sgitg);
    } else if (n_g < p.Nq + p.Nk) {
        matmul_q4_k_mma_body(Wk, X, K_out, p.M, p.Nk, p.K, m0, n_g - p.Nq, shmem, tid, sgitg);
    } else if (n_g < p.Nq + p.Nk + p.Nv) {
        matmul_q6_k_mma_body(Wv, X, V_out, p.M, p.Nv, p.K, m0, n_g - p.Nq - p.Nk, shmem, tid, sgitg);
    }
}

kernel void matmul_qkv_q8_0_mma(
    device const block_q8_0* Wq [[buffer(0)]],
    device const block_q8_0* Wk [[buffer(1)]],
    device const block_q8_0* Wv [[buffer(2)]],
    device const half* X [[buffer(3)]],
    device float* Q [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant QKVPrefillParams& p [[buffer(7)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n_g = tn * 64u;
    if (m0 >= p.M) return;
    threadgroup uint4 shmem[1024];
    if (n_g < p.Nq) {
        matmul_q8_0_mma_body(Wq, X, Q, p.M, p.Nq, p.K, m0, n_g, shmem, tid, sgitg);
    } else if (n_g < p.Nq + p.Nk) {
        matmul_q8_0_mma_body(Wk, X, K_out, p.M, p.Nk, p.K, m0, n_g - p.Nq, shmem, tid, sgitg);
    } else if (n_g < p.Nq + p.Nk + p.Nv) {
        matmul_q8_0_mma_body(Wv, X, V_out, p.M, p.Nv, p.K, m0, n_g - p.Nq - p.Nk, shmem, tid, sgitg);
    }
}

// ============================================================================
// 8D. Fused 8-Simdgroup Prefill Gate + Up + GeGLU MMA (writes FP16 directly!)
//     - 256 threads (8 SGs): SGs 0..3 compute gate, SGs 4..7 compute up
//     - Shared sX in TG memory -> 2x lower X bandwidth & 1 uint4 load/thread!
//     - Double-buffered 2 x 12288 B = 24576 B (< 32768 B, 8 SGs/core)
//     - Epilogue fuses GeGLU in TG memory -> ZERO gate/up DRAM writes, ZERO geglu dispatch!
//     Grid: ((M + 63) / 64, (N + 63) / 64, 1), TG: (256, 1, 1)
// ============================================================================

static inline void mma_store_geglu_f16_64x64(
    thread simdgroup_float8x8* mc,
    threadgroup uint4* shmem,
    device half* Y_half,
    uint m0, uint n0, uint M, uint N,
    uint is_up, uint sg_m, uint sg_n, uint tid)
{
    // Stage 32x64 floats for gate (8192 B) + 32x64 floats for up (8192 B) = 16384 B <= 24576 B
    threadgroup float* stage_g  = (threadgroup float*)shmem;
    threadgroup float* stage_u  = stage_g + 2048u;
    threadgroup float* my_stage = is_up ? stage_u : stage_g;

    const uint r  = tid >> 3;        // 0..31
    const uint c8 = (tid & 7u) * 8u; // 0, 8, ..., 56

    #pragma unroll
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_m == half_m) {
            #pragma unroll
            for (uint i = 0; i < 4u; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4u; ++j) {
                    simdgroup_store(mc[i * 4u + j], my_stage + (i * 8u) * 64u + sg_n * 32u + j * 8u, 64u, ulong2(0, 0), false);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint gm = m0 + half_m * 32u + r;
        if (gm < M && n0 + c8 < N) {
            const uint idx = r * 64u + c8;
            const float4 g0 = *(threadgroup float4*)(stage_g + idx + 0u);
            const float4 g1 = *(threadgroup float4*)(stage_g + idx + 4u);
            const float4 u0 = *(threadgroup float4*)(stage_u + idx + 0u);
            const float4 u1 = *(threadgroup float4*)(stage_u + idx + 4u);
            const half4 r0 = half4(gelu_tanh4(g0) * u0);
            const half4 r1 = half4(gelu_tanh4(g1) * u1);
            device half* dst = Y_half + uint64_t(gm) * N + n0 + c8;
            *(device half4*)(dst + 0u) = r0;
            *(device half4*)(dst + 4u) = r1;
        }
    }
}

kernel void matmul_gate_up_geglu_q4_k_mma(
    device const block_q4_K* W_gate [[buffer(0)]],
    device const block_q4_K* W_up [[buffer(1)]],
    device const half* X [[buffer(2)]],
    device half* Y_half [[buffer(3)]],
    constant MatmulParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n0 = tn * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    // 24576 B = 1536 * 16B: 2 stages x (sX[2048] + sWg[2048] + sWu[2048]) halfs
    threadgroup uint4 shmem[1536];
    threadgroup half* sX0 = (threadgroup half*)shmem;
    threadgroup half* sX1 = sX0 + 6144u;

    const uint is_up  = sgitg >> 2;  // 0 = gate (SGs 0..3), 1 = up (SGs 4..7)
    const uint sg_loc = sgitg & 3u;
    const uint sg_m   = sg_loc >> 1;
    const uint sg_n   = sg_loc & 1u;

    const uint w_stage_off = is_up ? 4096u : 2048u;
    threadgroup half* sW0 = sX0 + w_stage_off;
    threadgroup half* sW1 = sX1 + w_stage_off;

    // W loader: 128 threads per matrix (gate & up run identically in parallel!)
    const uint wtid    = tid & 127u;
    const uint w_row_i = wtid >> 1;
    const uint w_half  = wtid & 1u;
    const uint w_col   = w_half * 16u;
    const uint w_dst0  = ((w_half * 2u) * 8u + (w_row_i >> 3)) * 64u + (w_row_i & 7u) * 8u;
    const uint w_dst1  = w_dst0 + 512u;

    // X loader: all 256 threads load 64x32 halfs = 1 uint4 (8 halfs) per thread!
    const uint x_row_i = tid >> 2;
    const uint x_q4    = tid & 3u;
    const uint x_dst   = (x_q4 * 8u + (x_row_i >> 3)) * 64u + (x_row_i & 7u) * 8u;

    const uint nb       = p.K / 256u;
    const uint n_chunks = nb * 4u;
    const uint n_idx    = min(n0 + w_row_i, p.N - 1u);
    const uint m_idx    = min(m0 + x_row_i, p.M - 1u);

    device const block_q4_K* w_row = (is_up ? W_up : W_gate) + uint64_t(n_idx) * nb;
    device const half*       x_row = X + uint64_t(m_idx) * p.K + x_q4 * 8u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            mc[i * 4u + j] = simdgroup_float8x8(0.0f);
        }
    }

    // Prologue: chunk 0 Phase 0 -> buf 0
    Q4KScales sc = load_q4k_scales(w_row[0]);
    half dl0, ml0, dl1, ml1;
    q4k_chunk_params(sc, 0u, dl0, ml0, dl1, ml1);
    uint4 qv = *(device const uint4*)(w_row[0].qs + w_col);
    {
        const uint4 xv = *(device const uint4*)(x_row + 0u);
        *(threadgroup half4*)(sW0 + w_dst0 + 0u) = fma(half4(as_type<uchar4>(qv.x) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup half4*)(sW0 + w_dst0 + 4u) = fma(half4(as_type<uchar4>(qv.y) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup half4*)(sW0 + w_dst1 + 0u) = fma(half4(as_type<uchar4>(qv.z) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup half4*)(sW0 + w_dst1 + 4u) = fma(half4(as_type<uchar4>(qv.w) & 0x0Fu), half4(dl0), half4(-ml0));
        *(threadgroup uint4*)(sX0 + x_dst)       = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < n_chunks; ++c) {
        const uint k_base = c * 64u;

        // Phase 1 -> buf 1 while buf 0 computes
        {
            const uint4 xv = *(device const uint4*)(x_row + k_base + 32u);
            *(threadgroup half4*)(sW1 + w_dst0 + 0u) = fma(half4(as_type<uchar4>(qv.x) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup half4*)(sW1 + w_dst0 + 4u) = fma(half4(as_type<uchar4>(qv.y) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup half4*)(sW1 + w_dst1 + 0u) = fma(half4(as_type<uchar4>(qv.z) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup half4*)(sW1 + w_dst1 + 4u) = fma(half4(as_type<uchar4>(qv.w) >> 4), half4(dl1), half4(-ml1));
            *(threadgroup uint4*)(sX1 + x_dst)       = xv;
        }
        mma_compute_blocked_64x64x32(sX0, sW0, sg_m, sg_n, mc);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Next chunk Phase 0 -> buf 0 while buf 1 computes
        if (c + 1u < n_chunks) {
            const uint cn = c + 1u;
            const uint ib_n = cn >> 2;
            const uint g_n  = cn & 3u;
            if (g_n == 0u) {
                sc = load_q4k_scales(w_row[ib_n]);
            }
            q4k_chunk_params(sc, g_n, dl0, ml0, dl1, ml1);
            qv = *(device const uint4*)(w_row[ib_n].qs + 32u * g_n + w_col);
            const uint4 xv = *(device const uint4*)(x_row + cn * 64u);
            *(threadgroup half4*)(sW0 + w_dst0 + 0u) = fma(half4(as_type<uchar4>(qv.x) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup half4*)(sW0 + w_dst0 + 4u) = fma(half4(as_type<uchar4>(qv.y) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup half4*)(sW0 + w_dst1 + 0u) = fma(half4(as_type<uchar4>(qv.z) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup half4*)(sW0 + w_dst1 + 4u) = fma(half4(as_type<uchar4>(qv.w) & 0x0Fu), half4(dl0), half4(-ml0));
            *(threadgroup uint4*)(sX0 + x_dst)       = xv;
        }
        mma_compute_blocked_64x64x32(sX1, sW1, sg_m, sg_n, mc);
        if (c + 1u < n_chunks) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mma_store_geglu_f16_64x64(mc, shmem, Y_half, m0, n0, p.M, p.N, is_up, sg_m, sg_n, tid);
}

kernel void matmul_gate_up_geglu_q8_0_mma(
    device const block_q8_0* W_gate [[buffer(0)]],
    device const block_q8_0* W_up [[buffer(1)]],
    device const half* X [[buffer(2)]],
    device half* Y_half [[buffer(3)]],
    constant MatmulParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 gp [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]])
{
    uint tm, tn;
    swizzle_mn(tgpig, gp, tm, tn);
    const uint m0 = tm * 64u;
    const uint n0 = tn * 64u;
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup uint4 shmem[1536];
    threadgroup half* sBase = (threadgroup half*)shmem;

    const uint is_up  = sgitg >> 2;
    const uint sg_loc = sgitg & 3u;
    const uint sg_m   = sg_loc >> 1;
    const uint sg_n   = sg_loc & 1u;
    const uint w_stage_off = is_up ? 4096u : 2048u;

    const uint wtid    = tid & 127u;
    const uint w_row_i = wtid >> 1;
    const uint w_half  = wtid & 1u;
    const uint w_col   = w_half * 16u;
    const uint w_dst0  = ((w_half * 2u) * 8u + (w_row_i >> 3)) * 64u + (w_row_i & 7u) * 8u;
    const uint w_dst1  = w_dst0 + 512u;

    const uint x_row_i = tid >> 2;
    const uint x_q4    = tid & 3u;
    const uint x_dst   = (x_q4 * 8u + (x_row_i >> 3)) * 64u + (x_row_i & 7u) * 8u;

    const uint nb    = p.K / 32u;
    const uint n_idx = min(n0 + w_row_i, p.N - 1u);
    const uint m_idx = min(m0 + x_row_i, p.M - 1u);

    device const block_q8_0* w_row = (is_up ? W_up : W_gate) + uint64_t(n_idx) * nb;
    device const half*       x_row = X + uint64_t(m_idx) * p.K + x_q4 * 8u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4u; ++j) {
            mc[i * 4u + j] = simdgroup_float8x8(0.0f);
        }
    }

    // Prologue: block 0 -> buf 0
    {
        device const block_q8_0& b = w_row[0];
        const half d = b.d;
        const ushort4 u0 = *(device const packed_ushort4*)(b.qs + w_col + 0u);
        const ushort4 u1 = *(device const packed_ushort4*)(b.qs + w_col + 8u);
        const uint4 xv = *(device const uint4*)(x_row + 0u);
        *(threadgroup half4*)(sBase + w_stage_off + w_dst0 + 0u) = half4(as_type<char4>(u0.xy)) * d;
        *(threadgroup half4*)(sBase + w_stage_off + w_dst0 + 4u) = half4(as_type<char4>(u0.zw)) * d;
        *(threadgroup half4*)(sBase + w_stage_off + w_dst1 + 0u) = half4(as_type<char4>(u1.xy)) * d;
        *(threadgroup half4*)(sBase + w_stage_off + w_dst1 + 4u) = half4(as_type<char4>(u1.zw)) * d;
        *(threadgroup uint4*)(sBase + x_dst)                     = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ib = 0u; ib < nb; ++ib) {
        const uint cur = ib & 1u;
        const uint nxt = cur ^ 1u;
        threadgroup half* sX_cur = sBase + cur * 6144u;
        threadgroup half* sW_cur = sX_cur + w_stage_off;

        if (ib + 1u < nb) {
            threadgroup half* sX_nxt = sBase + nxt * 6144u;
            threadgroup half* sW_nxt = sX_nxt + w_stage_off;
            device const block_q8_0& b = w_row[ib + 1u];
            const half d = b.d;
            const ushort4 u0 = *(device const packed_ushort4*)(b.qs + w_col + 0u);
            const ushort4 u1 = *(device const packed_ushort4*)(b.qs + w_col + 8u);
            const uint4 xv = *(device const uint4*)(x_row + (ib + 1u) * 32u);
            *(threadgroup half4*)(sW_nxt + w_dst0 + 0u) = half4(as_type<char4>(u0.xy)) * d;
            *(threadgroup half4*)(sW_nxt + w_dst0 + 4u) = half4(as_type<char4>(u0.zw)) * d;
            *(threadgroup half4*)(sW_nxt + w_dst1 + 0u) = half4(as_type<char4>(u1.xy)) * d;
            *(threadgroup half4*)(sW_nxt + w_dst1 + 4u) = half4(as_type<char4>(u1.zw)) * d;
            *(threadgroup uint4*)(sX_nxt + x_dst)       = xv;
        }

        mma_compute_blocked_64x64x32(sX_cur, sW_cur, sg_m, sg_n, mc);

        if (ib + 1u < nb) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    mma_store_geglu_f16_64x64(mc, shmem, Y_half, m0, n0, p.M, p.N, is_up, sg_m, sg_n, tid);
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
