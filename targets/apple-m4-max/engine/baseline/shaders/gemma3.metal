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

static inline void get_scale_min_k4(int j, device const uint8_t* q,
                                    thread uint8_t& sc, thread uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

// ============================================================================
// 1. Token Embedding Lookup + Scaling by sqrt(hidden_size)
// ============================================================================

struct EmbedParams {
    uint n_tok;
    uint K;       // hidden_size = 2560
    float scale;  // sqrt(2560.0f)
};

// Grid: (K / 256, n_tok, 1), TG: (32, 1, 1)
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
    const uint is = tid >> 4; // 0 for tid=0..15, 1 for tid=16..31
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

// Grid: (K / 32, n_tok, 1), TG: (32, 1, 1)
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
// 2. RMSNorm (F32, +1.0 already folded in GGUF weights) & Residual Add
// ============================================================================

struct RMSNormParams {
    uint D;
    float eps;
};

// Grid: (n_rows, 1, 1), TG: (256, 1, 1)
// Safe for in-place (out == x)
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
    device const float* row_in = x + tgpig * p.D;
    device float* row_out = out + tgpig * p.D;

    float sum_sq = 0.0f;
    for (uint i = tid; i < p.D; i += 256) {
        float v = row_in[i];
        sum_sq += v * v;
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[8];
    if (simd_lane == 0) {
        shared[simd_id] = sum_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total = 0.0f;
    if (simd_id == 0) {
        float v = (simd_lane < 8) ? shared[simd_lane] : 0.0f;
        total = simd_sum(v);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared[0];
    for (uint i = tid; i < p.D; i += 256) {
        row_out[i] = (row_in[i] * inv_rms) * w[i];
    }
}

kernel void add_f32(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < N) {
        out[gid] = a[gid] + b[gid];
    }
}

// ============================================================================
// 3. NeoX RoPE (In-Place, half-split pairs (d, d + head_dim/2))
// ============================================================================

struct RopeParams {
    uint start_pos;
    uint n_heads;
    uint head_dim;
    float freq_base;
    float freq_scale;
};

// Grid: (n_heads, n_tok, 1), TG: (head_dim / 2, 1, 1)
kernel void rope_neox_f32(
    device float* x [[buffer(0)]],
    constant RopeParams& p [[buffer(1)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint h = tgpig.x;
    const uint m = tgpig.y;
    const uint half_dim = p.head_dim / 2;
    if (tid >= half_dim) return;

    const uint pos = p.start_pos + m;
    const float inv_freq = precise::pow(p.freq_base, -float(2 * tid) / float(p.head_dim));
    const float theta = float(pos) * inv_freq * p.freq_scale;
    const float c = precise::cos(theta);
    const float s = precise::sin(theta);

    device float* head_ptr = x + (m * p.n_heads + h) * p.head_dim;
    const float x0 = head_ptr[tid];
    const float x1 = head_ptr[tid + half_dim];
    head_ptr[tid]            = x0 * c - x1 * s;
    head_ptr[tid + half_dim] = x0 * s + x1 * c;
}

// ============================================================================
// 4. KV Cache Store (FP32 -> FP16)
// ============================================================================

struct KVStoreParams {
    uint start_pos;
    uint n_tok;
    uint kv_dim; // n_kv_heads * head_dim = 1024
};

kernel void kv_cache_store_f16(
    device const float* K_in [[buffer(0)]],
    device const float* V_in [[buffer(1)]],
    device half* K_cache [[buffer(2)]],
    device half* V_cache [[buffer(3)]],
    constant KVStoreParams& p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint idx = gid.x;
    const uint m   = gid.y;
    if (idx >= p.kv_dim || m >= p.n_tok) return;

    const uint src_off = m * p.kv_dim + idx;
    const uint dst_off = (p.start_pos + m) * p.kv_dim + idx;
    K_cache[dst_off] = half(K_in[src_off]);
    V_cache[dst_off] = half(V_in[src_off]);
}

// ============================================================================
// 5. Online-Softmax GQA Attention (Causal + Sliding Window)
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

// Grid: (n_heads, n_tok, 1), TG: (256, 1, 1)
kernel void attention_gqa_f32(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant AttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint hq = tgpig.x;
    const uint m  = tgpig.y;
    const uint hk = hq / (p.n_heads / p.n_kv_heads);
    const uint q_pos = p.start_pos + m;

    const uint k_start = (p.sliding_window > 0 && q_pos >= p.sliding_window)
                         ? (q_pos - p.sliding_window + 1)
                         : 0;
    const uint k_end = q_pos;

    const float q_val = Q[(m * p.n_heads + hq) * p.head_dim + tid] * p.scale;

    threadgroup float tg_sum[8];
    threadgroup float tg_score;

    float max_score = -INFINITY;
    float sum_exp = 0.0f;
    float out_acc = 0.0f;

    const uint kv_stride = p.n_kv_heads * p.head_dim;
    const uint hk_off = hk * p.head_dim + tid;

    for (uint pos = k_start; pos <= k_end; ++pos) {
        const uint kv_idx = pos * kv_stride + hk_off;
        const float k_val = float(K_cache[kv_idx]);
        float partial = simd_sum(q_val * k_val);
        if (simd_lane == 0) {
            tg_sum[simd_id] = partial;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0) {
            float v = (simd_lane < 8) ? tg_sum[simd_lane] : 0.0f;
            float total = simd_sum(v);
            if (simd_lane == 0) {
                tg_score = total;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float score = tg_score;
        const float new_max = max(max_score, score);
        const float rescale = (pos == k_start) ? 0.0f : exp(max_score - new_max);
        const float w = exp(score - new_max);
        sum_exp = sum_exp * rescale + w;

        const float v_val = float(V_cache[kv_idx]);
        out_acc = out_acc * rescale + w * v_val;
        max_score = new_max;
    }

    O[(m * p.n_heads + hq) * p.head_dim + tid] = out_acc / sum_exp;
}

// ============================================================================
// 6. GeGLU Activation (gelu_pytorch_tanh(gate) * up)
// ============================================================================

kernel void geglu_f32(
    device const float* gate [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& N [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= N) return;
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    constexpr float GELU_COEF_A    = 0.044715f;
    const float x = gate[gid];
    const float inner = clamp(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x), -15.0f, 15.0f);
    const float g = 0.5f * x * (1.0f + precise::tanh(inner));
    out[gid] = g * up[gid];
}

// ============================================================================
// 7. Quantized Matrix Multiply Kernels (Q4_K, Q6_K, Q8_0)
//    - Single-token decode (M = 1): 4 simdgroups/TG = 4 output rows/TG
//    - Batched prefill (M > 1):     4 simdgroups/TG, each handles up to 8 tokens
// ============================================================================

struct MatmulParams {
    uint M; // batch/seq tokens
    uint N; // output features (rows of W)
    uint K; // input features (cols of W, multiple of 256)
};

// --- Q4_K Decode (M == 1) ---
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1)
kernel void matvec_q4_k(
    device const block_q4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;

    const uint nb = p.K / 256;
    device const block_q4_K* w_row = W + row * nb;
    float acc = 0.0f;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q4_K& b = w_row[ib];
        const float d    = float(b.d);
        const float dmin = float(b.dmin);
        const uint k_base = ib * 256;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * g + 0, b.scales, sc0, m0);
            get_scale_min_k4(2 * g + 1, b.scales, sc1, m1);

            const float d0 = d * float(sc0);
            const float min0 = dmin * float(m0);
            const float d1 = d * float(sc1);
            const float min1 = dmin * float(m1);

            const uint8_t q = b.qs[32 * g + simd_lane];
            const float w0 = d0 * float(q & 0x0F) - min0;
            const float w1 = d1 * float(q >> 4)   - min1;

            const uint x_off = k_base + 64 * g + simd_lane;
            acc += w0 * X[x_off] + w1 * X[x_off + 32];
        }
    }

    const float sum = simd_sum(acc);
    if (simd_lane == 0) {
        Y[row] = sum;
    }
}

// --- Q4_K Batched Prefill (up to 8 tokens per TG) ---
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), TG: (128, 1, 1)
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
    device const block_q4_K* w_row = W + row * nb;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q4_K& b = w_row[ib];
        const float d    = float(b.d);
        const float dmin = float(b.dmin);
        const uint k_base = ib * 256;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, min0_q, sc1, min1_q;
            get_scale_min_k4(2 * g + 0, b.scales, sc0, min0_q);
            get_scale_min_k4(2 * g + 1, b.scales, sc1, min1_q);

            const float d0 = d * float(sc0);
            const float min0 = dmin * float(min0_q);
            const float d1 = d * float(sc1);
            const float min1 = dmin * float(min1_q);

            const uint8_t q = b.qs[32 * g + simd_lane];
            const float w0 = d0 * float(q & 0x0F) - min0;
            const float w1 = d1 * float(q >> 4)   - min1;

            const uint x_col = k_base + 64 * g + simd_lane;
            for (uint t = 0; t < m_cnt; ++t) {
                device const float* xt = X + (m0 + t) * p.K + x_col;
                acc[t] += w0 * xt[0] + w1 * xt[32];
            }
        }
    }

    for (uint t = 0; t < m_cnt; ++t) {
        const float sum = simd_sum(acc[t]);
        if (simd_lane == 0) {
            Y[(m0 + t) * p.N + row] = sum;
        }
    }
}

// --- Q6_K Decode (M == 1) ---
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1)
kernel void matvec_q6_k(
    device const block_q6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;

    const uint nb = p.K / 256;
    const uint is = simd_lane >> 4;
    device const block_q6_K* w_row = W + row * nb;
    float acc = 0.0f;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q6_K& b = w_row[ib];
        const float d = float(b.d);
        const uint k_base = ib * 256;

        for (uint h = 0; h < 2; ++h) {
            device const uint8_t* ql = b.ql + 64 * h;
            device const uint8_t* qh = b.qh + 32 * h;
            device const int8_t*  sc = b.scales + 8 * h;

            const uint8_t ql0 = ql[simd_lane];
            const uint8_t ql1 = ql[simd_lane + 32];
            const uint8_t qhv = qh[simd_lane];

            const float w1 = d * float(sc[is + 0]) * float(int((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32);
            const float w2 = d * float(sc[is + 2]) * float(int((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32);
            const float w3 = d * float(sc[is + 4]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32);
            const float w4 = d * float(sc[is + 6]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32);

            device const float* xh = X + k_base + 128 * h + simd_lane;
            acc += w1 * xh[0] + w2 * xh[32] + w3 * xh[64] + w4 * xh[96];
        }
    }

    const float sum = simd_sum(acc);
    if (simd_lane == 0) {
        Y[row] = sum;
    }
}

// --- Q6_K Batched Prefill (up to 8 tokens per TG) ---
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), TG: (128, 1, 1)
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
    const uint is = simd_lane >> 4;
    device const block_q6_K* w_row = W + row * nb;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q6_K& b = w_row[ib];
        const float d = float(b.d);
        const uint k_base = ib * 256;

        for (uint h = 0; h < 2; ++h) {
            device const uint8_t* ql = b.ql + 64 * h;
            device const uint8_t* qh = b.qh + 32 * h;
            device const int8_t*  sc = b.scales + 8 * h;

            const uint8_t ql0 = ql[simd_lane];
            const uint8_t ql1 = ql[simd_lane + 32];
            const uint8_t qhv = qh[simd_lane];

            const float w1 = d * float(sc[is + 0]) * float(int((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32);
            const float w2 = d * float(sc[is + 2]) * float(int((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32);
            const float w3 = d * float(sc[is + 4]) * float(int((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32);
            const float w4 = d * float(sc[is + 6]) * float(int((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32);

            const uint x_col = k_base + 128 * h + simd_lane;
            for (uint t = 0; t < m_cnt; ++t) {
                device const float* xh = X + (m0 + t) * p.K + x_col;
                acc[t] += w1 * xh[0] + w2 * xh[32] + w3 * xh[64] + w4 * xh[96];
            }
        }
    }

    for (uint t = 0; t < m_cnt; ++t) {
        const float sum = simd_sum(acc[t]);
        if (simd_lane == 0) {
            Y[(m0 + t) * p.N + row] = sum;
        }
    }
}

// --- Q8_0 Decode (M == 1) ---
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1)
kernel void matvec_q8_0(
    device const block_q8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;

    const uint nb = p.K / 32;
    device const block_q8_0* w_row = W + row * nb;
    float acc = 0.0f;

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q8_0& b = w_row[ib];
        const float w = float(b.d) * float(b.qs[simd_lane]);
        acc += w * X[ib * 32 + simd_lane];
    }

    const float sum = simd_sum(acc);
    if (simd_lane == 0) {
        Y[row] = sum;
    }
}

// --- Q8_0 Batched Prefill (up to 8 tokens per TG) ---
// Grid: ((N + 3) / 4, (M + 7) / 8, 1), TG: (128, 1, 1)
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
    device const block_q8_0* w_row = W + row * nb;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint ib = 0; ib < nb; ++ib) {
        device const block_q8_0& b = w_row[ib];
        const float w = float(b.d) * float(b.qs[simd_lane]);
        const uint x_col = ib * 32 + simd_lane;
        for (uint t = 0; t < m_cnt; ++t) {
            acc[t] += w * X[(m0 + t) * p.K + x_col];
        }
    }

    for (uint t = 0; t < m_cnt; ++t) {
        const float sum = simd_sum(acc[t]);
        if (simd_lane == 0) {
            Y[(m0 + t) * p.N + row] = sum;
        }
    }
}
