#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Repacked 4-Row x 512-Element Super-Tile Layouts (16-Byte Aligned, Planar)
//
// Each super-tile packs 4 consecutive output rows x 512 input elements (2 QK_K
// blocks or 16 Q8_0 blocks), organized so 1 SIMD-32 group streams a single
// contiguous memory address range with 100% coalesced bursts.
// For ffn_gate_up, rows 0..1 hold gate[2*t..2*t+1] and rows 2..3 hold
// up[2*t..2*t+1] inside the exact same 4-row Super-Tile (single stream!).
// ============================================================================

struct TileQ8_0 {
    uint4 qs[4][32];  // 2048 B: [row 0..3][lane 0..31] -> 16 int8 weights (elems 16*lane..+15)
    half  d[4][16];   //  128 B: [row 0..3][blk 0..15]  -> scale for 32 weights
};
static_assert(sizeof(TileQ8_0) == 2176, "TileQ8_0 must be 2176 bytes (0% overhead)");

struct TileQ4_K {
    uint2  qs[4][32]; // 1024 B: [row 0..3][lane 0..31] -> 16 4-bit nibbles
                      //   q.x low nibbles = elems 0..3, high = 4..7
                      //   q.y low nibbles = elems 8..11, high = 12..15
    uchar2 sm[4][16]; //  128 B: [row 0..3][sb 0..15] -> unpacked (sc, m) 6-bit ints
    half2  dd[4][2];  //   32 B: [row 0..3][blk 0..1] -> (d, dmin)
};
static_assert(sizeof(TileQ4_K) == 1184, "TileQ4_K must be 1184 bytes (+2.78% overhead)");

struct TileQ6_K {
    uint2  ql[4][32]; // 1024 B: [row 0..3][lane 0..31] -> low 4 bits of 16 weights
    uint   qh[4][32]; //  512 B: [row 0..3][lane 0..31] -> high 2 bits of 16 weights
    int8_t sc[4][32]; //  128 B: [row 0..3][lane 0..31] -> signed int8 sub-block scale
    half   d[4][2];   //   16 B: [row 0..3][blk 0..1]   -> super-block scale
};
static_assert(sizeof(TileQ6_K) == 1680, "TileQ6_K must be 1680 bytes (0% overhead)");

// ============================================================================
// Helper: Exact Gemma 3 tanh-approximated GELU
// ============================================================================

static inline float gelu_tanh(float x) {
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    constexpr float GELU_COEF_A    = 0.044715f;
    const float inner = clamp(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + precise::tanh(inner));
}

// ============================================================================
// 1. Token Embedding Lookup + Scaling by sqrt(hidden_size) from Repacked Tiles
// ============================================================================

struct EmbedParams {
    uint n_tok;
    uint K;       // hidden_size = 2560
    uint n_k2;    // (K + 511) / 512
    float scale;  // sqrt(2560.0f)
};

// Grid: (n_k2, n_tok, 1), TG: (32, 1, 1)
kernel void embed_repacked_q6_k(
    device const TileQ6_K* W [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint m  = tgpig.y;
    const uint tok_id = uint(tokens[m]);
    const uint tile_id = tok_id >> 2;
    const uint r = tok_id & 3;

    device const TileQ6_K& t = W[tile_id * p.n_k2 + k2];
    const uint2 ql = t.ql[r][lane];
    const uint  qh = t.qh[r][lane];
    const float s = float(t.d[r][lane >> 4]) * float(t.sc[r][lane]) * p.scale;

    const uchar4 b0 = as_type<uchar4>(ql.x);
    const uchar4 b1 = as_type<uchar4>(ql.y);
    const uchar4 hv = as_type<uchar4>(qh);

    const float4 u0 = (float4((b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4))) - 32.0f) * s;
    const float4 u1 = (float4((b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2))) - 32.0f) * s;
    const float4 u2 = (float4((b1 & uchar(0x0F)) |  (hv & uchar(0x30)))              - 32.0f) * s;
    const float4 u3 = (float4((b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2))) - 32.0f) * s;

    const uint base_k = k2 * 512 + lane * 16;
    if (base_k + 16 <= p.K) {
        device float4* dst = (device float4*)(out + m * p.K + base_k);
        dst[0] = u0;
        dst[1] = u1;
        dst[2] = u2;
        dst[3] = u3;
    }
}

// Grid: (n_k2, n_tok, 1), TG: (32, 1, 1)
kernel void embed_repacked_q8_0(
    device const TileQ8_0* W [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant EmbedParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint m  = tgpig.y;
    const uint tok_id = uint(tokens[m]);
    const uint tile_id = tok_id >> 2;
    const uint r = tok_id & 3;

    device const TileQ8_0& t = W[tile_id * p.n_k2 + k2];
    const uint4 q = t.qs[r][lane];
    const float s = float(t.d[r][lane >> 1]) * p.scale;

    const uint base_k = k2 * 512 + lane * 16;
    if (base_k + 16 <= p.K) {
        device float4* dst = (device float4*)(out + m * p.K + base_k);
        dst[0] = float4(as_type<char4>(q.x)) * s;
        dst[1] = float4(as_type<char4>(q.y)) * s;
        dst[2] = float4(as_type<char4>(q.z)) * s;
        dst[3] = float4(as_type<char4>(q.w)) * s;
    }
}

// ============================================================================
// 2. Vectorized float4 RMSNorm & Fused Post-Norm + Residual Add + Next Pre-Norm
//    TG = (128, 1, 1) (4 simdgroups), D = 2560 -> 640 float4 = 5 float4/thread!
// ============================================================================

struct RMSNormParams {
    uint D;
    float eps;
};

// Grid: (n_rows, 1, 1), TG: (128, 1, 1)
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

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared[0];
    for (uint i = tid; i < D4; i += 128) {
        row_out[i] = (row_in[i] * inv_rms) * w4[i];
    }
}

// Prefill variant: RMSNorm writing FP16 directly (zero separate cast kernel!)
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

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared[0];
    for (uint i = tid; i < D4; i += 128) {
        row_out[i] = half4((row_in[i] * inv_rms) * w4[i]);
    }
}

// Fused: x += RMSNorm(proj, w_post)
// Grid: (n_tok, 1, 1), TG: (128, 1, 1)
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
    device const float4* proj_row = (device const float4*)(proj + tgpig * p.D);
    device const float4* wp4      = (device const float4*)w_post;
    device float4* x_row          = (device float4*)(x + tgpig * p.D);

    float sum_sq = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 v = proj_row[i];
        sum_sq += dot(v, v);
    }

    sum_sq = simd_sum(sum_sq);
    threadgroup float shared[4];
    if (simd_lane == 0) shared[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = shared[0];
    for (uint i = tid; i < D4; i += 128) {
        x_row[i] = fma(proj_row[i] * inv_rms, wp4[i], x_row[i]);
    }
}

// Fused float4:
//   x += RMSNorm(proj, w_post)
//   norm_out = RMSNorm(x, w_next)
// Grid: (n_tok, 1, 1), TG: (128, 1, 1)
// For D = 2560 (D4 = 640), each thread holds 5 float4s in registers!
kernel void post_norm_add_rmsnorm_f32(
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
    const uint D4 = p.D >> 2;
    device const float4* proj_row = (device const float4*)(proj + tgpig * p.D);
    device const float4* wp4      = (device const float4*)w_post;
    device float4* x_row          = (device float4*)(x + tgpig * p.D);
    device const float4* wn4      = (device const float4*)w_next;
    device float4* norm_row       = (device float4*)(norm_out + tgpig * p.D);

    threadgroup float shared_p[4];
    threadgroup float shared_x[4];

    float4 p_reg[8]; // supports D up to 4096 (D=2560 -> 5 float4s)
    float4 x_reg[8];
    uint count = 0;

    float sum_sq_p = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 v = proj_row[i];
        p_reg[count++] = v;
        sum_sq_p += dot(v, v);
    }

    sum_sq_p = simd_sum(sum_sq_p);
    if (simd_lane == 0) shared_p[simd_id] = sum_sq_p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared_p[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared_p[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_p = shared_p[0];

    float sum_sq_x = 0.0f;
    for (uint j = 0; j < count; ++j) {
        const uint i = tid + j * 128;
        const float4 xn = fma(p_reg[j] * inv_rms_p, wp4[i], x_row[i]);
        x_reg[j] = xn;
        x_row[i] = xn;
        sum_sq_x += dot(xn, xn);
    }

    sum_sq_x = simd_sum(sum_sq_x);
    if (simd_lane == 0) shared_x[simd_id] = sum_sq_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared_x[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared_x[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_x = shared_x[0];

    for (uint j = 0; j < count; ++j) {
        const uint i = tid + j * 128;
        norm_row[i] = (x_reg[j] * inv_rms_x) * wn4[i];
    }
}

// Prefill variant: Fused Post-Norm + Residual Add + Next Pre-Norm writing FP16 directly!
kernel void post_norm_add_rmsnorm_f16(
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
    const uint D4 = p.D >> 2;
    device const float4* proj_row = (device const float4*)(proj + tgpig * p.D);
    device const float4* wp4      = (device const float4*)w_post;
    device float4* x_row          = (device float4*)(x + tgpig * p.D);
    device const float4* wn4      = (device const float4*)w_next;
    device half4* norm_row        = (device half4*)(norm_out + tgpig * p.D);

    threadgroup float shared_p[4];
    threadgroup float shared_x[4];

    float4 p_reg[8];
    float4 x_reg[8];
    uint count = 0;

    float sum_sq_p = 0.0f;
    for (uint i = tid; i < D4; i += 128) {
        float4 v = proj_row[i];
        p_reg[count++] = v;
        sum_sq_p += dot(v, v);
    }

    sum_sq_p = simd_sum(sum_sq_p);
    if (simd_lane == 0) shared_p[simd_id] = sum_sq_p;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared_p[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared_p[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_p = shared_p[0];

    float sum_sq_x = 0.0f;
    for (uint j = 0; j < count; ++j) {
        const uint i = tid + j * 128;
        const float4 xn = fma(p_reg[j] * inv_rms_p, wp4[i], x_row[i]);
        x_reg[j] = xn;
        x_row[i] = xn;
        sum_sq_x += dot(xn, xn);
    }

    sum_sq_x = simd_sum(sum_sq_x);
    if (simd_lane == 0) shared_x[simd_id] = sum_sq_x;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float v = (simd_lane < 4) ? shared_x[simd_lane] : 0.0f;
        float total = simd_sum(v);
        if (simd_lane == 0) {
            shared_x[0] = rsqrt(total / float(p.D) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_x = shared_x[0];

    for (uint j = 0; j < count; ++j) {
        const uint i = tid + j * 128;
        norm_row[i] = half4((x_reg[j] * inv_rms_x) * wn4[i]);
    }
}

// ============================================================================
// 3. Fused QK-Norm + NeoX RoPE (Precomputed inv_freq!) + FP16 KV Cache Store
// ============================================================================

struct QKRopeKVParams {
    uint start_pos;
    uint n_tok;
    uint n_heads;    // 8
    uint n_kv_heads; // 4
    uint head_dim;   // 256
    float eps;
};

// Grid: (n_heads + 2 * n_kv_heads, n_tok, 1), TG: (128, 1, 1) (head_dim / 2)
kernel void qk_norm_rope_kv_store_f32(
    device float* Q [[buffer(0)]],
    device const float* K [[buffer(1)]],
    device const float* V [[buffer(2)]],
    device const float* q_norm_w [[buffer(3)]],
    device const float* k_norm_w [[buffer(4)]],
    device half* K_cache [[buffer(5)]],
    device half* V_cache [[buffer(6)]],
    device const float* inv_freq_scaled [[buffer(7)]], // precomputed inv_freq * freq_scale [128]
    constant QKRopeKVParams& p [[buffer(8)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint bh = tgpig.x;
    const uint m  = tgpig.y;
    const uint half_dim = p.head_dim >> 1; // 128
    if (tid >= half_dim) return;

    const uint pos = p.start_pos + m;
    threadgroup float shared[4];

    if (bh < p.n_heads) {
        device float* qp = Q + (m * p.n_heads + bh) * p.head_dim;
        const float x0 = qp[tid];
        const float x1 = qp[tid + half_dim];

        float ssq = simd_sum(fma(x0, x0, x1 * x1));
        if (simd_lane == 0) shared[simd_id] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float v = (simd_lane < 4) ? shared[simd_lane] : 0.0f;
            float tot = simd_sum(v);
            if (simd_lane == 0) shared[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = shared[0];
        const float n0 = (x0 * inv_rms) * q_norm_w[tid];
        const float n1 = (x1 * inv_rms) * q_norm_w[tid + half_dim];

        const float theta = float(pos) * inv_freq_scaled[tid];
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);

        qp[tid]            = n0 * c - n1 * s;
        qp[tid + half_dim] = n0 * s + n1 * c;
    } else if (bh < p.n_heads + p.n_kv_heads) {
        const uint hk = bh - p.n_heads;
        device const float* kp = K + (m * p.n_kv_heads + hk) * p.head_dim;
        const float x0 = kp[tid];
        const float x1 = kp[tid + half_dim];

        float ssq = simd_sum(fma(x0, x0, x1 * x1));
        if (simd_lane == 0) shared[simd_id] = ssq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0) {
            float v = (simd_lane < 4) ? shared[simd_lane] : 0.0f;
            float tot = simd_sum(v);
            if (simd_lane == 0) shared[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = shared[0];
        const float n0 = (x0 * inv_rms) * k_norm_w[tid];
        const float n1 = (x1 * inv_rms) * k_norm_w[tid + half_dim];

        const float theta = float(pos) * inv_freq_scaled[tid];
        const float c = precise::cos(theta);
        const float s = precise::sin(theta);

        device half* kdst = K_cache + (pos * p.n_kv_heads + hk) * p.head_dim;
        kdst[tid]            = half(n0 * c - n1 * s);
        kdst[tid + half_dim] = half(n0 * s + n1 * c);
    } else {
        const uint hv = bh - p.n_heads - p.n_kv_heads;
        device const float* vp = V + (m * p.n_kv_heads + hv) * p.head_dim;
        device half* vdst = V_cache + (pos * p.n_kv_heads + hv) * p.head_dim;
        vdst[tid]            = half(vp[tid]);
        vdst[tid + half_dim] = half(vp[tid + half_dim]);
    }
}

// ============================================================================
// 4. High-Occupancy Split-K GQA-2 FlashDecoding Attention (Decode n_tok == 1)
//    - Fast hardware exp2 + s > m branch (skips ~98% of rescales!)
//    - 2 Q heads share 1 KV head (2x lower KV memory bandwidth!)
//    - Zero TG barriers inside KV loop
// ============================================================================

struct SplitKAttnParams {
    uint pos;            // current token position
    uint n_heads;        // 8
    uint n_kv_heads;     // 4 (GQA group = 2)
    uint head_dim;       // 256
    uint sliding_window; // 1024 for local, 0 for global
    uint num_splits;     // 1..32
    float scale_log2e;   // attn_scale * log2(e)
};

// Stage 1: Grid (n_kv_heads, num_splits, 1), TG (128, 1, 1) (4 simdgroups/TG!)
// High latency hiding via 4 simdgroups/TG, fast exp2 + s > m branch, 2x KV BW savings via GQA-2!
kernel void attention_decode_splitk_s1(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O_direct [[buffer(3)]],     // used when num_splits == 1
    device float2* partial_ml [[buffer(4)]],  // [n_heads * num_splits] -> (m_log2, l)
    device float* partial_o [[buffer(5)]],    // [n_heads * num_splits * 256]
    constant SplitKAttnParams& p [[buffer(6)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint hk = tgpig.x;
    const uint split_id = tgpig.y;
    const uint hq0 = hk * 2;
    const uint hq1 = hk * 2 + 1;

    const uint k_start = (p.sliding_window > 0 && p.pos >= p.sliding_window)
                         ? (p.pos - p.sliding_window + 1)
                         : 0;
    const uint kv_len = p.pos - k_start + 1;
    const uint chunk = (kv_len + p.num_splits - 1) / p.num_splits;
    const uint s_start = k_start + min(kv_len, split_id * chunk);
    const uint s_end   = k_start + min(kv_len, (split_id + 1) * chunk);

    device const float4* q0p = (device const float4*)(Q + hq0 * 256 + lane * 8);
    device const float4* q1p = (device const float4*)(Q + hq1 * 256 + lane * 8);
    const float4 q0a = q0p[0] * p.scale_log2e;
    const float4 q0b = q0p[1] * p.scale_log2e;
    const float4 q1a = q1p[0] * p.scale_log2e;
    const float4 q1b = q1p[1] * p.scale_log2e;

    float m0 = -1e30f, l0 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float m1 = -1e30f, l1 = 0.0f;
    float4 o1a = float4(0.0f), o1b = float4(0.0f);

    const uint kv_stride = p.n_kv_heads * 256;
    const uint hk_lane_off = hk * 256 + lane * 8;

    for (uint kp = s_start + simd_id; kp < s_end; kp += 4) {
        const uint kv_off = kp * kv_stride + hk_lane_off;
        device const half4* kp_ptr = (device const half4*)(K_cache + kv_off);
        const float4 ka = float4(kp_ptr[0]);
        const float4 kb = float4(kp_ptr[1]);

        const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb));
        const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb));

        device const half4* vp_ptr = (device const half4*)(V_cache + kv_off);
        const float4 va = float4(vp_ptr[0]);
        const float4 vb = float4(vp_ptr[1]);

        if (s0 > m0) {
            const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0);
            l0  = fma(l0, r, 1.0f);
            o0a = fma(o0a, float4(r), va);
            o0b = fma(o0b, float4(r), vb);
            m0  = s0;
        } else {
            const float w = exp2(s0 - m0);
            l0  += w;
            o0a = fma(va, float4(w), o0a);
            o0b = fma(vb, float4(w), o0b);
        }

        if (s1 > m1) {
            const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1);
            l1  = fma(l1, r, 1.0f);
            o1a = fma(o1a, float4(r), va);
            o1b = fma(o1b, float4(r), vb);
            m1  = s1;
        } else {
            const float w = exp2(s1 - m1);
            l1  += w;
            o1a = fma(va, float4(w), o1a);
            o1b = fma(vb, float4(w), o1b);
        }
    }

    threadgroup float  tg_m[2][4];
    threadgroup float  tg_l[2][4];
    threadgroup float4 tg_oa[2][4][32];
    threadgroup float4 tg_ob[2][4][32];

    if (lane == 0) {
        tg_m[0][simd_id] = m0;
        tg_l[0][simd_id] = l0;
        tg_m[1][simd_id] = m1;
        tg_l[1][simd_id] = l1;
    }
    tg_oa[0][simd_id][lane] = o0a;
    tg_ob[0][simd_id][lane] = o0b;
    tg_oa[1][simd_id][lane] = o1a;
    tg_ob[1][simd_id][lane] = o1b;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id < 2) {
        const uint h = simd_id;
        const uint hq = hk * 2 + h;

        float  mt = -1e30f;
        float  lt = 0.0f;
        float4 oa = float4(0.0f);
        float4 ob = float4(0.0f);

        for (uint sg = 0; sg < 4; ++sg) {
            const float ls = tg_l[h][sg];
            if (ls > 0.0f) {
                const float ms = tg_m[h][sg];
                const float4 sa = tg_oa[h][sg][lane];
                const float4 sb = tg_ob[h][sg][lane];
                if (lt == 0.0f) {
                    mt = ms;
                    lt = ls;
                    oa = sa;
                    ob = sb;
                } else {
                    const float mb = max(mt, ms);
                    const float rt = exp2(mt - mb);
                    const float rs = exp2(ms - mb);
                    lt = lt * rt + ls * rs;
                    oa = oa * rt + sa * rs;
                    ob = ob * rt + sb * rs;
                    mt = mb;
                }
            }
        }

        if (p.num_splits == 1) {
            const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
            device float4* dst = (device float4*)(O_direct + hq * 256 + lane * 8);
            dst[0] = oa * inv_l;
            dst[1] = ob * inv_l;
        } else {
            const uint idx = hq * p.num_splits + split_id;
            if (lane == 0) {
                partial_ml[idx] = float2(mt, lt);
            }
            device float4* dst = (device float4*)(partial_o + idx * 256 + lane * 8);
            dst[0] = oa;
            dst[1] = ob;
        }
    }
}

// Stage 2: Combine splits across [0..num_splits-1]
// Grid: (n_heads, 1, 1), TG: (32, 1, 1)
kernel void attention_decode_splitk_s2(
    device const float2* partial_ml [[buffer(0)]],
    device const float* partial_o [[buffer(1)]],
    device float* O [[buffer(2)]],
    constant SplitKAttnParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]])
{
    const uint hq = tgpig;
    const uint base_idx = hq * p.num_splits;

    float  mt = -1e30f;
    float  lt = 0.0f;
    float4 oa = float4(0.0f);
    float4 ob = float4(0.0f);

    for (uint s = 0; s < p.num_splits; ++s) {
        const float2 ml = partial_ml[base_idx + s];
        const float ls = ml.y;
        if (ls > 0.0f) {
            const float ms = ml.x;
            device const float4* src = (device const float4*)(partial_o + (base_idx + s) * 256 + lane * 8);
            const float4 sa = src[0];
            const float4 sb = src[1];
            if (lt == 0.0f) {
                mt = ms;
                lt = ls;
                oa = sa;
                ob = sb;
            } else {
                const float mb = max(mt, ms);
                const float rt = exp2(mt - mb);
                const float rs = exp2(ms - mb);
                lt = lt * rt + ls * rs;
                oa = oa * rt + sa * rs;
                ob = ob * rt + sb * rs;
                mt = mb;
            }
        }
    }

    const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f;
    device float4* dst = (device float4*)(O + hq * 256 + lane * 8);
    dst[0] = oa * inv_l;
    dst[1] = ob * inv_l;
}

// Prefill GQA-2 Attention (n_tok > 1): Zero barriers, 4 tokens/TG, fast exp2
struct PrefillAttnParams {
    uint start_pos;
    uint n_tok;
    uint n_heads;        // 8
    uint n_kv_heads;     // 4
    uint head_dim;       // 256
    uint sliding_window; // 1024 for local, 0 for global
    float scale_log2e;   // attn_scale * log2(e)
};

// Grid: (n_kv_heads, (n_tok + 3) / 4, 1), TG: (128, 1, 1)
kernel void attention_prefill_gqa2_f32(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant PrefillAttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint m = tgpig.y * 4 + simd_id;
    if (m >= p.n_tok) return;

    const uint hk = tgpig.x;
    const uint hq0 = hk * 2;
    const uint hq1 = hk * 2 + 1;
    const uint q_pos = p.start_pos + m;

    const uint k_start = (p.sliding_window > 0 && q_pos >= p.sliding_window)
                         ? (q_pos - p.sliding_window + 1)
                         : 0;
    const uint k_end = q_pos;

    device const float4* q0p = (device const float4*)(Q + (m * p.n_heads + hq0) * 256 + lane * 8);
    device const float4* q1p = (device const float4*)(Q + (m * p.n_heads + hq1) * 256 + lane * 8);
    const float4 q0a = q0p[0] * p.scale_log2e;
    const float4 q0b = q0p[1] * p.scale_log2e;
    const float4 q1a = q1p[0] * p.scale_log2e;
    const float4 q1b = q1p[1] * p.scale_log2e;

    float m0 = -1e30f, l0 = 0.0f;
    float4 o0a = float4(0.0f), o0b = float4(0.0f);
    float m1 = -1e30f, l1 = 0.0f;
    float4 o1a = float4(0.0f), o1b = float4(0.0f);

    const uint kv_stride = p.n_kv_heads * 256;
    const uint hk_lane_off = hk * 256 + lane * 8;

    for (uint kp = k_start; kp <= k_end; ++kp) {
        const uint kv_off = kp * kv_stride + hk_lane_off;
        device const half4* kp_ptr = (device const half4*)(K_cache + kv_off);
        const float4 ka = float4(kp_ptr[0]);
        const float4 kb = float4(kp_ptr[1]);

        const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb));
        const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb));

        device const half4* vp_ptr = (device const half4*)(V_cache + kv_off);
        const float4 va = float4(vp_ptr[0]);
        const float4 vb = float4(vp_ptr[1]);

        if (s0 > m0) {
            const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0);
            l0  = fma(l0, r, 1.0f);
            o0a = fma(o0a, float4(r), va);
            o0b = fma(o0b, float4(r), vb);
            m0  = s0;
        } else {
            const float w = exp2(s0 - m0);
            l0  += w;
            o0a = fma(va, float4(w), o0a);
            o0b = fma(vb, float4(w), o0b);
        }

        if (s1 > m1) {
            const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1);
            l1  = fma(l1, r, 1.0f);
            o1a = fma(o1a, float4(r), va);
            o1b = fma(o1b, float4(r), vb);
            m1  = s1;
        } else {
            const float w = exp2(s1 - m1);
            l1  += w;
            o1a = fma(va, float4(w), o1a);
            o1b = fma(vb, float4(w), o1b);
        }
    }

    const float inv_l0 = 1.0f / l0;
    const float inv_l1 = 1.0f / l1;
    device float4* d0 = (device float4*)(O + (m * p.n_heads + hq0) * 256 + lane * 8);
    device float4* d1 = (device float4*)(O + (m * p.n_heads + hq1) * 256 + lane * 8);
    d0[0] = o0a * inv_l0;
    d0[1] = o0b * inv_l0;
    d1[0] = o1a * inv_l1;
    d1[1] = o1b * inv_l1;
}

// ----------------------------------------------------------------------------
// 4B. Hardware simdgroup_matrix FlashAttention-2 Prefill Kernel (GQA-2, D=256)
//     Grid: (n_kv_heads, (n_tok + 15) / 16, 1), TG: (128, 1, 1) (4 simdgroups)
//     - 16 tokens x 2 GQA heads = 32 Q rows share 1 KV head (2x less KV BW!)
//     - Diagonal simdgroup_multiply online softmax rescale keeps O_acc in regs!
//     - Exact SWA=1024 + global causal mask + arbitrary start_pos & tail n_tok.
// ----------------------------------------------------------------------------
kernel void attention_prefill_fa_f32(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant PrefillAttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    constexpr uint Q_STRIDE  = 264; // 256 + 8 pad (528 B = 132 banks -> conflict-free)
    constexpr uint KV_STRIDE = 72;  // 64 + 8 pad  (144 B = 36 banks -> conflict-free)
    constexpr uint P_STRIDE  = 40;  // 32 + 8 pad  (80 B = 20 banks -> conflict-free)

    const uint hk   = tgpig.x;
    const uint m_tg = tgpig.y * 16;
    if (m_tg >= p.n_tok) return;

    const uint hq        = hk * 2 + (simd_id >> 1);
    const uint sg_m_off  = (simd_id & 1) * 8;
    const uint m_sg_base = m_tg + sg_m_off;
    const uint q_row_base = simd_id * 8;

    // TG memory: 16896 + 4608 + 4096 + 1024 = 26624 B (< 32768 B)
    threadgroup half  Q_smem[32 * Q_STRIDE];
    threadgroup half  KV_smem[32 * KV_STRIDE];
    threadgroup float SP_smem[4 * 256]; // per SG: 8x32 float S, reused as 8x40 half P (640B <= 1024B)
    threadgroup float D_smem[4 * 64];   // per SG: 8x8 diagonal rescale / inv_l matrix

    // 1. Cooperatively load Q[16 tok x 2 GQA heads][256] scaled by scale_log2e into Q_smem
    {
        const uint row = tid >> 2;         // 0..31
        const uint h_loc = row >> 4;       // 0 or 1
        const uint t_loc = row & 15;       // 0..15
        const uint m_g = m_tg + t_loc;
        const uint hq_g = hk * 2 + h_loc;
        const uint d_start = (tid & 3) * 64;

        threadgroup half4* q_dst = (threadgroup half4*)(Q_smem + row * Q_STRIDE + d_start);
        if (m_g < p.n_tok) {
            device const float4* q_src = (device const float4*)(Q + (m_g * p.n_heads + hq_g) * 256 + d_start);
            const float4 sc = float4(p.scale_log2e);
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                q_dst[c] = half4(q_src[c] * sc);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                q_dst[c] = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Initialize O_acc[32] (8 x 256) and online softmax state (m_row[8], l_row[8])
    simdgroup_float8x8 O_acc[32];
    #pragma unroll
    for (uint d = 0; d < 32; ++d) {
        O_acc[d] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (uint r = 0; r < 8; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    const uint q_pos_min = p.start_pos + m_tg;
    const uint q_pos_max = p.start_pos + min(p.n_tok - 1, m_tg + 15);
    const uint k_begin = (p.sliding_window > 0 && q_pos_min >= p.sliding_window)
                         ? (q_pos_min - p.sliding_window + 1)
                         : 0;
    const uint k_end_excl = q_pos_max + 1;

    const uint kv_stride_tok = p.n_kv_heads * 256;
    const uint kv_r = tid >> 2;          // 0..31
    const uint kv_c = (tid & 3) * 16;    // 0, 16, 32, 48

    threadgroup float* S_sg = SP_smem + simd_id * 256;
    threadgroup half*  P_sg = (threadgroup half*)S_sg;
    threadgroup float* D_sg = D_smem + simd_id * 64;

    // 3. Stream KV blocks of BKV = 32
    for (uint kb = k_begin; kb < k_end_excl; kb += 32) {
        const uint k_cnt = min(32u, k_end_excl - kb);

        // 3a. S = Q @ K^T (8x32 per SG) across D = 4 x 64
        simdgroup_float8x8 S_acc[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            S_acc[j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        for (uint d_blk = 0; d_blk < 256; d_blk += 64) {
            threadgroup half4* kv_dst = (threadgroup half4*)(KV_smem + kv_r * KV_STRIDE + kv_c);
            if (kv_r < k_cnt) {
                device const half4* k_src = (device const half4*)(
                    K_cache + (kb + kv_r) * kv_stride_tok + hk * 256 + d_blk + kv_c);
                kv_dst[0] = k_src[0];
                kv_dst[1] = k_src[1];
                kv_dst[2] = k_src[2];
                kv_dst[3] = k_src[3];
            } else {
                kv_dst[0] = half4(0.0h);
                kv_dst[1] = half4(0.0h);
                kv_dst[2] = half4(0.0h);
                kv_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint id = 0; id < 64; id += 8) {
                simdgroup_half8x8 mq;
                simdgroup_half8x8 mk[4];
                simdgroup_load(mq, Q_smem + q_row_base * Q_STRIDE + d_blk + id, Q_STRIDE, 0, false);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(mk[j], KV_smem + (j * 8) * KV_STRIDE + id, KV_STRIDE, 0, true);
                }
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(S_acc[j], mq, mk[j], S_acc[j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 3b. Online Softmax in S_sg (8x32) + diagonal O_acc rescale
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(S_acc[j], S_sg + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float scale_row[8];
        half  p_reg[8];
        bool  any_rescale = false;
        const uint k_pos = kb + lane;

        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            const uint m_g = m_sg_base + r;
            const uint q_pos = p.start_pos + m_g;
            const bool valid = (m_g < p.n_tok) && (lane < k_cnt) && (k_pos <= q_pos)
                               && (p.sliding_window == 0 || (k_pos + p.sliding_window > q_pos));
            const float score = valid ? S_sg[r * 32 + lane] : -1e30f;
            const float row_max = simd_max(score);

            if (row_max > -1e29f) {
                const float m_new = max(m_row[r], row_max);
                const bool do_rsc = (l_row[r] > 0.0f) && (m_new > m_row[r]);
                const float alpha = do_rsc ? exp2(m_row[r] - m_new) : 1.0f;
                const float pv = valid ? exp2(score - m_new) : 0.0f;
                const float p_sum = simd_sum(pv);
                l_row[r] = l_row[r] * alpha + p_sum;
                m_row[r] = m_new;
                scale_row[r] = alpha;
                p_reg[r] = half(pv);
                any_rescale = any_rescale || do_rsc;
            } else {
                scale_row[r] = 1.0f;
                p_reg[r] = half(0.0h);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            P_sg[r * P_STRIDE + lane] = p_reg[r];
        }

        if (simd_any(any_rescale)) {
            const uint i0 = lane;
            const uint i1 = lane + 32;
            float s0 = 1.0f, s1 = 1.0f;
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                s0 = (r == (i0 >> 3)) ? scale_row[r] : s0;
                s1 = (r == (i1 >> 3)) ? scale_row[r] : s1;
            }
            D_sg[i0] = ((i0 >> 3) == (i0 & 7)) ? s0 : 0.0f;
            D_sg[i1] = ((i1 >> 3) == (i1 & 7)) ? s1 : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 D_mat;
            simdgroup_load(D_mat, D_sg, 8, 0, false);
            #pragma unroll
            for (uint d = 0; d < 32; ++d) {
                simdgroup_multiply(O_acc[d], D_mat, O_acc[d]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3c. O += P @ V across D = 4 x 64 (fully unrolled -> O_acc stays in registers)
        #pragma unroll
        for (uint d_blk = 0; d_blk < 256; d_blk += 64) {
            threadgroup half4* kv_dst = (threadgroup half4*)(KV_smem + kv_r * KV_STRIDE + kv_c);
            if (kv_r < k_cnt) {
                device const half4* v_src = (device const half4*)(
                    V_cache + (kb + kv_r) * kv_stride_tok + hk * 256 + d_blk + kv_c);
                kv_dst[0] = v_src[0];
                kv_dst[1] = v_src[1];
                kv_dst[2] = v_src[2];
                kv_dst[3] = v_src[3];
            } else {
                kv_dst[0] = half4(0.0h);
                kv_dst[1] = half4(0.0h);
                kv_dst[2] = half4(0.0h);
                kv_dst[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint d_idx = d_blk >> 3;
            #pragma unroll
            for (uint ik = 0; ik < 32; ik += 8) {
                simdgroup_half8x8 mp;
                simdgroup_load(mp, P_sg + ik, P_STRIDE, 0, false);
                #pragma unroll
                for (uint j = 0; j < 8; ++j) {
                    simdgroup_half8x8 mv;
                    simdgroup_load(mv, KV_smem + ik * KV_STRIDE + j * 8, KV_STRIDE, 0, false);
                    simdgroup_multiply_accumulate(O_acc[d_idx + j], mp, mv, O_acc[d_idx + j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // 4. Final normalization O *= diag(1 / l_row) and store to O
    {
        const uint i0 = lane;
        const uint i1 = lane + 32;
        const uint r0 = i0 >> 3;
        const uint r1 = i1 >> 3;
        float l0 = 0.0f, l1 = 0.0f;
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            l0 = (r == r0) ? l_row[r] : l0;
            l1 = (r == r1) ? l_row[r] : l1;
        }
        D_sg[i0] = (r0 == (i0 & 7)) ? ((l0 > 0.0f) ? (1.0f / l0) : 0.0f) : 0.0f;
        D_sg[i1] = (r1 == (i1 & 7)) ? ((l1 > 0.0f) ? (1.0f / l1) : 0.0f) : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 D_mat;
        simdgroup_load(D_mat, D_sg, 8, 0, false);
        #pragma unroll
        for (uint d = 0; d < 32; ++d) {
            simdgroup_multiply(O_acc[d], D_mat, O_acc[d]);
        }
    }

    const uint o_row_stride = p.n_heads * 256;
    if (m_sg_base + 8 <= p.n_tok) {
        device float* o_base = O + (m_sg_base * p.n_heads + hq) * 256;
        #pragma unroll
        for (uint d = 0; d < 32; ++d) {
            simdgroup_store(O_acc[d], o_base + d * 8, o_row_stride, 0, false);
        }
    } else if (m_sg_base < p.n_tok) {
        const uint m_cnt = p.n_tok - m_sg_base;
        #pragma unroll
        for (uint blk = 0; blk < 8; ++blk) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(O_acc[blk * 4 + j], S_sg + j * 8, 32, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < m_cnt; ++r) {
                O[((m_sg_base + r) * p.n_heads + hq) * 256 + blk * 32 + lane] = S_sg[r * 32 + lane];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Fast vectorized float -> half cast for prefill activation reuse
// Grid: ((N4 + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void cast_f32_to_f16(
    device const float4* src [[buffer(0)]],
    device half4* dst [[buffer(1)]],
    constant uint& n4 [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n4) {
        dst[gid] = half4(src[gid]);
    }
}

// ----------------------------------------------------------------------------
// 4C. Phase 3 Ultra-Fast FlashAttention-2 Prefill (Register-Pinned Q, D=64 split!)
//     Grid: (n_kv_heads, (n_tok + 7) / 8, 1), TG: (128, 1, 1) (4 simdgroups)
//     - 8 tokens x 2 GQA heads = 16 Q rows sharing 1 KV head (half causal waste!)
//     - 4 SGs split D=256 into 4x64 -> Q_reg[2][8] & O_acc[2][8] stay in regs!
//     - 19.8 KB TG memory (3 TGs/core!), only 6 barriers/32 KV tokens (down from 16!)
// ----------------------------------------------------------------------------
kernel void attention_prefill_fa2_d64_f32(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device float* O [[buffer(3)]],
    constant PrefillAttnParams& p [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    constexpr uint KV_STRIDE = 72; // 64 + 8 pad (144B = 16B aligned, 36 banks -> conflict-free)
    constexpr uint SLAB_ELEMS = 32 * KV_STRIDE; // 2304 halfs = 4608 B per D64 slab
    constexpr uint P_STRIDE = 40;

    const uint hk   = tgpig.x;
    const uint m_tg = tgpig.y * 8;
    if (m_tg >= p.n_tok) return;

    // Total TG memory: 18432 + 1280 + 512 + 16 = 20240 B (19.8 KB -> 3 TGs/core!)
    threadgroup uint4 shared_raw[(4 * SLAB_ELEMS) / 8]; // 18432 B: holds KV[4][32][72] or S_partial[4][16][32]
    threadgroup half  P_smem[16 * P_STRIDE];           //  1280 B
    threadgroup float D_smem[2 * 64];                  //   512 B (2 diagonal 8x8 matrices)
    threadgroup uint  tg_rsc[4];                       //    16 B

    threadgroup half*  KV_smem = (threadgroup half*)shared_raw;
    threadgroup float* S_all   = (threadgroup float*)shared_raw;

    // Zero D_smem once (128 threads = exact 128 floats); off-diagonals stay 0 forever!
    D_smem[tid] = 0.0f;

    // 1. Load Q[16 rows (8 tok x 2 GQA heads)][256] into KV_smem temp -> pin Q_reg[2][8] in regs!
    {
        const uint q_r         = tid >> 3;         // 0..15 (0..7 = hq0, 8..15 = hq1)
        const uint q_slab      = (tid >> 1) & 3;   // 0..3
        const uint q_c_in_slab = (tid & 1) * 32;   // 0 or 32
        const uint h_loc       = q_r >> 3;         // 0 or 1
        const uint t_loc       = q_r & 7;          // 0..7
        const uint m_g         = m_tg + t_loc;
        const uint hq_g        = hk * 2 + h_loc;

        threadgroup half4* q_dst = (threadgroup half4*)(KV_smem + q_slab * SLAB_ELEMS + q_r * KV_STRIDE + q_c_in_slab);
        if (m_g < p.n_tok) {
            device const float4* q_src = (device const float4*)(
                Q + (m_g * p.n_heads + hq_g) * 256 + q_slab * 64 + q_c_in_slab);
            const float4 sc = float4(p.scale_log2e);
            #pragma unroll
            for (uint c = 0; c < 8; ++c) {
                q_dst[c] = half4(q_src[c] * sc);
            }
        } else {
            #pragma unroll
            for (uint c = 0; c < 8; ++c) {
                q_dst[c] = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8 Q_reg[2][8];
    {
        threadgroup const half* q_slab_ptr = KV_smem + simd_id * SLAB_ELEMS;
        #pragma unroll
        for (uint r8 = 0; r8 < 2; ++r8) {
            #pragma unroll
            for (uint c8 = 0; c8 < 8; ++c8) {
                simdgroup_load(Q_reg[r8][c8], q_slab_ptr + (r8 * 8) * KV_STRIDE + c8 * 8, KV_STRIDE, 0, false);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Initialize O_acc[2][8] (only 16 tiles = 32 float regs!) and per-SG 4-row softmax state
    simdgroup_float8x8 O_acc[2][8];
    #pragma unroll
    for (uint r8 = 0; r8 < 2; ++r8) {
        #pragma unroll
        for (uint c8 = 0; c8 < 8; ++c8) {
            O_acc[r8][c8] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    float m_row[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    float l_row[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    const uint q_pos_min = p.start_pos + m_tg;
    const uint q_pos_max = p.start_pos + min(p.n_tok - 1, m_tg + 7);
    const uint k_begin = (p.sliding_window > 0 && q_pos_min >= p.sliding_window)
                         ? (q_pos_min - p.sliding_window + 1)
                         : 0;
    const uint k_end_excl = q_pos_max + 1;

    const uint kv_stride_tok = p.n_kv_heads * 256;
    const uint kv_r    = tid >> 2; // 0..31
    const uint kv_slab = tid & 3;  // 0..3 (each thread loads 64 consecutive halfs = 8 uint4 = 128B!)
    threadgroup uint4* kv_dst_u4 = (threadgroup uint4*)(KV_smem + kv_slab * SLAB_ELEMS + kv_r * KV_STRIDE);
    threadgroup const half* my_kv_slab = KV_smem + simd_id * SLAB_ELEMS;
    threadgroup float* my_s_partial = S_all + simd_id * 512;
    const uint sm_r_base = simd_id * 4;

    // 3. Stream KV blocks of 32
    for (uint kb = k_begin; kb < k_end_excl; kb += 32) {
        const uint k_cnt = min(32u, k_end_excl - kb);

        // 3a. Load ALL K[32][256] in one burst (8 uint4/thread = full 128B cacheline!)
        if (kv_r < k_cnt) {
            device const uint4* k_src = (device const uint4*)(
                K_cache + (kb + kv_r) * kv_stride_tok + hk * 256 + kv_slab * 64);
            #pragma unroll
            for (uint u = 0; u < 8; ++u) kv_dst_u4[u] = k_src[u];
        } else {
            #pragma unroll
            for (uint u = 0; u < 8; ++u) kv_dst_u4[u] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3b. Partial S_acc[2][4] = Q_reg[2][8] @ K_slab^T
        simdgroup_float8x8 S_acc[2][4];
        #pragma unroll
        for (uint r8 = 0; r8 < 2; ++r8) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                S_acc[r8][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }
        #pragma unroll
        for (uint c8 = 0; c8 < 8; ++c8) {
            simdgroup_half8x8 mk0, mk1, mk2, mk3;
            simdgroup_load(mk0, my_kv_slab +  0 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true);
            simdgroup_load(mk1, my_kv_slab +  8 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true);
            simdgroup_load(mk2, my_kv_slab + 16 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true);
            simdgroup_load(mk3, my_kv_slab + 24 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true);
            simdgroup_multiply_accumulate(S_acc[0][0], Q_reg[0][c8], mk0, S_acc[0][0]);
            simdgroup_multiply_accumulate(S_acc[0][1], Q_reg[0][c8], mk1, S_acc[0][1]);
            simdgroup_multiply_accumulate(S_acc[0][2], Q_reg[0][c8], mk2, S_acc[0][2]);
            simdgroup_multiply_accumulate(S_acc[0][3], Q_reg[0][c8], mk3, S_acc[0][3]);
            simdgroup_multiply_accumulate(S_acc[1][0], Q_reg[1][c8], mk0, S_acc[1][0]);
            simdgroup_multiply_accumulate(S_acc[1][1], Q_reg[1][c8], mk1, S_acc[1][1]);
            simdgroup_multiply_accumulate(S_acc[1][2], Q_reg[1][c8], mk2, S_acc[1][2]);
            simdgroup_multiply_accumulate(S_acc[1][3], Q_reg[1][c8], mk3, S_acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3c. Store S_partial into shared_raw, reduce across 4 D-slabs, online softmax (4 rows/SG!)
        #pragma unroll
        for (uint r8 = 0; r8 < 2; ++r8) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(S_acc[r8][j], my_s_partial + (r8 * 8) * 32 + j * 8, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_rsc = false;
        const uint k_pos = kb + lane;
        #pragma unroll
        for (uint lr = 0; lr < 4; ++lr) {
            const uint r = sm_r_base + lr;
            const uint t_loc = r & 7;
            const uint m_g = m_tg + t_loc;
            const uint q_pos = p.start_pos + m_g;
            const bool valid = (m_g < p.n_tok) && (lane < k_cnt) && (k_pos <= q_pos)
                               && (p.sliding_window == 0 || (k_pos + p.sliding_window > q_pos));
            const uint s_off = r * 32 + lane;
            const float sum_s = (S_all[s_off] + S_all[512 + s_off])
                              + (S_all[1024 + s_off] + S_all[1536 + s_off]);
            const float score = valid ? sum_s : -1e30f;
            const float row_max = simd_max(score);

            float alpha = 1.0f;
            half  p_h = half(0.0h);
            if (row_max > -1e29f) {
                const float m_new = max(m_row[lr], row_max);
                const bool do_rsc = (l_row[lr] > 0.0f) && (m_new > m_row[lr]);
                alpha = do_rsc ? exp2(m_row[lr] - m_new) : 1.0f;
                const float pv = valid ? exp2(score - m_new) : 0.0f;
                const float p_sum = simd_sum(pv);
                l_row[lr] = l_row[lr] * alpha + p_sum;
                m_row[lr] = m_new;
                p_h = half(pv);
                any_rsc = any_rsc || do_rsc;
            }
            P_smem[r * P_STRIDE + lane] = p_h;
            if (lane == 0) {
                D_smem[(r >> 3) * 64 + (r & 7) * 9] = alpha;
            }
        }
        if (lane == 0) tg_rsc[simd_id] = any_rsc ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3d. Rescale O_acc in registers if any row updated m, and load ALL V[32][256]!
        if ((tg_rsc[0] | tg_rsc[1] | tg_rsc[2] | tg_rsc[3]) != 0u) {
            simdgroup_float8x8 D0, D1;
            simdgroup_load(D0, D_smem,      8, 0, false);
            simdgroup_load(D1, D_smem + 64, 8, 0, false);
            #pragma unroll
            for (uint c8 = 0; c8 < 8; ++c8) {
                simdgroup_multiply(O_acc[0][c8], D0, O_acc[0][c8]);
                simdgroup_multiply(O_acc[1][c8], D1, O_acc[1][c8]);
            }
        }

        if (kv_r < k_cnt) {
            device const uint4* v_src = (device const uint4*)(
                V_cache + (kb + kv_r) * kv_stride_tok + hk * 256 + kv_slab * 64);
            #pragma unroll
            for (uint u = 0; u < 8; ++u) kv_dst_u4[u] = v_src[u];
        } else {
            #pragma unroll
            for (uint u = 0; u < 8; ++u) kv_dst_u4[u] = uint4(0u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3e. O_acc[2][8] += P_smem[16][32] @ V_slab[32][64]
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mp0, mp1;
            simdgroup_load(mp0, P_smem + 0 * P_STRIDE + ik, P_STRIDE, 0, false);
            simdgroup_load(mp1, P_smem + 8 * P_STRIDE + ik, P_STRIDE, 0, false);
            #pragma unroll
            for (uint c8 = 0; c8 < 8; ++c8) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, my_kv_slab + ik * KV_STRIDE + c8 * 8, KV_STRIDE, 0, false);
                simdgroup_multiply_accumulate(O_acc[0][c8], mp0, mv, O_acc[0][c8]);
                simdgroup_multiply_accumulate(O_acc[1][c8], mp1, mv, O_acc[1][c8]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 4. Final normalization O *= diag(1 / l_row) and store to O
    if (lane == 0) {
        #pragma unroll
        for (uint lr = 0; lr < 4; ++lr) {
            const uint r = sm_r_base + lr;
            D_smem[(r >> 3) * 64 + (r & 7) * 9] = (l_row[lr] > 0.0f) ? (1.0f / l_row[lr]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        simdgroup_float8x8 D0, D1;
        simdgroup_load(D0, D_smem,      8, 0, false);
        simdgroup_load(D1, D_smem + 64, 8, 0, false);
        #pragma unroll
        for (uint c8 = 0; c8 < 8; ++c8) {
            simdgroup_multiply(O_acc[0][c8], D0, O_acc[0][c8]);
            simdgroup_multiply(O_acc[1][c8], D1, O_acc[1][c8]);
        }
    }

    const uint o_row_stride = p.n_heads * 256;
    const uint d_base = simd_id * 64;
    if (m_tg + 8 <= p.n_tok) {
        device float* o0 = O + (m_tg * p.n_heads + hk * 2 + 0) * 256 + d_base;
        device float* o1 = O + (m_tg * p.n_heads + hk * 2 + 1) * 256 + d_base;
        #pragma unroll
        for (uint c8 = 0; c8 < 8; ++c8) {
            simdgroup_store(O_acc[0][c8], o0 + c8 * 8, o_row_stride, 0, false);
            simdgroup_store(O_acc[1][c8], o1 + c8 * 8, o_row_stride, 0, false);
        }
    } else {
        const uint m_cnt = p.n_tok - m_tg;
        #pragma unroll
        for (uint r8 = 0; r8 < 2; ++r8) {
            #pragma unroll
            for (uint c8 = 0; c8 < 8; ++c8) {
                simdgroup_store(O_acc[r8][c8], my_s_partial + c8 * 8, 64, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint hq = hk * 2 + r8;
            for (uint t = 0; t < m_cnt; ++t) {
                device float* dst = O + ((m_tg + t) * p.n_heads + hq) * 256 + d_base;
                dst[lane]      = my_s_partial[t * 64 + lane];
                dst[lane + 32] = my_s_partial[t * 64 + lane + 32];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 5. GPU Argmax Stage 1 (262144 logits -> 256 (val, idx) pairs in ~7 us!)
// ============================================================================

struct ArgmaxPair {
    float val;
    uint  idx;
};

// Grid: (256, 1, 1), TG: (256, 1, 1)
kernel void argmax_stage1_f32(
    device const float* logits [[buffer(0)]],
    device ArgmaxPair* out [[buffer(1)]],
    constant uint& N [[buffer(2)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint stride = 256u * 256u; // 65536
    float best_v = -INFINITY;
    uint  best_i = 0;

    for (uint i = tgpig * 256u + tid; i < N; i += stride) {
        float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Simdgroup reduction
    for (uint offset = 16; offset > 0; offset >>= 1) {
        float ov = simd_shuffle_down(best_v, offset);
        uint  oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0) {
        tg_v[simd_id] = best_v;
        tg_i[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float bv = tg_v[0];
        uint  bi = tg_i[0];
        for (uint s = 1; s < 8; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                bv = tg_v[s];
                bi = tg_i[s];
            }
        }
        out[tgpig] = ArgmaxPair{bv, bi};
    }
}

// ============================================================================
// 6. Ultra-Lean SIMD-32 Multi-Row GEMV Helpers on Repacked Super-Tiles
// ============================================================================

static inline void accum_tile_q4_k(
    device const TileQ4_K& t,
    uint lane,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float x_sum,
    thread float acc[4])
{
    const uint sb = lane >> 1;
    const uint blk = lane >> 4;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const uint2  q  = t.qs[r][lane];
        const uchar2 sm = t.sm[r][sb];
        const half2  dd = t.dd[r][blk];

        const uchar4 b0 = as_type<uchar4>(q.x);
        const uchar4 b1 = as_type<uchar4>(q.y);

        const float dot_q = dot(float4(b0 & uchar(0x0F)), x0)
                          + dot(float4(b0 >> uchar(4)),   x1)
                          + dot(float4(b1 & uchar(0x0F)), x2)
                          + dot(float4(b1 >> uchar(4)),   x3);
        const float d_eff = float(dd.x) * float(sm.x);
        const float m_eff = float(dd.y) * float(sm.y);
        acc[r] = fma(d_eff, dot_q, fma(-m_eff, x_sum, acc[r]));
    }
}

static inline void accum_tile_q6_k(
    device const TileQ6_K& t,
    uint lane,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float x_sum,
    thread float acc[4])
{
    const uint blk = lane >> 4;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const uint2  ql = t.ql[r][lane];
        const uint   qh = t.qh[r][lane];
        const int8_t sc = t.sc[r][lane];
        const half   d  = t.d[r][blk];

        const uchar4 b0 = as_type<uchar4>(ql.x);
        const uchar4 b1 = as_type<uchar4>(ql.y);
        const uchar4 hv = as_type<uchar4>(qh);

        const uchar4 u0 = (b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4));
        const uchar4 u1 = (b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2));
        const uchar4 u2 = (b1 & uchar(0x0F)) |  (hv & uchar(0x30));
        const uchar4 u3 = (b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2));

        const float dot_u = dot(float4(u0), x0)
                          + dot(float4(u1), x1)
                          + dot(float4(u2), x2)
                          + dot(float4(u3), x3);
        const float s_eff = float(d) * float(sc);
        acc[r] = fma(s_eff, fma(-32.0f, x_sum, dot_u), acc[r]);
    }
}

static inline void accum_tile_q8_0(
    device const TileQ8_0& t,
    uint lane,
    float4 x0, float4 x1, float4 x2, float4 x3,
    thread float acc[4])
{
    const uint blk = lane >> 1;
    #pragma unroll
    for (uint r = 0; r < 4; ++r) {
        const uint4 q = t.qs[r][lane];
        const float s = float(t.d[r][blk]);

        const float dot_q = dot(float4(as_type<char4>(q.x)), x0)
                          + dot(float4(as_type<char4>(q.y)), x1)
                          + dot(float4(as_type<char4>(q.z)), x2)
                          + dot(float4(as_type<char4>(q.w)), x3);
        acc[r] = fma(s, dot_q, acc[r]);
    }
}

static inline void store_tile4(device float* Y, uint row_base, uint N, float4 tot) {
    if (row_base + 4 <= N) {
        *(device float4*)(Y + row_base) = tot;
    } else {
        if (row_base + 0 < N) Y[row_base + 0] = tot.x;
        if (row_base + 1 < N) Y[row_base + 1] = tot.y;
        if (row_base + 2 < N) Y[row_base + 2] = tot.z;
        if (row_base + 3 < N) Y[row_base + 3] = tot.w;
    }
}

struct MatmulParams {
    uint M;
    uint N;
    uint K;
    uint n_k2; // (K + 511) / 512
};

// ============================================================================
// 7A. Standalone Decode GEMV (No Split-K, for huge N like lm_head 262k)
//     Grid: ((N_tiles + NSG - 1) / NSG, 1, 1), TG: (32 * NSG, 1, 1)
// ============================================================================

kernel void matvec_tile_q4_k(
    device const TileQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig * n_sg + simd_id;
    const uint row_base = tile_id * 4;
    if (row_base >= p.N) return;

    device const TileQ4_K* w_tile = W + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float4 tot = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (lane == 0) store_tile4(Y, row_base, p.N, tot);
}

kernel void matvec_tile_q6_k(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig * n_sg + simd_id;
    const uint row_base = tile_id * 4;
    if (row_base >= p.N) return;

    device const TileQ6_K* w_tile = W + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float4 tot = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (lane == 0) store_tile4(Y, row_base, p.N, tot);
}

kernel void matvec_tile_q8_0(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig * n_sg + simd_id;
    const uint row_base = tile_id * 4;
    if (row_base >= p.N) return;

    device const TileQ8_0* w_tile = W + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    }

    const float4 tot = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (lane == 0) store_tile4(Y, row_base, p.N, tot);
}

// ============================================================================
// 7B. Intra-TG Split-K Decode GEMV (High-Occupancy for N = 2560: ffn_down, o_proj)
//     Grid: (N_tiles, 1, 1), TG: (32 * S_K, 1, 1) (S_K in 1..8)
//     All S_K simdgroups stream consecutive K-tiles of the same 4-row Super-Tile
//     in parallel, then reduce 16 floats in 128B TG memory with 1 single barrier!
// ============================================================================

kernel void matvec_tile_q4_k_sk(
    device const TileQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= p.N) return;

    device const TileQ4_K* w_tile = W + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (n_sg == 1) {
        if (lane == 0) store_tile4(Y, row_base, p.N, partial);
        return;
    }

    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_tile4(Y, row_base, p.N, tot);
    }
}

kernel void matvec_tile_q6_k_sk(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= p.N) return;

    device const TileQ6_K* w_tile = W + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (n_sg == 1) {
        if (lane == 0) store_tile4(Y, row_base, p.N, partial);
        return;
    }

    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_tile4(Y, row_base, p.N, tot);
    }
}

kernel void matvec_tile_q8_0_sk(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= p.N) return;

    device const TileQ8_0* w_tile = W + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (n_sg == 1) {
        if (lane == 0) store_tile4(Y, row_base, p.N, partial);
        return;
    }

    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_tile4(Y, row_base, p.N, tot);
    }
}

// ============================================================================
// 8. Fused Q+K+V Decode GEMV with Intra-TG Split-K (Grid: total_tiles, TG: 32*S_K)
//    For K=2560 (n_k2=5), S_K=5 -> 1024 TGs x 5 SGs = 5120 SGs (128 SGs/core)!
// ============================================================================

struct FusedQKVParams {
    uint N_q;
    uint N_k;
    uint N_v;
    uint K;
    uint n_k2;
};

kernel void matvec_qkv_sk_q4k_q4k_q4k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ4_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    const uint tile_g = tgpig;

    device const TileQ4_K* w_tile;
    device float* y_out;
    uint row_base;
    uint n_lim;

    if (tile_g < tq) {
        w_tile = Wq + tile_g * p.n_k2;
        y_out = Q_out;
        row_base = tile_g * 4;
        n_lim = p.N_q;
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        w_tile = Wk + tl * p.n_k2;
        y_out = K_out;
        row_base = tl * 4;
        n_lim = p.N_k;
    } else {
        const uint tl = tile_g - tq - tk;
        w_tile = Wv + tl * p.n_k2;
        y_out = V_out;
        row_base = tl * 4;
        n_lim = p.N_v;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (n_sg == 1) {
        if (lane == 0) store_tile4(y_out, row_base, n_lim, partial);
        return;
    }
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_tile4(y_out, row_base, n_lim, tot);
    }
}

kernel void matvec_qkv_sk_q4k_q4k_q6k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ6_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    const uint tile_g = tgpig;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device float* y_out;
    uint row_base;
    uint n_lim;

    if (tile_g < tq + tk) {
        device const TileQ4_K* w_tile = (tile_g < tq) ? (Wq + tile_g * p.n_k2) : (Wk + (tile_g - tq) * p.n_k2);
        y_out    = (tile_g < tq) ? Q_out : K_out;
        row_base = (tile_g < tq) ? (tile_g * 4) : ((tile_g - tq) * 4);
        n_lim    = (tile_g < tq) ? p.N_q : p.N_k;

        for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    } else {
        const uint tl = tile_g - tq - tk;
        device const TileQ6_K* w_tile = Wv + tl * p.n_k2;
        y_out    = V_out;
        row_base = tl * 4;
        n_lim    = p.N_v;

        for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (n_sg == 1) {
        if (lane == 0) store_tile4(y_out, row_base, n_lim, partial);
        return;
    }
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_tile4(y_out, row_base, n_lim, tot);
    }
}

kernel void matvec_qkv_sk_q8_0_q8_0_q8_0(
    device const TileQ8_0* Wq [[buffer(0)]],
    device const TileQ8_0* Wk [[buffer(1)]],
    device const TileQ8_0* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device float* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    const uint tile_g = tgpig;

    device const TileQ8_0* w_tile;
    device float* y_out;
    uint row_base;
    uint n_lim;

    if (tile_g < tq) {
        w_tile = Wq + tile_g * p.n_k2;
        y_out = Q_out;
        row_base = tile_g * 4;
        n_lim = p.N_q;
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        w_tile = Wk + tl * p.n_k2;
        y_out = K_out;
        row_base = tl * 4;
        n_lim = p.N_k;
    } else {
        const uint tl = tile_g - tq - tk;
        w_tile = Wv + tl * p.n_k2;
        y_out = V_out;
        row_base = tl * 4;
        n_lim = p.N_v;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (n_sg == 1) {
        if (lane == 0) store_tile4(y_out, row_base, n_lim, partial);
        return;
    }
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_tile4(y_out, row_base, n_lim, tot);
    }
}

// ============================================================================
// 9. Interleaved Single-Stream Gate + Up + GeGLU Decode GEMV!
//    Each Super-Tile holds [gate(2t), gate(2t+1), up(2t), up(2t+1)] in ONE
//    contiguous TileQ4_K / TileQ8_0!
//    - 5120 tiles (2x occupancy!)
//    - Half the register pressure (acc[4] instead of acc_g[4]+acc_u[4])!
//    - Single sequential memory stream per simdgroup!
// ============================================================================

// Grid: ((N/2 + NSG - 1) / NSG, 1, 1), TG: (32 * NSG, 1, 1)
kernel void matvec_interleaved_gate_up_geglu_q4_k(
    device const TileQ4_K* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig * n_sg + simd_id;
    const uint row_base = tile_id * 2;
    if (row_base >= p.N) return;

    device const TileQ4_K* w_tile = W_gu + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float g0 = simd_sum(acc[0]);
    const float g1 = simd_sum(acc[1]);
    const float u0 = simd_sum(acc[2]);
    const float u1 = simd_sum(acc[3]);

    if (lane == 0) {
        const float2 res = float2(gelu_tanh(g0) * u0, gelu_tanh(g1) * u1);
        if (row_base + 2 <= p.N) {
            *(device float2*)(Y + row_base) = res;
        } else {
            Y[row_base] = res.x;
        }
    }
}

kernel void matvec_interleaved_gate_up_geglu_q8_0(
    device const TileQ8_0* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig * n_sg + simd_id;
    const uint row_base = tile_id * 2;
    if (row_base >= p.N) return;

    device const TileQ8_0* w_tile = W_gu + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    }

    const float g0 = simd_sum(acc[0]);
    const float g1 = simd_sum(acc[1]);
    const float u0 = simd_sum(acc[2]);
    const float u1 = simd_sum(acc[3]);

    if (lane == 0) {
        const float2 res = float2(gelu_tanh(g0) * u0, gelu_tanh(g1) * u1);
        if (row_base + 2 <= p.N) {
            *(device float2*)(Y + row_base) = res;
        } else {
            Y[row_base] = res.x;
        }
    }
}

// Intra-TG Split-K variants for Interleaved Gate+Up+GeGLU (Grid: N/2, TG: 32*S_K)
kernel void matvec_interleaved_gate_up_geglu_q4_k_sk(
    device const TileQ4_K* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 2;
    if (row_base >= p.N) return;

    device const TileQ4_K* w_tile = W_gu + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        const float2 res = float2(gelu_tanh(tot.x) * tot.z, gelu_tanh(tot.y) * tot.w);
        if (row_base + 2 <= p.N) {
            *(device float2*)(Y + row_base) = res;
        } else {
            Y[row_base] = res.x;
        }
    }
}

kernel void matvec_interleaved_gate_up_geglu_q8_0_sk(
    device const TileQ8_0* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 2;
    if (row_base >= p.N) return;

    device const TileQ8_0* w_tile = W_gu + tile_id * p.n_k2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        const float2 res = float2(gelu_tanh(tot.x) * tot.z, gelu_tanh(tot.y) * tot.w);
        if (row_base + 2 <= p.N) {
            *(device float2*)(Y + row_base) = res;
        } else {
            Y[row_base] = res.x;
        }
    }
}

// ============================================================================
// 10. Batched Prefill GEMM on Repacked Super-Tiles (M > 1, up to 8 tokens/TG)
//     + Fused Interleaved Gate+Up+GeGLU Prefill GEMM!
// ============================================================================

kernel void matmul_tile_q4_k_m8(
    device const TileQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tile_id = tgpig.x;
    const uint row = tile_id * 4 + simd_id;
    if (row >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    device const TileQ4_K* w_tile = W + tile_id * p.n_k2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint sb = lane >> 1;
    const uint blk = lane >> 4;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileQ4_K& t = w_tile[k2];
        const uint2  q  = t.qs[simd_id][lane];
        const uchar2 sm = t.sm[simd_id][sb];
        const half2  dd = t.dd[simd_id][blk];

        const float d_eff = float(dd.x) * float(sm.x);
        const float m_eff = float(dd.y) * float(sm.y);

        const uchar4 b0 = as_type<uchar4>(q.x);
        const uchar4 b1 = as_type<uchar4>(q.y);

        const float4 w0 = fma(float4(b0 & uchar(0x0F)), float4(d_eff), float4(-m_eff));
        const float4 w1 = fma(float4(b0 >> uchar(4)),   float4(d_eff), float4(-m_eff));
        const float4 w2 = fma(float4(b1 & uchar(0x0F)), float4(d_eff), float4(-m_eff));
        const float4 w3 = fma(float4(b1 >> uchar(4)),   float4(d_eff), float4(-m_eff));

        const uint x_col = k2 * 512 + lane * 16;
        for (uint ti = 0; ti < m_cnt; ++ti) {
            device const float4* xp = (device const float4*)(X + (m0 + ti) * p.K + x_col);
            acc[ti] += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
        }
    }

    for (uint ti = 0; ti < m_cnt; ++ti) {
        const float sum = simd_sum(acc[ti]);
        if (lane == 0) {
            Y[(m0 + ti) * p.N + row] = sum;
        }
    }
}

kernel void matmul_tile_q6_k_m8(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tile_id = tgpig.x;
    const uint row = tile_id * 4 + simd_id;
    if (row >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    device const TileQ6_K* w_tile = W + tile_id * p.n_k2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint blk = lane >> 4;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileQ6_K& t = w_tile[k2];
        const uint2  ql = t.ql[simd_id][lane];
        const uint   qh = t.qh[simd_id][lane];
        const int8_t sc = t.sc[simd_id][lane];
        const half   d  = t.d[simd_id][blk];
        const float s_eff = float(d) * float(sc);

        const uchar4 b0 = as_type<uchar4>(ql.x);
        const uchar4 b1 = as_type<uchar4>(ql.y);
        const uchar4 hv = as_type<uchar4>(qh);

        const float4 w0 = (float4((b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4))) - 32.0f) * s_eff;
        const float4 w1 = (float4((b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2))) - 32.0f) * s_eff;
        const float4 w2 = (float4((b1 & uchar(0x0F)) |  (hv & uchar(0x30)))              - 32.0f) * s_eff;
        const float4 w3 = (float4((b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2))) - 32.0f) * s_eff;

        const uint x_col = k2 * 512 + lane * 16;
        for (uint ti = 0; ti < m_cnt; ++ti) {
            device const float4* xp = (device const float4*)(X + (m0 + ti) * p.K + x_col);
            acc[ti] += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
        }
    }

    for (uint ti = 0; ti < m_cnt; ++ti) {
        const float sum = simd_sum(acc[ti]);
        if (lane == 0) {
            Y[(m0 + ti) * p.N + row] = sum;
        }
    }
}

kernel void matmul_tile_q8_0_m8(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tile_id = tgpig.x;
    const uint row = tile_id * 4 + simd_id;
    if (row >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    device const TileQ8_0* w_tile = W + tile_id * p.n_k2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint blk = lane >> 1;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileQ8_0& t = w_tile[k2];
        const uint4 q = t.qs[simd_id][lane];
        const float s = float(t.d[simd_id][blk]);

        const float4 w0 = float4(as_type<char4>(q.x)) * s;
        const float4 w1 = float4(as_type<char4>(q.y)) * s;
        const float4 w2 = float4(as_type<char4>(q.z)) * s;
        const float4 w3 = float4(as_type<char4>(q.w)) * s;

        const uint x_col = k2 * 512 + lane * 16;
        for (uint ti = 0; ti < m_cnt; ++ti) {
            device const float4* xp = (device const float4*)(X + (m0 + ti) * p.K + x_col);
            acc[ti] += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
        }
    }

    for (uint ti = 0; ti < m_cnt; ++ti) {
        const float sum = simd_sum(acc[ti]);
        if (lane == 0) {
            Y[(m0 + ti) * p.N + row] = sum;
        }
    }
}

// Fused Interleaved Gate + Up + GeGLU Prefill GEMM!
// Grid: ((N + 1) / 2, (M + 7) / 8, 1), TG: (128, 1, 1)
// simd_id 0,1 compute gate[2*tile + 0..1], simd_id 2,3 compute up[2*tile + 0..1],
// fuse GeGLU in TG memory and write directly to gate_buf!
kernel void matmul_interleaved_gate_up_geglu_q4_k_m8(
    device const TileQ4_K* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tile_id = tgpig.x;
    const uint row_base = tile_id * 2;
    if (row_base >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    device const TileQ4_K* w_tile = W_gu + tile_id * p.n_k2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint sb = lane >> 1;
    const uint blk = lane >> 4;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileQ4_K& t = w_tile[k2];
        const uint2  q  = t.qs[simd_id][lane];
        const uchar2 sm = t.sm[simd_id][sb];
        const half2  dd = t.dd[simd_id][blk];

        const float d_eff = float(dd.x) * float(sm.x);
        const float m_eff = float(dd.y) * float(sm.y);

        const uchar4 b0 = as_type<uchar4>(q.x);
        const uchar4 b1 = as_type<uchar4>(q.y);

        const float4 w0 = fma(float4(b0 & uchar(0x0F)), float4(d_eff), float4(-m_eff));
        const float4 w1 = fma(float4(b0 >> uchar(4)),   float4(d_eff), float4(-m_eff));
        const float4 w2 = fma(float4(b1 & uchar(0x0F)), float4(d_eff), float4(-m_eff));
        const float4 w3 = fma(float4(b1 >> uchar(4)),   float4(d_eff), float4(-m_eff));

        const uint x_col = k2 * 512 + lane * 16;
        for (uint ti = 0; ti < m_cnt; ++ti) {
            device const float4* xp = (device const float4*)(X + (m0 + ti) * p.K + x_col);
            acc[ti] += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
        }
    }

    threadgroup float tg_vals[4][8];
    for (uint ti = 0; ti < m_cnt; ++ti) {
        const float sum = simd_sum(acc[ti]);
        if (lane == 0) {
            tg_vals[simd_id][ti] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id < 2 && lane < m_cnt) {
        const uint row = row_base + simd_id;
        if (row < p.N) {
            const float g = tg_vals[simd_id][lane];
            const float u = tg_vals[simd_id + 2][lane];
            Y[(m0 + lane) * p.N + row] = gelu_tanh(g) * u;
        }
    }
}

kernel void matmul_interleaved_gate_up_geglu_q8_0_m8(
    device const TileQ8_0* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tile_id = tgpig.x;
    const uint row_base = tile_id * 2;
    if (row_base >= p.N) return;

    const uint m0 = tgpig.y * 8;
    const uint m_cnt = min(8u, p.M - m0);
    device const TileQ8_0* w_tile = W_gu + tile_id * p.n_k2;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint blk = lane >> 1;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileQ8_0& t = w_tile[k2];
        const uint4 q = t.qs[simd_id][lane];
        const float s = float(t.d[simd_id][blk]);

        const float4 w0 = float4(as_type<char4>(q.x)) * s;
        const float4 w1 = float4(as_type<char4>(q.y)) * s;
        const float4 w2 = float4(as_type<char4>(q.z)) * s;
        const float4 w3 = float4(as_type<char4>(q.w)) * s;

        const uint x_col = k2 * 512 + lane * 16;
        for (uint ti = 0; ti < m_cnt; ++ti) {
            device const float4* xp = (device const float4*)(X + (m0 + ti) * p.K + x_col);
            acc[ti] += dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
        }
    }

    threadgroup float tg_vals[4][8];
    for (uint ti = 0; ti < m_cnt; ++ti) {
        const float sum = simd_sum(acc[ti]);
        if (lane == 0) {
            tg_vals[simd_id][ti] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id < 2 && lane < m_cnt) {
        const uint row = row_base + simd_id;
        if (row < p.N) {
            const float g = tg_vals[simd_id][lane];
            const float u = tg_vals[simd_id + 2][lane];
            Y[(m0 + lane) * p.N + row] = gelu_tanh(g) * u;
        }
    }
}

// ============================================================================
// 11. Hardware simdgroup_matrix<half, 8, 8> Tiled Prefill GEMM on Repacked
//     Super-Tiles (TileQ4_K, TileQ6_K, TileQ8_0) + Fused Interleaved GeGLU!
//
//     Bank-conflict-free padded threadgroup memory:
//       - BK=32 -> stride = 40 halfs (80 B = 20 banks -> all 32 banks hit once)
//       - BK=64 -> stride = 72 halfs (144 B = 36 banks -> all 32 banks hit once)
//     FP32 accumulation in simdgroup_float8x8 for full numerical stability.
//     Tail-safe for arbitrary M and N.
// ============================================================================

static inline void dequant16_tile_q4_k(
    device const TileQ4_K& t, uint r, uint lane,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3)
{
    const uint2  q  = t.qs[r][lane];
    const uchar2 sm = t.sm[r][lane >> 1];
    const half2  dd = t.dd[r][lane >> 4];

    const half d_h = half(float(dd.x) * float(sm.x));
    const half m_h = half(-float(dd.y) * float(sm.y));

    const uchar4 b0 = as_type<uchar4>(q.x);
    const uchar4 b1 = as_type<uchar4>(q.y);

    w0 = fma(half4(b0 & uchar(0x0F)), half4(d_h), half4(m_h));
    w1 = fma(half4(b0 >> uchar(4)),   half4(d_h), half4(m_h));
    w2 = fma(half4(b1 & uchar(0x0F)), half4(d_h), half4(m_h));
    w3 = fma(half4(b1 >> uchar(4)),   half4(d_h), half4(m_h));
}

static inline void dequant16_tile_q6_k(
    device const TileQ6_K& t, uint r, uint lane,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3)
{
    const uint2  ql = t.ql[r][lane];
    const uint   qh = t.qh[r][lane];
    const int8_t sc = t.sc[r][lane];
    const half   d  = t.d[r][lane >> 4];
    const half   s_h = half(float(d) * float(sc));

    const uchar4 b0 = as_type<uchar4>(ql.x);
    const uchar4 b1 = as_type<uchar4>(ql.y);
    const uchar4 hv = as_type<uchar4>(qh);

    const uchar4 u0 = (b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4));
    const uchar4 u1 = (b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2));
    const uchar4 u2 = (b1 & uchar(0x0F)) |  (hv & uchar(0x30));
    const uchar4 u3 = (b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2));

    w0 = (half4(u0) - half4(32.0h)) * s_h;
    w1 = (half4(u1) - half4(32.0h)) * s_h;
    w2 = (half4(u2) - half4(32.0h)) * s_h;
    w3 = (half4(u3) - half4(32.0h)) * s_h;
}

static inline void dequant16_tile_q8_0(
    device const TileQ8_0& t, uint r, uint lane,
    thread half4& w0, thread half4& w1, thread half4& w2, thread half4& w3)
{
    const uint4 q = t.qs[r][lane];
    const half  s = t.d[r][lane >> 1];

    w0 = half4(as_type<char4>(q.x)) * s;
    w1 = half4(as_type<char4>(q.y)) * s;
    w2 = half4(as_type<char4>(q.z)) * s;
    w3 = half4(as_type<char4>(q.w)) * s;
}

// ----------------------------------------------------------------------------
// 11A. 64x64x32 MMA GEMM (4 simdgroups = 128 threads, 10 KB TG memory)
//      tgpig.x = M tile (or N tile if swap_xy), tgpig.y = N tile (or M tile)
//      Each SG computes 32(M) x 32(N) via 4x4 simdgroup_float8x8 accumulators.
// ----------------------------------------------------------------------------
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          bool FusedGeGLU>
static inline void matmul_mma_64x64x32_impl(
    device const TileT* W,
    device const float* X,
    device float* Y,
    constant MatmulParams& p,
    threadgroup uint4* shmem_raw,
    uint3 tgpig,
    uint tid,
    uint lane,
    uint simd_id)
{
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint SA_STRIDE = 40; // 80 B = 20 banks -> conflict-free
    constexpr uint SB_STRIDE = 40; // 80 B = 20 banks -> conflict-free

    const uint m0 = tgpig.x * BM;
    const uint n_blk = tgpig.y;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half* sa = (threadgroup half*)shmem_raw;
    threadgroup half* sb = sa + BN * SA_STRIDE;

    const uint w_row_loc = tid >> 1; // 0..63
    const uint w_sub_k   = tid & 1;  // 0..1

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2; // 0..15 (16 interleaved tiles = 32 channels)
        w_r               = w_row_loc & 3;  // 0,1 = gate; 2,3 = up
        const uint max_t  = (p.N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1); // 0..31
        const uint sg_n_i = c_loc >> 4;               // 0 or 1
        const uint c_in   = c_loc & 15;               // 0..15
        const uint is_up  = w_r >> 1;                 // 0 or 1
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, p.N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * p.n_k2;

    const uint x_row_loc = tid >> 1; // 0..63
    const uint x_sub_k   = tid & 1;  // 0..1
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < p.M);
    device const float* x_row_ptr = X + (x_valid ? x_row_g : (p.M - 1)) * p.K;

    simdgroup_float8x8 mc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 32;
    const uint sg_n = (simd_id &  1) * 32;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileT& wt = w_ptr[k2];
        const uint k_base_tile = k2 * 512;

        for (uint s = 0; s < 16; ++s) {
            const uint tile_lane = (s << 1) | w_sub_k;
            const uint k_col = k_base_tile + tile_lane * 16;

            half4 w0, w1, w2, w3;
            DequantFn(wt, w_r, tile_lane, w0, w1, w2, w3);

            half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
            if (x_valid && (k_col < p.K)) {
                device const float4* xp = (device const float4*)(x_row_ptr + k_col);
                x0 = half4(xp[0]);
                x1 = half4(xp[1]);
                x2 = half4(xp[2]);
                x3 = half4(xp[3]);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half4* sa_dst = (threadgroup half4*)(sa + sa_row * SA_STRIDE + w_sub_k * 16);
            sa_dst[0] = w0;
            sa_dst[1] = w1;
            sa_dst[2] = w2;
            sa_dst[3] = w3;

            threadgroup half4* sb_dst = (threadgroup half4*)(sb + x_row_loc * SB_STRIDE + x_sub_k * 16);
            sb_dst[0] = x0;
            sb_dst[1] = x1;
            sb_dst[2] = x2;
            sb_dst[3] = x3;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ik = 0; ik < 32; ik += 8) {
                simdgroup_half8x8 mb[4];
                simdgroup_half8x8 ma[4];

                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    simdgroup_load(mb[i], sb + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(ma[j], sa + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                    }
                }
            }
        }
    }

    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        const uint c_in_sg = lane & 15;
        const uint row_off = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;

        for (uint hm = 0; hm < 2; ++hm) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[hm * 2 + 0][j], sg_out + j * 8,           32, 0, false);
                simdgroup_store(mc[hm * 2 + 1][j], sg_out + 8 * 32 + j * 8,  32, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (c_global < p.N) {
                const uint m_base = m0 + sg_m + hm * 16;
                #pragma unroll
                for (uint rr = 0; rr < 16; rr += 2) {
                    const uint r_loc = rr + row_off;
                    const uint m_g = m_base + r_loc;
                    if (m_g < p.M) {
                        const float g = sg_out[r_loc * 32 + c_in_sg];
                        const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                        Y[m_g * p.N + c_global] = gelu_tanh(g) * u;
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else if (m0 + BM <= p.M && n0 + BN <= p.N) {
        device float* C = Y + (m0 + sg_m) * p.N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * p.N + (j * 8), p.N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        const uint n_g = n0 + sg_n + lane;

        for (uint hm = 0; hm < 2; ++hm) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[hm * 2 + 0][j], sg_out + j * 8,          32, 0, false);
                simdgroup_store(mc[hm * 2 + 1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (n_g < p.N) {
                const uint m_base = m0 + sg_m + hm * 16;
                for (uint r_loc = 0; r_loc < 16; ++r_loc) {
                    const uint m_g = m_base + r_loc;
                    if (m_g < p.M) {
                        Y[m_g * p.N + n_g] = sg_out[r_loc * 32 + lane];
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ----------------------------------------------------------------------------
// 11B. 32x64x32 MMA GEMM (4 simdgroups = 128 threads, 8 KB TG memory)
//      Lower register count (8 accumulators/SG) & great for small M (8..32)
//      or small N (K/V/O projections).
// ----------------------------------------------------------------------------
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          bool FusedGeGLU>
static inline void matmul_mma_32x64x32_impl(
    device const TileT* W,
    device const float* X,
    device float* Y,
    constant MatmulParams& p,
    threadgroup uint4* shmem_raw,
    uint3 tgpig,
    uint tid,
    uint lane,
    uint simd_id)
{
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint SA_STRIDE = 40;
    constexpr uint SB_STRIDE = 40;

    const uint m0 = tgpig.x * BM;
    const uint n_blk = tgpig.y;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half* sa = (threadgroup half*)shmem_raw;
    threadgroup half* sb = sa + BN * SA_STRIDE;

    const uint w_row_loc = tid >> 1; // 0..63
    const uint w_sub_k   = tid & 1;  // 0..1

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2;
        w_r               = w_row_loc & 3;
        const uint max_t  = (p.N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1);
        const uint sg_n_i = c_loc >> 4;
        const uint c_in   = c_loc & 15;
        const uint is_up  = w_r >> 1;
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, p.N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * p.n_k2;

    const uint x_row_loc = tid >> 2; // 0..31
    const uint x_sub_k   = tid & 3;  // 0..3 (8 elements/thread)
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < p.M);
    device const float* x_row_ptr = X + (x_valid ? x_row_g : (p.M - 1)) * p.K;

    simdgroup_float8x8 mc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 16;
    const uint sg_n = (simd_id &  1) * 32;

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileT& wt = w_ptr[k2];
        const uint k_base_tile = k2 * 512;

        for (uint s = 0; s < 16; ++s) {
            const uint tile_lane = (s << 1) | w_sub_k;
            half4 w0, w1, w2, w3;
            DequantFn(wt, w_r, tile_lane, w0, w1, w2, w3);

            const uint x_col = k_base_tile + s * 32 + x_sub_k * 8;
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (x_valid && (x_col < p.K)) {
                device const float4* xp = (device const float4*)(x_row_ptr + x_col);
                x0 = half4(xp[0]);
                x1 = half4(xp[1]);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half4* sa_dst = (threadgroup half4*)(sa + sa_row * SA_STRIDE + w_sub_k * 16);
            sa_dst[0] = w0;
            sa_dst[1] = w1;
            sa_dst[2] = w2;
            sa_dst[3] = w3;

            threadgroup half4* sb_dst = (threadgroup half4*)(sb + x_row_loc * SB_STRIDE + x_sub_k * 8);
            sb_dst[0] = x0;
            sb_dst[1] = x1;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ik = 0; ik < 32; ik += 8) {
                simdgroup_half8x8 mb[2];
                simdgroup_half8x8 ma[4];

                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_load(mb[i], sb + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(ma[j], sa + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                    }
                }
            }
        }
    }

    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg = lane & 15;
        const uint row_off = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < p.N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 16; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < p.M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * p.N + c_global] = gelu_tanh(g) * u;
                }
            }
        }
    } else if (m0 + BM <= p.M && n0 + BN <= p.N) {
        device float* C = Y + (m0 + sg_m) * p.N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * p.N + (j * 8), p.N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < p.N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 16; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < p.M) {
                    Y[m_g * p.N + n_g] = sg_out[r_loc * 32 + lane];
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 11C. 64x64x64 MMA GEMM (8 simdgroups = 256 threads, 18.4 KB TG memory)
//      4(M) x 2(N) simdgroup grid -> each SG computes 16(M) x 32(N) (8 accs).
//      2x fewer barriers, 4-lane coalesced K loads, 1-pass GeGLU & tail store!
// ----------------------------------------------------------------------------
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          bool FusedGeGLU>
static inline void matmul_mma_64x64x64_impl(
    device const TileT* W,
    device const float* X,
    device float* Y,
    constant MatmulParams& p,
    threadgroup uint4* shmem_raw,
    uint3 tgpig,
    uint tid,
    uint lane,
    uint simd_id)
{
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint SA_STRIDE = 72; // 144 B = 36 banks -> conflict-free
    constexpr uint SB_STRIDE = 72;

    const uint m0 = tgpig.x * BM;
    const uint n_blk = tgpig.y;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= p.M || n0 >= p.N) return;

    threadgroup half* sa = (threadgroup half*)shmem_raw;
    threadgroup half* sb = sa + BN * SA_STRIDE;

    const uint w_row_loc = tid >> 2; // 0..63
    const uint w_sub_k   = tid & 3;  // 0..3 (4 lanes = 64 K-elems/row!)

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2;
        w_r               = w_row_loc & 3;
        const uint max_t  = (p.N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1);
        const uint sg_n_i = c_loc >> 4;
        const uint c_in   = c_loc & 15;
        const uint is_up  = w_r >> 1;
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, p.N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * p.n_k2;

    const uint x_row_loc = tid >> 2; // 0..63
    const uint x_sub_k   = tid & 3;  // 0..3
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < p.M);
    device const float* x_row_ptr = X + (x_valid ? x_row_g : (p.M - 1)) * p.K;

    simdgroup_float8x8 mc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 16; // 0, 16, 32, 48
    const uint sg_n = (simd_id &  1) * 32; // 0, 32

    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const TileT& wt = w_ptr[k2];
        const uint k_base_tile = k2 * 512;

        for (uint s = 0; s < 8; ++s) {
            const uint tile_lane = (s << 2) | w_sub_k;
            const uint k_col = k_base_tile + tile_lane * 16;

            half4 w0, w1, w2, w3;
            DequantFn(wt, w_r, tile_lane, w0, w1, w2, w3);

            half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
            if (x_valid && (k_col < p.K)) {
                device const float4* xp = (device const float4*)(x_row_ptr + k_col);
                x0 = half4(xp[0]);
                x1 = half4(xp[1]);
                x2 = half4(xp[2]);
                x3 = half4(xp[3]);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            threadgroup half4* sa_dst = (threadgroup half4*)(sa + sa_row * SA_STRIDE + w_sub_k * 16);
            sa_dst[0] = w0;
            sa_dst[1] = w1;
            sa_dst[2] = w2;
            sa_dst[3] = w3;

            threadgroup half4* sb_dst = (threadgroup half4*)(sb + x_row_loc * SB_STRIDE + x_sub_k * 16);
            sb_dst[0] = x0;
            sb_dst[1] = x1;
            sb_dst[2] = x2;
            sb_dst[3] = x3;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ik = 0; ik < 64; ik += 8) {
                simdgroup_half8x8 mb[2];
                simdgroup_half8x8 ma[4];

                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_load(mb[i], sb + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(ma[j], sa + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
                }
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                    }
                }
            }
        }
    }

    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg = lane & 15;
        const uint row_off = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < p.N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 16; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < p.M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * p.N + c_global] = gelu_tanh(g) * u;
                }
            }
        }
    } else if (m0 + BM <= p.M && n0 + BN <= p.N) {
        device float* C = Y + (m0 + sg_m) * p.N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * p.N + (j * 8), p.N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < p.N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 16; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < p.M) {
                    Y[m_g * p.N + n_g] = sg_out[r_loc * 32 + lane];
                }
            }
        }
    }
}

// Kernel entrypoints (note: threadgroup memory is passed from kernel scope or declared in impl?
// Wait: in MSL, threadgroup variables can only be declared in kernel functions! Let's pass shmem_raw!)
#define DEFINE_MMA_KERNEL(KNAME, IMPL, TILE_T, DEQ_FN, GEGLU, SHMEM_U4) \
kernel void KNAME( \
    device const TILE_T* W [[buffer(0)]], \
    device const float* X [[buffer(1)]], \
    device float* Y [[buffer(2)]], \
    constant MatmulParams& p [[buffer(3)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup uint4 shmem_raw[SHMEM_U4]; \
    IMPL<TILE_T, DEQ_FN, GEGLU>(W, X, Y, p, shmem_raw, tgpig, tid, lane, simd_id); \
}

DEFINE_MMA_KERNEL(matmul_mma_64x64x32_q4_k,          matmul_mma_64x64x32_impl, TileQ4_K, dequant16_tile_q4_k, false, (64*40 + 64*40)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x32_q6_k,          matmul_mma_64x64x32_impl, TileQ6_K, dequant16_tile_q6_k, false, (64*40 + 64*40)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x32_q8_0,          matmul_mma_64x64x32_impl, TileQ8_0, dequant16_tile_q8_0, false, (64*40 + 64*40)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x32_gu_geglu_q4_k, matmul_mma_64x64x32_impl, TileQ4_K, dequant16_tile_q4_k, true,  (64*40 + 64*40)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x32_gu_geglu_q8_0, matmul_mma_64x64x32_impl, TileQ8_0, dequant16_tile_q8_0, true,  (64*40 + 64*40)/8)

DEFINE_MMA_KERNEL(matmul_mma_32x64x32_q4_k,          matmul_mma_32x64x32_impl, TileQ4_K, dequant16_tile_q4_k, false, 8192/16)
DEFINE_MMA_KERNEL(matmul_mma_32x64x32_q6_k,          matmul_mma_32x64x32_impl, TileQ6_K, dequant16_tile_q6_k, false, 8192/16)
DEFINE_MMA_KERNEL(matmul_mma_32x64x32_q8_0,          matmul_mma_32x64x32_impl, TileQ8_0, dequant16_tile_q8_0, false, 8192/16)
DEFINE_MMA_KERNEL(matmul_mma_32x64x32_gu_geglu_q4_k, matmul_mma_32x64x32_impl, TileQ4_K, dequant16_tile_q4_k, true,  8192/16)
DEFINE_MMA_KERNEL(matmul_mma_32x64x32_gu_geglu_q8_0, matmul_mma_32x64x32_impl, TileQ8_0, dequant16_tile_q8_0, true,  8192/16)

DEFINE_MMA_KERNEL(matmul_mma_64x64x64_q4_k,          matmul_mma_64x64x64_impl, TileQ4_K, dequant16_tile_q4_k, false, (64*72 + 64*72)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x64_q6_k,          matmul_mma_64x64x64_impl, TileQ6_K, dequant16_tile_q6_k, false, (64*72 + 64*72)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x64_q8_0,          matmul_mma_64x64x64_impl, TileQ8_0, dequant16_tile_q8_0, false, (64*72 + 64*72)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x64_gu_geglu_q4_k, matmul_mma_64x64x64_impl, TileQ4_K, dequant16_tile_q4_k, true,  (64*72 + 64*72)/8)
DEFINE_MMA_KERNEL(matmul_mma_64x64x64_gu_geglu_q8_0, matmul_mma_64x64x64_impl, TileQ8_0, dequant16_tile_q8_0, true,  (64*72 + 64*72)/8)

// ============================================================================
// 12. Phase 2: Double-Buffered FP16-X MMA GEMMs (1 barrier/K-step, 2x less X BW!)
//     + Fused Q+K+V Prefill MMA + Direct FP16 Gate+Up+GeGLU Output!
// ============================================================================

struct FusedQKVPrefillParams {
    uint M;
    uint N_q;
    uint N_k;
    uint N_v;
    uint K;
    uint n_k2;
};

// 12A. Double-Buffered 64x64x32 (4 SGs = 128t, 20 KB TG mem, 1 barrier/step!)
//      Reads device const half* X (via 2x 16B uint4 loads!).
//      When FusedGeGLU==true, writes half directly to Y (for zero-cast ffn_down!).
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          typename OutT,
          bool FusedGeGLU>
static inline void matmul_mma_db_64x64x32_f16x_impl(
    device const TileT* W,
    device const half* X,
    device OutT* Y,
    uint M, uint N, uint K, uint n_k2,
    uint m_blk, uint n_blk,
    threadgroup uint4* shmem_raw,
    uint tid, uint lane, uint simd_id)
{
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint SA_STRIDE = 40;
    constexpr uint SB_STRIDE = 40;
    constexpr uint BUF_ELEMS = BN * SA_STRIDE + BM * SB_STRIDE; // 5120 halfs = 10240 B per buf

    const uint grid_m = (M + BM - 1) / BM;
    const uint grid_n = FusedGeGLU ? ((N + 31) >> 5) : ((N + BN - 1) / BN);
    const uint linear = n_blk * grid_m + m_blk;
    constexpr uint SWZ_M = 8;
    const uint strip = linear / (SWZ_M * grid_n);
    const uint rem   = linear - strip * (SWZ_M * grid_n);
    const uint m_in_strip = min(SWZ_M, grid_m - strip * SWZ_M);
    n_blk = rem / m_in_strip;
    m_blk = strip * SWZ_M + (rem - n_blk * m_in_strip);

    const uint m0 = m_blk * BM;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= M || n0 >= N) return;

    threadgroup half* buf0 = (threadgroup half*)shmem_raw;
    threadgroup half* buf1 = buf0 + BUF_ELEMS;

    const uint w_row_loc = tid >> 1; // 0..63
    const uint w_sub_k   = tid & 1;  // 0..1

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2;
        w_r               = w_row_loc & 3;
        const uint max_t  = (N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1);
        const uint sg_n_i = c_loc >> 4;
        const uint c_in   = c_loc & 15;
        const uint is_up  = w_r >> 1;
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * n_k2;

    const uint x_row_loc = tid >> 1;
    const uint x_sub_k   = tid & 1;
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < M);
    device const half* x_row_ptr = X + (x_valid ? x_row_g : (M - 1)) * K;

    simdgroup_float8x8 mc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 32;
    const uint sg_n = (simd_id &  1) * 32;
    const uint total_s = n_k2 * 16;

    const uint sa_off = sa_row * SA_STRIDE + w_sub_k * 16;
    const uint sb_off = BN * SA_STRIDE + x_row_loc * SB_STRIDE + x_sub_k * 16;

    // Prologue: step 0 -> buf0
    {
        const uint tile_lane = w_sub_k;
        half4 w0, w1, w2, w3;
        DequantFn(w_ptr[0], w_r, tile_lane, w0, w1, w2, w3);

        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        const uint k_col = tile_lane * 16;
        if (x_valid && (k_col < K)) {
            device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
            const uint4 v0 = xp[0];
            const uint4 v1 = xp[1];
            x0 = as_type<half4>(v0.xy);
            x1 = as_type<half4>(v0.zw);
            x2 = as_type<half4>(v1.xy);
            x3 = as_type<half4>(v1.zw);
        }

        threadgroup half4* sa_dst = (threadgroup half4*)(buf0 + sa_off);
        sa_dst[0] = w0; sa_dst[1] = w1; sa_dst[2] = w2; sa_dst[3] = w3;
        threadgroup half4* sb_dst = (threadgroup half4*)(buf0 + sb_off);
        sb_dst[0] = x0; sb_dst[1] = x1; sb_dst[2] = x2; sb_dst[3] = x3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Main double-buffered loop: 1 barrier per K-step!
    for (uint step = 1; step < total_s; ++step) {
        threadgroup half* cur_buf = ((step & 1) != 0) ? buf0 : buf1;
        threadgroup half* nxt_buf = ((step & 1) != 0) ? buf1 : buf0;

        // 1. Issue global loads & dequant for NEXT step into registers
        const uint k2 = step >> 4;
        const uint s  = step & 15;
        const uint tile_lane = (s << 1) | w_sub_k;
        const uint k_col = (k2 << 9) + (tile_lane << 4);

        half4 w0, w1, w2, w3;
        DequantFn(w_ptr[k2], w_r, tile_lane, w0, w1, w2, w3);

        half4 x0 = half4(0.0h), x1 = half4(0.0h), x2 = half4(0.0h), x3 = half4(0.0h);
        if (x_valid && (k_col < K)) {
            device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
            const uint4 v0 = xp[0];
            const uint4 v1 = xp[1];
            x0 = as_type<half4>(v0.xy);
            x1 = as_type<half4>(v0.zw);
            x2 = as_type<half4>(v1.xy);
            x3 = as_type<half4>(v1.zw);
        }

        // 2. MMA on CURRENT buffer while global loads overlap!
        threadgroup const half* sa_cur = cur_buf;
        threadgroup const half* sb_cur = cur_buf + BN * SA_STRIDE;
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mb[4];
            simdgroup_half8x8 ma[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(mb[i], sb_cur + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(ma[j], sa_cur + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                }
            }
        }

        // 3. Store prefetched NEXT tile into nxt_buf + SINGLE barrier!
        threadgroup half4* sa_dst = (threadgroup half4*)(nxt_buf + sa_off);
        sa_dst[0] = w0; sa_dst[1] = w1; sa_dst[2] = w2; sa_dst[3] = w3;
        threadgroup half4* sb_dst = (threadgroup half4*)(nxt_buf + sb_off);
        sb_dst[0] = x0; sb_dst[1] = x1; sb_dst[2] = x2; sb_dst[3] = x3;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue MMA on final buffer
    {
        threadgroup const half* cur_buf = (((total_s - 1) & 1) == 0) ? buf0 : buf1;
        threadgroup const half* sa_cur = cur_buf;
        threadgroup const half* sb_cur = cur_buf + BN * SA_STRIDE;
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mb[4];
            simdgroup_half8x8 ma[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(mb[i], sb_cur + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(ma[j], sa_cur + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                }
            }
        }
    }

    // Output store (20480 B >= 4 * 32 * 32 * 4 = 16384 B -> 1-pass epilogue!)
    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (32 * 32);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], sg_out + (i * 8) * 32 + j * 8, 32, 0, false);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg  = lane & 15;
        const uint row_off  = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 32; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * N + c_global] = OutT(gelu_tanh(g) * u);
                }
            }
        }
    } else if (m0 + BM <= M && n0 + BN <= N) {
        device float* C = ((device float*)Y) + (m0 + sg_m) * N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * N + (j * 8), N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (32 * 32);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], sg_out + (i * 8) * 32 + j * 8, 32, 0, false);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 32; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    Y[m_g * N + n_g] = OutT(sg_out[r_loc * 32 + lane]);
                }
            }
        }
    }
}

// 12B. Double-Buffered 32x64x32 (4 SGs = 128t, 15.36 KB TG mem, 8 accs/SG, 1 barrier/step!)
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          typename OutT,
          bool FusedGeGLU>
static inline void matmul_mma_db_32x64x32_f16x_impl(
    device const TileT* W,
    device const half* X,
    device OutT* Y,
    uint M, uint N, uint K, uint n_k2,
    uint m_blk, uint n_blk,
    threadgroup uint4* shmem_raw,
    uint tid, uint lane, uint simd_id)
{
    constexpr uint BM = 32;
    constexpr uint BN = 64;
    constexpr uint SA_STRIDE = 40;
    constexpr uint SB_STRIDE = 40;
    constexpr uint BUF_ELEMS = BN * SA_STRIDE + BM * SB_STRIDE; // 3840 halfs = 7680 B per buf

    const uint grid_m = (M + BM - 1) / BM;
    const uint grid_n = FusedGeGLU ? ((N + 31) >> 5) : ((N + BN - 1) / BN);
    const uint linear = n_blk * grid_m + m_blk;
    constexpr uint SWZ_M = 8;
    const uint strip = linear / (SWZ_M * grid_n);
    const uint rem   = linear - strip * (SWZ_M * grid_n);
    const uint m_in_strip = min(SWZ_M, grid_m - strip * SWZ_M);
    n_blk = rem / m_in_strip;
    m_blk = strip * SWZ_M + (rem - n_blk * m_in_strip);

    const uint m0 = m_blk * BM;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= M || n0 >= N) return;

    threadgroup half* buf0 = (threadgroup half*)shmem_raw;
    threadgroup half* buf1 = buf0 + BUF_ELEMS;

    const uint w_row_loc = tid >> 1;
    const uint w_sub_k   = tid & 1;

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2;
        w_r               = w_row_loc & 3;
        const uint max_t  = (N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1);
        const uint sg_n_i = c_loc >> 4;
        const uint c_in   = c_loc & 15;
        const uint is_up  = w_r >> 1;
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * n_k2;

    const uint x_row_loc = tid >> 2; // 0..31
    const uint x_sub_k   = tid & 3;  // 0..3 (8 halfs = 1 uint4!)
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < M);
    device const half* x_row_ptr = X + (x_valid ? x_row_g : (M - 1)) * K;

    simdgroup_float8x8 mc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 16;
    const uint sg_n = (simd_id &  1) * 32;
    const uint total_s = n_k2 * 16;

    const uint sa_off = sa_row * SA_STRIDE + w_sub_k * 16;
    const uint sb_off = BN * SA_STRIDE + x_row_loc * SB_STRIDE + x_sub_k * 8;

    // Prologue: step 0 -> buf0
    {
        const uint tile_lane = w_sub_k;
        half4 w0, w1, w2, w3;
        DequantFn(w_ptr[0], w_r, tile_lane, w0, w1, w2, w3);

        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        const uint x_col = x_sub_k * 8;
        if (x_valid && (x_col < K)) {
            const uint4 xv = *(device const uint4*)(x_row_ptr + x_col);
            x0 = as_type<half4>(xv.xy);
            x1 = as_type<half4>(xv.zw);
        }

        threadgroup half4* sa_dst = (threadgroup half4*)(buf0 + sa_off);
        sa_dst[0] = w0; sa_dst[1] = w1; sa_dst[2] = w2; sa_dst[3] = w3;
        threadgroup half4* sb_dst = (threadgroup half4*)(buf0 + sb_off);
        sb_dst[0] = x0; sb_dst[1] = x1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 1; step < total_s; ++step) {
        threadgroup half* cur_buf = ((step & 1) != 0) ? buf0 : buf1;
        threadgroup half* nxt_buf = ((step & 1) != 0) ? buf1 : buf0;

        const uint k2 = step >> 4;
        const uint s  = step & 15;
        const uint tile_lane = (s << 1) | w_sub_k;

        half4 w0, w1, w2, w3;
        DequantFn(w_ptr[k2], w_r, tile_lane, w0, w1, w2, w3);

        const uint x_col = (k2 << 9) + (s << 5) + (x_sub_k << 3);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (x_valid && (x_col < K)) {
            const uint4 xv = *(device const uint4*)(x_row_ptr + x_col);
            x0 = as_type<half4>(xv.xy);
            x1 = as_type<half4>(xv.zw);
        }

        threadgroup const half* sa_cur = cur_buf;
        threadgroup const half* sb_cur = cur_buf + BN * SA_STRIDE;
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mb[2];
            simdgroup_half8x8 ma[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(mb[i], sb_cur + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(ma[j], sa_cur + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                }
            }
        }

        threadgroup half4* sa_dst = (threadgroup half4*)(nxt_buf + sa_off);
        sa_dst[0] = w0; sa_dst[1] = w1; sa_dst[2] = w2; sa_dst[3] = w3;
        threadgroup half4* sb_dst = (threadgroup half4*)(nxt_buf + sb_off);
        sb_dst[0] = x0; sb_dst[1] = x1;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue MMA on final buffer
    {
        threadgroup const half* cur_buf = (((total_s - 1) & 1) == 0) ? buf0 : buf1;
        threadgroup const half* sa_cur = cur_buf;
        threadgroup const half* sb_cur = cur_buf + BN * SA_STRIDE;
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mb[2];
            simdgroup_half8x8 ma[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(mb[i], sb_cur + (sg_m + i * 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(ma[j], sa_cur + (sg_n + j * 8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            }
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 2; ++i) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(mc[i][j], mb[i], ma[j], mc[i][j]);
                }
            }
        }
    }

    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg  = lane & 15;
        const uint row_off  = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 16; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * N + c_global] = OutT(gelu_tanh(g) * u);
                }
            }
        }
    } else if (m0 + BM <= M && n0 + BN <= N) {
        device float* C = ((device float*)Y) + (m0 + sg_m) * N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * N + (j * 8), N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 16; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    Y[m_g * N + n_g] = OutT(sg_out[r_loc * 32 + lane]);
                }
            }
        }
    }
}

#define DEFINE_MMA_DB_F16X_KERNEL(KNAME, IMPL, TILE_T, DEQ_FN, OUT_T, GEGLU, SHMEM_U4) \
kernel void KNAME( \
    device const TILE_T* W [[buffer(0)]], \
    device const half* X [[buffer(1)]], \
    device OUT_T* Y [[buffer(2)]], \
    constant MatmulParams& p [[buffer(3)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup uint4 shmem_raw[SHMEM_U4]; \
    IMPL<TILE_T, DEQ_FN, OUT_T, GEGLU>(W, X, Y, p.M, p.N, p.K, p.n_k2, tgpig.x, tgpig.y, shmem_raw, tid, lane, simd_id); \
}

DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_q4_k,          matmul_mma_db_64x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, float, false, 20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_q6_k,          matmul_mma_db_64x64x32_f16x_impl, TileQ6_K, dequant16_tile_q6_k, float, false, 20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_q8_0,          matmul_mma_db_64x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, float, false, 20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_gu_geglu_q4_k, matmul_mma_db_64x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, half,  true,  20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_gu_geglu_q8_0, matmul_mma_db_64x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, half,  true,  20480/16)

DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_32x64x32_q4_k,          matmul_mma_db_32x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, float, false, 15360/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_32x64x32_q6_k,          matmul_mma_db_32x64x32_f16x_impl, TileQ6_K, dequant16_tile_q6_k, float, false, 15360/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_32x64x32_q8_0,          matmul_mma_db_32x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, float, false, 15360/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_32x64x32_gu_geglu_q4_k, matmul_mma_db_32x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, half,  true,  15360/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_32x64x32_gu_geglu_q8_0, matmul_mma_db_32x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, half,  true,  15360/16)

// Fused Q+K+V Prefill MMA (eliminates wave quantization on K/V & keeps X hot in L2!)
#define DEFINE_MMA_DB_QKV_SAME_KERNEL(KNAME, IMPL, TILE_T, DEQ_FN, SHMEM_U4) \
kernel void KNAME( \
    device const TILE_T* Wq [[buffer(0)]], \
    device const TILE_T* Wk [[buffer(1)]], \
    device const TILE_T* Wv [[buffer(2)]], \
    device const half* X [[buffer(3)]], \
    device float* Q_out [[buffer(4)]], \
    device float* K_out [[buffer(5)]], \
    device float* V_out [[buffer(6)]], \
    constant FusedQKVPrefillParams& p [[buffer(7)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup uint4 shmem_raw[SHMEM_U4]; \
    const uint bq = (p.N_q + 63) >> 6; \
    const uint bk = (p.N_k + 63) >> 6; \
    const uint nb = tgpig.y; \
    if (nb < bq) { \
        IMPL<TILE_T, DEQ_FN, float, false>(Wq, X, Q_out, p.M, p.N_q, p.K, p.n_k2, tgpig.x, nb, shmem_raw, tid, lane, simd_id); \
    } else if (nb < bq + bk) { \
        IMPL<TILE_T, DEQ_FN, float, false>(Wk, X, K_out, p.M, p.N_k, p.K, p.n_k2, tgpig.x, nb - bq, shmem_raw, tid, lane, simd_id); \
    } else { \
        IMPL<TILE_T, DEQ_FN, float, false>(Wv, X, V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id); \
    } \
}

#define DEFINE_MMA_DB_QKV_MIXED_KERNEL(KNAME, IMPL, SHMEM_U4) \
kernel void KNAME( \
    device const TileQ4_K* Wq [[buffer(0)]], \
    device const TileQ4_K* Wk [[buffer(1)]], \
    device const TileQ6_K* Wv [[buffer(2)]], \
    device const half* X [[buffer(3)]], \
    device float* Q_out [[buffer(4)]], \
    device float* K_out [[buffer(5)]], \
    device float* V_out [[buffer(6)]], \
    constant FusedQKVPrefillParams& p [[buffer(7)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup uint4 shmem_raw[SHMEM_U4]; \
    const uint bq = (p.N_q + 63) >> 6; \
    const uint bk = (p.N_k + 63) >> 6; \
    const uint nb = tgpig.y; \
    if (nb < bq) { \
        IMPL<TileQ4_K, dequant16_tile_q4_k, float, false>(Wq, X, Q_out, p.M, p.N_q, p.K, p.n_k2, tgpig.x, nb, shmem_raw, tid, lane, simd_id); \
    } else if (nb < bq + bk) { \
        IMPL<TileQ4_K, dequant16_tile_q4_k, float, false>(Wk, X, K_out, p.M, p.N_k, p.K, p.n_k2, tgpig.x, nb - bq, shmem_raw, tid, lane, simd_id); \
    } else { \
        IMPL<TileQ6_K, dequant16_tile_q6_k, float, false>(Wv, X, V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id); \
    } \
}

DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_64x64x32_qkv_q4k_q4k_q4k, matmul_mma_db_64x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, 20480/16)
DEFINE_MMA_DB_QKV_MIXED_KERNEL(matmul_mma_db_64x64x32_qkv_q4k_q4k_q6k, matmul_mma_db_64x64x32_f16x_impl, 20480/16)
DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_64x64x32_qkv_q8_0_q8_0_q8_0, matmul_mma_db_64x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, 20480/16)

DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_32x64x32_qkv_q4k_q4k_q4k, matmul_mma_db_32x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, 15360/16)
DEFINE_MMA_DB_QKV_MIXED_KERNEL(matmul_mma_db_32x64x32_qkv_q4k_q4k_q6k, matmul_mma_db_32x64x32_f16x_impl, 15360/16)
DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_32x64x32_qkv_q8_0_q8_0_q8_0, matmul_mma_db_32x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, 15360/16)

// ============================================================================
// 13. Phase 3: 8-SG Split-Loader Double-Buffered 64x64x32 FP16-X MMA!
//     - 256 threads (8 SGs arranged 4(M) x 2(N)) -> ONLY 8 accumulators/SG (16 regs!)
//     - SGs 0..3 load & dequant W (64x32), SGs 4..7 load X (64x32) IN PARALLEL!
//     - Half the register pressure (~40 regs/thread -> max occupancy!)
//     - 20 KB TG mem (3 TGs/core = 24 SGs/core), 1 barrier/step, 1-pass epilogue!
// ============================================================================
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          typename OutT,
          bool FusedGeGLU>
static inline void matmul_mma_db_64x64x32_8sg_f16x_impl(
    device const TileT* W,
    device const half* X,
    device OutT* Y,
    uint M, uint N, uint K, uint n_k2,
    uint m_blk, uint n_blk,
    threadgroup uint4* shmem_raw,
    uint tid, uint lane, uint simd_id)
{
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint SA_STRIDE = 40;
    constexpr uint SB_STRIDE = 40;
    constexpr uint BUF_ELEMS = BN * SA_STRIDE + BM * SB_STRIDE; // 5120 halfs = 10240 B per buf

    const uint grid_m = (M + BM - 1) / BM;
    const uint grid_n = FusedGeGLU ? ((N + 31) >> 5) : ((N + BN - 1) / BN);
    const uint linear = n_blk * grid_m + m_blk;
    constexpr uint SWZ_M = 8;
    const uint strip = linear / (SWZ_M * grid_n);
    const uint rem   = linear - strip * (SWZ_M * grid_n);
    const uint m_in_strip = min(SWZ_M, grid_m - strip * SWZ_M);
    n_blk = rem / m_in_strip;
    m_blk = strip * SWZ_M + (rem - n_blk * m_in_strip);

    const uint m0 = m_blk * BM;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= M || n0 >= N) return;

    threadgroup half* buf0 = (threadgroup half*)shmem_raw;
    threadgroup half* buf1 = buf0 + BUF_ELEMS;

    const bool is_w_loader = (tid < 128);
    const uint ltid = tid & 127;
    const uint row_loc = ltid >> 1; // 0..63
    const uint sub_k   = ltid & 1;  // 0..1

    // W loader state (only active on SGs 0..3)
    device const TileT* w_ptr = W;
    uint w_r = 0;
    uint dst_off = 0;

    // X loader state (only active on SGs 4..7)
    device const half* x_row_ptr = X;
    bool x_valid = false;

    if (is_w_loader) {
        uint w_tile_id;
        uint sa_row;
        if (FusedGeGLU) {
            const uint t_loc  = row_loc >> 2;
            w_r               = row_loc & 3;
            const uint max_t  = (N - 1) >> 1;
            w_tile_id         = min(n_blk * 16 + t_loc, max_t);
            const uint c_loc  = (t_loc << 1) | (w_r & 1);
            const uint sg_n_i = c_loc >> 4;
            const uint c_in   = c_loc & 15;
            const uint is_up  = w_r >> 1;
            sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
        } else {
            const uint w_row_g = min(n0 + row_loc, N - 1);
            w_tile_id          = w_row_g >> 2;
            w_r                = w_row_g & 3;
            sa_row             = row_loc;
        }
        w_ptr   = W + w_tile_id * n_k2;
        dst_off = sa_row * SA_STRIDE + sub_k * 16;
    } else {
        const uint x_row_g = m0 + row_loc;
        x_valid   = (x_row_g < M);
        x_row_ptr = X + (x_valid ? x_row_g : (M - 1)) * K;
        dst_off   = BN * SA_STRIDE + row_loc * SB_STRIDE + sub_k * 16;
    }

    simdgroup_float8x8 mc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m = (simd_id >> 1) * 16; // 0, 16, 32, 48
    const uint sg_n = (simd_id &  1) * 32; // 0, 32
    const uint total_s = n_k2 * 16;

    // Prologue: step 0 -> buf0
    {
        half4 r0 = half4(0.0h), r1 = half4(0.0h), r2 = half4(0.0h), r3 = half4(0.0h);
        if (is_w_loader) {
            DequantFn(w_ptr[0], w_r, sub_k, r0, r1, r2, r3);
        } else {
            const uint k_col = sub_k * 16;
            if (x_valid && (k_col < K)) {
                device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
                const uint4 v0 = xp[0];
                const uint4 v1 = xp[1];
                r0 = as_type<half4>(v0.xy);
                r1 = as_type<half4>(v0.zw);
                r2 = as_type<half4>(v1.xy);
                r3 = as_type<half4>(v1.zw);
            }
        }
        threadgroup half4* dst = (threadgroup half4*)(buf0 + dst_off);
        dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Main double-buffered loop: W & X prefetch in parallel + MMA overlap + 1 barrier!
    for (uint step = 1; step < total_s; ++step) {
        threadgroup half* cur_buf = ((step & 1) != 0) ? buf0 : buf1;
        threadgroup half* nxt_buf = ((step & 1) != 0) ? buf1 : buf0;

        const uint k2 = step >> 4;
        const uint s  = step & 15;
        const uint tile_lane = (s << 1) | sub_k;

        half4 r0 = half4(0.0h), r1 = half4(0.0h), r2 = half4(0.0h), r3 = half4(0.0h);
        if (is_w_loader) {
            DequantFn(w_ptr[k2], w_r, tile_lane, r0, r1, r2, r3);
        } else {
            const uint k_col = (k2 << 9) + (tile_lane << 4);
            if (x_valid && (k_col < K)) {
                device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
                const uint4 v0 = xp[0];
                const uint4 v1 = xp[1];
                r0 = as_type<half4>(v0.xy);
                r1 = as_type<half4>(v0.zw);
                r2 = as_type<half4>(v1.xy);
                r3 = as_type<half4>(v1.zw);
            }
        }

        threadgroup const half* sa_cur = cur_buf;
        threadgroup const half* sb_cur = cur_buf + BN * SA_STRIDE;
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mb0, mb1;
            simdgroup_half8x8 ma0, ma1, ma2, ma3;
            simdgroup_load(mb0, sb_cur + (sg_m + 0) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            simdgroup_load(mb1, sb_cur + (sg_m + 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            simdgroup_load(ma0, sa_cur + (sg_n +  0) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_load(ma1, sa_cur + (sg_n +  8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_load(ma2, sa_cur + (sg_n + 16) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_load(ma3, sa_cur + (sg_n + 24) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_multiply_accumulate(mc[0][0], mb0, ma0, mc[0][0]);
            simdgroup_multiply_accumulate(mc[0][1], mb0, ma1, mc[0][1]);
            simdgroup_multiply_accumulate(mc[0][2], mb0, ma2, mc[0][2]);
            simdgroup_multiply_accumulate(mc[0][3], mb0, ma3, mc[0][3]);
            simdgroup_multiply_accumulate(mc[1][0], mb1, ma0, mc[1][0]);
            simdgroup_multiply_accumulate(mc[1][1], mb1, ma1, mc[1][1]);
            simdgroup_multiply_accumulate(mc[1][2], mb1, ma2, mc[1][2]);
            simdgroup_multiply_accumulate(mc[1][3], mb1, ma3, mc[1][3]);
        }

        threadgroup half4* dst = (threadgroup half4*)(nxt_buf + dst_off);
        dst[0] = r0; dst[1] = r1; dst[2] = r2; dst[3] = r3;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue MMA on final buffer
    {
        threadgroup const half* cur_buf = (((total_s - 1) & 1) == 0) ? buf0 : buf1;
        threadgroup const half* sa_cur = cur_buf;
        threadgroup const half* sb_cur = cur_buf + BN * SA_STRIDE;
        #pragma unroll
        for (uint ik = 0; ik < 32; ik += 8) {
            simdgroup_half8x8 mb0, mb1;
            simdgroup_half8x8 ma0, ma1, ma2, ma3;
            simdgroup_load(mb0, sb_cur + (sg_m + 0) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            simdgroup_load(mb1, sb_cur + (sg_m + 8) * SB_STRIDE + ik, SB_STRIDE, 0, false);
            simdgroup_load(ma0, sa_cur + (sg_n +  0) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_load(ma1, sa_cur + (sg_n +  8) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_load(ma2, sa_cur + (sg_n + 16) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_load(ma3, sa_cur + (sg_n + 24) * SA_STRIDE + ik, SA_STRIDE, 0, true);
            simdgroup_multiply_accumulate(mc[0][0], mb0, ma0, mc[0][0]);
            simdgroup_multiply_accumulate(mc[0][1], mb0, ma1, mc[0][1]);
            simdgroup_multiply_accumulate(mc[0][2], mb0, ma2, mc[0][2]);
            simdgroup_multiply_accumulate(mc[0][3], mb0, ma3, mc[0][3]);
            simdgroup_multiply_accumulate(mc[1][0], mb1, ma0, mc[1][0]);
            simdgroup_multiply_accumulate(mc[1][1], mb1, ma1, mc[1][1]);
            simdgroup_multiply_accumulate(mc[1][2], mb1, ma2, mc[1][2]);
            simdgroup_multiply_accumulate(mc[1][3], mb1, ma3, mc[1][3]);
        }
    }

    // 1-pass epilogue (8 SGs x 16 x 32 floats = 16384 B <= 20480 B!)
    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg  = lane & 15;
        const uint row_off  = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 16; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * N + c_global] = OutT(gelu_tanh(g) * u);
                }
            }
        }
    } else if (m0 + BM <= M && n0 + BN <= N) {
        device float* C = ((device float*)Y) + (m0 + sg_m) * N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * N + (j * 8), N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 16; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    Y[m_g * N + n_g] = OutT(sg_out[r_loc * 32 + lane]);
                }
            }
        }
    }
}

DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_8sg_q4_k,          matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ4_K, dequant16_tile_q4_k, float, false, 20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_8sg_q6_k,          matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ6_K, dequant16_tile_q6_k, float, false, 20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_8sg_q8_0,          matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ8_0, dequant16_tile_q8_0, float, false, 20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_8sg_gu_geglu_q4_k, matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ4_K, dequant16_tile_q4_k, half,  true,  20480/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_64x64x32_8sg_gu_geglu_q8_0, matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ8_0, dequant16_tile_q8_0, half,  true,  20480/16)

DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_64x64x32_8sg_qkv_q4k_q4k_q4k, matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ4_K, dequant16_tile_q4_k, 20480/16)
DEFINE_MMA_DB_QKV_MIXED_KERNEL(matmul_mma_db_64x64x32_8sg_qkv_q4k_q4k_q6k, matmul_mma_db_64x64x32_8sg_f16x_impl, 20480/16)
DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_64x64x32_8sg_qkv_q8_0_q8_0_q8_0, matmul_mma_db_64x64x32_8sg_f16x_impl, TileQ8_0, dequant16_tile_q8_0, 20480/16)

// ============================================================================
// 14. Phase 4: Peak-Throughput 8x8-Blocked Double-Buffered FP16-X MMA!
//     - ZERO transpose=true! BOTH ma & mb use native simdgroup_load(..., 8, 0, false)!
//     - 64x64x32 DB = EXACTLY 16384 B (16.0 KB -> 4 TGs/core = +33% occupancy!)
//     - 32x64x32 DB = EXACTLY 12288 B (12.0 KB -> 5 TGs/core, 1 uint4 X-copy!)
//     - 2x unrolled double-buffer loop -> compile-time constant buf0/buf1 pointers!
//     - 1 barrier/K-step, 1-pass GeGLU & tail epilogue!
// ============================================================================

template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          typename OutT,
          bool FusedGeGLU>
static inline void matmul_mma_db_8x8_64x64x32_f16x_impl(
    device const TileT* W,
    device const half* X,
    device OutT* Y,
    uint M, uint N, uint K, uint n_k2,
    uint m_blk, uint n_blk,
    threadgroup uint4* shmem_raw,
    uint tid, uint lane, uint simd_id)
{
    constexpr uint BM = 64;
    constexpr uint BN = 64;

    const uint grid_m = (M + BM - 1) / BM;
    const uint grid_n = FusedGeGLU ? ((N + 31) >> 5) : ((N + BN - 1) / BN);
    const uint linear = n_blk * grid_m + m_blk;
    constexpr uint SWZ_M = 8;
    const uint strip = linear / (SWZ_M * grid_n);
    const uint rem   = linear - strip * (SWZ_M * grid_n);
    const uint m_in_strip = min(SWZ_M, grid_m - strip * SWZ_M);
    n_blk = rem / m_in_strip;
    m_blk = strip * SWZ_M + (rem - n_blk * m_in_strip);

    const uint m0 = m_blk * BM;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= M || n0 >= N) return;

    // 16384 B total: sa0(4KB) + sb0(4KB) + sa1(4KB) + sb1(4KB)
    threadgroup half* sa0 = (threadgroup half*)shmem_raw;
    threadgroup half* sb0 = sa0 + 2048;
    threadgroup half* sa1 = sb0 + 2048;
    threadgroup half* sb1 = sa1 + 2048;

    const uint w_row_loc = tid >> 1; // 0..63
    const uint w_sub_k   = tid & 1;  // 0..1

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2;
        w_r               = w_row_loc & 3;
        const uint max_t  = (N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1);
        const uint sg_n_i = c_loc >> 4;
        const uint c_in   = c_loc & 15;
        const uint is_up  = w_r >> 1;
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * n_k2;

    const uint nb = sa_row >> 3;
    const uint ni = sa_row & 7;
    const uint sa_off0 = (w_sub_k * 2) * 512 + nb * 64 + ni;
    const uint sa_off1 = sa_off0 + 512;

    const uint x_row_loc = tid >> 1;
    const uint x_sub_k   = tid & 1;
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < M);
    device const half* x_row_ptr = X + (x_valid ? x_row_g : (M - 1)) * K;

    const uint mb_i = x_row_loc >> 3;
    const uint mi   = x_row_loc & 7;
    const uint sb_off0 = (x_sub_k * 2) * 512 + mb_i * 64 + mi * 8;
    const uint sb_off1 = sb_off0 + 512;

    simdgroup_float8x8 mc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m_off = (simd_id >> 1) * (4 * 64); // 0 or 256
    const uint sg_n_off = (simd_id &  1) * (4 * 64); // 0 or 256
    const uint sg_m = (simd_id >> 1) * 32;
    const uint sg_n = (simd_id &  1) * 32;

    // Prologue: load (k2=0, s=0) -> sa0, sb0
    {
        half4 w0, w1, w2, w3;
        DequantFn(w_ptr[0], w_r, w_sub_k, w0, w1, w2, w3);

        uint4 xv0 = uint4(0u), xv1 = uint4(0u);
        const uint k_col = w_sub_k * 16;
        if (x_valid && (k_col < K)) {
            device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
            xv0 = xp[0];
            xv1 = xp[1];
        }

        threadgroup half* p0 = sa0 + sa_off0;
        p0[ 0] = w0.x; p0[ 8] = w0.y; p0[16] = w0.z; p0[24] = w0.w;
        p0[32] = w1.x; p0[40] = w1.y; p0[48] = w1.z; p0[56] = w1.w;
        threadgroup half* p1 = sa0 + sa_off1;
        p1[ 0] = w2.x; p1[ 8] = w2.y; p1[16] = w2.z; p1[24] = w2.w;
        p1[32] = w3.x; p1[40] = w3.y; p1[48] = w3.z; p1[56] = w3.w;

        *(threadgroup uint4*)(sb0 + sb_off0) = xv0;
        *(threadgroup uint4*)(sb0 + sb_off1) = xv1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2x-unrolled main loop: compile-time constant sa0/sb0 and sa1/sb1!
    for (uint k2 = 0; k2 < n_k2; ++k2) {
        device const TileT& wt = w_ptr[k2];
        const uint k_base = k2 << 9;

        for (uint s2 = 0; s2 < 16; s2 += 2) {
            // --- Half-step A: Prefetch (k2, s2 + 1), MMA on (sa0, sb0), store -> (sa1, sb1) ---
            {
                const uint tl = ((s2 + 1) << 1) | w_sub_k;
                half4 w0, w1, w2, w3;
                DequantFn(wt, w_r, tl, w0, w1, w2, w3);

                uint4 xv0 = uint4(0u), xv1 = uint4(0u);
                const uint k_col = k_base + (tl << 4);
                if (x_valid && (k_col < K)) {
                    device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
                    xv0 = xp[0];
                    xv1 = xp[1];
                }

                threadgroup const half* lsma = sa0 + sg_n_off;
                threadgroup const half* lsmb = sb0 + sg_m_off;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 ma0, ma1, ma2, ma3;
                    simdgroup_load(ma0, lsma +   0, 8, 0, false);
                    simdgroup_load(ma1, lsma +  64, 8, 0, false);
                    simdgroup_load(ma2, lsma + 128, 8, 0, false);
                    simdgroup_load(ma3, lsma + 192, 8, 0, false);
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        simdgroup_half8x8 mbi;
                        simdgroup_load(mbi, lsmb + i * 64, 8, 0, false);
                        simdgroup_multiply_accumulate(mc[i][0], mbi, ma0, mc[i][0]);
                        simdgroup_multiply_accumulate(mc[i][1], mbi, ma1, mc[i][1]);
                        simdgroup_multiply_accumulate(mc[i][2], mbi, ma2, mc[i][2]);
                        simdgroup_multiply_accumulate(mc[i][3], mbi, ma3, mc[i][3]);
                    }
                    lsma += 512;
                    lsmb += 512;
                }

                threadgroup half* p0 = sa1 + sa_off0;
                p0[ 0] = w0.x; p0[ 8] = w0.y; p0[16] = w0.z; p0[24] = w0.w;
                p0[32] = w1.x; p0[40] = w1.y; p0[48] = w1.z; p0[56] = w1.w;
                threadgroup half* p1 = sa1 + sa_off1;
                p1[ 0] = w2.x; p1[ 8] = w2.y; p1[16] = w2.z; p1[24] = w2.w;
                p1[32] = w3.x; p1[40] = w3.y; p1[48] = w3.z; p1[56] = w3.w;

                *(threadgroup uint4*)(sb1 + sb_off0) = xv0;
                *(threadgroup uint4*)(sb1 + sb_off1) = xv1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // --- Half-step B: Prefetch next (if any), MMA on (sa1, sb1), store -> (sa0, sb0) ---
            {
                const bool has_next = (s2 < 14) || (k2 + 1 < n_k2);
                half4 w0, w1, w2, w3;
                uint4 xv0 = uint4(0u), xv1 = uint4(0u);
                if (has_next) {
                    const uint nk2 = (s2 < 14) ? k2 : (k2 + 1);
                    const uint ns  = (s2 < 14) ? (s2 + 2) : 0u;
                    const uint tl  = (ns << 1) | w_sub_k;
                    DequantFn(w_ptr[nk2], w_r, tl, w0, w1, w2, w3);

                    const uint k_col = (nk2 << 9) + (tl << 4);
                    if (x_valid && (k_col < K)) {
                        device const uint4* xp = (device const uint4*)(x_row_ptr + k_col);
                        xv0 = xp[0];
                        xv1 = xp[1];
                    }
                }

                threadgroup const half* lsma = sa1 + sg_n_off;
                threadgroup const half* lsmb = sb1 + sg_m_off;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 ma0, ma1, ma2, ma3;
                    simdgroup_load(ma0, lsma +   0, 8, 0, false);
                    simdgroup_load(ma1, lsma +  64, 8, 0, false);
                    simdgroup_load(ma2, lsma + 128, 8, 0, false);
                    simdgroup_load(ma3, lsma + 192, 8, 0, false);
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) {
                        simdgroup_half8x8 mbi;
                        simdgroup_load(mbi, lsmb + i * 64, 8, 0, false);
                        simdgroup_multiply_accumulate(mc[i][0], mbi, ma0, mc[i][0]);
                        simdgroup_multiply_accumulate(mc[i][1], mbi, ma1, mc[i][1]);
                        simdgroup_multiply_accumulate(mc[i][2], mbi, ma2, mc[i][2]);
                        simdgroup_multiply_accumulate(mc[i][3], mbi, ma3, mc[i][3]);
                    }
                    lsma += 512;
                    lsmb += 512;
                }

                if (has_next) {
                    threadgroup half* p0 = sa0 + sa_off0;
                    p0[ 0] = w0.x; p0[ 8] = w0.y; p0[16] = w0.z; p0[24] = w0.w;
                    p0[32] = w1.x; p0[40] = w1.y; p0[48] = w1.z; p0[56] = w1.w;
                    threadgroup half* p1 = sa0 + sa_off1;
                    p1[ 0] = w2.x; p1[ 8] = w2.y; p1[16] = w2.z; p1[24] = w2.w;
                    p1[32] = w3.x; p1[40] = w3.y; p1[48] = w3.z; p1[56] = w3.w;

                    *(threadgroup uint4*)(sb0 + sb_off0) = xv0;
                    *(threadgroup uint4*)(sb0 + sb_off1) = xv1;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    // 1-pass epilogue (16384 B == 4 * 32 * 32 * 4 B!)
    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (32 * 32);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], sg_out + (i * 8) * 32 + j * 8, 32, 0, false);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg  = lane & 15;
        const uint row_off  = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 32; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * N + c_global] = OutT(gelu_tanh(g) * u);
                }
            }
        }
    } else if (m0 + BM <= M && n0 + BN <= N) {
        device float* C = ((device float*)Y) + (m0 + sg_m) * N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * N + (j * 8), N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (32 * 32);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], sg_out + (i * 8) * 32 + j * 8, 32, 0, false);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 32; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    Y[m_g * N + n_g] = OutT(sg_out[r_loc * 32 + lane]);
                }
            }
        }
    }
}

// 14B. 12.0 KB 8x8-Blocked Double-Buffered 32x64x32 (5 TGs/core, 8 accs/SG, 1 uint4 X-copy!)
template <typename TileT,
          void (*DequantFn)(device const TileT&, uint, uint, thread half4&, thread half4&, thread half4&, thread half4&),
          typename OutT,
          bool FusedGeGLU>
static inline void matmul_mma_db_8x8_32x64x32_f16x_impl(
    device const TileT* W,
    device const half* X,
    device OutT* Y,
    uint M, uint N, uint K, uint n_k2,
    uint m_blk, uint n_blk,
    threadgroup uint4* shmem_raw,
    uint tid, uint lane, uint simd_id)
{
    constexpr uint BM = 32;
    constexpr uint BN = 64;

    const uint grid_m = (M + BM - 1) / BM;
    const uint grid_n = FusedGeGLU ? ((N + 31) >> 5) : ((N + BN - 1) / BN);
    const uint linear = n_blk * grid_m + m_blk;
    constexpr uint SWZ_M = 8;
    const uint strip = linear / (SWZ_M * grid_n);
    const uint rem   = linear - strip * (SWZ_M * grid_n);
    const uint m_in_strip = min(SWZ_M, grid_m - strip * SWZ_M);
    n_blk = rem / m_in_strip;
    m_blk = strip * SWZ_M + (rem - n_blk * m_in_strip);

    const uint m0 = m_blk * BM;
    const uint n0 = FusedGeGLU ? (n_blk * 32) : (n_blk * BN);
    if (m0 >= M || n0 >= N) return;

    // 12288 B total: sa0(4KB) + sb0(2KB) + sa1(4KB) + sb1(2KB)
    threadgroup half* sa0 = (threadgroup half*)shmem_raw;
    threadgroup half* sb0 = sa0 + 2048;
    threadgroup half* sa1 = sb0 + 1024;
    threadgroup half* sb1 = sa1 + 2048;

    const uint w_row_loc = tid >> 1;
    const uint w_sub_k   = tid & 1;

    uint w_tile_id;
    uint w_r;
    uint sa_row;
    if (FusedGeGLU) {
        const uint t_loc  = w_row_loc >> 2;
        w_r               = w_row_loc & 3;
        const uint max_t  = (N - 1) >> 1;
        w_tile_id         = min(n_blk * 16 + t_loc, max_t);
        const uint c_loc  = (t_loc << 1) | (w_r & 1);
        const uint sg_n_i = c_loc >> 4;
        const uint c_in   = c_loc & 15;
        const uint is_up  = w_r >> 1;
        sa_row            = (sg_n_i << 5) | (is_up << 4) | c_in;
    } else {
        const uint w_row_g = min(n0 + w_row_loc, N - 1);
        w_tile_id          = w_row_g >> 2;
        w_r                = w_row_g & 3;
        sa_row             = w_row_loc;
    }
    device const TileT* w_ptr = W + w_tile_id * n_k2;

    const uint nb = sa_row >> 3;
    const uint ni = sa_row & 7;
    const uint sa_off0 = (w_sub_k * 2) * 512 + nb * 64 + ni;
    const uint sa_off1 = sa_off0 + 512;

    const uint x_row_loc = tid >> 2; // 0..31
    const uint x_sub_k   = tid & 3;  // 0..3 (1 uint4 = 8 halfs = exact 1 ik_blk!)
    const uint x_row_g   = m0 + x_row_loc;
    const bool x_valid   = (x_row_g < M);
    device const half* x_row_ptr = X + (x_valid ? x_row_g : (M - 1)) * K;

    const uint mb_i = x_row_loc >> 3; // 0..3
    const uint mi   = x_row_loc & 7;  // 0..7
    const uint sb_off = x_sub_k * 256 + mb_i * 64 + mi * 8;

    simdgroup_float8x8 mc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            mc[i][j] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const uint sg_m_off = (simd_id >> 1) * (2 * 64); // 0 or 128
    const uint sg_n_off = (simd_id &  1) * (4 * 64); // 0 or 256
    const uint sg_m = (simd_id >> 1) * 16;
    const uint sg_n = (simd_id &  1) * 32;

    // Prologue: load (k2=0, s=0) -> sa0, sb0
    {
        half4 w0, w1, w2, w3;
        DequantFn(w_ptr[0], w_r, w_sub_k, w0, w1, w2, w3);

        uint4 xv = uint4(0u);
        const uint x_col = x_sub_k * 8;
        if (x_valid && (x_col < K)) {
            xv = *(device const uint4*)(x_row_ptr + x_col);
        }

        threadgroup half* p0 = sa0 + sa_off0;
        p0[ 0] = w0.x; p0[ 8] = w0.y; p0[16] = w0.z; p0[24] = w0.w;
        p0[32] = w1.x; p0[40] = w1.y; p0[48] = w1.z; p0[56] = w1.w;
        threadgroup half* p1 = sa0 + sa_off1;
        p1[ 0] = w2.x; p1[ 8] = w2.y; p1[16] = w2.z; p1[24] = w2.w;
        p1[32] = w3.x; p1[40] = w3.y; p1[48] = w3.z; p1[56] = w3.w;

        *(threadgroup uint4*)(sb0 + sb_off) = xv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k2 = 0; k2 < n_k2; ++k2) {
        device const TileT& wt = w_ptr[k2];
        const uint k_base = k2 << 9;

        for (uint s2 = 0; s2 < 16; s2 += 2) {
            // Half-step A
            {
                const uint tl = ((s2 + 1) << 1) | w_sub_k;
                half4 w0, w1, w2, w3;
                DequantFn(wt, w_r, tl, w0, w1, w2, w3);

                uint4 xv = uint4(0u);
                const uint x_col = k_base + ((s2 + 1) << 5) + (x_sub_k << 3);
                if (x_valid && (x_col < K)) {
                    xv = *(device const uint4*)(x_row_ptr + x_col);
                }

                threadgroup const half* lsma = sa0 + sg_n_off;
                threadgroup const half* lsmb = sb0 + sg_m_off;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 mb[2];
                    simdgroup_half8x8 ma[4];
                    simdgroup_load(mb[0], lsmb +   0, 8, 0, false);
                    simdgroup_load(mb[1], lsmb +  64, 8, 0, false);
                    simdgroup_load(ma[0], lsma +   0, 8, 0, false);
                    simdgroup_load(ma[1], lsma +  64, 8, 0, false);
                    simdgroup_load(ma[2], lsma + 128, 8, 0, false);
                    simdgroup_load(ma[3], lsma + 192, 8, 0, false);
                    simdgroup_multiply_accumulate(mc[0][0], mb[0], ma[0], mc[0][0]);
                    simdgroup_multiply_accumulate(mc[0][1], mb[0], ma[1], mc[0][1]);
                    simdgroup_multiply_accumulate(mc[0][2], mb[0], ma[2], mc[0][2]);
                    simdgroup_multiply_accumulate(mc[0][3], mb[0], ma[3], mc[0][3]);
                    simdgroup_multiply_accumulate(mc[1][0], mb[1], ma[0], mc[1][0]);
                    simdgroup_multiply_accumulate(mc[1][1], mb[1], ma[1], mc[1][1]);
                    simdgroup_multiply_accumulate(mc[1][2], mb[1], ma[2], mc[1][2]);
                    simdgroup_multiply_accumulate(mc[1][3], mb[1], ma[3], mc[1][3]);
                    lsma += 512;
                    lsmb += 256;
                }

                threadgroup half* p0 = sa1 + sa_off0;
                p0[ 0] = w0.x; p0[ 8] = w0.y; p0[16] = w0.z; p0[24] = w0.w;
                p0[32] = w1.x; p0[40] = w1.y; p0[48] = w1.z; p0[56] = w1.w;
                threadgroup half* p1 = sa1 + sa_off1;
                p1[ 0] = w2.x; p1[ 8] = w2.y; p1[16] = w2.z; p1[24] = w2.w;
                p1[32] = w3.x; p1[40] = w3.y; p1[48] = w3.z; p1[56] = w3.w;

                *(threadgroup uint4*)(sb1 + sb_off) = xv;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            // Half-step B
            {
                const bool has_next = (s2 < 14) || (k2 + 1 < n_k2);
                half4 w0, w1, w2, w3;
                uint4 xv = uint4(0u);
                if (has_next) {
                    const uint nk2 = (s2 < 14) ? k2 : (k2 + 1);
                    const uint ns  = (s2 < 14) ? (s2 + 2) : 0u;
                    const uint tl  = (ns << 1) | w_sub_k;
                    DequantFn(w_ptr[nk2], w_r, tl, w0, w1, w2, w3);

                    const uint x_col = (nk2 << 9) + (ns << 5) + (x_sub_k << 3);
                    if (x_valid && (x_col < K)) {
                        xv = *(device const uint4*)(x_row_ptr + x_col);
                    }
                }

                threadgroup const half* lsma = sa1 + sg_n_off;
                threadgroup const half* lsmb = sb1 + sg_m_off;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 mb[2];
                    simdgroup_half8x8 ma[4];
                    simdgroup_load(mb[0], lsmb +   0, 8, 0, false);
                    simdgroup_load(mb[1], lsmb +  64, 8, 0, false);
                    simdgroup_load(ma[0], lsma +   0, 8, 0, false);
                    simdgroup_load(ma[1], lsma +  64, 8, 0, false);
                    simdgroup_load(ma[2], lsma + 128, 8, 0, false);
                    simdgroup_load(ma[3], lsma + 192, 8, 0, false);
                    simdgroup_multiply_accumulate(mc[0][0], mb[0], ma[0], mc[0][0]);
                    simdgroup_multiply_accumulate(mc[0][1], mb[0], ma[1], mc[0][1]);
                    simdgroup_multiply_accumulate(mc[0][2], mb[0], ma[2], mc[0][2]);
                    simdgroup_multiply_accumulate(mc[0][3], mb[0], ma[3], mc[0][3]);
                    simdgroup_multiply_accumulate(mc[1][0], mb[1], ma[0], mc[1][0]);
                    simdgroup_multiply_accumulate(mc[1][1], mb[1], ma[1], mc[1][1]);
                    simdgroup_multiply_accumulate(mc[1][2], mb[1], ma[2], mc[1][2]);
                    simdgroup_multiply_accumulate(mc[1][3], mb[1], ma[3], mc[1][3]);
                    lsma += 512;
                    lsmb += 256;
                }

                if (has_next) {
                    threadgroup half* p0 = sa0 + sa_off0;
                    p0[ 0] = w0.x; p0[ 8] = w0.y; p0[16] = w0.z; p0[24] = w0.w;
                    p0[32] = w1.x; p0[40] = w1.y; p0[48] = w1.z; p0[56] = w1.w;
                    threadgroup half* p1 = sa0 + sa_off1;
                    p1[ 0] = w2.x; p1[ 8] = w2.y; p1[16] = w2.z; p1[24] = w2.w;
                    p1[32] = w3.x; p1[40] = w3.y; p1[48] = w3.z; p1[56] = w3.w;

                    *(threadgroup uint4*)(sb0 + sb_off) = xv;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }

    if (FusedGeGLU) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint c_in_sg  = lane & 15;
        const uint row_off  = lane >> 4;
        const uint c_global = n0 + (simd_id & 1) * 16 + c_in_sg;
        if (c_global < N) {
            const uint m_base = m0 + sg_m;
            #pragma unroll
            for (uint rr = 0; rr < 16; rr += 2) {
                const uint r_loc = rr + row_off;
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    const float g = sg_out[r_loc * 32 + c_in_sg];
                    const float u = sg_out[r_loc * 32 + c_in_sg + 16];
                    Y[m_g * N + c_global] = OutT(gelu_tanh(g) * u);
                }
            }
        }
    } else if (m0 + BM <= M && n0 + BN <= N) {
        device float* C = ((device float*)Y) + (m0 + sg_m) * N + (n0 + sg_n);
        #pragma unroll
        for (uint i = 0; i < 2; ++i) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                simdgroup_store(mc[i][j], C + (i * 8) * N + (j * 8), N, 0, false);
            }
        }
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g = n0 + sg_n + lane;
        if (n_g < N) {
            const uint m_base = m0 + sg_m;
            for (uint r_loc = 0; r_loc < 16; ++r_loc) {
                const uint m_g = m_base + r_loc;
                if (m_g < M) {
                    Y[m_g * N + n_g] = OutT(sg_out[r_loc * 32 + lane]);
                }
            }
        }
    }
}

DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_64x64x32_q4_k,          matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, float, false, 16384/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_64x64x32_q6_k,          matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ6_K, dequant16_tile_q6_k, float, false, 16384/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_64x64x32_q8_0,          matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, float, false, 16384/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_64x64x32_gu_geglu_q4_k, matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, half,  true,  16384/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_64x64x32_gu_geglu_q8_0, matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, half,  true,  16384/16)

DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_8x8_64x64x32_qkv_q4k_q4k_q4k, matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, 16384/16)
DEFINE_MMA_DB_QKV_MIXED_KERNEL(matmul_mma_db_8x8_64x64x32_qkv_q4k_q4k_q6k, matmul_mma_db_8x8_64x64x32_f16x_impl, 16384/16)
DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_8x8_64x64x32_qkv_q8_0_q8_0_q8_0, matmul_mma_db_8x8_64x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, 16384/16)

DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_32x64x32_q4_k,          matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, float, false, 12288/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_32x64x32_q6_k,          matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ6_K, dequant16_tile_q6_k, float, false, 12288/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_32x64x32_q8_0,          matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, float, false, 12288/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_32x64x32_gu_geglu_q4_k, matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, half,  true,  12288/16)
DEFINE_MMA_DB_F16X_KERNEL(matmul_mma_db_8x8_32x64x32_gu_geglu_q8_0, matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, half,  true,  12288/16)

DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_8x8_32x64x32_qkv_q4k_q4k_q4k, matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ4_K, dequant16_tile_q4_k, 12288/16)
DEFINE_MMA_DB_QKV_MIXED_KERNEL(matmul_mma_db_8x8_32x64x32_qkv_q4k_q4k_q6k, matmul_mma_db_8x8_32x64x32_f16x_impl, 12288/16)
DEFINE_MMA_DB_QKV_SAME_KERNEL(matmul_mma_db_8x8_32x64x32_qkv_q8_0_q8_0_q8_0, matmul_mma_db_8x8_32x64x32_f16x_impl, TileQ8_0, dequant16_tile_q8_0, 12288/16)
