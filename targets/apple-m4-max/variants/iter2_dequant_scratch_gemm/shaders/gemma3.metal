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
        vdst[tid]            = half(clamp(vp[tid], -65504.0f, 65504.0f));
        vdst[tid + half_dim] = half(clamp(vp[tid + half_dim], -65504.0f, 65504.0f));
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
// 11. Loop 2 Phase 2: SLC-Resident Dequant-ONCE + Peak-ALU Swizzled Pure-MSL
//     GEMM (Branchless Fast Path) + Fused QKV / Fused GeGLU + Direct-Device
//     MMA FlashAttention!
// ============================================================================

static inline float gelu_tanh_fast(float x) {
    constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
    constexpr float GELU_COEF_A    = 0.044715f;
    const float inner = clamp(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x), -15.0f, 15.0f);
    return 0.5f * x * (1.0f + tanh(inner));
}

// Fused RMSNorm -> FP16 output (for prefill M >= 16 layer 0 init norm)
kernel void rmsnorm_f32_to_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out_f16 [[buffer(2)]],
    constant RMSNormParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint D4 = p.D >> 2;
    device const float4* row_in = (device const float4*)(x + tgpig * p.D);
    device const float4* w4     = (device const float4*)w;
    device half4* row_out       = (device half4*)(out_f16 + tgpig * p.D);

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
        float4 res = (row_in[i] * inv_rms) * w4[i];
        row_out[i] = half4(clamp(res, float4(-65504.0f), float4(65504.0f)));
    }
}

// Fused Post-Norm + Residual Add (FP32) + Next Pre-Norm (FP16 output!)
kernel void post_norm_add_rmsnorm_f32_to_f16(
    device const float* proj [[buffer(0)]],
    device const float* w_post [[buffer(1)]],
    device float* x [[buffer(2)]],
    device const float* w_next [[buffer(3)]],
    device half* norm_out_f16 [[buffer(4)]],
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
    device half4* norm_row        = (device half4*)(norm_out_f16 + tgpig * p.D);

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
        const float4 res = (x_reg[j] * inv_rms_x) * wn4[i];
        norm_row[i] = half4(clamp(res, float4(-65504.0f), float4(65504.0f)));
    }
}

// ============================================================================
// 11A. Dequant-ONCE-to-FP16-Scratchpad Kernels (16B uint4 coalesced stores,
//      supports N-slicing for SLC/L2 cache residency!)
// ============================================================================

struct DequantParams {
    uint N;         // number of output rows in this slice
    uint K;
    uint n_k2;
    uint n_offset;  // starting row in source quantized tensor (multiple of 4)
};

static inline void store_16h(device half* dst_row_k, half4 w0, half4 w1, half4 w2, half4 w3) {
    device uint4* dst16 = (device uint4*)dst_row_k;
    dst16[0] = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
    dst16[1] = uint4(as_type<uint2>(w2), as_type<uint2>(w3));
}

static inline void dequant_row_q4_k(device const TileQ4_K& t, uint r, uint lane, device half* dst_row_k) {
    const uint2  q  = t.qs[r][lane];
    const uchar2 sm = t.sm[r][lane >> 1];
    const half2  dd = t.dd[r][lane >> 4];

    const float d_eff = float(dd.x) * float(sm.x);
    const float m_eff = float(dd.y) * float(sm.y);

    const uchar4 b0 = as_type<uchar4>(q.x);
    const uchar4 b1 = as_type<uchar4>(q.y);

    store_16h(dst_row_k,
        half4(fma(float4(b0 & uchar(0x0F)), float4(d_eff), float4(-m_eff))),
        half4(fma(float4(b0 >> uchar(4)),   float4(d_eff), float4(-m_eff))),
        half4(fma(float4(b1 & uchar(0x0F)), float4(d_eff), float4(-m_eff))),
        half4(fma(float4(b1 >> uchar(4)),   float4(d_eff), float4(-m_eff))));
}

static inline void dequant_row_q6_k(device const TileQ6_K& t, uint r, uint lane, device half* dst_row_k) {
    const uint2  ql = t.ql[r][lane];
    const uint   qh = t.qh[r][lane];
    const int8_t sc = t.sc[r][lane];
    const half   d  = t.d[r][lane >> 4];
    const float s_eff = float(d) * float(sc);

    const uchar4 b0 = as_type<uchar4>(ql.x);
    const uchar4 b1 = as_type<uchar4>(ql.y);
    const uchar4 hv = as_type<uchar4>(qh);

    store_16h(dst_row_k,
        half4((float4((b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4))) - 32.0f) * s_eff),
        half4((float4((b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2))) - 32.0f) * s_eff),
        half4((float4((b1 & uchar(0x0F)) |  (hv & uchar(0x30)))              - 32.0f) * s_eff),
        half4((float4((b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2))) - 32.0f) * s_eff));
}

static inline void dequant_row_q8_0(device const TileQ8_0& t, uint r, uint lane, device half* dst_row_k) {
    const uint4 q = t.qs[r][lane];
    const float s = float(t.d[r][lane >> 1]);

    store_16h(dst_row_k,
        half4(float4(as_type<char4>(q.x)) * s),
        half4(float4(as_type<char4>(q.y)) * s),
        half4(float4(as_type<char4>(q.z)) * s),
        half4(float4(as_type<char4>(q.w)) * s));
}

// Grid: (n_k2, (N + 3) / 4, 1), TG: (128, 1, 1)
kernel void dequant_tile_q4_k(
    device const TileQ4_K* W [[buffer(0)]],
    device half* W_f16 [[buffer(1)]],
    constant DequantParams& p [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint local_tile = tgpig.y;
    const uint local_row = local_tile * 4 + simd_id;
    if (local_row >= p.N) return;
    const uint src_tile = (p.n_offset >> 2) + local_tile;
    dequant_row_q4_k(W[src_tile * p.n_k2 + k2], simd_id, lane, W_f16 + local_row * p.K + k2 * 512 + lane * 16);
}

kernel void dequant_tile_q6_k(
    device const TileQ6_K* W [[buffer(0)]],
    device half* W_f16 [[buffer(1)]],
    constant DequantParams& p [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint local_tile = tgpig.y;
    const uint local_row = local_tile * 4 + simd_id;
    if (local_row >= p.N) return;
    const uint src_tile = (p.n_offset >> 2) + local_tile;
    dequant_row_q6_k(W[src_tile * p.n_k2 + k2], simd_id, lane, W_f16 + local_row * p.K + k2 * 512 + lane * 16);
}

kernel void dequant_tile_q8_0(
    device const TileQ8_0* W [[buffer(0)]],
    device half* W_f16 [[buffer(1)]],
    constant DequantParams& p [[buffer(2)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint local_tile = tgpig.y;
    const uint local_row = local_tile * 4 + simd_id;
    if (local_row >= p.N) return;
    const uint src_tile = (p.n_offset >> 2) + local_tile;
    dequant_row_q8_0(W[src_tile * p.n_k2 + k2], simd_id, lane, W_f16 + local_row * p.K + k2 * 512 + lane * 16);
}

// Fused Q+K+V Dequant into contiguous W_qkv_f16[N_q + N_k + N_v, K] (20 MiB -> 100% SLC resident!)
kernel void dequant_qkv_q4k_q4k_q4k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ4_K* Wv [[buffer(2)]],
    device half* W_qkv_f16 [[buffer(3)]],
    constant FusedQKVParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint tile_g = tgpig.y;
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    const uint k_off = k2 * 512 + lane * 16;

    if (tile_g < tq) {
        const uint row = tile_g * 4 + simd_id;
        if (row < p.N_q) dequant_row_q4_k(Wq[tile_g * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + row * p.K + k_off);
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        const uint row = tl * 4 + simd_id;
        if (row < p.N_k) dequant_row_q4_k(Wk[tl * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + (p.N_q + row) * p.K + k_off);
    } else {
        const uint tl = tile_g - tq - tk;
        const uint row = tl * 4 + simd_id;
        if (row < p.N_v) dequant_row_q4_k(Wv[tl * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + (p.N_q + p.N_k + row) * p.K + k_off);
    }
}

kernel void dequant_qkv_q4k_q4k_q6k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ6_K* Wv [[buffer(2)]],
    device half* W_qkv_f16 [[buffer(3)]],
    constant FusedQKVParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint tile_g = tgpig.y;
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    const uint k_off = k2 * 512 + lane * 16;

    if (tile_g < tq) {
        const uint row = tile_g * 4 + simd_id;
        if (row < p.N_q) dequant_row_q4_k(Wq[tile_g * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + row * p.K + k_off);
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        const uint row = tl * 4 + simd_id;
        if (row < p.N_k) dequant_row_q4_k(Wk[tl * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + (p.N_q + row) * p.K + k_off);
    } else {
        const uint tl = tile_g - tq - tk;
        const uint row = tl * 4 + simd_id;
        if (row < p.N_v) dequant_row_q6_k(Wv[tl * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + (p.N_q + p.N_k + row) * p.K + k_off);
    }
}

kernel void dequant_qkv_q8_0_q8_0_q8_0(
    device const TileQ8_0* Wq [[buffer(0)]],
    device const TileQ8_0* Wk [[buffer(1)]],
    device const TileQ8_0* Wv [[buffer(2)]],
    device half* W_qkv_f16 [[buffer(3)]],
    constant FusedQKVParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint tile_g = tgpig.y;
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    const uint k_off = k2 * 512 + lane * 16;

    if (tile_g < tq) {
        const uint row = tile_g * 4 + simd_id;
        if (row < p.N_q) dequant_row_q8_0(Wq[tile_g * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + row * p.K + k_off);
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        const uint row = tl * 4 + simd_id;
        if (row < p.N_k) dequant_row_q8_0(Wk[tl * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + (p.N_q + row) * p.K + k_off);
    } else {
        const uint tl = tile_g - tq - tk;
        const uint row = tl * 4 + simd_id;
        if (row < p.N_v) dequant_row_q8_0(Wv[tl * p.n_k2 + k2], simd_id, lane, W_qkv_f16 + (p.N_q + p.N_k + row) * p.K + k_off);
    }
}

// Fused Interleaved Gate+Up Dequant (supports N-slicing for 25 MiB SLC residency!)
// Grid: (n_k2, (N + 1) / 2, 1), TG: (128, 1, 1)
kernel void dequant_interleaved_gu_q4_k(
    device const TileQ4_K* W_gu [[buffer(0)]],
    device half* W_gate_f16 [[buffer(1)]],
    device half* W_up_f16 [[buffer(2)]],
    constant DequantParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint local_tile = tgpig.y;
    const uint local_row = local_tile * 2 + (simd_id & 1);
    if (local_row >= p.N) return;
    const uint src_tile = (p.n_offset >> 1) + local_tile;
    device half* dst = (simd_id < 2) ? W_gate_f16 : W_up_f16;
    dequant_row_q4_k(W_gu[src_tile * p.n_k2 + k2], simd_id, lane, dst + local_row * p.K + k2 * 512 + lane * 16);
}

kernel void dequant_interleaved_gu_q8_0(
    device const TileQ8_0* W_gu [[buffer(0)]],
    device half* W_gate_f16 [[buffer(1)]],
    device half* W_up_f16 [[buffer(2)]],
    constant DequantParams& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint k2 = tgpig.x;
    const uint local_tile = tgpig.y;
    const uint local_row = local_tile * 2 + (simd_id & 1);
    if (local_row >= p.N) return;
    const uint src_tile = (p.n_offset >> 1) + local_tile;
    device half* dst = (simd_id < 2) ? W_gate_f16 : W_up_f16;
    dequant_row_q8_0(W_gu[src_tile * p.n_k2 + k2], simd_id, lane, dst + local_row * p.K + k2 * 512 + lane * 16);
}

// ============================================================================
// 11B. Peak-ALU 16 KB 8x8-Blocked Double-Buffered Pure-MSL FP16 GEMM (Phase 5)
//      - EXACTLY 16,384 B TG memory -> 2 full TGs/core!
//      - 2x-unrolled constant buf0/buf1 addressing (zero dynamic buf indexing!)
//      - Dual-issue ping-pong bf load interleaved with 4x4 MMA!
//      - ONLY 1 threadgroup_barrier per 32 K-steps!
//      - ZERO bounds checks (+64-row padded GPU-private buffers!)
// ============================================================================

struct GemmF16Params {
    uint M;
    uint N;
    uint K;
    uint N_out;
    uint n_offset;
    uint group_n;
    uint N_q;
    uint N_k;
    uint N_v;
};

static inline uint2 swizzle_mn(uint2 tgpig, uint2 ntg, uint group_n) {
    if (group_n <= 1) return tgpig;
    const uint gm = ntg.x;
    const uint gn = ntg.y;
    const uint linear = tgpig.y * gm + tgpig.x;
    const uint tiles_per_group = gm * group_n;
    const uint gid = linear / tiles_per_group;
    const uint first_n = gid * group_n;
    const uint cur_gn = min(group_n, gn - first_n);
    const uint rem = linear - gid * tiles_per_group;
    return uint2(rem / cur_gn, first_n + (rem % cur_gn));
}

// Macro for compile-time constant buf0/buf1 64x64x32 MMA step with dual-issue bf ping-pong!
#define DB16_MMA_4x4(AS_BUF, BS_BUF) \
    do { \
        _Pragma("unroll") \
        for (uint kb = 0; kb < 4; ++kb) { \
            simdgroup_matrix<half, 8, 8> af0, af1, af2, af3; \
            simdgroup_matrix<half, 8, 8> bf0, bf1; \
            threadgroup const half* ap_k = (AS_BUF) + (kb * 8 + sg_m_blk) * 64; \
            threadgroup const half* bp_k = (BS_BUF) + (kb * 8 + sg_n_blk) * 64; \
            simdgroup_load(af0, ap_k +   0, 8, ulong2(0, 0), false); \
            simdgroup_load(af1, ap_k +  64, 8, ulong2(0, 0), false); \
            simdgroup_load(af2, ap_k + 128, 8, ulong2(0, 0), false); \
            simdgroup_load(af3, ap_k + 192, 8, ulong2(0, 0), false); \
            simdgroup_load(bf0, bp_k +   0, 8, ulong2(0, 0), true); \
            simdgroup_load(bf1, bp_k +  64, 8, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(acc[0][0], af0, bf0, acc[0][0]); \
            simdgroup_multiply_accumulate(acc[1][0], af1, bf0, acc[1][0]); \
            simdgroup_multiply_accumulate(acc[2][0], af2, bf0, acc[2][0]); \
            simdgroup_multiply_accumulate(acc[3][0], af3, bf0, acc[3][0]); \
            simdgroup_load(bf0, bp_k + 128, 8, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(acc[0][1], af0, bf1, acc[0][1]); \
            simdgroup_multiply_accumulate(acc[1][1], af1, bf1, acc[1][1]); \
            simdgroup_multiply_accumulate(acc[2][1], af2, bf1, acc[2][1]); \
            simdgroup_multiply_accumulate(acc[3][1], af3, bf1, acc[3][1]); \
            simdgroup_load(bf1, bp_k + 192, 8, ulong2(0, 0), true); \
            simdgroup_multiply_accumulate(acc[0][2], af0, bf0, acc[0][2]); \
            simdgroup_multiply_accumulate(acc[1][2], af1, bf0, acc[1][2]); \
            simdgroup_multiply_accumulate(acc[2][2], af2, bf0, acc[2][2]); \
            simdgroup_multiply_accumulate(acc[3][2], af3, bf0, acc[3][2]); \
            simdgroup_multiply_accumulate(acc[0][3], af0, bf1, acc[0][3]); \
            simdgroup_multiply_accumulate(acc[1][3], af1, bf1, acc[1][3]); \
            simdgroup_multiply_accumulate(acc[2][3], af2, bf1, acc[2][3]); \
            simdgroup_multiply_accumulate(acc[3][3], af3, bf1, acc[3][3]); \
        } \
    } while (0)

#define DB16_MMA_GEGLU(AS_BUF, BG_BUF, BU_BUF) \
    do { \
        _Pragma("unroll") \
        for (uint kb = 0; kb < 4; ++kb) { \
            simdgroup_matrix<half, 8, 8> af[4], bgf[2], buf_m[2]; \
            threadgroup const half* ap_k = (AS_BUF) + (kb * 8 + sg_m_blk) * 64; \
            threadgroup const half* bg_k = (BG_BUF) + (kb * 4 + sg_n_blk) * 64; \
            threadgroup const half* bu_k = (BU_BUF) + (kb * 4 + sg_n_blk) * 64; \
            simdgroup_barrier(mem_flags::mem_none); \
            _Pragma("unroll") \
            for (uint i = 0; i < 4; ++i) \
                simdgroup_load(af[i], ap_k + i * 64, 8, ulong2(0, 0), false); \
            simdgroup_barrier(mem_flags::mem_none); \
            _Pragma("unroll") \
            for (uint j = 0; j < 2; ++j) { \
                simdgroup_load(bgf[j],   bg_k + j * 64, 8, ulong2(0, 0), true); \
                simdgroup_load(buf_m[j], bu_k + j * 64, 8, ulong2(0, 0), true); \
            } \
            simdgroup_barrier(mem_flags::mem_none); \
            _Pragma("unroll") \
            for (uint i = 0; i < 4; ++i) \
                _Pragma("unroll") \
                for (uint j = 0; j < 2; ++j) { \
                    simdgroup_multiply_accumulate(cg[i][j], af[i], bgf[j],   cg[i][j]); \
                    simdgroup_multiply_accumulate(cu[i][j], af[i], buf_m[j], cu[i][j]); \
                } \
        } \
    } while (0)

// 1. General 64x64x32 16KB 8x8-Blocked 2x-Unrolled Double-Buffered GEMM
kernel void gemm_f16_f32_64x64x32_db16(
    device const half* A [[buffer(0)]],
    device const half* B [[buffer(1)]],
    device float* C [[buffer(2)]],
    constant GemmF16Params& p [[buffer(3)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half As0[2048];
    threadgroup half As1[2048];
    threadgroup half Bs0[2048];
    threadgroup half Bs1[2048]; // 16,384 B exact!

    const uint2 tile = swizzle_mn(tgpig, ntg, p.group_n);
    const uint tg_m0 = tile.x * 64;
    const uint tg_n0 = tile.y * 64;
    const uint sg_m_blk = (simd_id >> 1) * 4;
    const uint sg_n_blk = (simd_id & 1) * 4;

    const uint lr    = tid >> 2;
    const uint k_blk = tid & 3;
    const uint lc    = k_blk * 8;
    const uint r_blk = lr >> 3;
    const uint r_in  = lr & 7;
    const uint off0  = (k_blk * 8 + r_blk) * 64 + r_in * 8;
    const uint off1  = off0 + 256;

    device const half* a_ptr0 = A + (tg_m0 + lr) * p.K + lc;
    device const half* a_ptr1 = A + (tg_m0 + lr + 32) * p.K + lc;
    device const half* b_ptr0 = B + (tg_n0 + lr) * p.K + lc;
    device const half* b_ptr1 = B + (tg_n0 + lr + 32) * p.K + lc;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Load k = 0 into buf0
    *(threadgroup uint4*)(As0 + off0) = *(device const uint4*)a_ptr0;
    *(threadgroup uint4*)(As0 + off1) = *(device const uint4*)a_ptr1;
    *(threadgroup uint4*)(Bs0 + off0) = *(device const uint4*)b_ptr0;
    *(threadgroup uint4*)(Bs0 + off1) = *(device const uint4*)b_ptr1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2x-unrolled K-loop (K is always a multiple of 512 -> exact multiple of 64!)
    for (uint k = 0; k < p.K; k += 64) {
        // Step A: prefetch k + 32 -> buf1 while computing buf0
        a_ptr0 += 32; a_ptr1 += 32; b_ptr0 += 32; b_ptr1 += 32;
        *(threadgroup uint4*)(As1 + off0) = *(device const uint4*)a_ptr0;
        *(threadgroup uint4*)(As1 + off1) = *(device const uint4*)a_ptr1;
        *(threadgroup uint4*)(Bs1 + off0) = *(device const uint4*)b_ptr0;
        *(threadgroup uint4*)(Bs1 + off1) = *(device const uint4*)b_ptr1;

        DB16_MMA_4x4(As0, Bs0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Step B: prefetch k + 64 -> buf0 (if not last) while computing buf1
        if (k + 64 < p.K) {
            a_ptr0 += 32; a_ptr1 += 32; b_ptr0 += 32; b_ptr1 += 32;
            *(threadgroup uint4*)(As0 + off0) = *(device const uint4*)a_ptr0;
            *(threadgroup uint4*)(As0 + off1) = *(device const uint4*)a_ptr1;
            *(threadgroup uint4*)(Bs0 + off0) = *(device const uint4*)b_ptr0;
            *(threadgroup uint4*)(Bs0 + off1) = *(device const uint4*)b_ptr1;
        }

        DB16_MMA_4x4(As1, Bs1);
        if (k + 64 < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint sg_m = sg_m_blk * 8;
    const uint sg_n = sg_n_blk * 8;
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j],
                C + (tg_m0 + sg_m + i * 8) * p.N_out + (p.n_offset + tg_n0 + sg_n + j * 8),
                p.N_out, ulong2(0, 0), false);
}

// 2. Fused Q+K+V 64x64x32 16KB 8x8-Blocked 2x-Unrolled Double-Buffered GEMM
kernel void gemm_f16_qkv_64x64x32_db16(
    device const half* A [[buffer(0)]],
    device const half* W_qkv [[buffer(1)]],
    device float* Q_out [[buffer(2)]],
    device float* K_out [[buffer(3)]],
    device float* V_out [[buffer(4)]],
    constant GemmF16Params& p [[buffer(5)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half As0[2048];
    threadgroup half As1[2048];
    threadgroup half Bs0[2048];
    threadgroup half Bs1[2048];

    const uint2 tile = swizzle_mn(tgpig, ntg, p.group_n);
    const uint tg_m0 = tile.x * 64;
    const uint tg_n0 = tile.y * 64;
    const uint sg_m_blk = (simd_id >> 1) * 4;
    const uint sg_n_blk = (simd_id & 1) * 4;

    const uint lr    = tid >> 2;
    const uint k_blk = tid & 3;
    const uint lc    = k_blk * 8;
    const uint r_blk = lr >> 3;
    const uint r_in  = lr & 7;
    const uint off0  = (k_blk * 8 + r_blk) * 64 + r_in * 8;
    const uint off1  = off0 + 256;

    device const half* a_ptr0 = A + (tg_m0 + lr) * p.K + lc;
    device const half* a_ptr1 = A + (tg_m0 + lr + 32) * p.K + lc;
    device const half* b_ptr0 = W_qkv + (tg_n0 + lr) * p.K + lc;
    device const half* b_ptr1 = W_qkv + (tg_n0 + lr + 32) * p.K + lc;

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    *(threadgroup uint4*)(As0 + off0) = *(device const uint4*)a_ptr0;
    *(threadgroup uint4*)(As0 + off1) = *(device const uint4*)a_ptr1;
    *(threadgroup uint4*)(Bs0 + off0) = *(device const uint4*)b_ptr0;
    *(threadgroup uint4*)(Bs0 + off1) = *(device const uint4*)b_ptr1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < p.K; k += 64) {
        a_ptr0 += 32; a_ptr1 += 32; b_ptr0 += 32; b_ptr1 += 32;
        *(threadgroup uint4*)(As1 + off0) = *(device const uint4*)a_ptr0;
        *(threadgroup uint4*)(As1 + off1) = *(device const uint4*)a_ptr1;
        *(threadgroup uint4*)(Bs1 + off0) = *(device const uint4*)b_ptr0;
        *(threadgroup uint4*)(Bs1 + off1) = *(device const uint4*)b_ptr1;

        DB16_MMA_4x4(As0, Bs0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k + 64 < p.K) {
            a_ptr0 += 32; a_ptr1 += 32; b_ptr0 += 32; b_ptr1 += 32;
            *(threadgroup uint4*)(As0 + off0) = *(device const uint4*)a_ptr0;
            *(threadgroup uint4*)(As0 + off1) = *(device const uint4*)a_ptr1;
            *(threadgroup uint4*)(Bs0 + off0) = *(device const uint4*)b_ptr0;
            *(threadgroup uint4*)(Bs0 + off1) = *(device const uint4*)b_ptr1;
        }

        DB16_MMA_4x4(As1, Bs1);
        if (k + 64 < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    device float* C_dst;
    uint dst_ld;
    uint local_n0;
    if (tg_n0 < p.N_q) {
        C_dst = Q_out; dst_ld = p.N_q; local_n0 = tg_n0;
    } else if (tg_n0 < p.N_q + p.N_k) {
        C_dst = K_out; dst_ld = p.N_k; local_n0 = tg_n0 - p.N_q;
    } else {
        C_dst = V_out; dst_ld = p.N_v; local_n0 = tg_n0 - p.N_q - p.N_k;
    }

    const uint sg_m = sg_m_blk * 8;
    const uint sg_n = sg_n_blk * 8;
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            simdgroup_store(acc[i][j], C_dst + (tg_m0 + sg_m + i * 8) * dst_ld + (local_n0 + sg_n + j * 8), dst_ld, ulong2(0, 0), false);
}

// 3. Fused Gate+Up+GeGLU 64x32x32 16KB 8x8-Blocked 2x-Unrolled DB GEMM -> FP16!
kernel void gemm_f16_geglu_64x32x32_db16(
    device const half* A [[buffer(0)]],
    device const half* W_gate [[buffer(1)]],
    device const half* W_up [[buffer(2)]],
    device half* Out_f16 [[buffer(3)]],
    constant GemmF16Params& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 ntg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup half As0[2048];
    threadgroup half As1[2048];
    threadgroup half Bg0[1024];
    threadgroup half Bg1[1024];
    threadgroup half Bu0[1024];
    threadgroup half Bu1[1024]; // 16,384 B exact!

    const uint2 tile = swizzle_mn(tgpig, ntg, p.group_n);
    const uint tg_m0 = tile.x * 64;
    const uint tg_n0 = tile.y * 32;
    const uint sg_m_blk = (simd_id >> 1) * 4;
    const uint sg_n_blk = (simd_id & 1) * 2;

    const uint lr    = tid >> 2;
    const uint k_blk = tid & 3;
    const uint lc    = k_blk * 8;
    const uint r_blk = lr >> 3;
    const uint r_in  = lr & 7;
    const uint off_a0 = (k_blk * 8 + r_blk) * 64 + r_in * 8;
    const uint off_a1 = off_a0 + 256;
    const uint off_b  = (k_blk * 4 + r_blk) * 64 + r_in * 8;

    device const half* a0p = A + (tg_m0 + lr) * p.K + lc;
    device const half* a1p = A + (tg_m0 + lr + 32) * p.K + lc;
    device const half* bgp = W_gate + (tg_n0 + lr) * p.K + lc;
    device const half* bup = W_up   + (tg_n0 + lr) * p.K + lc;

    simdgroup_matrix<float, 8, 8> cg[4][2];
    simdgroup_matrix<float, 8, 8> cu[4][2];
    #pragma unroll
    for (uint i = 0; i < 4; ++i)
        #pragma unroll
        for (uint j = 0; j < 2; ++j) {
            cg[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            cu[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    *(threadgroup uint4*)(As0 + off_a0) = *(device const uint4*)a0p;
    *(threadgroup uint4*)(As0 + off_a1) = *(device const uint4*)a1p;
    *(threadgroup uint4*)(Bg0 + off_b)  = *(device const uint4*)bgp;
    *(threadgroup uint4*)(Bu0 + off_b)  = *(device const uint4*)bup;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0; k < p.K; k += 64) {
        a0p += 32; a1p += 32; bgp += 32; bup += 32;
        *(threadgroup uint4*)(As1 + off_a0) = *(device const uint4*)a0p;
        *(threadgroup uint4*)(As1 + off_a1) = *(device const uint4*)a1p;
        *(threadgroup uint4*)(Bg1 + off_b)  = *(device const uint4*)bgp;
        *(threadgroup uint4*)(Bu1 + off_b)  = *(device const uint4*)bup;

        DB16_MMA_GEGLU(As0, Bg0, Bu0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k + 64 < p.K) {
            a0p += 32; a1p += 32; bgp += 32; bup += 32;
            *(threadgroup uint4*)(As0 + off_a0) = *(device const uint4*)a0p;
            *(threadgroup uint4*)(As0 + off_a1) = *(device const uint4*)a1p;
            *(threadgroup uint4*)(Bg0 + off_b)  = *(device const uint4*)bgp;
            *(threadgroup uint4*)(Bu0 + off_b)  = *(device const uint4*)bup;
        }

        DB16_MMA_GEGLU(As1, Bg1, Bu1);
        if (k + 64 < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_g = ((threadgroup float*)As0) + simd_id * 256;
    threadgroup float* sg_u = sg_g + 128;

    const uint sg_m    = sg_m_blk * 8;
    const uint sg_n    = sg_n_blk * 8;
    const uint c_col   = lane & 15;
    const uint r_base  = lane >> 4;
    const uint out_col = p.n_offset + tg_n0 + sg_n + c_col;

    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        simdgroup_store(cg[i][0], sg_g + 0, 16, ulong2(0, 0), false);
        simdgroup_store(cg[i][1], sg_g + 8, 16, ulong2(0, 0), false);
        simdgroup_store(cu[i][0], sg_u + 0, 16, ulong2(0, 0), false);
        simdgroup_store(cu[i][1], sg_u + 8, 16, ulong2(0, 0), false);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rr = 0; rr < 4; ++rr) {
            const uint r = r_base + rr * 2;
            const float g = sg_g[r * 16 + c_col];
            const float u = sg_u[r * 16 + c_col];
            Out_f16[(tg_m0 + sg_m + i * 8 + r) * p.N_out + out_col] =
                half(clamp(gelu_tanh_fast(g) * u, -65504.0f, 65504.0f));
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#undef DB16_MMA_4x4
#undef DB16_MMA_GEGLU

// ============================================================================
// 11C. Direct-Device Turbo Pure-MSL MMA FlashAttention (GQA-2, head_dim=256)
//      - ZERO skv copies -> 13,824 B TG memory (2x occupancy!)
//      - ONLY 2 threadgroup_barriers per 32 KV tokens (down from 6!)
//      - Unmasked fast interior softmax path (>95% of KV blocks on pp2048!)
//      - K_cache/V_cache allocated with +32 zero-padded tail slots for safety!
// ============================================================================
kernel void attention_prefill_mma_gqa2_f16(
    device const float* Q [[buffer(0)]],
    device const half* K_cache [[buffer(1)]],
    device const half* V_cache [[buffer(2)]],
    device half* O_f16 [[buffer(3)]],
    constant PrefillAttnParams& p [[buffer(4)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    constexpr uint DS = 264;
    constexpr uint PS = 40;
    threadgroup half  sq[16 * DS];      //  8,448 B
    threadgroup float sp_f32[4 * 256];  //  4,096 B
    threadgroup half  sp_f16[16 * PS];  //  1,280 B  (Total = 13,824 B -> 2 TGs/core!)

    const uint hk = tgpig.x;
    const uint q0 = tgpig.y * 8;
    if (q0 >= p.n_tok) return;

    const uint sg_head = simd_id >> 1;
    const uint sg_half = simd_id & 1;
    const uint hq      = hk * 2 + sg_head;
    const uint d_base  = sg_half * 128;
    const uint q_base  = sg_head * 8;

    // 1. Collaboratively load 16 Q rows into sq
    {
        const uint q_row = tid >> 3;
        const uint h_loc = q_row >> 3;
        const uint r_loc = q_row & 7;
        const uint qi    = q0 + r_loc;
        const uint t_col = tid & 7;
        if (qi < p.n_tok) {
            device const float4* qp = (device const float4*)(Q + (qi * p.n_heads + (hk * 2 + h_loc)) * 256);
            #pragma unroll
            for (uint c4 = t_col; c4 < 64; c4 += 8) {
                *(threadgroup half4*)(sq + q_row * DS + c4 * 4) =
                    half4(clamp(qp[c4], float4(-65504.0f), float4(65504.0f)));
            }
        } else {
            #pragma unroll
            for (uint c4 = t_col; c4 < 64; c4 += 8) {
                *(threadgroup half4*)(sq + q_row * DS + c4 * 4) = half4(0.0h);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint q_pos_min = p.start_pos + q0;
    const uint q_pos_max = p.start_pos + min(q0 + 7u, p.n_tok - 1u);
    const uint kv_min = (p.sliding_window > 0 && q_pos_min >= p.sliding_window)
                        ? (q_pos_min - p.sliding_window + 1u) : 0u;
    const uint kv_max = q_pos_max;
    const bool full_q = (q0 + 7u < p.n_tok);

    simdgroup_matrix<float, 8, 8> o_acc[16];
    #pragma unroll
    for (uint c = 0; c < 16; ++c) {
        o_acc[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    float m_prev[8];
    float l_prev[8];
    #pragma unroll
    for (uint r = 0; r < 8; ++r) {
        m_prev[r] = -1e30f;
        l_prev[r] = 0.0f;
    }

    const uint kv_stride = p.n_kv_heads * 256;
    threadgroup float* my_sp = sp_f32 + simd_id * 256;
    threadgroup float* sp_lo = sp_f32 + (sg_head * 2) * 256;
    threadgroup float* sp_hi = sp_f32 + (sg_head * 2 + 1) * 256;

    for (uint kv0 = kv_min; kv0 <= kv_max; kv0 += 32) {
        simdgroup_matrix<float, 8, 8> s_acc[4];
        #pragma unroll
        for (uint j = 0; j < 4; ++j)
            s_acc[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // --- Direct-Device Q @ K^T (ZERO skv copies, ZERO barriers!) ---
        device const half* kp_base = K_cache + kv0 * kv_stride + hk * 256 + d_base;
        #pragma unroll
        for (uint d = 0; d < 128; d += 8) {
            simdgroup_matrix<half, 8, 8> qa, kb0, kb1, kb2, kb3;
            simdgroup_load(qa,  sq + q_base * DS + d_base + d, DS, ulong2(0, 0), false);
            simdgroup_load(kb0, kp_base +  0 * kv_stride + d, kv_stride, ulong2(0, 0), true);
            simdgroup_load(kb1, kp_base +  8 * kv_stride + d, kv_stride, ulong2(0, 0), true);
            simdgroup_load(kb2, kp_base + 16 * kv_stride + d, kv_stride, ulong2(0, 0), true);
            simdgroup_load(kb3, kp_base + 24 * kv_stride + d, kv_stride, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s_acc[0], qa, kb0, s_acc[0]);
            simdgroup_multiply_accumulate(s_acc[1], qa, kb1, s_acc[1]);
            simdgroup_multiply_accumulate(s_acc[2], qa, kb2, s_acc[2]);
            simdgroup_multiply_accumulate(s_acc[3], qa, kb3, s_acc[3]);
        }

        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(s_acc[j], my_sp + j * 8, 32, ulong2(0, 0), false);
        }
        // Barrier #1: ensure sp_f32 ready across SG pair & previous sp_f16 reads done
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // --- Online Softmax (Fast unmasked interior path vs boundary masked path) ---
        float alpha_arr[8];
        bool need_rescale = false;
        const bool unmasked = full_q && (kv0 + 31u <= q_pos_min) &&
                              (p.sliding_window == 0u || (q_pos_max - kv0) < p.sliding_window);

        if (unmasked) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                const float val = (sp_lo[r * 32 + lane] + sp_hi[r * 32 + lane]) * p.scale_log2e;
                const float row_max = simd_max(val);
                const float m_new = max(m_prev[r], row_max);
                const float alpha = (l_prev[r] == 0.0f) ? 1.0f : exp2(m_prev[r] - m_new);
                const float pv = exp2(val - m_new);
                l_prev[r] = l_prev[r] * alpha + simd_sum(pv);
                m_prev[r] = m_new;
                alpha_arr[r] = alpha;
                if (alpha != 1.0f) need_rescale = true;
                if (sg_half == 0) sp_f16[(q_base + r) * PS + lane] = half(pv);
            }
        } else {
            const uint k_pos = kv0 + lane;
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                const uint qi = q0 + r;
                const uint q_pos = p.start_pos + qi;
                const bool valid = (qi < p.n_tok) && (k_pos <= q_pos) &&
                                   (p.sliding_window == 0u || (q_pos - k_pos) < p.sliding_window);
                const float raw_s = sp_lo[r * 32 + lane] + sp_hi[r * 32 + lane];
                const float val = valid ? (raw_s * p.scale_log2e) : -1e30f;
                const float row_max = simd_max(val);

                if (row_max > -1e29f) {
                    const float m_new = max(m_prev[r], row_max);
                    const float alpha = (l_prev[r] == 0.0f) ? 1.0f : exp2(m_prev[r] - m_new);
                    const float pv = valid ? exp2(val - m_new) : 0.0f;
                    l_prev[r] = l_prev[r] * alpha + simd_sum(pv);
                    m_prev[r] = m_new;
                    alpha_arr[r] = alpha;
                    if (alpha != 1.0f) need_rescale = true;
                    if (sg_half == 0) sp_f16[(q_base + r) * PS + lane] = half(pv);
                } else {
                    alpha_arr[r] = 1.0f;
                    if (sg_half == 0) sp_f16[(q_base + r) * PS + lane] = half(0.0h);
                }
            }
        }
        // Barrier #2: ensure sp_f16 visible to both SGs & sp_f32 free for rescale
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            my_sp[lane] = 0.0f;
            my_sp[lane + 32] = 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0) {
                #pragma unroll
                for (uint r = 0; r < 8; ++r) my_sp[r * 8 + r] = alpha_arr[r];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_matrix<float, 8, 8> dm;
            simdgroup_load(dm, my_sp, 8, ulong2(0, 0), false);
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                simdgroup_multiply(o_acc[c], dm, o_acc[c]);
            }
        }

        // --- Direct-Device P @ V (ZERO skv copies, ZERO barriers!) ---
        device const half* vp_base = V_cache + kv0 * kv_stride + hk * 256 + d_base;
        #pragma unroll
        for (uint ks = 0; ks < 32; ks += 8) {
            simdgroup_matrix<half, 8, 8> pf;
            simdgroup_load(pf, sp_f16 + q_base * PS + ks, PS, ulong2(0, 0), false);
            device const half* vp_ks = vp_base + ks * kv_stride;
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                simdgroup_matrix<half, 8, 8> vf;
                simdgroup_load(vf, vp_ks + c * 8, kv_stride, ulong2(0, 0), false);
                simdgroup_multiply_accumulate(o_acc[c], pf, vf, o_acc[c]);
            }
        }
    }

    // Final normalization: o_acc = diag(1 / l_prev) * o_acc
    {
        my_sp[lane] = 0.0f;
        my_sp[lane + 32] = 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            #pragma unroll
            for (uint r = 0; r < 8; ++r) {
                my_sp[r * 8 + r] = (l_prev[r] > 0.0f) ? (1.0f / l_prev[r]) : 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_matrix<float, 8, 8> dm;
        simdgroup_load(dm, my_sp, 8, ulong2(0, 0), false);
        #pragma unroll
        for (uint c = 0; c < 16; ++c) {
            simdgroup_multiply(o_acc[c], dm, o_acc[c]);
        }
    }

    // Coalesced FP16 store to O_f16[n_tok, n_heads, 256]
    #pragma unroll
    for (uint ch = 0; ch < 4; ++ch) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(o_acc[ch * 4 + j], my_sp + j * 8, 32, ulong2(0, 0), false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint col = d_base + ch * 32 + lane;
        #pragma unroll
        for (uint r = 0; r < 8; ++r) {
            const uint qi = q0 + r;
            if (qi < p.n_tok) {
                const float v = clamp(my_sp[r * 32 + lane], -65504.0f, 65504.0f);
                O_f16[(qi * p.n_heads + hq) * 256 + col] = half(v);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
