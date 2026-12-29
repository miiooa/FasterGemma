#include <metal_stdlib>
using namespace metal;

// ============================================================================
// Compile-time Gemma 3 4B Dimension Specialization via MTLFunctionConstantValues
// Eliminates dynamic loop bounds, stride multiplies, and reduction branches in
// hot decode GEMV / norm / LM-head kernels (falls back to runtime params if 0).
// ============================================================================
constant uint FC_HIDDEN       [[function_constant(0)]]; // 2560
constant uint FC_INTERMEDIATE [[function_constant(1)]]; // 10240
constant uint FC_HEAD_DIM     [[function_constant(2)]]; // 256
constant uint FC_N_HEADS      [[function_constant(3)]]; // 8
constant uint FC_N_KV_HEADS   [[function_constant(4)]]; // 4
constant uint FC_VOCAB        [[function_constant(5)]]; // 262144
constant uint FC_K            [[function_constant(6)]]; // per-op K (0 = dynamic)
constant uint FC_N            [[function_constant(7)]]; // per-op N (0 = dynamic)
constant uint FC_N_K2         [[function_constant(8)]]; // per-op n_k2 (0 = dynamic)
constant uint FC_SK           [[function_constant(9)]]; // per-op sk/n_sg (0 = dynamic)
constant bool HAS_FC_DIMS = is_function_constant_defined(FC_HIDDEN);
constant bool HAS_FC_GEMV = is_function_constant_defined(FC_K);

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
// 1B. Fused Token Embedding Lookup + Scale + Layer-0 RMSNorm (Eliminates 1 dispatch
//     AND eliminates re-reading x_buf from DRAM on both decode & prefill!)
//     Grid: (n_tok, 1, 1), TG: (32 * n_k2, 1, 1) (160 threads = 5 SGs for K=2560)
// ============================================================================

struct EmbedRMSNormParams {
    uint  n_tok;
    uint  K;       // hidden_size = 2560
    uint  n_k2;    // (K + 511) / 512 = 5
    float scale;   // sqrt(2560.0f)
    float eps;
};

#define DEFINE_EMBED_RMSNORM_Q6_K(KNAME, OUT_F16) \
kernel void KNAME( \
    device const TileQ6_K* W [[buffer(0)]], \
    device const int32_t* tokens [[buffer(1)]], \
    device float* x_out [[buffer(2)]], \
    device const float* w_norm [[buffer(3)]], \
    device uchar* norm_out [[buffer(4)]], \
    constant EmbedRMSNormParams& p [[buffer(5)]], \
    uint tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sgs [[simdgroups_per_threadgroup]]) \
{ \
    const uint m  = tgpig; \
    const uint k2 = simd_id; \
    const uint tok_id  = uint(tokens[m]); \
    const uint tile_id = tok_id >> 2; \
    const uint r       = tok_id & 3u; \
    \
    device const TileQ6_K& t = W[tile_id * p.n_k2 + k2]; \
    const uint2 ql = t.ql[r][lane]; \
    const uint  qh = t.qh[r][lane]; \
    const float s  = float(t.d[r][lane >> 4]) * float(t.sc[r][lane]) * p.scale; \
    \
    const uchar4 b0 = as_type<uchar4>(ql.x); \
    const uchar4 b1 = as_type<uchar4>(ql.y); \
    const uchar4 hv = as_type<uchar4>(qh); \
    \
    const float4 u0 = (float4((b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4))) - 32.0f) * s; \
    const float4 u1 = (float4((b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2))) - 32.0f) * s; \
    const float4 u2 = (float4((b1 & uchar(0x0F)) |  (hv & uchar(0x30)))              - 32.0f) * s; \
    const float4 u3 = (float4((b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2))) - 32.0f) * s; \
    \
    const uint base_k = k2 * 512u + lane * 16u; \
    const bool valid  = (base_k + 16u <= p.K); \
    float local_ssq = 0.0f; \
    if (valid) { \
        device float4* dst = (device float4*)(x_out + (ulong)m * p.K + base_k); \
        dst[0] = u0; \
        dst[1] = u1; \
        dst[2] = u2; \
        dst[3] = u3; \
        local_ssq = (dot(u0, u0) + dot(u1, u1)) + (dot(u2, u2) + dot(u3, u3)); \
    } \
    \
    const float sg_ssq = simd_sum(local_ssq); \
    threadgroup float shared[8]; \
    if (lane == 0u) shared[simd_id] = sg_ssq; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        const float v = (lane < n_sgs) ? shared[lane] : 0.0f; \
        const float tot = simd_sum(v); \
        if (lane == 0u) shared[0] = rsqrt(tot / float(p.K) + p.eps); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    if (valid) { \
        const float inv_rms = shared[0]; \
        device const float4* w4 = (device const float4*)(w_norm + base_k); \
        if (OUT_F16) { \
            device half4* nd = (device half4*)((device half*)norm_out + (ulong)m * p.K + base_k); \
            nd[0] = half4((u0 * inv_rms) * w4[0]); \
            nd[1] = half4((u1 * inv_rms) * w4[1]); \
            nd[2] = half4((u2 * inv_rms) * w4[2]); \
            nd[3] = half4((u3 * inv_rms) * w4[3]); \
        } else { \
            device float4* nd = (device float4*)((device float*)norm_out + (ulong)m * p.K + base_k); \
            nd[0] = (u0 * inv_rms) * w4[0]; \
            nd[1] = (u1 * inv_rms) * w4[1]; \
            nd[2] = (u2 * inv_rms) * w4[2]; \
            nd[3] = (u3 * inv_rms) * w4[3]; \
        } \
    } \
}

#define DEFINE_EMBED_RMSNORM_Q8_0(KNAME, OUT_F16) \
kernel void KNAME( \
    device const TileQ8_0* W [[buffer(0)]], \
    device const int32_t* tokens [[buffer(1)]], \
    device float* x_out [[buffer(2)]], \
    device const float* w_norm [[buffer(3)]], \
    device uchar* norm_out [[buffer(4)]], \
    constant EmbedRMSNormParams& p [[buffer(5)]], \
    uint tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sgs [[simdgroups_per_threadgroup]]) \
{ \
    const uint m  = tgpig; \
    const uint k2 = simd_id; \
    const uint tok_id  = uint(tokens[m]); \
    const uint tile_id = tok_id >> 2; \
    const uint r       = tok_id & 3u; \
    \
    device const TileQ8_0& t = W[tile_id * p.n_k2 + k2]; \
    const uint4 q = t.qs[r][lane]; \
    const float s = float(t.d[r][lane >> 1]) * p.scale; \
    \
    const float4 u0 = float4(as_type<char4>(q.x)) * s; \
    const float4 u1 = float4(as_type<char4>(q.y)) * s; \
    const float4 u2 = float4(as_type<char4>(q.z)) * s; \
    const float4 u3 = float4(as_type<char4>(q.w)) * s; \
    \
    const uint base_k = k2 * 512u + lane * 16u; \
    const bool valid  = (base_k + 16u <= p.K); \
    float local_ssq = 0.0f; \
    if (valid) { \
        device float4* dst = (device float4*)(x_out + (ulong)m * p.K + base_k); \
        dst[0] = u0; \
        dst[1] = u1; \
        dst[2] = u2; \
        dst[3] = u3; \
        local_ssq = (dot(u0, u0) + dot(u1, u1)) + (dot(u2, u2) + dot(u3, u3)); \
    } \
    \
    const float sg_ssq = simd_sum(local_ssq); \
    threadgroup float shared[8]; \
    if (lane == 0u) shared[simd_id] = sg_ssq; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if (simd_id == 0u) { \
        const float v = (lane < n_sgs) ? shared[lane] : 0.0f; \
        const float tot = simd_sum(v); \
        if (lane == 0u) shared[0] = rsqrt(tot / float(p.K) + p.eps); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    if (valid) { \
        const float inv_rms = shared[0]; \
        device const float4* w4 = (device const float4*)(w_norm + base_k); \
        if (OUT_F16) { \
            device half4* nd = (device half4*)((device half*)norm_out + (ulong)m * p.K + base_k); \
            nd[0] = half4((u0 * inv_rms) * w4[0]); \
            nd[1] = half4((u1 * inv_rms) * w4[1]); \
            nd[2] = half4((u2 * inv_rms) * w4[2]); \
            nd[3] = half4((u3 * inv_rms) * w4[3]); \
        } else { \
            device float4* nd = (device float4*)((device float*)norm_out + (ulong)m * p.K + base_k); \
            nd[0] = (u0 * inv_rms) * w4[0]; \
            nd[1] = (u1 * inv_rms) * w4[1]; \
            nd[2] = (u2 * inv_rms) * w4[2]; \
            nd[3] = (u3 * inv_rms) * w4[3]; \
        } \
    } \
}

DEFINE_EMBED_RMSNORM_Q6_K(embed_rmsnorm_q6_k_f32, 0)
DEFINE_EMBED_RMSNORM_Q6_K(embed_rmsnorm_q6_k_f16, 1)
DEFINE_EMBED_RMSNORM_Q8_0(embed_rmsnorm_q8_0_f32, 0)
DEFINE_EMBED_RMSNORM_Q8_0(embed_rmsnorm_q8_0_f16, 1)

// ============================================================================
// 2. Vectorized float4 RMSNorm & Fused Post-Norm + Residual Add + Next Pre-Norm
//    TG = (128, 1, 1) (4 simdgroups), D = 2560 -> 640 float4 = 5 float4/thread!
// ============================================================================

struct RMSNormParams {
    uint D;
    float eps;
};

// Fused Decode Embed + Scale + Layer-0 RMSNorm (D == 2560, n_k2 == 5, 1 TG of 160 threads = 5 SGs!)
// Eliminates 1 dispatch + zero x_buf re-read!
kernel void embed_rmsnorm_q6_k_d2560(
    device const TileQ6_K* W [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    device float* norm_out [[buffer(4)]],
    constant EmbedParams& ep [[buffer(5)]],
    constant RMSNormParams& np [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tok_id = uint(tokens[0]);
    const uint tile_id = tok_id >> 2;
    const uint r = tok_id & 3;

    device const TileQ6_K& t = W[tile_id * 5 + simd_id];
    const uint2 ql = t.ql[r][lane];
    const uint  qh = t.qh[r][lane];
    const float s = float(t.d[r][lane >> 4]) * float(t.sc[r][lane]) * ep.scale;

    const uchar4 b0 = as_type<uchar4>(ql.x);
    const uchar4 b1 = as_type<uchar4>(ql.y);
    const uchar4 hv = as_type<uchar4>(qh);

    const float4 u0 = (float4((b0 & uchar(0x0F)) | ((hv & uchar(0x03)) << uchar(4))) - 32.0f) * s;
    const float4 u1 = (float4((b0 >> uchar(4))   | ((hv & uchar(0x0C)) << uchar(2))) - 32.0f) * s;
    const float4 u2 = (float4((b1 & uchar(0x0F)) |  (hv & uchar(0x30)))              - 32.0f) * s;
    const float4 u3 = (float4((b1 >> uchar(4))   | ((hv & uchar(0xC0)) >> uchar(2))) - 32.0f) * s;

    const uint base_k = simd_id * 512 + lane * 16;
    device float4* xdst = (device float4*)(x_out + base_k);
    xdst[0] = u0; xdst[1] = u1; xdst[2] = u2; xdst[3] = u3;

    const float ssq = simd_sum(dot(u0, u0) + dot(u1, u1) + dot(u2, u2) + dot(u3, u3));
    threadgroup float sh[5];
    if (lane == 0) sh[simd_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float tot = simd_sum((lane < 5) ? sh[lane] : 0.0f);
        if (lane == 0) sh[0] = rsqrt(tot * (1.0f / 2560.0f) + np.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sh[0];

    device const float4* w4 = (device const float4*)(norm_w + base_k);
    device float4* ndst = (device float4*)(norm_out + base_k);
    ndst[0] = (u0 * ir) * w4[0];
    ndst[1] = (u1 * ir) * w4[1];
    ndst[2] = (u2 * ir) * w4[2];
    ndst[3] = (u3 * ir) * w4[3];
}

kernel void embed_rmsnorm_q8_0_d2560(
    device const TileQ8_0* W [[buffer(0)]],
    device const int32_t* tokens [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* x_out [[buffer(3)]],
    device float* norm_out [[buffer(4)]],
    constant EmbedParams& ep [[buffer(5)]],
    constant RMSNormParams& np [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tok_id = uint(tokens[0]);
    const uint tile_id = tok_id >> 2;
    const uint r = tok_id & 3;

    device const TileQ8_0& t = W[tile_id * 5 + simd_id];
    const uint4 q = t.qs[r][lane];
    const float s = float(t.d[r][lane >> 1]) * ep.scale;

    const float4 u0 = float4(as_type<char4>(q.x)) * s;
    const float4 u1 = float4(as_type<char4>(q.y)) * s;
    const float4 u2 = float4(as_type<char4>(q.z)) * s;
    const float4 u3 = float4(as_type<char4>(q.w)) * s;

    const uint base_k = simd_id * 512 + lane * 16;
    device float4* xdst = (device float4*)(x_out + base_k);
    xdst[0] = u0; xdst[1] = u1; xdst[2] = u2; xdst[3] = u3;

    const float ssq = simd_sum(dot(u0, u0) + dot(u1, u1) + dot(u2, u2) + dot(u3, u3));
    threadgroup float sh[5];
    if (lane == 0) sh[simd_id] = ssq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float tot = simd_sum((lane < 5) ? sh[lane] : 0.0f);
        if (lane == 0) sh[0] = rsqrt(tot * (1.0f / 2560.0f) + np.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ir = sh[0];

    device const float4* w4 = (device const float4*)(norm_w + base_k);
    device float4* ndst = (device float4*)(norm_out + base_k);
    ndst[0] = (u0 * ir) * w4[0];
    ndst[1] = (u1 * ir) * w4[1];
    ndst[2] = (u2 * ir) * w4[2];
    ndst[3] = (u3 * ir) * w4[3];
}

// ============================================================================
// 2. Vectorized float4 RMSNorm & Fused Post-Norm + Residual Add + Next Pre-Norm
//    TG = (128, 1, 1) (4 simdgroups), D = 2560 -> 640 float4 = 5 float4/thread!
// ============================================================================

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

// Dedicated Zero-Loop 640-Thread Decode RMSNorm (D == 2560 -> 640 float4s, 1 float4/thread!)
// Grid: (1, 1, 1), TG: (640, 1, 1) (20 simdgroups, 12 regs/thread)
kernel void rmsnorm_d2560_640t(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant RMSNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* row_in = (device const float4*)x;
    device const float4* w4     = (device const float4*)w;
    device float4* row_out      = (device float4*)out;

    threadgroup float shared[20];
    const float4 v = row_in[tid];
    const float s = simd_sum(dot(v, v));
    if (simd_lane == 0) shared[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float tot = simd_sum((simd_lane < 20) ? shared[simd_lane] : 0.0f);
        if (simd_lane == 0) shared[0] = rsqrt(tot * (1.0f / 2560.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_out[tid] = (v * shared[0]) * w4[tid];
}

// Dedicated Zero-Loop 640-Thread Decode Fused Post-Norm + Residual Add + Next Pre-Norm (D == 2560!)
// Nearly 2x faster than 128t loop (~2.0 us vs ~4.7 us -> saves ~0.18 ms/tok across 68 calls!)
// Grid: (1, 1, 1), TG: (640, 1, 1)
kernel void post_norm_add_rmsnorm_d2560_640t(
    device const float* proj [[buffer(0)]],
    device const float* w_post [[buffer(1)]],
    device float* x [[buffer(2)]],
    device const float* w_next [[buffer(3)]],
    device float* norm_out [[buffer(4)]],
    constant RMSNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* proj_row = (device const float4*)proj;
    device const float4* wp4      = (device const float4*)w_post;
    device float4* x_row          = (device float4*)x;
    device const float4* wn4      = (device const float4*)w_next;
    device float4* norm_row       = (device float4*)norm_out;

    threadgroup float shared[20];

    const float4 pr = proj_row[tid];
    const float sp = simd_sum(dot(pr, pr));
    if (simd_lane == 0) shared[simd_id] = sp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float tot = simd_sum((simd_lane < 20) ? shared[simd_lane] : 0.0f);
        if (simd_lane == 0) shared[0] = rsqrt(tot * (1.0f / 2560.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_p = shared[0];

    const float4 xn = fma(pr * inv_rms_p, wp4[tid], x_row[tid]);
    x_row[tid] = xn;
    const float sx = simd_sum(dot(xn, xn));
    if (simd_lane == 0) shared[simd_id] = sx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float tot = simd_sum((simd_lane < 20) ? shared[simd_lane] : 0.0f);
        if (simd_lane == 0) shared[0] = rsqrt(tot * (1.0f / 2560.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    norm_row[tid] = (xn * shared[0]) * wn4[tid];
}

// Dedicated Zero-Loop 640-Thread Decode RMSNorm writing FP16 directly (5 KB!)
kernel void rmsnorm_d2560_640t_f16(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device half* out [[buffer(2)]],
    constant RMSNormParams& p [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* row_in = (device const float4*)x;
    device const float4* w4     = (device const float4*)w;
    device half4* row_out       = (device half4*)out;

    threadgroup float shared[20];
    const float4 v = row_in[tid];
    const float s = simd_sum(dot(v, v));
    if (simd_lane == 0) shared[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float tot = simd_sum((simd_lane < 20) ? shared[simd_lane] : 0.0f);
        if (simd_lane == 0) shared[0] = rsqrt(tot * (1.0f / 2560.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    row_out[tid] = half4((v * shared[0]) * w4[tid]);
}

// Dedicated Zero-Loop 640-Thread Decode Fused Post-Norm + Residual Add + Next Pre-Norm writing FP16!
kernel void post_norm_add_rmsnorm_d2560_640t_f16(
    device const float* proj [[buffer(0)]],
    device const float* w_post [[buffer(1)]],
    device float* x [[buffer(2)]],
    device const float* w_next [[buffer(3)]],
    device half* norm_out [[buffer(4)]],
    constant RMSNormParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* proj_row = (device const float4*)proj;
    device const float4* wp4      = (device const float4*)w_post;
    device float4* x_row          = (device float4*)x;
    device const float4* wn4      = (device const float4*)w_next;
    device half4* norm_row        = (device half4*)norm_out;

    threadgroup float shared[20];

    const float4 pr = proj_row[tid];
    const float sp = simd_sum(dot(pr, pr));
    if (simd_lane == 0) shared[simd_id] = sp;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float tot = simd_sum((simd_lane < 20) ? shared[simd_lane] : 0.0f);
        if (simd_lane == 0) shared[0] = rsqrt(tot * (1.0f / 2560.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_rms_p = shared[0];

    const float4 xn = fma(pr * inv_rms_p, wp4[tid], x_row[tid]);
    x_row[tid] = xn;
    const float sx = simd_sum(dot(xn, xn));
    if (simd_lane == 0) shared[simd_id] = sx;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float tot = simd_sum((simd_lane < 20) ? shared[simd_lane] : 0.0f);
        if (simd_lane == 0) shared[0] = rsqrt(tot * (1.0f / 2560.0f) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    norm_row[tid] = half4((xn * shared[0]) * wn4[tid]);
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
// 3. Fused QK-Norm + NeoX RoPE (Precomputed inv_freq) + Head-Major KV Store
//    - Zero-barrier 1-simdgroup-per-head vectorized float4 kernel (decode / small M)
//    - Token-centric fused prefill kernel: 12x fewer cos/sin, pre-scaled FP16 Q!
//    - Supports both Head-Major FP16 KV and Head-Major Q8_0 SoA KV!
// ============================================================================

struct QKRopeKVParams {
    uint start_pos;
    uint n_tok;
    uint n_heads;         // 8
    uint n_kv_heads;      // 4
    uint head_dim;        // 256
    uint kv_stride_slots; // padded slots per KV head
    uint skip_v;          // 1 when QKV already wrote V directly to V_cache
    uint q_mode;          // 0=normal, 1=last_layer_trim (only m==n_tok-1 -> Q f32 in-place), 2=skip all Q
    float eps;
    float scale_log2e;    // attn_scale * log2(e) for pre-scaled FP16 Q
};

// Store 256-elem row from 128 threads (tid = 0..127 -> v0 at tid, v1 at 128+tid) into Q8_0 SoA
// Each simdgroup (simd_id = 0..3) owns ONE exact 32-elem sub-block in lo and ONE in hi!
inline void store_q8_0_row_128t(
    float v0,
    float v1,
    device char* dst_q,
    device half* dst_s,
    uint tid,
    uint lane,
    uint simd_id)
{
    const float a0 = simd_max(fabs(v0));
    const half d0 = half(a0 * (1.0f / 127.0f));
    const float id0 = (float(d0) > 0.0f) ? (1.0f / float(d0)) : 0.0f;
    dst_q[tid] = char(clamp(rint(v0 * id0), -127.0f, 127.0f));
    if (lane == 0) dst_s[simd_id] = d0;

    const float a1 = simd_max(fabs(v1));
    const half d1 = half(a1 * (1.0f / 127.0f));
    const float id1 = (float(d1) > 0.0f) ? (1.0f / float(d1)) : 0.0f;
    dst_q[128 + tid] = char(clamp(rint(v1 * id1), -127.0f, 127.0f));
    if (lane == 0) dst_s[4 + simd_id] = d1;
}

// Store 256-elem row (v0 = [lane*4..+3], v1 = [128+lane*4..+3]) into Q8_0 SoA (256B qs + 16B scales)
inline void store_q8_0_row_sg(
    float4 v0,
    float4 v1,
    device char* dst_q,
    device half* dst_s,
    uint lane)
{
    float a0 = max(max(fabs(v0.x), fabs(v0.y)), max(fabs(v0.z), fabs(v0.w)));
    a0 = max(a0, simd_shuffle_xor(a0, 1));
    a0 = max(a0, simd_shuffle_xor(a0, 2));
    a0 = max(a0, simd_shuffle_xor(a0, 4));
    const half d0 = half(a0 * (1.0f / 127.0f));
    const float id0 = (float(d0) > 0.0f) ? (1.0f / float(d0)) : 0.0f;
    ((device char4*)dst_q)[lane] = char4(clamp(rint(v0 * id0), -127.0f, 127.0f));
    if ((lane & 7) == 0) {
        dst_s[lane >> 3] = d0;
    }

    float a1 = max(max(fabs(v1.x), fabs(v1.y)), max(fabs(v1.z), fabs(v1.w)));
    a1 = max(a1, simd_shuffle_xor(a1, 1));
    a1 = max(a1, simd_shuffle_xor(a1, 2));
    a1 = max(a1, simd_shuffle_xor(a1, 4));
    const half d1 = half(a1 * (1.0f / 127.0f));
    const float id1 = (float(d1) > 0.0f) ? (1.0f / float(d1)) : 0.0f;
    ((device char4*)dst_q)[32 + lane] = char4(clamp(rint(v1 * id1), -127.0f, 127.0f));
    if ((lane & 7) == 0) {
        dst_s[(lane >> 3) + 4] = d1;
    }
}

// Head-parallel ultra-low-latency QK-Norm + RoPE + Head-Major KV-Store (1 pair/thread = 1 cos/sin!)
// Grid: (n_heads + (skip_v ? n_kv_heads : 2 * n_kv_heads), n_tok, 1), TG: (128, 1, 1)
#define DEFINE_QK_ROPE_KV_HEAD(KNAME, IS_Q8_KV, Q_OUT_F16) \
kernel void KNAME( \
    device float* Q [[buffer(0)]], \
    device const float* K [[buffer(1)]], \
    device const float* V [[buffer(2)]], \
    device const float* q_norm_w [[buffer(3)]], \
    device const float* k_norm_w [[buffer(4)]], \
    device uchar* K_cache [[buffer(5)]], \
    device uchar* V_cache [[buffer(6)]], \
    device const float* inv_freq_scaled [[buffer(7)]], \
    device half* Q_f16 [[buffer(8)]], \
    constant QKRopeKVParams& p [[buffer(9)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    const uint bh  = tgpig.x; \
    const uint m   = tgpig.y; \
    const uint pos = p.start_pos + m; \
    threadgroup float shared[4]; \
    \
    if (bh < p.n_heads) { \
        if (p.q_mode == 2u || (p.q_mode == 1u && m + 1u != p.n_tok)) return; \
        device float* qp = Q + ((ulong)m * p.n_heads + bh) * 256; \
        const float x0 = qp[tid]; \
        const float x1 = qp[tid + 128]; \
        const float ssq = simd_sum(fma(x0, x0, x1 * x1)); \
        if (lane == 0) shared[simd_id] = ssq; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0) { \
            const float v = (lane < 4) ? shared[lane] : 0.0f; \
            const float tot = simd_sum(v); \
            if (lane == 0) shared[0] = rsqrt(tot * (1.0f / 256.0f) + p.eps); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const float inv_rms = shared[0]; \
        const float n0 = (x0 * inv_rms) * q_norm_w[tid]; \
        const float n1 = (x1 * inv_rms) * q_norm_w[tid + 128]; \
        const float theta = float(pos) * inv_freq_scaled[tid]; \
        const float c = precise::cos(theta); \
        const float s = precise::sin(theta); \
        const float r0 = n0 * c - n1 * s; \
        const float r1 = n0 * s + n1 * c; \
        if (Q_OUT_F16) { \
            device half* qh = Q_f16 + ((ulong)bh * p.n_tok + m) * 256; \
            qh[tid]       = half(r0 * p.scale_log2e); \
            qh[tid + 128] = half(r1 * p.scale_log2e); \
        } else { \
            qp[tid]       = r0; \
            qp[tid + 128] = r1; \
        } \
    } else if (bh < p.n_heads + p.n_kv_heads) { \
        const uint hk = bh - p.n_heads; \
        device const float* kp = K + ((ulong)m * p.n_kv_heads + hk) * 256; \
        const float x0 = kp[tid]; \
        const float x1 = kp[tid + 128]; \
        const float ssq = simd_sum(fma(x0, x0, x1 * x1)); \
        if (lane == 0) shared[simd_id] = ssq; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (simd_id == 0) { \
            const float v = (lane < 4) ? shared[lane] : 0.0f; \
            const float tot = simd_sum(v); \
            if (lane == 0) shared[0] = rsqrt(tot * (1.0f / 256.0f) + p.eps); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const float inv_rms = shared[0]; \
        const float n0 = (x0 * inv_rms) * k_norm_w[tid]; \
        const float n1 = (x1 * inv_rms) * k_norm_w[tid + 128]; \
        const float theta = float(pos) * inv_freq_scaled[tid]; \
        const float c = precise::cos(theta); \
        const float s = precise::sin(theta); \
        const float r0 = n0 * c - n1 * s; \
        const float r1 = n0 * s + n1 * c; \
        const ulong slot_idx = (ulong)hk * p.kv_stride_slots + pos; \
        if (IS_Q8_KV) { \
            const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256; \
            device char* dst_q = (device char*)K_cache + slot_idx * 256; \
            device half* dst_s = (device half*)(K_cache + q_region) + slot_idx * 8; \
            store_q8_0_row_128t(r0, r1, dst_q, dst_s, tid, lane, simd_id); \
        } else { \
            device half* kdst = (device half*)K_cache + slot_idx * 256; \
            kdst[tid]       = half(r0); \
            kdst[tid + 128] = half(r1); \
        } \
    } else { \
        const uint hv = bh - p.n_heads - p.n_kv_heads; \
        device const float* vp = V + ((ulong)m * p.n_kv_heads + hv) * 256; \
        const float v0 = vp[tid]; \
        const float v1 = vp[tid + 128]; \
        const ulong slot_idx = (ulong)hv * p.kv_stride_slots + pos; \
        if (IS_Q8_KV) { \
            const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256; \
            device char* dst_q = (device char*)V_cache + slot_idx * 256; \
            device half* dst_s = (device half*)(V_cache + q_region) + slot_idx * 8; \
            store_q8_0_row_128t(v0, v1, dst_q, dst_s, tid, lane, simd_id); \
        } else { \
            device half* vdst = (device half*)V_cache + slot_idx * 256; \
            vdst[tid]       = half(v0); \
            vdst[tid + 128] = half(v1); \
        } \
    } \
}

DEFINE_QK_ROPE_KV_HEAD(qk_norm_rope_kv_store_f16_q32, 0, 0)
DEFINE_QK_ROPE_KV_HEAD(qk_norm_rope_kv_store_q8_q32,  1, 0)
DEFINE_QK_ROPE_KV_HEAD(qk_norm_rope_kv_store_f16_q16, 0, 1)
DEFINE_QK_ROPE_KV_HEAD(qk_norm_rope_kv_store_q8_q16,  1, 1)

// Token-centric fused Prefill QK-Norm + NeoX RoPE + Head-Major KV-Store
// 1 simdgroup = 1 token: computes cos/sin ONCE (12x fewer trig ops!), caches q_norm_w/k_norm_w
// in registers, writes pre-scaled head-major FP16 Q and head-major K/V! Zero barriers!
// Grid: (n_tok, 1, 1), TG: (32, 1, 1)
#define DEFINE_QK_ROPE_KV_PREFILL(KNAME, IS_Q8_KV) \
kernel void KNAME( \
    device float* Q [[buffer(0)]], \
    device const float* K [[buffer(1)]], \
    device const float* V [[buffer(2)]], \
    device const float* q_norm_w [[buffer(3)]], \
    device const float* k_norm_w [[buffer(4)]], \
    device uchar* K_cache [[buffer(5)]], \
    device uchar* V_cache [[buffer(6)]], \
    device const float* inv_freq_scaled [[buffer(7)]], \
    device half* Q_f16 [[buffer(8)]], \
    constant QKRopeKVParams& p [[buffer(9)]], \
    uint tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]]) \
{ \
    const uint m = tgpig; \
    if (m >= p.n_tok) return; \
    const uint pos = p.start_pos + m; \
    \
    const float4 inv_f = ((device const float4*)inv_freq_scaled)[lane]; \
    const float4 theta = float(pos) * inv_f; \
    const float4 c = precise::cos(theta); \
    const float4 s = precise::sin(theta); \
    const float sc = p.scale_log2e; \
    \
    /* 1. All 8 Q heads (skipped on non-final last-layer chunk, or last-token-only FP32 on final chunk!) */ \
    if (p.q_mode == 0u) { \
        device const float4* qw_ptr = (device const float4*)q_norm_w; \
        const float4 qw0 = qw_ptr[lane]; \
        const float4 qw1 = qw_ptr[32 + lane]; \
        const ulong q_tok_base = (ulong)m * p.n_heads * 256; \
        for (uint hq = 0; hq < p.n_heads; ++hq) { \
            device const float4* qp = (device const float4*)(Q + q_tok_base + (ulong)hq * 256); \
            const float4 x0 = qp[lane]; \
            const float4 x1 = qp[32 + lane]; \
            const float ssq = simd_sum(dot(x0, x0) + dot(x1, x1)); \
            const float inv_rms = rsqrt(ssq * (1.0f / 256.0f) + p.eps); \
            const float4 n0 = (x0 * inv_rms) * qw0; \
            const float4 n1 = (x1 * inv_rms) * qw1; \
            device half4* qh = (device half4*)(Q_f16 + ((ulong)hq * p.n_tok + m) * 256); \
            qh[lane]      = half4((n0 * c - n1 * s) * sc); \
            qh[32 + lane] = half4((n0 * s + n1 * c) * sc); \
        } \
    } else if (p.q_mode == 1u && m + 1u == p.n_tok) { \
        device const float4* qw_ptr = (device const float4*)q_norm_w; \
        const float4 qw0 = qw_ptr[lane]; \
        const float4 qw1 = qw_ptr[32 + lane]; \
        const ulong q_tok_base = (ulong)m * p.n_heads * 256; \
        for (uint hq = 0; hq < p.n_heads; ++hq) { \
            device float4* qp = (device float4*)(Q + q_tok_base + (ulong)hq * 256); \
            const float4 x0 = qp[lane]; \
            const float4 x1 = qp[32 + lane]; \
            const float ssq = simd_sum(dot(x0, x0) + dot(x1, x1)); \
            const float inv_rms = rsqrt(ssq * (1.0f / 256.0f) + p.eps); \
            const float4 n0 = (x0 * inv_rms) * qw0; \
            const float4 n1 = (x1 * inv_rms) * qw1; \
            qp[lane]      = n0 * c - n1 * s; \
            qp[32 + lane] = n0 * s + n1 * c; \
        } \
    } \
    \
    const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256; \
    const ulong kv_tok_base = (ulong)m * p.n_kv_heads * 256; \
    \
    /* 2. All 4 K heads -> head-major K_cache */ \
    { \
        device const float4* kw_ptr = (device const float4*)k_norm_w; \
        const float4 kw0 = kw_ptr[lane]; \
        const float4 kw1 = kw_ptr[32 + lane]; \
        for (uint hk = 0; hk < p.n_kv_heads; ++hk) { \
            device const float4* kp = (device const float4*)(K + kv_tok_base + (ulong)hk * 256); \
            const float4 x0 = kp[lane]; \
            const float4 x1 = kp[32 + lane]; \
            const float ssq = simd_sum(dot(x0, x0) + dot(x1, x1)); \
            const float inv_rms = rsqrt(ssq * (1.0f / 256.0f) + p.eps); \
            const float4 n0 = (x0 * inv_rms) * kw0; \
            const float4 n1 = (x1 * inv_rms) * kw1; \
            const float4 r0 = n0 * c - n1 * s; \
            const float4 r1 = n0 * s + n1 * c; \
            const ulong slot_idx = (ulong)hk * p.kv_stride_slots + pos; \
            if (IS_Q8_KV) { \
                device char* dst_q = (device char*)K_cache + slot_idx * 256; \
                device half* dst_s = (device half*)(K_cache + q_region) + slot_idx * 8; \
                store_q8_0_row_sg(r0, r1, dst_q, dst_s, lane); \
            } else { \
                device half4* kdst = (device half4*)((device half*)K_cache + slot_idx * 256); \
                kdst[lane]      = half4(r0); \
                kdst[32 + lane] = half4(r1); \
            } \
        } \
    } \
    \
    /* 3. All 4 V heads -> head-major V_cache (skipped when QKV wrote V directly!) */ \
    if (p.skip_v == 0) { \
        for (uint hv = 0; hv < p.n_kv_heads; ++hv) { \
            device const float4* vp = (device const float4*)(V + kv_tok_base + (ulong)hv * 256); \
            const float4 v0 = vp[lane]; \
            const float4 v1 = vp[32 + lane]; \
            const ulong slot_idx = (ulong)hv * p.kv_stride_slots + pos; \
            if (IS_Q8_KV) { \
                device char* dst_q = (device char*)V_cache + slot_idx * 256; \
                device half* dst_s = (device half*)(V_cache + q_region) + slot_idx * 8; \
                store_q8_0_row_sg(v0, v1, dst_q, dst_s, lane); \
            } else { \
                device half4* vdst = (device half4*)((device half*)V_cache + slot_idx * 256); \
                vdst[lane]      = half4(v0); \
                vdst[32 + lane] = half4(v1); \
            } \
        } \
    } \
}

DEFINE_QK_ROPE_KV_PREFILL(qk_norm_rope_kv_prefill_f16, 0)
DEFINE_QK_ROPE_KV_PREFILL(qk_norm_rope_kv_prefill_q8,  1)

// ============================================================================
// 4. High-Occupancy Split-K GQA-2 FlashDecoding Attention (Decode n_tok == 1)
//    - Head-Major contiguous KV layout (2 KiB contiguous across 4 simdgroups!)
//    - Fast hardware exp2 + s > m branch (skips ~98% of rescales!)
//    - Both FP16 and Q8_0 SoA KV cache variants
// ============================================================================

struct SplitKAttnParams {
    uint pos;             // current token position
    uint n_heads;         // 8
    uint n_kv_heads;      // 4 (GQA group = 2)
    uint head_dim;        // 256
    uint sliding_window;  // 1024 for local, 0 for global
    uint num_splits;      // 1..32
    uint kv_stride_slots; // padded slots per KV head
    float scale_log2e;    // attn_scale * log2(e)
};

// Stage 1: Grid (n_kv_heads, num_splits, 1), TG (128, 1, 1) (4 simdgroups/TG!)
#define DEFINE_ATTN_DECODE_SPLITK_S1(KNAME, IS_Q8_KV) \
kernel void KNAME( \
    device const float* Q [[buffer(0)]], \
    device const uchar* K_cache [[buffer(1)]], \
    device const uchar* V_cache [[buffer(2)]], \
    device float* O_direct [[buffer(3)]], \
    device float2* partial_ml [[buffer(4)]], \
    device float* partial_o [[buffer(5)]], \
    constant SplitKAttnParams& p [[buffer(6)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    const uint hk = tgpig.x; \
    const uint split_id = tgpig.y; \
    const uint hq0 = hk * 2; \
    const uint hq1 = hk * 2 + 1; \
    \
    const uint k_start = (p.sliding_window > 0 && p.pos >= p.sliding_window) \
                         ? (p.pos - p.sliding_window + 1) \
                         : 0; \
    const uint kv_len = p.pos - k_start + 1; \
    const uint chunk = (kv_len + p.num_splits - 1) / p.num_splits; \
    const uint s_start = k_start + min(kv_len, split_id * chunk); \
    const uint s_end   = k_start + min(kv_len, (split_id + 1) * chunk); \
    \
    device const float4* q0p = (device const float4*)(Q + hq0 * 256 + lane * 8); \
    device const float4* q1p = (device const float4*)(Q + hq1 * 256 + lane * 8); \
    const float4 q0a = q0p[0] * p.scale_log2e; \
    const float4 q0b = q0p[1] * p.scale_log2e; \
    const float4 q1a = q1p[0] * p.scale_log2e; \
    const float4 q1b = q1p[1] * p.scale_log2e; \
    \
    float m0 = -1e30f, l0 = 0.0f; \
    float4 o0a = float4(0.0f), o0b = float4(0.0f); \
    float m1 = -1e30f, l1 = 0.0f; \
    float4 o1a = float4(0.0f), o1b = float4(0.0f); \
    \
    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots; \
    const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256; \
    \
    if (IS_Q8_KV) { \
        device const uint2* K_q = (device const uint2*)(K_cache + head_slot_base * 256); \
        device const half*  K_s = (device const half*)(K_cache + q_region) + head_slot_base * 8; \
        device const uint2* V_q = (device const uint2*)(V_cache + head_slot_base * 256); \
        device const half*  V_s = (device const half*)(V_cache + q_region) + head_slot_base * 8; \
        const uint sb = lane >> 2; \
        \
        for (uint kp = s_start + simd_id; kp < s_end; kp += 4) { \
            const ulong row_u2 = (ulong)kp * 32 + lane; \
            const uint2 kraw = K_q[row_u2]; \
            const float ks = float(K_s[(ulong)kp * 8 + sb]); \
            const float4 ka = float4(as_type<char4>(kraw.x)); \
            const float4 kb = float4(as_type<char4>(kraw.y)); \
            \
            const float s0 = simd_sum((dot(q0a, ka) + dot(q0b, kb)) * ks); \
            const float s1 = simd_sum((dot(q1a, ka) + dot(q1b, kb)) * ks); \
            \
            const uint2 vraw = V_q[row_u2]; \
            const float vs = float(V_s[(ulong)kp * 8 + sb]); \
            const float4 va = float4(as_type<char4>(vraw.x)); \
            const float4 vb = float4(as_type<char4>(vraw.y)); \
            \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0  = fma(l0, r, 1.0f); \
                o0a = fma(o0a, float4(r), va * vs); \
                o0b = fma(o0b, float4(r), vb * vs); \
                m0  = s0; \
            } else { \
                const float w = exp2(s0 - m0); \
                const float wv = w * vs; \
                l0  += w; \
                o0a = fma(va, float4(wv), o0a); \
                o0b = fma(vb, float4(wv), o0b); \
            } \
            \
            if (s1 > m1) { \
                const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1); \
                l1  = fma(l1, r, 1.0f); \
                o1a = fma(o1a, float4(r), va * vs); \
                o1b = fma(o1b, float4(r), vb * vs); \
                m1  = s1; \
            } else { \
                const float w = exp2(s1 - m1); \
                const float wv = w * vs; \
                l1  += w; \
                o1a = fma(va, float4(wv), o1a); \
                o1b = fma(vb, float4(wv), o1b); \
            } \
        } \
    } else { \
        device const half* K_head = (device const half*)K_cache + head_slot_base * 256; \
        device const half* V_head = (device const half*)V_cache + head_slot_base * 256; \
        \
        for (uint kp = s_start + simd_id; kp < s_end; kp += 4) { \
            const ulong kv_off = (ulong)kp * 256 + lane * 8; \
            device const half4* kp_ptr = (device const half4*)(K_head + kv_off); \
            const float4 ka = float4(kp_ptr[0]); \
            const float4 kb = float4(kp_ptr[1]); \
            \
            const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb)); \
            const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb)); \
            \
            device const half4* vp_ptr = (device const half4*)(V_head + kv_off); \
            const float4 va = float4(vp_ptr[0]); \
            const float4 vb = float4(vp_ptr[1]); \
            \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0  = fma(l0, r, 1.0f); \
                o0a = fma(o0a, float4(r), va); \
                o0b = fma(o0b, float4(r), vb); \
                m0  = s0; \
            } else { \
                const float w = exp2(s0 - m0); \
                l0  += w; \
                o0a = fma(va, float4(w), o0a); \
                o0b = fma(vb, float4(w), o0b); \
            } \
            \
            if (s1 > m1) { \
                const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1); \
                l1  = fma(l1, r, 1.0f); \
                o1a = fma(o1a, float4(r), va); \
                o1b = fma(o1b, float4(r), vb); \
                m1  = s1; \
            } else { \
                const float w = exp2(s1 - m1); \
                l1  += w; \
                o1a = fma(va, float4(w), o1a); \
                o1b = fma(vb, float4(w), o1b); \
            } \
        } \
    } \
    \
    threadgroup float  tg_m[2][4]; \
    threadgroup float  tg_l[2][4]; \
    threadgroup float4 tg_oa[2][4][32]; \
    threadgroup float4 tg_ob[2][4][32]; \
    \
    if (lane == 0) { \
        tg_m[0][simd_id] = m0; \
        tg_l[0][simd_id] = l0; \
        tg_m[1][simd_id] = m1; \
        tg_l[1][simd_id] = l1; \
    } \
    tg_oa[0][simd_id][lane] = o0a; \
    tg_ob[0][simd_id][lane] = o0b; \
    tg_oa[1][simd_id][lane] = o1a; \
    tg_ob[1][simd_id][lane] = o1b; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    if (simd_id < 2) { \
        const uint h = simd_id; \
        const uint hq = hk * 2 + h; \
        \
        float  mt = -1e30f; \
        float  lt = 0.0f; \
        float4 oa = float4(0.0f); \
        float4 ob = float4(0.0f); \
        \
        for (uint sg = 0; sg < 4; ++sg) { \
            const float ls = tg_l[h][sg]; \
            if (ls > 0.0f) { \
                const float ms = tg_m[h][sg]; \
                const float4 sa = tg_oa[h][sg][lane]; \
                const float4 sb = tg_ob[h][sg][lane]; \
                if (lt == 0.0f) { \
                    mt = ms; \
                    lt = ls; \
                    oa = sa; \
                    ob = sb; \
                } else { \
                    const float mb = max(mt, ms); \
                    const float rt = exp2(mt - mb); \
                    const float rs = exp2(ms - mb); \
                    lt = lt * rt + ls * rs; \
                    oa = oa * rt + sa * rs; \
                    ob = ob * rt + sb * rs; \
                    mt = mb; \
                } \
            } \
        } \
        \
        if (p.num_splits == 1) { \
            const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f; \
            device float4* dst = (device float4*)(O_direct + hq * 256 + lane * 8); \
            dst[0] = oa * inv_l; \
            dst[1] = ob * inv_l; \
        } else { \
            const uint idx = hq * p.num_splits + split_id; \
            if (lane == 0) { \
                partial_ml[idx] = float2(mt, lt); \
            } \
            device float4* dst = (device float4*)(partial_o + idx * 256 + lane * 8); \
            dst[0] = oa; \
            dst[1] = ob; \
        } \
    } \
}

DEFINE_ATTN_DECODE_SPLITK_S1(attention_decode_splitk_s1_f16, 0)
DEFINE_ATTN_DECODE_SPLITK_S1(attention_decode_splitk_s1_q8,  1)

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

// ============================================================================
// 4A-2. Upgraded FlashDecoding Kernels on Head-Major FP16 & Q8_0 KV Cache
//       - Single-launch 8-TG decode for small kv_len (zero Stage 2!)
//       - 2x-unrolled overlapped K+V Split-K Stage 1 with compact 4KB TG mem
//       - 16-TG parallel vectorized Stage 2 Combine (up to 64 splits!)
// ============================================================================

#define DEFINE_ATTN_DECODE_SINGLE_8TG(KNAME, IS_Q8_KV) \
kernel void KNAME( \
    device const float* Q [[buffer(0)]], \
    device const uchar* K_cache [[buffer(1)]], \
    device const uchar* V_cache [[buffer(2)]], \
    device float* O [[buffer(3)]], \
    constant SplitKAttnParams& p [[buffer(4)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sgs [[simdgroups_per_threadgroup]]) \
{ \
    const uint hq = tgpig.x; \
    const uint hk = hq >> 1; \
    \
    const uint k_start = (p.sliding_window > 0u && p.pos >= p.sliding_window) \
                         ? (p.pos - p.sliding_window + 1u) \
                         : 0u; \
    const uint kv_len = p.pos - k_start + 1u; \
    \
    const uint sg_chunk = (kv_len + n_sgs - 1u) / n_sgs; \
    const uint my_start = k_start + min(kv_len, simd_id * sg_chunk); \
    const uint my_end   = k_start + min(kv_len, (simd_id + 1u) * sg_chunk); \
    \
    device const float4* qp = (device const float4*)(Q + hq * 256u + lane * 8u); \
    const float4 qa = qp[0] * p.scale_log2e; \
    const float4 qb = qp[1] * p.scale_log2e; \
    \
    float m0 = -1e30f, l0 = 0.0f; \
    float4 oa = float4(0.0f), ob = float4(0.0f); \
    \
    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots; \
    const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256u; \
    \
    if (IS_Q8_KV) { \
        device const uint2* K_q = (device const uint2*)(K_cache + head_slot_base * 256u); \
        device const half*  K_s = (device const half*)(K_cache + q_region) + head_slot_base * 8u; \
        device const uint2* V_q = (device const uint2*)(V_cache + head_slot_base * 256u); \
        device const half*  V_s = (device const half*)(V_cache + q_region) + head_slot_base * 8u; \
        const uint sb = lane >> 2; \
        \
        uint kp = my_start; \
        for (; kp + 1u < my_end; kp += 2u) { \
            const ulong r0 = (ulong)kp * 32u + lane; \
            const ulong r1 = r0 + 32u; \
            const uint2 k0_u = K_q[r0]; \
            const uint2 k1_u = K_q[r1]; \
            const float ks0  = float(K_s[(ulong)kp * 8u + sb]); \
            const float ks1  = float(K_s[(ulong)(kp + 1u) * 8u + sb]); \
            const uint2 v0_u = V_q[r0]; \
            const uint2 v1_u = V_q[r1]; \
            const float vs0  = float(V_s[(ulong)kp * 8u + sb]); \
            const float vs1  = float(V_s[(ulong)(kp + 1u) * 8u + sb]); \
            \
            const float s0 = simd_sum((dot(qa, float4(as_type<char4>(k0_u.x))) \
                                     + dot(qb, float4(as_type<char4>(k0_u.y)))) * ks0); \
            const float s1 = simd_sum((dot(qa, float4(as_type<char4>(k1_u.x))) \
                                     + dot(qb, float4(as_type<char4>(k1_u.y)))) * ks1); \
            \
            const float4 v0a = float4(as_type<char4>(v0_u.x)); \
            const float4 v0b = float4(as_type<char4>(v0_u.y)); \
            const float4 v1a = float4(as_type<char4>(v1_u.x)); \
            const float4 v1b = float4(as_type<char4>(v1_u.y)); \
            \
            const float mb = max(s0, s1); \
            if (mb > m0) { \
                const float r  = (l0 == 0.0f) ? 0.0f : exp2(m0 - mb); \
                const float w0 = exp2(s0 - mb); \
                const float w1 = exp2(s1 - mb); \
                const float w0v = w0 * vs0; \
                const float w1v = w1 * vs1; \
                l0 = fma(l0, r, w0 + w1); \
                oa = fma(oa, float4(r), fma(v0a, float4(w0v), v1a * float4(w1v))); \
                ob = fma(ob, float4(r), fma(v0b, float4(w0v), v1b * float4(w1v))); \
                m0 = mb; \
            } else { \
                const float w0 = exp2(s0 - m0); \
                const float w1 = exp2(s1 - m0); \
                const float w0v = w0 * vs0; \
                const float w1v = w1 * vs1; \
                l0 += (w0 + w1); \
                oa = fma(v1a, float4(w1v), fma(v0a, float4(w0v), oa)); \
                ob = fma(v1b, float4(w1v), fma(v0b, float4(w0v), ob)); \
            } \
        } \
        if (kp < my_end) { \
            const ulong r0 = (ulong)kp * 32u + lane; \
            const uint2 k0_u = K_q[r0]; \
            const float ks0  = float(K_s[(ulong)kp * 8u + sb]); \
            const uint2 v0_u = V_q[r0]; \
            const float vs0  = float(V_s[(ulong)kp * 8u + sb]); \
            const float s0 = simd_sum((dot(qa, float4(as_type<char4>(k0_u.x))) \
                                     + dot(qb, float4(as_type<char4>(k0_u.y)))) * ks0); \
            const float4 v0a = float4(as_type<char4>(v0_u.x)) * vs0; \
            const float4 v0b = float4(as_type<char4>(v0_u.y)) * vs0; \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0 = fma(l0, r, 1.0f); \
                oa = fma(oa, float4(r), v0a); \
                ob = fma(ob, float4(r), v0b); \
                m0 = s0; \
            } else { \
                const float w0 = exp2(s0 - m0); \
                l0 += w0; \
                oa = fma(v0a, float4(w0), oa); \
                ob = fma(v0b, float4(w0), ob); \
            } \
        } \
    } else { \
        device const half* K_head = (device const half*)K_cache + head_slot_base * 256u; \
        device const half* V_head = (device const half*)V_cache + head_slot_base * 256u; \
        \
        uint kp = my_start; \
        for (; kp + 1u < my_end; kp += 2u) { \
            const ulong off0 = (ulong)kp * 256u + lane * 8u; \
            const ulong off1 = off0 + 256u; \
            const uint4 k0_u = *(device const uint4*)(K_head + off0); \
            const uint4 k1_u = *(device const uint4*)(K_head + off1); \
            const uint4 v0_u = *(device const uint4*)(V_head + off0); \
            const uint4 v1_u = *(device const uint4*)(V_head + off1); \
            \
            const float s0 = simd_sum(dot(qa, float4(as_type<half4>(k0_u.xy))) \
                                    + dot(qb, float4(as_type<half4>(k0_u.zw)))); \
            const float s1 = simd_sum(dot(qa, float4(as_type<half4>(k1_u.xy))) \
                                    + dot(qb, float4(as_type<half4>(k1_u.zw)))); \
            \
            const float4 v0a = float4(as_type<half4>(v0_u.xy)); \
            const float4 v0b = float4(as_type<half4>(v0_u.zw)); \
            const float4 v1a = float4(as_type<half4>(v1_u.xy)); \
            const float4 v1b = float4(as_type<half4>(v1_u.zw)); \
            \
            const float mb = max(s0, s1); \
            if (mb > m0) { \
                const float r  = (l0 == 0.0f) ? 0.0f : exp2(m0 - mb); \
                const float w0 = exp2(s0 - mb); \
                const float w1 = exp2(s1 - mb); \
                l0 = fma(l0, r, w0 + w1); \
                oa = fma(oa, float4(r), fma(v0a, float4(w0), v1a * float4(w1))); \
                ob = fma(ob, float4(r), fma(v0b, float4(w0), v1b * float4(w1))); \
                m0 = mb; \
            } else { \
                const float w0 = exp2(s0 - m0); \
                const float w1 = exp2(s1 - m0); \
                l0 += (w0 + w1); \
                oa = fma(v1a, float4(w1), fma(v0a, float4(w0), oa)); \
                ob = fma(v1b, float4(w1), fma(v0b, float4(w0), ob)); \
            } \
        } \
        if (kp < my_end) { \
            const ulong off0 = (ulong)kp * 256u + lane * 8u; \
            const uint4 k0_u = *(device const uint4*)(K_head + off0); \
            const uint4 v0_u = *(device const uint4*)(V_head + off0); \
            const float s0 = simd_sum(dot(qa, float4(as_type<half4>(k0_u.xy))) \
                                    + dot(qb, float4(as_type<half4>(k0_u.zw)))); \
            const float4 v0a = float4(as_type<half4>(v0_u.xy)); \
            const float4 v0b = float4(as_type<half4>(v0_u.zw)); \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0 = fma(l0, r, 1.0f); \
                oa = fma(oa, float4(r), v0a); \
                ob = fma(ob, float4(r), v0b); \
                m0 = s0; \
            } else { \
                const float w0 = exp2(s0 - m0); \
                l0 += w0; \
                oa = fma(v0a, float4(w0), oa); \
                ob = fma(v0b, float4(w0), ob); \
            } \
        } \
    } \
    \
    if (n_sgs == 1u) { \
        const float inv_l = (l0 > 0.0f) ? (1.0f / l0) : 0.0f; \
        device float4* dst = (device float4*)(O + hq * 256u + lane * 8u); \
        dst[0] = oa * inv_l; \
        dst[1] = ob * inv_l; \
        return; \
    } \
    \
    threadgroup float  tg_m[8]; \
    threadgroup float  tg_l[8]; \
    threadgroup float4 tg_oa[8][32]; \
    threadgroup float4 tg_ob[8][32]; \
    \
    if (lane == 0u) { \
        tg_m[simd_id] = m0; \
        tg_l[simd_id] = l0; \
    } \
    tg_oa[simd_id][lane] = oa; \
    tg_ob[simd_id][lane] = ob; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    if (simd_id == 0u) { \
        float m_max = -1e30f; \
        for (uint sg = 0u; sg < n_sgs; ++sg) { \
            if (tg_l[sg] > 0.0f) m_max = max(m_max, tg_m[sg]); \
        } \
        float l_tot = 0.0f; \
        float4 ota = float4(0.0f), otb = float4(0.0f); \
        for (uint sg = 0u; sg < n_sgs; ++sg) { \
            const float ls = tg_l[sg]; \
            if (ls > 0.0f) { \
                const float w = exp2(tg_m[sg] - m_max); \
                l_tot = fma(ls, w, l_tot); \
                ota = fma(tg_oa[sg][lane], float4(w), ota); \
                otb = fma(tg_ob[sg][lane], float4(w), otb); \
            } \
        } \
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f; \
        device float4* dst = (device float4*)(O + hq * 256u + lane * 8u); \
        dst[0] = ota * inv_l; \
        dst[1] = otb * inv_l; \
    } \
}

DEFINE_ATTN_DECODE_SINGLE_8TG(attention_decode_single_8tg_f16, 0)
DEFINE_ATTN_DECODE_SINGLE_8TG(attention_decode_single_8tg_q8,  1)

// Split-K Stage 1 (Multi-SG/TG: nsg in {2, 4}, GQA-2, 2x-unrolled overlapped Head-Major K+V, 4KB TG mem!)
#define DEFINE_ATTN_DECODE_SPLITK_S1_NSG(KNAME, IS_Q8_KV) \
kernel void KNAME( \
    device const float* Q [[buffer(0)]], \
    device const uchar* K_cache [[buffer(1)]], \
    device const uchar* V_cache [[buffer(2)]], \
    device float* O_direct [[buffer(3)]], \
    device float2* partial_ml [[buffer(4)]], \
    device float* partial_o [[buffer(5)]], \
    constant SplitKAttnParams& p [[buffer(6)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint n_sgs [[simdgroups_per_threadgroup]]) \
{ \
    const uint hk = tgpig.x; \
    const uint split_id = tgpig.y; \
    const uint hq0 = hk * 2u; \
    const uint hq1 = hk * 2u + 1u; \
    \
    const uint k_start = (p.sliding_window > 0u && p.pos >= p.sliding_window) \
                         ? (p.pos - p.sliding_window + 1u) \
                         : 0u; \
    const uint kv_len = p.pos - k_start + 1u; \
    const uint chunk = (kv_len + p.num_splits - 1u) / p.num_splits; \
    const uint s_start = k_start + min(kv_len, split_id * chunk); \
    const uint s_end   = k_start + min(kv_len, (split_id + 1u) * chunk); \
    \
    if (s_start >= s_end) { \
        if (p.num_splits > 1u && simd_id == 0u && lane == 0u) { \
            partial_ml[hq0 * p.num_splits + split_id] = float2(-1e30f, 0.0f); \
            partial_ml[hq1 * p.num_splits + split_id] = float2(-1e30f, 0.0f); \
        } \
        return; \
    } \
    \
    const uint s_len = s_end - s_start; \
    const uint sg_chunk = (s_len + n_sgs - 1u) / n_sgs; \
    const uint my_start = s_start + min(s_len, simd_id * sg_chunk); \
    const uint my_end   = s_start + min(s_len, (simd_id + 1u) * sg_chunk); \
    \
    device const float4* q0p = (device const float4*)(Q + hq0 * 256u + lane * 8u); \
    device const float4* q1p = (device const float4*)(Q + hq1 * 256u + lane * 8u); \
    const float4 q0a = q0p[0] * p.scale_log2e; \
    const float4 q0b = q0p[1] * p.scale_log2e; \
    const float4 q1a = q1p[0] * p.scale_log2e; \
    const float4 q1b = q1p[1] * p.scale_log2e; \
    \
    float m0 = -1e30f, l0 = 0.0f; \
    float4 o0a = float4(0.0f), o0b = float4(0.0f); \
    float m1 = -1e30f, l1 = 0.0f; \
    float4 o1a = float4(0.0f), o1b = float4(0.0f); \
    \
    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots; \
    const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256u; \
    \
    if (IS_Q8_KV) { \
        device const uint2* K_q = (device const uint2*)(K_cache + head_slot_base * 256u); \
        device const half*  K_s = (device const half*)(K_cache + q_region) + head_slot_base * 8u; \
        device const uint2* V_q = (device const uint2*)(V_cache + head_slot_base * 256u); \
        device const half*  V_s = (device const half*)(V_cache + q_region) + head_slot_base * 8u; \
        const uint sb = lane >> 2; \
        \
        uint kp = my_start; \
        for (; kp + 1u < my_end; kp += 2u) { \
            const ulong r0 = (ulong)kp * 32u + lane; \
            const ulong r1 = r0 + 32u; \
            const uint2 k0_u = K_q[r0]; \
            const uint2 k1_u = K_q[r1]; \
            const float ks0  = float(K_s[(ulong)kp * 8u + sb]); \
            const float ks1  = float(K_s[(ulong)(kp + 1u) * 8u + sb]); \
            const uint2 v0_u = V_q[r0]; \
            const uint2 v1_u = V_q[r1]; \
            const float vs0  = float(V_s[(ulong)kp * 8u + sb]); \
            const float vs1  = float(V_s[(ulong)(kp + 1u) * 8u + sb]); \
            \
            const float4 k0a = float4(as_type<char4>(k0_u.x)); \
            const float4 k0b = float4(as_type<char4>(k0_u.y)); \
            const float4 k1a = float4(as_type<char4>(k1_u.x)); \
            const float4 k1b = float4(as_type<char4>(k1_u.y)); \
            \
            const float s0_0 = simd_sum((dot(q0a, k0a) + dot(q0b, k0b)) * ks0); \
            const float s0_1 = simd_sum((dot(q0a, k1a) + dot(q0b, k1b)) * ks1); \
            const float s1_0 = simd_sum((dot(q1a, k0a) + dot(q1b, k0b)) * ks0); \
            const float s1_1 = simd_sum((dot(q1a, k1a) + dot(q1b, k1b)) * ks1); \
            \
            const float4 v0a = float4(as_type<char4>(v0_u.x)); \
            const float4 v0b = float4(as_type<char4>(v0_u.y)); \
            const float4 v1a = float4(as_type<char4>(v1_u.x)); \
            const float4 v1b = float4(as_type<char4>(v1_u.y)); \
            \
            { \
                const float mb = max(s0_0, s0_1); \
                if (mb > m0) { \
                    const float r  = (l0 == 0.0f) ? 0.0f : exp2(m0 - mb); \
                    const float w0 = exp2(s0_0 - mb); \
                    const float w1 = exp2(s0_1 - mb); \
                    const float w0v = w0 * vs0; \
                    const float w1v = w1 * vs1; \
                    l0  = fma(l0, r, w0 + w1); \
                    o0a = fma(o0a, float4(r), fma(v0a, float4(w0v), v1a * float4(w1v))); \
                    o0b = fma(o0b, float4(r), fma(v0b, float4(w0v), v1b * float4(w1v))); \
                    m0  = mb; \
                } else { \
                    const float w0 = exp2(s0_0 - m0); \
                    const float w1 = exp2(s0_1 - m0); \
                    const float w0v = w0 * vs0; \
                    const float w1v = w1 * vs1; \
                    l0  += (w0 + w1); \
                    o0a = fma(v1a, float4(w1v), fma(v0a, float4(w0v), o0a)); \
                    o0b = fma(v1b, float4(w1v), fma(v0b, float4(w0v), o0b)); \
                } \
            } \
            { \
                const float mb = max(s1_0, s1_1); \
                if (mb > m1) { \
                    const float r  = (l1 == 0.0f) ? 0.0f : exp2(m1 - mb); \
                    const float w0 = exp2(s1_0 - mb); \
                    const float w1 = exp2(s1_1 - mb); \
                    const float w0v = w0 * vs0; \
                    const float w1v = w1 * vs1; \
                    l1  = fma(l1, r, w0 + w1); \
                    o1a = fma(o1a, float4(r), fma(v0a, float4(w0v), v1a * float4(w1v))); \
                    o1b = fma(o1b, float4(r), fma(v0b, float4(w0v), v1b * float4(w1v))); \
                    m1  = mb; \
                } else { \
                    const float w0 = exp2(s1_0 - m1); \
                    const float w1 = exp2(s1_1 - m1); \
                    const float w0v = w0 * vs0; \
                    const float w1v = w1 * vs1; \
                    l1  += (w0 + w1); \
                    o1a = fma(v1a, float4(w1v), fma(v0a, float4(w0v), o1a)); \
                    o1b = fma(v1b, float4(w1v), fma(v0b, float4(w0v), o1b)); \
                } \
            } \
        } \
        if (kp < my_end) { \
            const ulong r0 = (ulong)kp * 32u + lane; \
            const uint2 k0_u = K_q[r0]; \
            const float ks0  = float(K_s[(ulong)kp * 8u + sb]); \
            const uint2 v0_u = V_q[r0]; \
            const float vs0  = float(V_s[(ulong)kp * 8u + sb]); \
            const float4 k0a = float4(as_type<char4>(k0_u.x)); \
            const float4 k0b = float4(as_type<char4>(k0_u.y)); \
            const float s0 = simd_sum((dot(q0a, k0a) + dot(q0b, k0b)) * ks0); \
            const float s1 = simd_sum((dot(q1a, k0a) + dot(q1b, k0b)) * ks0); \
            const float4 v0a = float4(as_type<char4>(v0_u.x)) * vs0; \
            const float4 v0b = float4(as_type<char4>(v0_u.y)) * vs0; \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0  = fma(l0, r, 1.0f); \
                o0a = fma(o0a, float4(r), v0a); \
                o0b = fma(o0b, float4(r), v0b); \
                m0  = s0; \
            } else { \
                const float w = exp2(s0 - m0); \
                l0  += w; \
                o0a = fma(v0a, float4(w), o0a); \
                o0b = fma(v0b, float4(w), o0b); \
            } \
            if (s1 > m1) { \
                const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1); \
                l1  = fma(l1, r, 1.0f); \
                o1a = fma(o1a, float4(r), v0a); \
                o1b = fma(o1b, float4(r), v0b); \
                m1  = s1; \
            } else { \
                const float w = exp2(s1 - m1); \
                l1  += w; \
                o1a = fma(v0a, float4(w), o1a); \
                o1b = fma(v0b, float4(w), o1b); \
            } \
        } \
    } else { \
        device const half* K_head = (device const half*)K_cache + head_slot_base * 256u; \
        device const half* V_head = (device const half*)V_cache + head_slot_base * 256u; \
        \
        uint kp = my_start; \
        for (; kp + 1u < my_end; kp += 2u) { \
            const ulong off0 = (ulong)kp * 256u + lane * 8u; \
            const ulong off1 = off0 + 256u; \
            const uint4 k0_u = *(device const uint4*)(K_head + off0); \
            const uint4 k1_u = *(device const uint4*)(K_head + off1); \
            const uint4 v0_u = *(device const uint4*)(V_head + off0); \
            const uint4 v1_u = *(device const uint4*)(V_head + off1); \
            \
            const float4 k0a = float4(as_type<half4>(k0_u.xy)); \
            const float4 k0b = float4(as_type<half4>(k0_u.zw)); \
            const float4 k1a = float4(as_type<half4>(k1_u.xy)); \
            const float4 k1b = float4(as_type<half4>(k1_u.zw)); \
            \
            const float s0_0 = simd_sum(dot(q0a, k0a) + dot(q0b, k0b)); \
            const float s0_1 = simd_sum(dot(q0a, k1a) + dot(q0b, k1b)); \
            const float s1_0 = simd_sum(dot(q1a, k0a) + dot(q1b, k0b)); \
            const float s1_1 = simd_sum(dot(q1a, k1a) + dot(q1b, k1b)); \
            \
            const float4 v0a = float4(as_type<half4>(v0_u.xy)); \
            const float4 v0b = float4(as_type<half4>(v0_u.zw)); \
            const float4 v1a = float4(as_type<half4>(v1_u.xy)); \
            const float4 v1b = float4(as_type<half4>(v1_u.zw)); \
            \
            { \
                const float mb = max(s0_0, s0_1); \
                if (mb > m0) { \
                    const float r  = (l0 == 0.0f) ? 0.0f : exp2(m0 - mb); \
                    const float w0 = exp2(s0_0 - mb); \
                    const float w1 = exp2(s0_1 - mb); \
                    l0  = fma(l0, r, w0 + w1); \
                    o0a = fma(o0a, float4(r), fma(v0a, float4(w0), v1a * float4(w1))); \
                    o0b = fma(o0b, float4(r), fma(v0b, float4(w0), v1b * float4(w1))); \
                    m0  = mb; \
                } else { \
                    const float w0 = exp2(s0_0 - m0); \
                    const float w1 = exp2(s0_1 - m0); \
                    l0  += (w0 + w1); \
                    o0a = fma(v1a, float4(w1), fma(v0a, float4(w0), o0a)); \
                    o0b = fma(v1b, float4(w1), fma(v0b, float4(w0), o0b)); \
                } \
            } \
            { \
                const float mb = max(s1_0, s1_1); \
                if (mb > m1) { \
                    const float r  = (l1 == 0.0f) ? 0.0f : exp2(m1 - mb); \
                    const float w0 = exp2(s1_0 - mb); \
                    const float w1 = exp2(s1_1 - mb); \
                    l1  = fma(l1, r, w0 + w1); \
                    o1a = fma(o1a, float4(r), fma(v0a, float4(w0), v1a * float4(w1))); \
                    o1b = fma(o1b, float4(r), fma(v0b, float4(w0), v1b * float4(w1))); \
                    m1  = mb; \
                } else { \
                    const float w0 = exp2(s1_0 - m1); \
                    const float w1 = exp2(s1_1 - m1); \
                    l1  += (w0 + w1); \
                    o1a = fma(v1a, float4(w1), fma(v0a, float4(w0), o1a)); \
                    o1b = fma(v1b, float4(w1), fma(v0b, float4(w0), o1b)); \
                } \
            } \
        } \
        if (kp < my_end) { \
            const ulong off0 = (ulong)kp * 256u + lane * 8u; \
            const uint4 k0_u = *(device const uint4*)(K_head + off0); \
            const uint4 v0_u = *(device const uint4*)(V_head + off0); \
            const float4 k0a = float4(as_type<half4>(k0_u.xy)); \
            const float4 k0b = float4(as_type<half4>(k0_u.zw)); \
            const float s0 = simd_sum(dot(q0a, k0a) + dot(q0b, k0b)); \
            const float s1 = simd_sum(dot(q1a, k0a) + dot(q1b, k0b)); \
            const float4 v0a = float4(as_type<half4>(v0_u.xy)); \
            const float4 v0b = float4(as_type<half4>(v0_u.zw)); \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0  = fma(l0, r, 1.0f); \
                o0a = fma(o0a, float4(r), v0a); \
                o0b = fma(o0b, float4(r), v0b); \
                m0  = s0; \
            } else { \
                const float w = exp2(s0 - m0); \
                l0  += w; \
                o0a = fma(v0a, float4(w), o0a); \
                o0b = fma(v0b, float4(w), o0b); \
            } \
            if (s1 > m1) { \
                const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1); \
                l1  = fma(l1, r, 1.0f); \
                o1a = fma(o1a, float4(r), v0a); \
                o1b = fma(o1b, float4(r), v0b); \
                m1  = s1; \
            } else { \
                const float w = exp2(s1 - m1); \
                l1  += w; \
                o1a = fma(v0a, float4(w), o1a); \
                o1b = fma(v0b, float4(w), o1b); \
            } \
        } \
    } \
    \
    threadgroup float  tg_m[2][4]; \
    threadgroup float  tg_l[2][4]; \
    threadgroup float4 tg_oa[4][32]; \
    threadgroup float4 tg_ob[4][32]; \
    \
    if (lane == 0u) { \
        tg_m[0][simd_id] = m0; \
        tg_l[0][simd_id] = l0; \
        tg_m[1][simd_id] = m1; \
        tg_l[1][simd_id] = l1; \
    } \
    tg_oa[simd_id][lane] = o0a; \
    tg_ob[simd_id][lane] = o0b; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    if (simd_id == 0u) { \
        float m_max = -1e30f; \
        for (uint sg = 0u; sg < n_sgs; ++sg) { \
            if (tg_l[0][sg] > 0.0f) m_max = max(m_max, tg_m[0][sg]); \
        } \
        float lt = 0.0f; \
        float4 oa = float4(0.0f), ob = float4(0.0f); \
        for (uint sg = 0u; sg < n_sgs; ++sg) { \
            const float ls = tg_l[0][sg]; \
            if (ls > 0.0f) { \
                const float w = exp2(tg_m[0][sg] - m_max); \
                lt = fma(ls, w, lt); \
                oa = fma(tg_oa[sg][lane], float4(w), oa); \
                ob = fma(tg_ob[sg][lane], float4(w), ob); \
            } \
        } \
        if (p.num_splits == 1u) { \
            const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f; \
            device float4* dst = (device float4*)(O_direct + hq0 * 256u + lane * 8u); \
            dst[0] = oa * inv_l; \
            dst[1] = ob * inv_l; \
        } else { \
            const uint idx = hq0 * p.num_splits + split_id; \
            if (lane == 0u) partial_ml[idx] = float2(m_max, lt); \
            device float4* dst = (device float4*)(partial_o + idx * 256u + lane * 8u); \
            dst[0] = oa; \
            dst[1] = ob; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    tg_oa[simd_id][lane] = o1a; \
    tg_ob[simd_id][lane] = o1b; \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    if (simd_id == 0u) { \
        float m_max = -1e30f; \
        for (uint sg = 0u; sg < n_sgs; ++sg) { \
            if (tg_l[1][sg] > 0.0f) m_max = max(m_max, tg_m[1][sg]); \
        } \
        float lt = 0.0f; \
        float4 oa = float4(0.0f), ob = float4(0.0f); \
        for (uint sg = 0u; sg < n_sgs; ++sg) { \
            const float ls = tg_l[1][sg]; \
            if (ls > 0.0f) { \
                const float w = exp2(tg_m[1][sg] - m_max); \
                lt = fma(ls, w, lt); \
                oa = fma(tg_oa[sg][lane], float4(w), oa); \
                ob = fma(tg_ob[sg][lane], float4(w), ob); \
            } \
        } \
        if (p.num_splits == 1u) { \
            const float inv_l = (lt > 0.0f) ? (1.0f / lt) : 0.0f; \
            device float4* dst = (device float4*)(O_direct + hq1 * 256u + lane * 8u); \
            dst[0] = oa * inv_l; \
            dst[1] = ob * inv_l; \
        } else { \
            const uint idx = hq1 * p.num_splits + split_id; \
            if (lane == 0u) partial_ml[idx] = float2(m_max, lt); \
            device float4* dst = (device float4*)(partial_o + idx * 256u + lane * 8u); \
            dst[0] = oa; \
            dst[1] = ob; \
        } \
    } \
}

DEFINE_ATTN_DECODE_SPLITK_S1_NSG(attention_decode_splitk_s1_nsg_f16, 0)
DEFINE_ATTN_DECODE_SPLITK_S1_NSG(attention_decode_splitk_s1_nsg_q8,  1)

// Parallel Vectorized Stage 2 Combine (supports up to 64 splits!)
// Grid: (n_heads, 2, 1) -> 16 TGs (128 dims/TG, float4/lane!), TG: (128, 1, 1) (4 SGs)
kernel void attention_decode_splitk_s2_fast(
    device const float2* partial_ml [[buffer(0)]],
    device const float* partial_o [[buffer(1)]],
    device float* O [[buffer(2)]],
    constant SplitKAttnParams& p [[buffer(3)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint hq = tgpig.x;
    const uint d_base = tgpig.y * 128u;
    const uint base_idx = hq * p.num_splits;

    threadgroup float  tg_w[64];
    threadgroup float4 tg_o[4][32]; // 2048 B

    if (simd_id == 0u) {
        float m0 = -1e30f, l0 = 0.0f;
        float m1 = -1e30f, l1 = 0.0f;
        if (lane < p.num_splits) {
            const float2 ml = partial_ml[base_idx + lane];
            if (ml.y > 0.0f) { m0 = ml.x; l0 = ml.y; }
        }
        if (lane + 32u < p.num_splits) {
            const float2 ml = partial_ml[base_idx + lane + 32u];
            if (ml.y > 0.0f) { m1 = ml.x; l1 = ml.y; }
        }
        const float m_max = simd_max(max(m0, m1));
        const float w0 = (l0 > 0.0f) ? exp2(m0 - m_max) : 0.0f;
        const float w1 = (l1 > 0.0f) ? exp2(m1 - m_max) : 0.0f;
        const float l_tot = simd_sum(fma(l0, w0, l1 * w1));
        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
        if (lane < p.num_splits)       tg_w[lane]       = w0 * inv_l;
        if (lane + 32u < p.num_splits) tg_w[lane + 32u] = w1 * inv_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc = float4(0.0f);
    const uint d_off = d_base + lane * 4u;
    for (uint s = simd_id; s < p.num_splits; s += 4u) {
        const float w = tg_w[s];
        if (w > 0.0f) {
            const float4 v = *(device const float4*)(partial_o + (base_idx + s) * 256u + d_off);
            acc = fma(v, float4(w), acc);
        }
    }
    tg_o[simd_id][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u) {
        const float4 tot = (tg_o[0][lane] + tg_o[1][lane]) + (tg_o[2][lane] + tg_o[3][lane]);
        *(device float4*)(O + hq * 256u + d_off) = tot;
    }
}

// Prefill GQA-2 Attention (2 <= n_tok < 8): Zero barriers, 4 tokens/TG, head-major KV
struct PrefillAttnParams {
    uint start_pos;
    uint n_tok;
    uint n_heads;         // 8
    uint n_kv_heads;      // 4
    uint head_dim;        // 256
    uint sliding_window;  // 1024 for local, 0 for global
    uint kv_stride_slots; // padded slots per KV head
    float scale_log2e;    // attn_scale * log2(e)
};

// Grid: (n_kv_heads, (n_tok + 3) / 4, 1), TG: (128, 1, 1)
#define DEFINE_ATTN_PREFILL_GQA2(KNAME, IS_Q8_KV) \
kernel void KNAME( \
    device const float* Q [[buffer(0)]], \
    device const uchar* K_cache [[buffer(1)]], \
    device const uchar* V_cache [[buffer(2)]], \
    device float* O [[buffer(3)]], \
    constant PrefillAttnParams& p [[buffer(4)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    const uint m = tgpig.y * 4 + simd_id; \
    if (m >= p.n_tok) return; \
    \
    const uint hk = tgpig.x; \
    const uint hq0 = hk * 2; \
    const uint hq1 = hk * 2 + 1; \
    const uint q_pos = p.start_pos + m; \
    \
    const uint k_start = (p.sliding_window > 0 && q_pos >= p.sliding_window) \
                         ? (q_pos - p.sliding_window + 1) \
                         : 0; \
    const uint k_end = q_pos; \
    \
    device const float4* q0p = (device const float4*)(Q + (m * p.n_heads + hq0) * 256 + lane * 8); \
    device const float4* q1p = (device const float4*)(Q + (m * p.n_heads + hq1) * 256 + lane * 8); \
    const float4 q0a = q0p[0] * p.scale_log2e; \
    const float4 q0b = q0p[1] * p.scale_log2e; \
    const float4 q1a = q1p[0] * p.scale_log2e; \
    const float4 q1b = q1p[1] * p.scale_log2e; \
    \
    float m0 = -1e30f, l0 = 0.0f; \
    float4 o0a = float4(0.0f), o0b = float4(0.0f); \
    float m1 = -1e30f, l1 = 0.0f; \
    float4 o1a = float4(0.0f), o1b = float4(0.0f); \
    \
    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots; \
    const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256; \
    \
    if (IS_Q8_KV) { \
        device const uint2* K_q = (device const uint2*)(K_cache + head_slot_base * 256); \
        device const half*  K_s = (device const half*)(K_cache + q_region) + head_slot_base * 8; \
        device const uint2* V_q = (device const uint2*)(V_cache + head_slot_base * 256); \
        device const half*  V_s = (device const half*)(V_cache + q_region) + head_slot_base * 8; \
        const uint sb = lane >> 2; \
        \
        for (uint kp = k_start; kp <= k_end; ++kp) { \
            const ulong row_u2 = (ulong)kp * 32 + lane; \
            const uint2 kraw = K_q[row_u2]; \
            const float ks = float(K_s[(ulong)kp * 8 + sb]); \
            const float4 ka = float4(as_type<char4>(kraw.x)); \
            const float4 kb = float4(as_type<char4>(kraw.y)); \
            \
            const float s0 = simd_sum((dot(q0a, ka) + dot(q0b, kb)) * ks); \
            const float s1 = simd_sum((dot(q1a, ka) + dot(q1b, kb)) * ks); \
            \
            const uint2 vraw = V_q[row_u2]; \
            const float vs = float(V_s[(ulong)kp * 8 + sb]); \
            const float4 va = float4(as_type<char4>(vraw.x)); \
            const float4 vb = float4(as_type<char4>(vraw.y)); \
            \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0  = fma(l0, r, 1.0f); \
                o0a = fma(o0a, float4(r), va * vs); \
                o0b = fma(o0b, float4(r), vb * vs); \
                m0  = s0; \
            } else { \
                const float w = exp2(s0 - m0); \
                const float wv = w * vs; \
                l0  += w; \
                o0a = fma(va, float4(wv), o0a); \
                o0b = fma(vb, float4(wv), o0b); \
            } \
            \
            if (s1 > m1) { \
                const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1); \
                l1  = fma(l1, r, 1.0f); \
                o1a = fma(o1a, float4(r), va * vs); \
                o1b = fma(o1b, float4(r), vb * vs); \
                m1  = s1; \
            } else { \
                const float w = exp2(s1 - m1); \
                const float wv = w * vs; \
                l1  += w; \
                o1a = fma(va, float4(wv), o1a); \
                o1b = fma(vb, float4(wv), o1b); \
            } \
        } \
    } else { \
        device const half* K_head = (device const half*)K_cache + head_slot_base * 256; \
        device const half* V_head = (device const half*)V_cache + head_slot_base * 256; \
        \
        for (uint kp = k_start; kp <= k_end; ++kp) { \
            const ulong kv_off = (ulong)kp * 256 + lane * 8; \
            device const half4* kp_ptr = (device const half4*)(K_head + kv_off); \
            const float4 ka = float4(kp_ptr[0]); \
            const float4 kb = float4(kp_ptr[1]); \
            \
            const float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb)); \
            const float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb)); \
            \
            device const half4* vp_ptr = (device const half4*)(V_head + kv_off); \
            const float4 va = float4(vp_ptr[0]); \
            const float4 vb = float4(vp_ptr[1]); \
            \
            if (s0 > m0) { \
                const float r = (l0 == 0.0f) ? 0.0f : exp2(m0 - s0); \
                l0  = fma(l0, r, 1.0f); \
                o0a = fma(o0a, float4(r), va); \
                o0b = fma(o0b, float4(r), vb); \
                m0  = s0; \
            } else { \
                const float w = exp2(s0 - m0); \
                l0  += w; \
                o0a = fma(va, float4(w), o0a); \
                o0b = fma(vb, float4(w), o0b); \
            } \
            \
            if (s1 > m1) { \
                const float r = (l1 == 0.0f) ? 0.0f : exp2(m1 - s1); \
                l1  = fma(l1, r, 1.0f); \
                o1a = fma(o1a, float4(r), va); \
                o1b = fma(o1b, float4(r), vb); \
                m1  = s1; \
            } else { \
                const float w = exp2(s1 - m1); \
                l1  += w; \
                o1a = fma(va, float4(w), o1a); \
                o1b = fma(vb, float4(w), o1b); \
            } \
        } \
    } \
    \
    const float inv_l0 = 1.0f / l0; \
    const float inv_l1 = 1.0f / l1; \
    device float4* d0 = (device float4*)(O + (m * p.n_heads + hq0) * 256 + lane * 8); \
    device float4* d1 = (device float4*)(O + (m * p.n_heads + hq1) * 256 + lane * 8); \
    d0[0] = o0a * inv_l0; \
    d0[1] = o0b * inv_l0; \
    d1[0] = o1a * inv_l1; \
    d1[1] = o1b * inv_l1; \
}

DEFINE_ATTN_PREFILL_GQA2(attention_prefill_gqa2_f16, 0)
DEFINE_ATTN_PREFILL_GQA2(attention_prefill_gqa2_q8,  1)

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

    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots;
    device const half* K_head = K_cache + head_slot_base * 256;
    device const half* V_head = V_cache + head_slot_base * 256;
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
                    K_head + (ulong)(kb + kv_r) * 256 + d_blk + kv_c);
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
                    V_head + (ulong)(kb + kv_r) * 256 + d_blk + kv_c);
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
// 4C. Coalesced Head-Major FlashAttention-2 Prefill (Register-Pinned Q, D=64 split)
//     Grid: (n_kv_heads, (n_tok + 7) / 8, 1), TG: (128, 1, 1) (4 simdgroups)
//     - Reads pre-scaled head-major FP16 Q_f16 (2x less Q BW, zero cast!)
//     - Reads Head-Major K/V with 100%-coalesced 32-lane row bursts (512B FP16 / 256B Q8!)
//     - Branchless interior-block fast path for both KV loads & online softmax
//     - Direct FP16 O output option eliminates cast_f32_to_f16 launch & 24 MiB traffic!
// ----------------------------------------------------------------------------
#define DEFINE_FA2_D64(KNAME, IS_Q8_KV, OUT_F16) \
kernel void KNAME( \
    device const half* Q_f16 [[buffer(0)]], \
    device const uchar* K_cache [[buffer(1)]], \
    device const uchar* V_cache [[buffer(2)]], \
    device uchar* O_raw [[buffer(3)]], \
    constant PrefillAttnParams& p [[buffer(4)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    constexpr uint KV_STRIDE    = 72; \
    constexpr uint KV_STRIDE_U4 = 9;    /* 72 / 8 */ \
    constexpr uint KV_STRIDE_H4 = 18;   /* 72 / 4 */ \
    constexpr uint SLAB_ELEMS   = 32 * KV_STRIDE; /* 2304 halfs = 4608 B */ \
    constexpr uint SLAB_U4      = SLAB_ELEMS >> 3; \
    constexpr uint SLAB_H4      = SLAB_ELEMS >> 2; \
    constexpr uint P_STRIDE     = 40; \
    \
    const uint hk   = tgpig.x; \
    const uint n_m_tiles = (p.n_tok + 7u) >> 3; \
    const uint m_tile = (n_m_tiles - 1u) - tgpig.y; \
    const uint m_tg = m_tile * 8u; \
    if (m_tg >= p.n_tok) return; \
    \
    threadgroup uint4 shared_raw[(4 * SLAB_ELEMS) / 8]; /* 18432 B */ \
    threadgroup half  P_smem[16 * P_STRIDE];           /*  1280 B */ \
    threadgroup float D_smem[2 * 64];                  /*   512 B */ \
    threadgroup uint  tg_rsc[4];                       /*    16 B */ \
    \
    threadgroup half*  KV_smem    = (threadgroup half*)shared_raw; \
    threadgroup uint4* kv_smem_u4 = (threadgroup uint4*)shared_raw; \
    threadgroup half4* kv_smem_h4 = (threadgroup half4*)shared_raw; \
    threadgroup float* S_all      = (threadgroup float*)shared_raw; \
    \
    D_smem[tid] = 0.0f; \
    \
    const uint dst_slab_u4_off = (lane >> 3) * SLAB_U4 + (lane & 7); \
    const uint dst_slab_h4_off = (lane >> 3) * SLAB_H4 + (lane & 7) * 2; \
    \
    /* 1. Coalesced 32-lane load of pre-scaled head-major FP16 Q[16][256] -> pin Q_reg[2][8] */ \
    { \
        _Pragma("unroll") \
        for (uint i = 0; i < 4; ++i) { \
            const uint q_r   = simd_id * 4 + i; /* 0..15 */ \
            const uint h_loc = q_r >> 3; \
            const uint t_loc = q_r & 7; \
            const uint m_g   = m_tg + t_loc; \
            const uint hq_g  = hk * 2 + h_loc; \
            if (m_g < p.n_tok) { \
                device const uint4* q_src = (device const uint4*)( \
                    Q_f16 + ((ulong)hq_g * p.n_tok + m_g) * 256); \
                kv_smem_u4[dst_slab_u4_off + q_r * KV_STRIDE_U4] = q_src[lane]; \
            } else { \
                kv_smem_u4[dst_slab_u4_off + q_r * KV_STRIDE_U4] = uint4(0u); \
            } \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    simdgroup_half8x8 Q_reg[2][8]; \
    { \
        threadgroup const half* q_slab_ptr = KV_smem + simd_id * SLAB_ELEMS; \
        _Pragma("unroll") \
        for (uint r8 = 0; r8 < 2; ++r8) { \
            _Pragma("unroll") \
            for (uint c8 = 0; c8 < 8; ++c8) { \
                simdgroup_load(Q_reg[r8][c8], q_slab_ptr + (r8 * 8) * KV_STRIDE + c8 * 8, KV_STRIDE, 0, false); \
            } \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    /* 2. Initialize O_acc[2][8] and per-SG 4-row softmax state */ \
    simdgroup_float8x8 O_acc[2][8]; \
    _Pragma("unroll") \
    for (uint r8 = 0; r8 < 2; ++r8) { \
        _Pragma("unroll") \
        for (uint c8 = 0; c8 < 8; ++c8) { \
            O_acc[r8][c8] = make_filled_simdgroup_matrix<float, 8>(0.0f); \
        } \
    } \
    \
    float m_row[4] = {-1e30f, -1e30f, -1e30f, -1e30f}; \
    float l_row[4] = {0.0f, 0.0f, 0.0f, 0.0f}; \
    \
    const uint q_pos_min = p.start_pos + m_tg; \
    const uint q_pos_max = p.start_pos + min(p.n_tok - 1, m_tg + 7); \
    const uint k_begin = (p.sliding_window > 0 && q_pos_min >= p.sliding_window) \
                         ? (q_pos_min - p.sliding_window + 1) \
                         : 0; \
    const uint k_end_excl = q_pos_max + 1; \
    const bool full_q_tile = (m_tg + 8 <= p.n_tok); \
    \
    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots; \
    const ulong q_region = (ulong)p.n_kv_heads * p.kv_stride_slots * 256; \
    device const uint4* K_f16_u4 = (device const uint4*)((device const half*)K_cache + head_slot_base * 256); \
    device const uint4* V_f16_u4 = (device const uint4*)((device const half*)V_cache + head_slot_base * 256); \
    device const uint2* K_q_u2   = (device const uint2*)(K_cache + head_slot_base * 256); \
    device const half*  K_s_h    = (device const half*)(K_cache + q_region) + head_slot_base * 8; \
    device const uint2* V_q_u2   = (device const uint2*)(V_cache + head_slot_base * 256); \
    device const half*  V_s_h    = (device const half*)(V_cache + q_region) + head_slot_base * 8; \
    const uint sb = lane >> 2; \
    \
    threadgroup const half* my_kv_slab = KV_smem + simd_id * SLAB_ELEMS; \
    threadgroup float* my_s_partial = S_all + simd_id * 512; \
    const uint sm_r_base = simd_id * 4; \
    \
    /* 3. Stream KV blocks of 32 */ \
    for (uint kb = k_begin; kb < k_end_excl; kb += 32) { \
        const uint k_cnt = min(32u, k_end_excl - kb); \
        const bool full_k_block = (k_cnt == 32u); \
        const bool full_unmasked = full_q_tile && (kb + 31 <= q_pos_min) \
                                   && (p.sliding_window == 0 || (kb + p.sliding_window > q_pos_max)); \
        \
        /* 3a. Coalesced 32-lane burst load of K[32][256] (512B FP16 or 256B Q8 + 16B scale per row) */ \
        if (IS_Q8_KV) { \
            if (full_k_block) { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    const ulong row_idx = (ulong)(kb + r); \
                    const half sc = K_s_h[row_idx * 8 + sb]; \
                    const uint2 raw = K_q_u2[row_idx * 32 + lane]; \
                    const half4 h0 = half4(as_type<char4>(raw.x)) * sc; \
                    const half4 h1 = half4(as_type<char4>(raw.y)) * sc; \
                    kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
                } \
            } else { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    if (r < k_cnt) { \
                        const ulong row_idx = (ulong)(kb + r); \
                        const half sc = K_s_h[row_idx * 8 + sb]; \
                        const uint2 raw = K_q_u2[row_idx * 32 + lane]; \
                        const half4 h0 = half4(as_type<char4>(raw.x)) * sc; \
                        const half4 h1 = half4(as_type<char4>(raw.y)) * sc; \
                        kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
                    } else { \
                        kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = uint4(0u); \
                    } \
                } \
            } \
        } else { \
            if (full_k_block) { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = K_f16_u4[(ulong)(kb + r) * 32 + lane]; \
                } \
            } else { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = \
                        (r < k_cnt) ? K_f16_u4[(ulong)(kb + r) * 32 + lane] : uint4(0u); \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        /* 3b. Partial S_acc[2][4] = Q_reg[2][8] @ K_slab^T */ \
        simdgroup_float8x8 S_acc[2][4]; \
        _Pragma("unroll") \
        for (uint r8 = 0; r8 < 2; ++r8) { \
            _Pragma("unroll") \
            for (uint j = 0; j < 4; ++j) { \
                S_acc[r8][j] = make_filled_simdgroup_matrix<float, 8>(0.0f); \
            } \
        } \
        _Pragma("unroll") \
        for (uint c8 = 0; c8 < 8; ++c8) { \
            simdgroup_half8x8 mk0, mk1, mk2, mk3; \
            simdgroup_load(mk0, my_kv_slab +  0 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true); \
            simdgroup_load(mk1, my_kv_slab +  8 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true); \
            simdgroup_load(mk2, my_kv_slab + 16 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true); \
            simdgroup_load(mk3, my_kv_slab + 24 * KV_STRIDE + c8 * 8, KV_STRIDE, 0, true); \
            simdgroup_multiply_accumulate(S_acc[0][0], Q_reg[0][c8], mk0, S_acc[0][0]); \
            simdgroup_multiply_accumulate(S_acc[0][1], Q_reg[0][c8], mk1, S_acc[0][1]); \
            simdgroup_multiply_accumulate(S_acc[0][2], Q_reg[0][c8], mk2, S_acc[0][2]); \
            simdgroup_multiply_accumulate(S_acc[0][3], Q_reg[0][c8], mk3, S_acc[0][3]); \
            simdgroup_multiply_accumulate(S_acc[1][0], Q_reg[1][c8], mk0, S_acc[1][0]); \
            simdgroup_multiply_accumulate(S_acc[1][1], Q_reg[1][c8], mk1, S_acc[1][1]); \
            simdgroup_multiply_accumulate(S_acc[1][2], Q_reg[1][c8], mk2, S_acc[1][2]); \
            simdgroup_multiply_accumulate(S_acc[1][3], Q_reg[1][c8], mk3, S_acc[1][3]); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        /* 3c. Store S_partial into shared_raw, reduce across 4 D-slabs, online softmax */ \
        _Pragma("unroll") \
        for (uint r8 = 0; r8 < 2; ++r8) { \
            _Pragma("unroll") \
            for (uint j = 0; j < 4; ++j) { \
                simdgroup_store(S_acc[r8][j], my_s_partial + (r8 * 8) * 32 + j * 8, 32, 0, false); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        bool any_rsc = false; \
        if (full_unmasked) { \
            _Pragma("unroll") \
            for (uint lr = 0; lr < 4; ++lr) { \
                const uint r = sm_r_base + lr; \
                const uint s_off = r * 32 + lane; \
                const float score = (S_all[s_off] + S_all[512 + s_off]) \
                                  + (S_all[1024 + s_off] + S_all[1536 + s_off]); \
                const float row_max = simd_max(score); \
                const float m_new = max(m_row[lr], row_max); \
                const bool do_rsc = (l_row[lr] > 0.0f) && (m_new > m_row[lr]); \
                const float alpha = do_rsc ? exp2(m_row[lr] - m_new) : 1.0f; \
                const float pv = exp2(score - m_new); \
                const float p_sum = simd_sum(pv); \
                l_row[lr] = l_row[lr] * alpha + p_sum; \
                m_row[lr] = m_new; \
                any_rsc = any_rsc || do_rsc; \
                P_smem[r * P_STRIDE + lane] = half(pv); \
                if (lane == 0) { \
                    D_smem[(r >> 3) * 64 + (r & 7) * 9] = alpha; \
                } \
            } \
        } else { \
            const uint k_pos = kb + lane; \
            _Pragma("unroll") \
            for (uint lr = 0; lr < 4; ++lr) { \
                const uint r = sm_r_base + lr; \
                const uint t_loc = r & 7; \
                const uint m_g = m_tg + t_loc; \
                const uint q_pos = p.start_pos + m_g; \
                const bool valid = (m_g < p.n_tok) && (lane < k_cnt) && (k_pos <= q_pos) \
                                   && (p.sliding_window == 0 || (k_pos + p.sliding_window > q_pos)); \
                const uint s_off = r * 32 + lane; \
                const float sum_s = (S_all[s_off] + S_all[512 + s_off]) \
                                  + (S_all[1024 + s_off] + S_all[1536 + s_off]); \
                const float score = valid ? sum_s : -1e30f; \
                const float row_max = simd_max(score); \
                float alpha = 1.0f; \
                half  p_h = half(0.0h); \
                if (row_max > -1e29f) { \
                    const float m_new = max(m_row[lr], row_max); \
                    const bool do_rsc = (l_row[lr] > 0.0f) && (m_new > m_row[lr]); \
                    alpha = do_rsc ? exp2(m_row[lr] - m_new) : 1.0f; \
                    const float pv = valid ? exp2(score - m_new) : 0.0f; \
                    const float p_sum = simd_sum(pv); \
                    l_row[lr] = l_row[lr] * alpha + p_sum; \
                    m_row[lr] = m_new; \
                    p_h = half(pv); \
                    any_rsc = any_rsc || do_rsc; \
                } \
                P_smem[r * P_STRIDE + lane] = p_h; \
                if (lane == 0) { \
                    D_smem[(r >> 3) * 64 + (r & 7) * 9] = alpha; \
                } \
            } \
        } \
        if (lane == 0) tg_rsc[simd_id] = any_rsc ? 1u : 0u; \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        /* 3d. Rescale O_acc in registers if needed, and coalesced burst load of V[32][256] */ \
        if ((tg_rsc[0] | tg_rsc[1] | tg_rsc[2] | tg_rsc[3]) != 0u) { \
            simdgroup_float8x8 D0, D1; \
            simdgroup_load(D0, D_smem,      8, 0, false); \
            simdgroup_load(D1, D_smem + 64, 8, 0, false); \
            _Pragma("unroll") \
            for (uint c8 = 0; c8 < 8; ++c8) { \
                simdgroup_multiply(O_acc[0][c8], D0, O_acc[0][c8]); \
                simdgroup_multiply(O_acc[1][c8], D1, O_acc[1][c8]); \
            } \
        } \
        \
        if (IS_Q8_KV) { \
            if (full_k_block) { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    const ulong row_idx = (ulong)(kb + r); \
                    const half sc = V_s_h[row_idx * 8 + sb]; \
                    const uint2 raw = V_q_u2[row_idx * 32 + lane]; \
                    const half4 h0 = half4(as_type<char4>(raw.x)) * sc; \
                    const half4 h1 = half4(as_type<char4>(raw.y)) * sc; \
                    kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
                } \
            } else { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    if (r < k_cnt) { \
                        const ulong row_idx = (ulong)(kb + r); \
                        const half sc = V_s_h[row_idx * 8 + sb]; \
                        const uint2 raw = V_q_u2[row_idx * 32 + lane]; \
                        const half4 h0 = half4(as_type<char4>(raw.x)) * sc; \
                        const half4 h1 = half4(as_type<char4>(raw.y)) * sc; \
                        kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
                    } else { \
                        kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = uint4(0u); \
                    } \
                } \
            } \
        } else { \
            if (full_k_block) { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = V_f16_u4[(ulong)(kb + r) * 32 + lane]; \
                } \
            } else { \
                _Pragma("unroll") \
                for (uint i = 0; i < 8; ++i) { \
                    const uint r = i * 4 + simd_id; \
                    kv_smem_u4[dst_slab_u4_off + r * KV_STRIDE_U4] = \
                        (r < k_cnt) ? V_f16_u4[(ulong)(kb + r) * 32 + lane] : uint4(0u); \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        /* 3e. O_acc[2][8] += P_smem[16][32] @ V_slab[32][64] */ \
        _Pragma("unroll") \
        for (uint ik = 0; ik < 32; ik += 8) { \
            simdgroup_half8x8 mp0, mp1; \
            simdgroup_load(mp0, P_smem + 0 * P_STRIDE + ik, P_STRIDE, 0, false); \
            simdgroup_load(mp1, P_smem + 8 * P_STRIDE + ik, P_STRIDE, 0, false); \
            _Pragma("unroll") \
            for (uint c8 = 0; c8 < 8; ++c8) { \
                simdgroup_half8x8 mv; \
                simdgroup_load(mv, my_kv_slab + ik * KV_STRIDE + c8 * 8, KV_STRIDE, 0, false); \
                simdgroup_multiply_accumulate(O_acc[0][c8], mp0, mv, O_acc[0][c8]); \
                simdgroup_multiply_accumulate(O_acc[1][c8], mp1, mv, O_acc[1][c8]); \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    \
    /* 4. Final normalization O *= diag(1 / l_row) and store to O (FP16 or FP32) */ \
    if (lane == 0) { \
        _Pragma("unroll") \
        for (uint lr = 0; lr < 4; ++lr) { \
            const uint r = sm_r_base + lr; \
            D_smem[(r >> 3) * 64 + (r & 7) * 9] = (l_row[lr] > 0.0f) ? (1.0f / l_row[lr]) : 0.0f; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    { \
        simdgroup_float8x8 D0, D1; \
        simdgroup_load(D0, D_smem,      8, 0, false); \
        simdgroup_load(D1, D_smem + 64, 8, 0, false); \
        _Pragma("unroll") \
        for (uint c8 = 0; c8 < 8; ++c8) { \
            simdgroup_multiply(O_acc[0][c8], D0, O_acc[0][c8]); \
            simdgroup_multiply(O_acc[1][c8], D1, O_acc[1][c8]); \
        } \
    } \
    \
    const uint d_base = simd_id * 64; \
    if (OUT_F16) { \
        device half* O_f16 = (device half*)O_raw; \
        const uint m_cnt = min(8u, p.n_tok - m_tg); \
        const uint lane_row = lane >> 4; \
        const uint lane_c4  = lane & 15; \
        _Pragma("unroll") \
        for (uint r8 = 0; r8 < 2; ++r8) { \
            _Pragma("unroll") \
            for (uint c8 = 0; c8 < 8; ++c8) { \
                simdgroup_store(O_acc[r8][c8], my_s_partial + c8 * 8, 64, 0, false); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            const uint hq = hk * 2 + r8; \
            for (uint t = lane_row; t < m_cnt; t += 2) { \
                const float4 v = ((threadgroup const float4*)(my_s_partial + t * 64))[lane_c4]; \
                device half4* dst = (device half4*)(O_f16 + ((ulong)(m_tg + t) * p.n_heads + hq) * 256 + d_base); \
                dst[lane_c4] = half4(v); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } else { \
        device float* O = (device float*)O_raw; \
        const uint o_row_stride = p.n_heads * 256; \
        if (m_tg + 8 <= p.n_tok) { \
            device float* o0 = O + ((ulong)m_tg * p.n_heads + hk * 2 + 0) * 256 + d_base; \
            device float* o1 = O + ((ulong)m_tg * p.n_heads + hk * 2 + 1) * 256 + d_base; \
            _Pragma("unroll") \
            for (uint c8 = 0; c8 < 8; ++c8) { \
                simdgroup_store(O_acc[0][c8], o0 + c8 * 8, o_row_stride, 0, false); \
                simdgroup_store(O_acc[1][c8], o1 + c8 * 8, o_row_stride, 0, false); \
            } \
        } else { \
            const uint m_cnt = p.n_tok - m_tg; \
            _Pragma("unroll") \
            for (uint r8 = 0; r8 < 2; ++r8) { \
                _Pragma("unroll") \
                for (uint c8 = 0; c8 < 8; ++c8) { \
                    simdgroup_store(O_acc[r8][c8], my_s_partial + c8 * 8, 64, 0, false); \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
                const uint hq = hk * 2 + r8; \
                for (uint t = 0; t < m_cnt; ++t) { \
                    device float* dst = O + ((ulong)(m_tg + t) * p.n_heads + hq) * 256 + d_base; \
                    dst[lane]      = my_s_partial[t * 64 + lane]; \
                    dst[lane + 32] = my_s_partial[t * 64 + lane + 32]; \
                } \
                simdgroup_barrier(mem_flags::mem_threadgroup); \
            } \
        } \
    } \
}

DEFINE_FA2_D64(attention_prefill_fa2_d64_f16kv_of16, 0, 1)
DEFINE_FA2_D64(attention_prefill_fa2_d64_f16kv_of32, 0, 0)
DEFINE_FA2_D64(attention_prefill_fa2_d64_q8kv_of16,  1, 1)
DEFINE_FA2_D64(attention_prefill_fa2_d64_q8kv_of32,  1, 0)

// ----------------------------------------------------------------------------
// 4D. 2-TG/Core (15,040 B TG mem <= 16 KB) FA2 Prefill (fa=5) on Head-Major KV!
//     - Longest-KV-first scheduling (m_tile = n_m_tiles - 1 - tgpig.y)
//     - Reads pre-scaled Head-Major FP16 Q_f16 (pure uint4 copy, zero cast!)
//     - Reads Head-Major FP16 & Q8_0 SoA K/V (128B/row cache-line bursts!)
//     - Low register pressure (mo[16] only) + 15,040 B TG mem -> 2 TGs/core!
//     Grid: (n_kv_heads, (n_tok + 7) / 8, 1), TG: (128, 1, 1)
// ----------------------------------------------------------------------------
#define DEFINE_FA2_SQ_D64(KNAME, IS_Q8_KV, OUT_F16) \
kernel void KNAME( \
    device const half* Q_f16 [[buffer(0)]], \
    device const uchar* K_cache [[buffer(1)]], \
    device const uchar* V_cache [[buffer(2)]], \
    device uchar* O_raw [[buffer(3)]], \
    constant PrefillAttnParams& p [[buffer(4)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sgitg [[simdgroup_index_in_threadgroup]]) \
{ \
    const uint hk = tgpig.x; \
    const uint n_m_tiles = (p.n_tok + 7u) >> 3; \
    const uint m_tile = (n_m_tiles - 1u) - tgpig.y; \
    const uint m_tg = m_tile * 8u; \
    if (m_tg >= p.n_tok) return; \
    \
    constexpr uint STRIDE_Q  = 264u; \
    constexpr uint STRIDE_KV = 72u; \
    constexpr uint STRIDE_P  = 40u; \
    \
    /* Total TG memory: 8448 + 4608 + 1280 + 512 + 192 = 15,040 B (<= 16,384 B -> 2 TGs/core!) */ \
    threadgroup uint4 sh_q[528];   /* 8448 B */ \
    threadgroup uint4 sh_kv[288];  /* 4608 B */ \
    threadgroup uint4 sh_p[80];    /* 1280 B */ \
    threadgroup float sDiag[128];  /*  512 B */ \
    threadgroup float sM[16]; \
    threadgroup float sL[16]; \
    threadgroup float sRescale[16]; \
    \
    threadgroup half*  sQ  = (threadgroup half*)sh_q; \
    threadgroup half*  sKV = (threadgroup half*)sh_kv; \
    threadgroup float* sS  = (threadgroup float*)sh_kv; \
    threadgroup half*  sP  = (threadgroup half*)sh_p; \
    \
    sDiag[tid] = 0.0f; \
    { \
        const uint qr    = tid >> 3; \
        const uint d0    = (tid & 7u) * 32u; \
        const uint h_loc = qr >> 3; \
        const uint m_g   = min(m_tg + (qr & 7u), p.n_tok - 1u); \
        const uint hq_g  = hk * 2u + h_loc; \
        device const uint4* q_src = (device const uint4*)( \
            Q_f16 + ((ulong)hq_g * p.n_tok + m_g) * 256u + d0); \
        threadgroup uint4*  q_dst = (threadgroup uint4*)(sQ + qr * STRIDE_Q + d0); \
        q_dst[0] = q_src[0]; \
        q_dst[1] = q_src[1]; \
        q_dst[2] = q_src[2]; \
        q_dst[3] = q_src[3]; \
        if (tid < 16u) { \
            sM[tid] = -3.402823466e38f; \
            sL[tid] = 0.0f; \
            sRescale[tid] = 1.0f; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    const uint sg_q = sgitg >> 1; \
    const uint sg_d = sgitg & 1u; \
    \
    simdgroup_float8x8 mo[16]; \
    _Pragma("unroll") \
    for (uint i = 0u; i < 16u; ++i) { \
        mo[i] = simdgroup_float8x8(0.0f); \
    } \
    \
    const uint q_pos_min = p.start_pos + m_tg; \
    const uint q_pos_max = p.start_pos + min(m_tg + 7u, p.n_tok - 1u); \
    const uint kv_min = (p.sliding_window > 0u && q_pos_min >= p.sliding_window) \
                        ? (q_pos_min - p.sliding_window + 1u) \
                        : 0u; \
    const uint kv_max = q_pos_max; \
    const uint kv_unmasked_min = (p.sliding_window > 0u && q_pos_max >= p.sliding_window) \
                                 ? (q_pos_max - p.sliding_window + 1u) \
                                 : 0u; \
    const bool full_q_tile = (m_tg + 8u <= p.n_tok); \
    \
    const ulong head_slot_base = (ulong)hk * p.kv_stride_slots; \
    const ulong q_region       = (ulong)p.n_kv_heads * p.kv_stride_slots * 256u; \
    device const half*  K_f16_head = (device const half*)K_cache + head_slot_base * 256u; \
    device const half*  V_f16_head = (device const half*)V_cache + head_slot_base * 256u; \
    device const uchar* K_q_head   = K_cache + head_slot_base * 256u; \
    device const half*  K_s_h      = (device const half*)(K_cache + q_region) + head_slot_base * 8u; \
    device const uchar* V_q_head   = V_cache + head_slot_base * 256u; \
    device const half*  V_s_h      = (device const half*)(V_cache + q_region) + head_slot_base * 8u; \
    \
    const uint kv_r  = tid >> 2; \
    const uint sub4  = tid & 3u; \
    const uint d_sub = sub4 * 16u; \
    const uint sb_lo = sub4 >> 1; \
    \
    const uint sm_r       = tid >> 3; \
    const uint sm_lane8   = tid & 7u; \
    const uint sm_c0      = sm_lane8 * 4u; \
    const uint sm_m       = m_tg + (sm_r & 7u); \
    const uint sm_q_pos   = p.start_pos + sm_m; \
    const uint sm_k_start = (p.sliding_window > 0u && sm_q_pos >= p.sliding_window) \
                            ? (sm_q_pos - p.sliding_window + 1u) \
                            : 0u; \
    const uint diag_idx   = (sm_r >> 3) * 64u + (sm_r & 7u) * 9u; \
    \
    threadgroup uint4* kv_dst = (threadgroup uint4*)(sKV + kv_r * STRIDE_KV + d_sub); \
    threadgroup const half* sk0 = sKV + (sg_d * 16u + 0u) * STRIDE_KV; \
    threadgroup const half* sk1 = sKV + (sg_d * 16u + 8u) * STRIDE_KV; \
    \
    for (uint kv0 = kv_min; kv0 <= kv_max; kv0 += 32u) { \
        const bool tile_unmasked = full_q_tile && (kv0 >= kv_unmasked_min) && (kv0 + 31u <= q_pos_min); \
        const uint kv_pos = tile_unmasked ? (kv0 + kv_r) : min(kv0 + kv_r, kv_max); \
        const ulong row_256 = (ulong)kv_pos * 256u; \
        \
        simdgroup_float8x8 ms0 = simdgroup_float8x8(0.0f); \
        simdgroup_float8x8 ms1 = simdgroup_float8x8(0.0f); \
        \
        _Pragma("unroll") \
        for (uint pass = 0u; pass < 4u; ++pass) { \
            const uint d_chunk = pass * 64u; \
            if (IS_Q8_KV) { \
                const half sc = K_s_h[(ulong)kv_pos * 8u + pass * 2u + sb_lo]; \
                const uint4 raw = *(device const uint4*)(K_q_head + row_256 + d_chunk + d_sub); \
                const half4 h0 = half4(as_type<char4>(raw.x)) * sc; \
                const half4 h1 = half4(as_type<char4>(raw.y)) * sc; \
                const half4 h2 = half4(as_type<char4>(raw.z)) * sc; \
                const half4 h3 = half4(as_type<char4>(raw.w)) * sc; \
                kv_dst[0] = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
                kv_dst[1] = uint4(as_type<uint2>(h2), as_type<uint2>(h3)); \
            } else { \
                device const uint4* k_src = (device const uint4*)(K_f16_head + row_256 + d_chunk + d_sub); \
                kv_dst[0] = k_src[0]; \
                kv_dst[1] = k_src[1]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            \
            threadgroup const half* sq_ptr = sQ + sg_q * 8u * STRIDE_Q + d_chunk; \
            _Pragma("unroll") \
            for (uint ik = 0u; ik < 8u; ++ik) { \
                const uint k_off = ik * 8u; \
                simdgroup_half8x8 mq, mk0, mk1; \
                simdgroup_load(mq,  sq_ptr + k_off, STRIDE_Q,  ulong2(0, 0), false); \
                simdgroup_load(mk0, sk0    + k_off, STRIDE_KV, ulong2(0, 0), true); \
                simdgroup_load(mk1, sk1    + k_off, STRIDE_KV, ulong2(0, 0), true); \
                simdgroup_multiply_accumulate(ms0, mq, mk0, ms0); \
                simdgroup_multiply_accumulate(ms1, mq, mk1, ms1); \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        \
        simdgroup_store(ms0, sS + sg_q * 8u * 32u + sg_d * 16u + 0u, 32u, ulong2(0, 0), false); \
        simdgroup_store(ms1, sS + sg_q * 8u * 32u + sg_d * 16u + 8u, 32u, ulong2(0, 0), false); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        { \
            float4 sv = *(threadgroup float4*)(sS + sm_r * 32u + sm_c0); \
            if (tile_unmasked) { \
                float rmax = max(max(sv.x, sv.y), max(sv.z, sv.w)); \
                rmax = max(rmax, simd_shuffle_xor(rmax, 1)); \
                rmax = max(rmax, simd_shuffle_xor(rmax, 2)); \
                rmax = max(rmax, simd_shuffle_xor(rmax, 4)); \
                \
                const float m_old = sM[sm_r]; \
                const float l_old = sL[sm_r]; \
                const float m_new = max(m_old, rmax); \
                const bool do_rsc = (l_old > 0.0f) && (m_new > m_old); \
                const float rescale = do_rsc ? exp2(m_old - m_new) : 1.0f; \
                \
                const float4 pv = exp2(sv - m_new); \
                float rsum = (pv.x + pv.y) + (pv.z + pv.w); \
                rsum += simd_shuffle_xor(rsum, 1); \
                rsum += simd_shuffle_xor(rsum, 2); \
                rsum += simd_shuffle_xor(rsum, 4); \
                \
                *(threadgroup half4*)(sP + sm_r * STRIDE_P + sm_c0) = half4(pv); \
                if (sm_lane8 == 0u) { \
                    sM[sm_r] = m_new; \
                    sL[sm_r] = fma(l_old, rescale, rsum); \
                    sRescale[sm_r] = rescale; \
                    sDiag[diag_idx] = rescale; \
                } \
            } else { \
                const bool m_ok = (sm_m < p.n_tok); \
                const uint k0 = kv0 + sm_c0; \
                const bool v0 = m_ok && (k0 + 0u >= sm_k_start) && (k0 + 0u <= sm_q_pos); \
                const bool v1 = m_ok && (k0 + 1u >= sm_k_start) && (k0 + 1u <= sm_q_pos); \
                const bool v2 = m_ok && (k0 + 2u >= sm_k_start) && (k0 + 2u <= sm_q_pos); \
                const bool v3 = m_ok && (k0 + 3u >= sm_k_start) && (k0 + 3u <= sm_q_pos); \
                \
                sv.x = v0 ? sv.x : -3.402823466e38f; \
                sv.y = v1 ? sv.y : -3.402823466e38f; \
                sv.z = v2 ? sv.z : -3.402823466e38f; \
                sv.w = v3 ? sv.w : -3.402823466e38f; \
                \
                float rmax = max(max(sv.x, sv.y), max(sv.z, sv.w)); \
                rmax = max(rmax, simd_shuffle_xor(rmax, 1)); \
                rmax = max(rmax, simd_shuffle_xor(rmax, 2)); \
                rmax = max(rmax, simd_shuffle_xor(rmax, 4)); \
                \
                if (rmax < -1e37f) { \
                    *(threadgroup half4*)(sP + sm_r * STRIDE_P + sm_c0) = half4(0.0h); \
                    if (sm_lane8 == 0u) { \
                        sRescale[sm_r] = 1.0f; \
                        sDiag[diag_idx] = 1.0f; \
                    } \
                } else { \
                    const float m_old = sM[sm_r]; \
                    const float l_old = sL[sm_r]; \
                    const float m_new = max(m_old, rmax); \
                    const bool do_rsc = (l_old > 0.0f) && (m_new > m_old); \
                    const float rescale = do_rsc ? exp2(m_old - m_new) : 1.0f; \
                    \
                    float4 pv; \
                    pv.x = v0 ? exp2(sv.x - m_new) : 0.0f; \
                    pv.y = v1 ? exp2(sv.y - m_new) : 0.0f; \
                    pv.z = v2 ? exp2(sv.z - m_new) : 0.0f; \
                    pv.w = v3 ? exp2(sv.w - m_new) : 0.0f; \
                    \
                    float rsum = (pv.x + pv.y) + (pv.z + pv.w); \
                    rsum += simd_shuffle_xor(rsum, 1); \
                    rsum += simd_shuffle_xor(rsum, 2); \
                    rsum += simd_shuffle_xor(rsum, 4); \
                    \
                    *(threadgroup half4*)(sP + sm_r * STRIDE_P + sm_c0) = half4(pv); \
                    if (sm_lane8 == 0u) { \
                        sM[sm_r] = m_new; \
                        sL[sm_r] = fma(l_old, rescale, rsum); \
                        sRescale[sm_r] = rescale; \
                        sDiag[diag_idx] = rescale; \
                    } \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        { \
            bool need_rescale = false; \
            _Pragma("unroll") \
            for (uint rr = 0u; rr < 8u; ++rr) { \
                if (sRescale[sg_q * 8u + rr] != 1.0f) need_rescale = true; \
            } \
            if (need_rescale) { \
                simdgroup_float8x8 m_diag; \
                simdgroup_load(m_diag, sDiag + sg_q * 64u, 8u, ulong2(0, 0), false); \
                _Pragma("unroll") \
                for (uint d = 0u; d < 16u; ++d) { \
                    simdgroup_multiply(mo[d], m_diag, mo[d]); \
                } \
            } \
        } \
        \
        threadgroup const half* sp_ptr = sP + sg_q * 8u * STRIDE_P; \
        const uint d_sg_off = sg_d * 32u; \
        \
        _Pragma("unroll") \
        for (uint pass = 0u; pass < 4u; ++pass) { \
            const uint d_chunk = pass * 64u; \
            if (IS_Q8_KV) { \
                const half sc = V_s_h[(ulong)kv_pos * 8u + pass * 2u + sb_lo]; \
                const uint4 raw = *(device const uint4*)(V_q_head + row_256 + d_chunk + d_sub); \
                const half4 h0 = half4(as_type<char4>(raw.x)) * sc; \
                const half4 h1 = half4(as_type<char4>(raw.y)) * sc; \
                const half4 h2 = half4(as_type<char4>(raw.z)) * sc; \
                const half4 h3 = half4(as_type<char4>(raw.w)) * sc; \
                kv_dst[0] = uint4(as_type<uint2>(h0), as_type<uint2>(h1)); \
                kv_dst[1] = uint4(as_type<uint2>(h2), as_type<uint2>(h3)); \
            } else { \
                device const uint4* v_src = (device const uint4*)(V_f16_head + row_256 + d_chunk + d_sub); \
                kv_dst[0] = v_src[0]; \
                kv_dst[1] = v_src[1]; \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            \
            const uint o_base = pass * 4u; \
            _Pragma("unroll") \
            for (uint ik = 0u; ik < 4u; ++ik) { \
                simdgroup_half8x8 mp; \
                simdgroup_load(mp, sp_ptr + ik * 8u, STRIDE_P, ulong2(0, 0), false); \
                threadgroup const half* sv_row = sKV + (ik * 8u) * STRIDE_KV + d_sg_off; \
                _Pragma("unroll") \
                for (uint j = 0u; j < 4u; ++j) { \
                    simdgroup_half8x8 mv; \
                    simdgroup_load(mv, sv_row + j * 8u, STRIDE_KV, ulong2(0, 0), false); \
                    simdgroup_multiply_accumulate(mo[o_base + j], mp, mv, mo[o_base + j]); \
                } \
            } \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
    \
    if (tid < 16u) { \
        const float l = sL[tid]; \
        sDiag[(tid >> 3) * 64u + (tid & 7u) * 9u] = (l > 0.0f) ? (1.0f / l) : 0.0f; \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    \
    { \
        simdgroup_float8x8 m_inv_l; \
        simdgroup_load(m_inv_l, sDiag + sg_q * 64u, 8u, ulong2(0, 0), false); \
        _Pragma("unroll") \
        for (uint d = 0u; d < 16u; ++d) { \
            simdgroup_multiply(mo[d], m_inv_l, mo[d]); \
        } \
    } \
    \
    threadgroup float* sO = (threadgroup float*)sh_q; \
    const uint out_r     = tid >> 3; \
    const uint out_d_loc = (tid & 7u) * 16u; \
    const uint out_h     = out_r >> 3; \
    const uint out_m     = m_tg + (out_r & 7u); \
    const uint out_hq    = hk * 2u + out_h; \
    \
    _Pragma("unroll") \
    for (uint half_d = 0u; half_d < 2u; ++half_d) { \
        const uint p0 = half_d * 2u; \
        const uint p1 = p0 + 1u; \
        _Pragma("unroll") \
        for (uint j = 0u; j < 4u; ++j) { \
            simdgroup_store(mo[p0 * 4u + j], sO + sg_q * 8u * 128u + (0u  + sg_d * 32u + j * 8u), 128u, ulong2(0, 0), false); \
            simdgroup_store(mo[p1 * 4u + j], sO + sg_q * 8u * 128u + (64u + sg_d * 32u + j * 8u), 128u, ulong2(0, 0), false); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        \
        if (out_m < p.n_tok) { \
            threadgroup const float4* src4 = (threadgroup const float4*)(sO + out_r * 128u + out_d_loc); \
            if (OUT_F16) { \
                device half4* dst4 = (device half4*)((device half*)O_raw + ((ulong)out_m * p.n_heads + out_hq) * 256u + half_d * 128u + out_d_loc); \
                dst4[0] = half4(src4[0]); \
                dst4[1] = half4(src4[1]); \
                dst4[2] = half4(src4[2]); \
                dst4[3] = half4(src4[3]); \
            } else { \
                device float4* dst4 = (device float4*)((device float*)O_raw + ((ulong)out_m * p.n_heads + out_hq) * 256u + half_d * 128u + out_d_loc); \
                dst4[0] = src4[0]; \
                dst4[1] = src4[1]; \
                dst4[2] = src4[2]; \
                dst4[3] = src4[3]; \
            } \
        } \
        if (half_d == 0u) threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
}

DEFINE_FA2_SQ_D64(attention_prefill_fa2_sq_d64_f16kv_of16, 0, 1)
DEFINE_FA2_SQ_D64(attention_prefill_fa2_sq_d64_f16kv_of32, 0, 0)
DEFINE_FA2_SQ_D64(attention_prefill_fa2_sq_d64_q8kv_of16,  1, 1)
DEFINE_FA2_SQ_D64(attention_prefill_fa2_sq_d64_q8kv_of32,  1, 0)

// ============================================================================
// 5. Fused 2-Stage GPU Argmax (Vectorized float4 Stage 1 + 4-Byte Stage 2!)
//    Returns ONLY 4 bytes (uint32_t token id) to CPU — zero 1 MiB logit readback!
// ============================================================================

struct ArgmaxPair {
    float val;
    uint  idx;
};

// Stage 1: Grid: (256, 1, 1), TG: (256, 1, 1) (vectorized float4 -> 1 pass for 262k!)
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
    const uint gid = tgpig * 256u + tid;
    const uint n4 = N >> 2;
    device const float4* logits4 = (device const float4*)logits;

    float best_v = -INFINITY;
    uint  best_i = 0u;

    for (uint i = gid; i < n4; i += stride) {
        const float4 v = logits4[i];
        const uint base = i << 2;
        if (v.x > best_v) { best_v = v.x; best_i = base + 0u; }
        if (v.y > best_v) { best_v = v.y; best_i = base + 1u; }
        if (v.z > best_v) { best_v = v.z; best_i = base + 2u; }
        if (v.w > best_v) { best_v = v.w; best_i = base + 3u; }
    }
    for (uint j = (n4 << 2) + gid; j < N; j += stride) {
        const float v = logits[j];
        if (v > best_v) { best_v = v; best_i = j; }
    }

    // Simdgroup reduction
    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint  oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) {
        tg_v[simd_id] = best_v;
        tg_i[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && lane == 0u) {
        float bv = tg_v[0];
        uint  bi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                bv = tg_v[s];
                bi = tg_i[s];
            }
        }
        out[tgpig] = ArgmaxPair{bv, bi};
    }
}

// Stage 2: Grid: (1, 1, 1), TG: (256, 1, 1) -> reduces 256 pairs to 4-byte uint32_t token id!
kernel void argmax_stage2_f32(
    device const ArgmaxPair* in_pairs [[buffer(0)]],
    device uint* out_token_id [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const ArgmaxPair p = in_pairs[tid];
    float best_v = p.val;
    uint  best_i = p.idx;

    for (uint offset = 16u; offset > 0u; offset >>= 1) {
        const float ov = simd_shuffle_down(best_v, offset);
        const uint  oi = simd_shuffle_down(best_i, offset);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) {
        tg_v[simd_id] = best_v;
        tg_i[simd_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0u && lane == 0u) {
        float bv = tg_v[0];
        uint  bi = tg_i[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                bv = tg_v[s];
                bi = tg_i[s];
            }
        }
        out_token_id[0] = bi;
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
    const uint N_val = (HAS_FC_GEMV && FC_N > 0u) ? FC_N : p.N;
    const uint NK2   = (HAS_FC_GEMV && FC_N_K2 > 0u) ? FC_N_K2 : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= N_val) return;

    device const TileQ4_K* w_tile = W + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (HAS_FC_GEMV && FC_N_K2 > 0u && FC_SK == FC_N_K2) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (NSG == 1) {
        if (lane == 0) store_tile4(Y, row_base, N_val, partial);
        return;
    }

    threadgroup float4 tg_sum[20];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float4 v = (lane < NSG) ? tg_sum[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0) store_tile4(Y, row_base, N_val, tot);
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
    const uint N_val = (HAS_FC_GEMV && FC_N > 0u) ? FC_N : p.N;
    const uint NK2   = (HAS_FC_GEMV && FC_N_K2 > 0u) ? FC_N_K2 : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= N_val) return;

    device const TileQ6_K* w_tile = W + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (HAS_FC_GEMV && FC_N_K2 > 0u && FC_SK == FC_N_K2) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (NSG == 1) {
        if (lane == 0) store_tile4(Y, row_base, N_val, partial);
        return;
    }

    threadgroup float4 tg_sum[20];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float4 v = (lane < NSG) ? tg_sum[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0) store_tile4(Y, row_base, N_val, tot);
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
    const uint N_val = (HAS_FC_GEMV && FC_N > 0u) ? FC_N : p.N;
    const uint NK2   = (HAS_FC_GEMV && FC_N_K2 > 0u) ? FC_N_K2 : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= N_val) return;

    device const TileQ8_0* w_tile = W + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (HAS_FC_GEMV && FC_N_K2 > 0u && FC_SK == FC_N_K2) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (NSG == 1) {
        if (lane == 0) store_tile4(Y, row_base, N_val, partial);
        return;
    }

    threadgroup float4 tg_sum[20];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        const float4 v = (lane < NSG) ? tg_sum[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0) store_tile4(Y, row_base, N_val, tot);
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
    uint pos;
    uint kv_stride_slots;
    uint v_direct_f16;
};

inline void store_qkv_tile4(
    device uchar* y_out,
    uint row_base,
    uint n_lim,
    bool is_v_direct,
    uint pos,
    uint kv_stride_slots,
    float4 val)
{
    if (is_v_direct) {
        const uint hv = row_base >> 8;
        const uint d  = row_base & 255;
        device half* vdst = (device half*)y_out + ((ulong)hv * kv_stride_slots + pos) * 256 + d;
        *(device half4*)vdst = half4(val);
    } else {
        store_tile4((device float*)y_out, row_base, n_lim, val);
    }
}

kernel void matvec_qkv_sk_q4k_q4k_q4k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ4_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint Nq  = (HAS_FC_DIMS && FC_N_HEADS > 0u) ? (FC_N_HEADS * FC_HEAD_DIM) : p.N_q;
    const uint Nk  = (HAS_FC_DIMS && FC_N_KV_HEADS > 0u) ? (FC_N_KV_HEADS * FC_HEAD_DIM) : p.N_k;
    const uint Nv  = (HAS_FC_DIMS && FC_N_KV_HEADS > 0u) ? (FC_N_KV_HEADS * FC_HEAD_DIM) : p.N_v;
    const uint NK2 = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tq = (Nq + 3) >> 2;
    const uint tk = (Nk + 3) >> 2;
    const uint tile_g = tgpig;

    device const TileQ4_K* w_tile;
    device uchar* y_out;
    uint row_base;
    uint n_lim;
    bool is_v_direct = false;

    if (tile_g < tq) {
        w_tile = Wq + tile_g * NK2;
        y_out = (device uchar*)Q_out;
        row_base = tile_g * 4;
        n_lim = Nq;
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        w_tile = Wk + tl * NK2;
        y_out = (device uchar*)K_out;
        row_base = tl * 4;
        n_lim = Nk;
    } else {
        const uint tl = tile_g - tq - tk;
        w_tile = Wv + tl * NK2;
        y_out = V_out;
        row_base = tl * 4;
        n_lim = Nv;
        is_v_direct = (p.v_direct_f16 != 0);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (HAS_FC_DIMS && HAS_FC_GEMV && FC_SK == ((FC_HIDDEN + 511u) >> 9)) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (NSG == 1) {
        if (lane == 0) store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, partial);
        return;
    }
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];
        store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
    }
}

kernel void matvec_qkv_sk_q4k_q4k_q6k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ6_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint Nq  = (HAS_FC_DIMS && FC_N_HEADS > 0u) ? (FC_N_HEADS * FC_HEAD_DIM) : p.N_q;
    const uint Nk  = (HAS_FC_DIMS && FC_N_KV_HEADS > 0u) ? (FC_N_KV_HEADS * FC_HEAD_DIM) : p.N_k;
    const uint Nv  = (HAS_FC_DIMS && FC_N_KV_HEADS > 0u) ? (FC_N_KV_HEADS * FC_HEAD_DIM) : p.N_v;
    const uint NK2 = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tq = (Nq + 3) >> 2;
    const uint tk = (Nk + 3) >> 2;
    const uint tile_g = tgpig;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device uchar* y_out;
    uint row_base;
    uint n_lim;
    bool is_v_direct = false;

    if (tile_g < tq + tk) {
        device const TileQ4_K* w_tile = (tile_g < tq) ? (Wq + tile_g * NK2) : (Wk + (tile_g - tq) * NK2);
        y_out    = (tile_g < tq) ? (device uchar*)Q_out : (device uchar*)K_out;
        row_base = (tile_g < tq) ? (tile_g * 4) : ((tile_g - tq) * 4);
        n_lim    = (tile_g < tq) ? Nq : Nk;

        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    } else {
        const uint tl = tile_g - tq - tk;
        device const TileQ6_K* w_tile = Wv + tl * NK2;
        y_out    = V_out;
        row_base = tl * 4;
        n_lim    = Nv;
        is_v_direct = (p.v_direct_f16 != 0);

        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (NSG == 1) {
        if (lane == 0) store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, partial);
        return;
    }
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];
        store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
    }
}

kernel void matvec_qkv_sk_q8_0_q8_0_q8_0(
    device const TileQ8_0* Wq [[buffer(0)]],
    device const TileQ8_0* Wk [[buffer(1)]],
    device const TileQ8_0* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint Nq  = (HAS_FC_DIMS && FC_N_HEADS > 0u) ? (FC_N_HEADS * FC_HEAD_DIM) : p.N_q;
    const uint Nk  = (HAS_FC_DIMS && FC_N_KV_HEADS > 0u) ? (FC_N_KV_HEADS * FC_HEAD_DIM) : p.N_k;
    const uint Nv  = (HAS_FC_DIMS && FC_N_KV_HEADS > 0u) ? (FC_N_KV_HEADS * FC_HEAD_DIM) : p.N_v;
    const uint NK2 = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tq = (Nq + 3) >> 2;
    const uint tk = (Nk + 3) >> 2;
    const uint tile_g = tgpig;

    device const TileQ8_0* w_tile;
    device uchar* y_out;
    uint row_base;
    uint n_lim;
    bool is_v_direct = false;

    if (tile_g < tq) {
        w_tile = Wq + tile_g * NK2;
        y_out = (device uchar*)Q_out;
        row_base = tile_g * 4;
        n_lim = Nq;
    } else if (tile_g < tq + tk) {
        const uint tl = tile_g - tq;
        w_tile = Wk + tl * NK2;
        y_out = (device uchar*)K_out;
        row_base = tl * 4;
        n_lim = Nk;
    } else {
        const uint tl = tile_g - tq - tk;
        w_tile = Wv + tl * NK2;
        y_out = V_out;
        row_base = tl * 4;
        n_lim = Nv;
        is_v_direct = (p.v_direct_f16 != 0);
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (HAS_FC_DIMS && HAS_FC_GEMV && FC_SK == ((FC_HIDDEN + 511u) >> 9)) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    if (NSG == 1) {
        if (lane == 0) store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, partial);
        return;
    }
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];
        store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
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
    const uint N_val = (HAS_FC_DIMS && FC_INTERMEDIATE > 0u) ? FC_INTERMEDIATE : p.N;
    const uint NK2   = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 2;
    if (row_base >= N_val) return;

    device const TileQ4_K* w_tile = W_gu + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (HAS_FC_DIMS && HAS_FC_GEMV && FC_SK == ((FC_HIDDEN + 511u) >> 9)) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];
        const float2 res = float2(gelu_tanh(tot.x) * tot.z, gelu_tanh(tot.y) * tot.w);
        if (row_base + 2 <= N_val) {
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
    const uint N_val = (HAS_FC_DIMS && FC_INTERMEDIATE > 0u) ? FC_INTERMEDIATE : p.N;
    const uint NK2   = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 2;
    if (row_base >= N_val) return;

    device const TileQ8_0* w_tile = W_gu + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (HAS_FC_DIMS && HAS_FC_GEMV && FC_SK == ((FC_HIDDEN + 511u) >> 9)) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            accum_tile_q8_0(w_tile[k2], lane, x0, x1, x2, x3, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];
        const float2 res = float2(gelu_tanh(tot.x) * tot.z, gelu_tanh(tot.y) * tot.w);
        if (row_base + 2 <= N_val) {
            *(device float2*)(Y + row_base) = res;
        } else {
            Y[row_base] = res.x;
        }
    }
}

// ============================================================================
// 9B. Loop 4 Zero-Barrier 1-Row/SG & 2-SG/Tile GEMVs + Fused 262k LM-Head Argmax
// ============================================================================

static inline float dot_row_q4_k(
    device const TileQ4_K& t, uint r, uint lane,
    float4 x0, float4 x1, float4 x2, float4 x3, float x_sum)
{
    const uint sb = lane >> 1;
    const uint blk = lane >> 4;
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
    return fma(d_eff, dot_q, -m_eff * x_sum);
}

static inline float dot_row_q6_k(
    device const TileQ6_K& t, uint r, uint lane,
    float4 x0, float4 x1, float4 x2, float4 x3, float x_sum)
{
    const uint blk = lane >> 4;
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
    const float dot_u = dot(float4(u0), x0) + dot(float4(u1), x1)
                      + dot(float4(u2), x2) + dot(float4(u3), x3);
    return (float(d) * float(sc)) * fma(-32.0f, x_sum, dot_u);
}

static inline float dot_row_q8_0(
    device const TileQ8_0& t, uint r, uint lane,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const uint blk = lane >> 1;
    const uint4 q = t.qs[r][lane];
    const float s = float(t.d[r][blk]);
    const float dot_q = dot(float4(as_type<char4>(q.x)), x0)
                      + dot(float4(as_type<char4>(q.y)), x1)
                      + dot(float4(as_type<char4>(q.z)), x2)
                      + dot(float4(as_type<char4>(q.w)), x3);
    return s * dot_q;
}

// Zero-barrier 4-SG/tile (1 row/SG, tg=128) GEMVs
kernel void matvec_tile_q4_k_1r_4sg(
    device const TileQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;
    device const TileQ4_K* w_tile = W + tgpig * p.n_k2;
    float acc = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        acc += dot_row_q4_k(w_tile[k2], simd_id, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
    }
    const float tot = simd_sum(acc);
    if (lane == 0) Y[row] = tot;
}

kernel void matvec_tile_q6_k_1r_4sg(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;
    device const TileQ6_K* w_tile = W + tgpig * p.n_k2;
    float acc = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        acc += dot_row_q6_k(w_tile[k2], simd_id, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
    }
    const float tot = simd_sum(acc);
    if (lane == 0) Y[row] = tot;
}

kernel void matvec_tile_q8_0_1r_4sg(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint row = tgpig * 4 + simd_id;
    if (row >= p.N) return;
    device const TileQ8_0* w_tile = W + tgpig * p.n_k2;
    float acc = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        acc += dot_row_q8_0(w_tile[k2], simd_id, lane, xp[0], xp[1], xp[2], xp[3]);
    }
    const float tot = simd_sum(acc);
    if (lane == 0) Y[row] = tot;
}

// 8-SG/tile (4 rows x 2 split-K, tg=256) GEMVs for ffn_down
kernel void matvec_tile_q4_k_1r_8sg_sk2(
    device const TileQ4_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r = simd_id & 3;
    const uint ks = simd_id >> 2;
    const uint row = tgpig * 4 + r;
    device const TileQ4_K* w_tile = W + tgpig * p.n_k2;
    float acc = 0.0f;
    for (uint k2 = ks; k2 < p.n_k2; k2 += 2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        acc += dot_row_q4_k(w_tile[k2], r, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
    }
    const float ps = simd_sum(acc);
    threadgroup float tg[8];
    if (lane == 0) tg[simd_id] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < 4 && lane == 0 && row < p.N) Y[row] = tg[simd_id] + tg[simd_id + 4];
}

kernel void matvec_tile_q6_k_1r_8sg_sk2(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r = simd_id & 3;
    const uint ks = simd_id >> 2;
    const uint row = tgpig * 4 + r;
    device const TileQ6_K* w_tile = W + tgpig * p.n_k2;
    float acc = 0.0f;
    for (uint k2 = ks; k2 < p.n_k2; k2 += 2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        acc += dot_row_q6_k(w_tile[k2], r, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
    }
    const float ps = simd_sum(acc);
    threadgroup float tg[8];
    if (lane == 0) tg[simd_id] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < 4 && lane == 0 && row < p.N) Y[row] = tg[simd_id] + tg[simd_id + 4];
}

kernel void matvec_tile_q8_0_1r_8sg_sk2(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint r = simd_id & 3;
    const uint ks = simd_id >> 2;
    const uint row = tgpig * 4 + r;
    device const TileQ8_0* w_tile = W + tgpig * p.n_k2;
    float acc = 0.0f;
    for (uint k2 = ks; k2 < p.n_k2; k2 += 2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        acc += dot_row_q8_0(w_tile[k2], r, lane, xp[0], xp[1], xp[2], xp[3]);
    }
    const float ps = simd_sum(acc);
    threadgroup float tg[8];
    if (lane == 0) tg[simd_id] = ps;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id < 4 && lane == 0 && row < p.N) Y[row] = tg[simd_id] + tg[simd_id + 4];
}

// Zero-barrier 4-SG/tile Fused QKV (tg=128, power-of-2, direct V_cache FP16 write!)
inline void store_qkv_row1(
    device uchar* y_out, uint row, uint n_lim,
    bool is_v_direct, uint pos, uint kv_stride_slots, float val)
{
    if (row >= n_lim) return;
    if (is_v_direct) {
        const uint hv = row >> 8;
        const uint d  = row & 255;
        ((device half*)y_out)[((ulong)hv * kv_stride_slots + pos) * 256 + d] = half(val);
    } else {
        ((device float*)y_out)[row] = val;
    }
}

kernel void matvec_qkv_1r_4sg_q4k_q4k_q4k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ4_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    device const TileQ4_K* w_tile;
    device uchar* y_out;
    uint row;
    uint n_lim;
    bool is_v_direct = false;
    if (tgpig < tq) {
        w_tile = Wq + tgpig * p.n_k2; y_out = (device uchar*)Q_out; row = tgpig * 4 + simd_id; n_lim = p.N_q;
    } else if (tgpig < tq + tk) {
        const uint tl = tgpig - tq;
        w_tile = Wk + tl * p.n_k2; y_out = (device uchar*)K_out; row = tl * 4 + simd_id; n_lim = p.N_k;
    } else {
        const uint tl = tgpig - tq - tk;
        w_tile = Wv + tl * p.n_k2; y_out = V_out; row = tl * 4 + simd_id; n_lim = p.N_v;
        is_v_direct = (p.v_direct_f16 != 0);
    }
    float acc = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        acc += dot_row_q4_k(w_tile[k2], simd_id, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
    }
    const float tot = simd_sum(acc);
    if (lane == 0) store_qkv_row1(y_out, row, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
}

kernel void matvec_qkv_1r_4sg_q4k_q4k_q6k(
    device const TileQ4_K* Wq [[buffer(0)]],
    device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ6_K* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    float acc = 0.0f;
    device uchar* y_out;
    uint row;
    uint n_lim;
    bool is_v_direct = false;
    if (tgpig < tq + tk) {
        device const TileQ4_K* w_tile = (tgpig < tq) ? (Wq + tgpig * p.n_k2) : (Wk + (tgpig - tq) * p.n_k2);
        y_out = (tgpig < tq) ? (device uchar*)Q_out : (device uchar*)K_out;
        row   = ((tgpig < tq) ? tgpig : (tgpig - tq)) * 4 + simd_id;
        n_lim = (tgpig < tq) ? p.N_q : p.N_k;
        for (uint k2 = 0; k2 < p.n_k2; ++k2) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            acc += dot_row_q4_k(w_tile[k2], simd_id, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
        }
    } else {
        const uint tl = tgpig - tq - tk;
        device const TileQ6_K* w_tile = Wv + tl * p.n_k2;
        y_out = V_out; row = tl * 4 + simd_id; n_lim = p.N_v;
        is_v_direct = (p.v_direct_f16 != 0);
        for (uint k2 = 0; k2 < p.n_k2; ++k2) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            acc += dot_row_q6_k(w_tile[k2], simd_id, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
        }
    }
    const float tot = simd_sum(acc);
    if (lane == 0) store_qkv_row1(y_out, row, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
}

kernel void matvec_qkv_1r_4sg_q8_0_q8_0_q8_0(
    device const TileQ8_0* Wq [[buffer(0)]],
    device const TileQ8_0* Wk [[buffer(1)]],
    device const TileQ8_0* Wv [[buffer(2)]],
    device const float* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]],
    device float* K_out [[buffer(5)]],
    device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    device const TileQ8_0* w_tile;
    device uchar* y_out;
    uint row;
    uint n_lim;
    bool is_v_direct = false;
    if (tgpig < tq) {
        w_tile = Wq + tgpig * p.n_k2; y_out = (device uchar*)Q_out; row = tgpig * 4 + simd_id; n_lim = p.N_q;
    } else if (tgpig < tq + tk) {
        const uint tl = tgpig - tq;
        w_tile = Wk + tl * p.n_k2; y_out = (device uchar*)K_out; row = tl * 4 + simd_id; n_lim = p.N_k;
    } else {
        const uint tl = tgpig - tq - tk;
        w_tile = Wv + tl * p.n_k2; y_out = V_out; row = tl * 4 + simd_id; n_lim = p.N_v;
        is_v_direct = (p.v_direct_f16 != 0);
    }
    float acc = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        acc += dot_row_q8_0(w_tile[k2], simd_id, lane, xp[0], xp[1], xp[2], xp[3]);
    }
    const float tot = simd_sum(acc);
    if (lane == 0) store_qkv_row1(y_out, row, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
}

// Zero-barrier 2-SG/tile Interleaved Gate+Up+GeGLU (1 gate + 1 up per SG!)
kernel void matvec_gu_geglu_2sg_q4_k(
    device const TileQ4_K* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint pair_id = tgpig * n_sg + simd_id;
    if (pair_id >= p.N) return;
    const uint tile_id = pair_id >> 1;
    const uint r_g = pair_id & 1;
    const uint r_u = r_g + 2;
    device const TileQ4_K* w_tile = W_gu + tile_id * p.n_k2;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        acc_g += dot_row_q4_k(w_tile[k2], r_g, lane, x0, x1, x2, x3, x_sum);
        acc_u += dot_row_q4_k(w_tile[k2], r_u, lane, x0, x1, x2, x3, x_sum);
    }
    const float g = simd_sum(acc_g);
    const float u = simd_sum(acc_u);
    if (lane == 0) Y[pair_id] = gelu_tanh(g) * u;
}

kernel void matvec_gu_geglu_2sg_q8_0(
    device const TileQ8_0* W_gu [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint pair_id = tgpig * n_sg + simd_id;
    if (pair_id >= p.N) return;
    const uint tile_id = pair_id >> 1;
    const uint r_g = pair_id & 1;
    const uint r_u = r_g + 2;
    device const TileQ8_0* w_tile = W_gu + tile_id * p.n_k2;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (uint k2 = 0; k2 < p.n_k2; ++k2) {
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        acc_g += dot_row_q8_0(w_tile[k2], r_g, lane, xp[0], xp[1], xp[2], xp[3]);
        acc_u += dot_row_q8_0(w_tile[k2], r_u, lane, xp[0], xp[1], xp[2], xp[3]);
    }
    const float g = simd_sum(acc_g);
    const float u = simd_sum(acc_u);
    if (lane == 0) Y[pair_id] = gelu_tanh(g) * u;
}

// ============================================================================
// 9C. Fused 262k LM-Head Argmax (Eliminates 1.05 MiB Write + 1.05 MiB Read + argmax_stage1!)
//     Exact forbid_id0 / forbid_id1 handling for ignore_eos / min_tokens!
// ============================================================================

struct LMHeadArgmaxParams {
    uint N;
    uint K;
    uint n_k2;
    uint forbid_id0;
    uint forbid_id1;
};

static inline uint float_to_ordered_uint(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

static inline void update_argmax_bucket(
    device atomic_ulong* buckets, uint bucket_idx,
    float bv, uint bi)
{
    if (bv <= -1e37f) return;
    const ulong key = (ulong(float_to_ordered_uint(bv)) << 32) | ulong(0xFFFFFFFFu - bi);
    // ~97.5% of tiles skip the atomic write cleanly via L2 peek (buckets monotonically increase)!
    if (key > ((device const ulong*)buckets)[bucket_idx]) {
        atomic_max_explicit(&buckets[bucket_idx], key, memory_order_relaxed);
    }
}

// Mode 1: 65,536-TG SK=5 Peak-BW Schedule + 256-Bucket Atomic Argmax (ZERO 1.05 MiB DRAM traffic!)
kernel void lmhead_argmax_q6_k_sk5_atomic(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device atomic_ulong* buckets [[buffer(2)]],
    constant LMHeadArgmaxParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint N_val = (HAS_FC_DIMS && FC_VOCAB > 0u) ? FC_VOCAB : p.N;
    const uint NK2   = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= N_val) return;

    device const TileQ6_K* w_tile = W + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (HAS_FC_DIMS && HAS_FC_GEMV && FC_SK == ((FC_HIDDEN + 511u) >> 9)) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        const float4 xs = (x0 + x1) + (x2 + x3);
        const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
        accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);
            accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, x_sum, acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];

        float bv = -INFINITY;
        uint  bi = 0;
        const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint idx = row_base + r;
            if (idx < N_val && idx != p.forbid_id0 && idx != p.forbid_id1 && vals[r] > bv) {
                bv = vals[r];
                bi = idx;
            }
        }
        update_argmax_bucket(buckets, ((tile_id >> 8) & 255u) * 16u, bv, bi);
    }
}

kernel void lmhead_argmax_q8_0_sk5_atomic(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device atomic_ulong* buckets [[buffer(2)]],
    constant LMHeadArgmaxParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint N_val = (HAS_FC_DIMS && FC_VOCAB > 0u) ? FC_VOCAB : p.N;
    const uint NK2   = (HAS_FC_DIMS && FC_HIDDEN > 0u) ? ((FC_HIDDEN + 511u) >> 9) : p.n_k2;
    const uint NSG   = (HAS_FC_GEMV && FC_SK > 0u) ? FC_SK : n_sg;
    const uint tile_id = tgpig;
    const uint row_base = tile_id * 4;
    if (row_base >= N_val) return;

    device const TileQ8_0* w_tile = W + tile_id * NK2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (HAS_FC_DIMS && HAS_FC_GEMV && FC_SK == ((FC_HIDDEN + 511u) >> 9)) {
        const uint k2 = simd_id;
        device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
        accum_tile_q8_0(w_tile[k2], lane, xp[0], xp[1], xp[2], xp[3], acc);
    } else {
        for (uint k2 = simd_id; k2 < NK2; k2 += NSG) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            accum_tile_q8_0(w_tile[k2], lane, xp[0], xp[1], xp[2], xp[3], acc);
        }
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < NSG; ++sg) tot += tg_sum[sg];

        float bv = -INFINITY;
        uint  bi = 0;
        const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint idx = row_base + r;
            if (idx < N_val && idx != p.forbid_id0 && idx != p.forbid_id1 && vals[r] > bv) {
                bv = vals[r];
                bi = idx;
            }
        }
        update_argmax_bucket(buckets, ((tile_id >> 8) & 255u) * 16u, bv, bi);
    }
}

// Mode 2: Persistent SK=5 (4 tiles/barrier, ping-pong tg_sum, 4-SG parallel reduce -> 1 ArgmaxPair/TG!)
kernel void lmhead_argmax_q6_k_sk5_4t(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device ArgmaxPair* out [[buffer(2)]],
    constant LMHeadArgmaxParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* xp = (device const float4*)(X + simd_id * 512 + lane * 16);
    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const float4 xs = (x0 + x1) + (x2 + x3);
    const float x_sum = (xs.x + xs.y) + (xs.z + xs.w);

    const uint n_tiles = (p.N + 3) >> 2;
    const uint per_tg  = ((n_tiles + n_tg - 1) / n_tg + 3) & ~3u;
    const uint t_start = tgpig * per_tg;
    const uint t_end   = min(n_tiles, t_start + per_tg);

    threadgroup float4 tg_sum[2][5][4];
    float best_v = -INFINITY;
    uint  best_i = 0;
    uint  buf = 0;

    for (uint t = t_start; t < t_end; t += 4) {
        #pragma unroll
        for (uint ti = 0; ti < 4; ++ti) {
            float4 part = float4(-INFINITY);
            if (t + ti < t_end) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                accum_tile_q6_k(W[(t + ti) * 5 + simd_id], lane, x0, x1, x2, x3, x_sum, acc);
                part = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
            }
            if (lane == 0) tg_sum[buf][simd_id][ti] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id < 4 && lane == 0 && (t + simd_id < t_end)) {
            const float4 tot = tg_sum[buf][0][simd_id] + tg_sum[buf][1][simd_id]
                             + tg_sum[buf][2][simd_id] + tg_sum[buf][3][simd_id] + tg_sum[buf][4][simd_id];
            const uint base = (t + simd_id) * 4;
            const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const uint idx = base + r;
                if (idx < p.N && idx != p.forbid_id0 && idx != p.forbid_id1 && vals[r] > best_v) {
                    best_v = vals[r]; best_i = idx;
                }
            }
        }
        buf ^= 1;
    }

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    if (simd_id < 4 && lane == 0) { tg_v[simd_id] = best_v; tg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float bv = tg_v[0]; uint bi = tg_i[0];
        for (uint s = 1; s < 4; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
        }
        out[tgpig] = ArgmaxPair{bv, bi};
    }
}

kernel void lmhead_argmax_q8_0_sk5_4t(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device ArgmaxPair* out [[buffer(2)]],
    constant LMHeadArgmaxParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    device const float4* xp = (device const float4*)(X + simd_id * 512 + lane * 16);
    const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];

    const uint n_tiles = (p.N + 3) >> 2;
    const uint per_tg  = ((n_tiles + n_tg - 1) / n_tg + 3) & ~3u;
    const uint t_start = tgpig * per_tg;
    const uint t_end   = min(n_tiles, t_start + per_tg);

    threadgroup float4 tg_sum[2][5][4];
    float best_v = -INFINITY;
    uint  best_i = 0;
    uint  buf = 0;

    for (uint t = t_start; t < t_end; t += 4) {
        #pragma unroll
        for (uint ti = 0; ti < 4; ++ti) {
            float4 part = float4(-INFINITY);
            if (t + ti < t_end) {
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                accum_tile_q8_0(W[(t + ti) * 5 + simd_id], lane, x0, x1, x2, x3, acc);
                part = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
            }
            if (lane == 0) tg_sum[buf][simd_id][ti] = part;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id < 4 && lane == 0 && (t + simd_id < t_end)) {
            const float4 tot = tg_sum[buf][0][simd_id] + tg_sum[buf][1][simd_id]
                             + tg_sum[buf][2][simd_id] + tg_sum[buf][3][simd_id] + tg_sum[buf][4][simd_id];
            const uint base = (t + simd_id) * 4;
            const float vals[4] = {tot.x, tot.y, tot.z, tot.w};
            #pragma unroll
            for (uint r = 0; r < 4; ++r) {
                const uint idx = base + r;
                if (idx < p.N && idx != p.forbid_id0 && idx != p.forbid_id1 && vals[r] > best_v) {
                    best_v = vals[r]; best_i = idx;
                }
            }
        }
        buf ^= 1;
    }

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    if (simd_id < 4 && lane == 0) { tg_v[simd_id] = best_v; tg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float bv = tg_v[0]; uint bi = tg_i[0];
        for (uint s = 1; s < 4; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
        }
        out[tgpig] = ArgmaxPair{bv, bi};
    }
}

// Mode 3: Zero-Barrier 1-Row/SG Fused LM-Head Argmax (4 SGs/TG, lockstep X L1 broadcast!)
kernel void lmhead_argmax_q6_k_1r_4sg(
    device const TileQ6_K* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device ArgmaxPair* out [[buffer(2)]],
    constant LMHeadArgmaxParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint n_tiles = (p.N + 3) >> 2;
    const uint per_tg  = (n_tiles + n_tg - 1) / n_tg;
    const uint t_start = tgpig * per_tg;
    const uint t_end   = min(n_tiles, t_start + per_tg);

    float best_v = -INFINITY;
    uint  best_i = 0;

    for (uint tile_id = t_start; tile_id < t_end; ++tile_id) {
        device const TileQ6_K* w_tile = W + tile_id * p.n_k2;
        float acc = 0.0f;
        for (uint k2 = 0; k2 < p.n_k2; ++k2) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
            const float4 xs = (x0 + x1) + (x2 + x3);
            acc += dot_row_q6_k(w_tile[k2], simd_id, lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w));
        }
        const float v = simd_sum(acc);
        if (lane == 0) {
            const uint idx = tile_id * 4 + simd_id;
            if (idx < p.N && idx != p.forbid_id0 && idx != p.forbid_id1 && v > best_v) {
                best_v = v; best_i = idx;
            }
        }
    }

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    if (lane == 0) { tg_v[simd_id] = best_v; tg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float bv = tg_v[0]; uint bi = tg_i[0];
        for (uint s = 1; s < 4; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
        }
        out[tgpig] = ArgmaxPair{bv, bi};
    }
}

kernel void lmhead_argmax_q8_0_1r_4sg(
    device const TileQ8_0* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device ArgmaxPair* out [[buffer(2)]],
    constant LMHeadArgmaxParams& p [[buffer(3)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint n_tg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    const uint n_tiles = (p.N + 3) >> 2;
    const uint per_tg  = (n_tiles + n_tg - 1) / n_tg;
    const uint t_start = tgpig * per_tg;
    const uint t_end   = min(n_tiles, t_start + per_tg);

    float best_v = -INFINITY;
    uint  best_i = 0;

    for (uint tile_id = t_start; tile_id < t_end; ++tile_id) {
        device const TileQ8_0* w_tile = W + tile_id * p.n_k2;
        float acc = 0.0f;
        for (uint k2 = 0; k2 < p.n_k2; ++k2) {
            device const float4* xp = (device const float4*)(X + k2 * 512 + lane * 16);
            acc += dot_row_q8_0(w_tile[k2], simd_id, lane, xp[0], xp[1], xp[2], xp[3]);
        }
        const float v = simd_sum(acc);
        if (lane == 0) {
            const uint idx = tile_id * 4 + simd_id;
            if (idx < p.N && idx != p.forbid_id0 && idx != p.forbid_id1 && v > best_v) {
                best_v = v; best_i = idx;
            }
        }
    }

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    if (lane == 0) { tg_v[simd_id] = best_v; tg_i[simd_id] = best_i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float bv = tg_v[0]; uint bi = tg_i[0];
        for (uint s = 1; s < 4; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) { bv = tg_v[s]; bi = tg_i[s]; }
        }
        out[tgpig] = ArgmaxPair{bv, bi};
    }
}

// ============================================================================
// 9D. FP16-X Decode GEMVs (2x smaller X footprint: 5KB norm, 20KB gate fits L1!
//     Full FP32 accumulation -> zero overflow risk, supports SK up to 20 SGs!)
// ============================================================================

kernel void matvec_tile_q4_k_sk_f16x(
    device const TileQ4_K* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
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
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[20];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float4 v = (lane < n_sg) ? tg_sum[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0) store_tile4(Y, row_base, p.N, tot);
    }
}

kernel void matvec_tile_q6_k_sk_f16x(
    device const TileQ6_K* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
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
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[20];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float4 v = (lane < n_sg) ? tg_sum[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0) store_tile4(Y, row_base, p.N, tot);
    }
}

kernel void matvec_tile_q8_0_sk_f16x(
    device const TileQ8_0* W [[buffer(0)]],
    device const half* X [[buffer(1)]],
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
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        accum_tile_q8_0(w_tile[k2], lane, float4(xp[0]), float4(xp[1]), float4(xp[2]), float4(xp[3]), acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[20];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        const float4 v = (lane < n_sg) ? tg_sum[lane] : float4(0.0f);
        const float4 tot = float4(simd_sum(v.x), simd_sum(v.y), simd_sum(v.z), simd_sum(v.w));
        if (lane == 0) store_tile4(Y, row_base, p.N, tot);
    }
}

// Interleaved Gate+Up+GeGLU reading FP16 X and writing FP16 gate_buf (20 KB fits L1!)
kernel void matvec_interleaved_gate_up_geglu_q4_k_sk_f16x(
    device const TileQ4_K* W_gu [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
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
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        const half2 res = half2(gelu_tanh(tot.x) * tot.z, gelu_tanh(tot.y) * tot.w);
        if (row_base + 2 <= p.N) *(device half2*)(Y + row_base) = res;
        else Y[row_base] = res.x;
    }
}

kernel void matvec_interleaved_gate_up_geglu_q8_0_sk_f16x(
    device const TileQ8_0* W_gu [[buffer(0)]],
    device const half* X [[buffer(1)]],
    device half* Y [[buffer(2)]],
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
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        accum_tile_q8_0(w_tile[k2], lane, float4(xp[0]), float4(xp[1]), float4(xp[2]), float4(xp[3]), acc);
    }

    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        const half2 res = half2(gelu_tanh(tot.x) * tot.z, gelu_tanh(tot.y) * tot.w);
        if (row_base + 2 <= p.N) *(device half2*)(Y + row_base) = res;
        else Y[row_base] = res.x;
    }
}

// Fused QKV reading FP16 X
kernel void matvec_qkv_sk_f16x_q4k_q4k_q4k(
    device const TileQ4_K* Wq [[buffer(0)]], device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ4_K* Wv [[buffer(2)]], device const half* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]], device float* K_out [[buffer(5)]], device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    device const TileQ4_K* w_tile;
    device uchar* y_out;
    uint row_base, n_lim;
    bool is_v_direct = false;
    if (tgpig < tq) { w_tile = Wq + tgpig * p.n_k2; y_out = (device uchar*)Q_out; row_base = tgpig * 4; n_lim = p.N_q; }
    else if (tgpig < tq + tk) { const uint tl = tgpig - tq; w_tile = Wk + tl * p.n_k2; y_out = (device uchar*)K_out; row_base = tl * 4; n_lim = p.N_k; }
    else { const uint tl = tgpig - tq - tk; w_tile = Wv + tl * p.n_k2; y_out = V_out; row_base = tl * 4; n_lim = p.N_v; is_v_direct = (p.v_direct_f16 != 0); }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
        const float4 xs = (x0 + x1) + (x2 + x3);
        accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
    }
    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
    }
}

kernel void matvec_qkv_sk_f16x_q4k_q4k_q6k(
    device const TileQ4_K* Wq [[buffer(0)]], device const TileQ4_K* Wk [[buffer(1)]],
    device const TileQ6_K* Wv [[buffer(2)]], device const half* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]], device float* K_out [[buffer(5)]], device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    device uchar* y_out;
    uint row_base, n_lim;
    bool is_v_direct = false;
    if (tgpig < tq + tk) {
        device const TileQ4_K* w_tile = (tgpig < tq) ? (Wq + tgpig * p.n_k2) : (Wk + (tgpig - tq) * p.n_k2);
        y_out = (tgpig < tq) ? (device uchar*)Q_out : (device uchar*)K_out;
        row_base = (tgpig < tq) ? (tgpig * 4) : ((tgpig - tq) * 4);
        n_lim = (tgpig < tq) ? p.N_q : p.N_k;
        for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
            device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            accum_tile_q4_k(w_tile[k2], lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
        }
    } else {
        const uint tl = tgpig - tq - tk;
        device const TileQ6_K* w_tile = Wv + tl * p.n_k2;
        y_out = V_out; row_base = tl * 4; n_lim = p.N_v; is_v_direct = (p.v_direct_f16 != 0);
        for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
            device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
            const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
            const float4 xs = (x0 + x1) + (x2 + x3);
            accum_tile_q6_k(w_tile[k2], lane, x0, x1, x2, x3, (xs.x + xs.y) + (xs.z + xs.w), acc);
        }
    }
    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
    }
}

kernel void matvec_qkv_sk_f16x_q8_0_q8_0_q8_0(
    device const TileQ8_0* Wq [[buffer(0)]], device const TileQ8_0* Wk [[buffer(1)]],
    device const TileQ8_0* Wv [[buffer(2)]], device const half* X [[buffer(3)]],
    device float* Q_out [[buffer(4)]], device float* K_out [[buffer(5)]], device uchar* V_out [[buffer(6)]],
    constant FusedQKVParams& p [[buffer(7)]],
    uint tgpig [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]], uint n_sg [[simdgroups_per_threadgroup]])
{
    const uint tq = (p.N_q + 3) >> 2;
    const uint tk = (p.N_k + 3) >> 2;
    device const TileQ8_0* w_tile;
    device uchar* y_out;
    uint row_base, n_lim;
    bool is_v_direct = false;
    if (tgpig < tq) { w_tile = Wq + tgpig * p.n_k2; y_out = (device uchar*)Q_out; row_base = tgpig * 4; n_lim = p.N_q; }
    else if (tgpig < tq + tk) { const uint tl = tgpig - tq; w_tile = Wk + tl * p.n_k2; y_out = (device uchar*)K_out; row_base = tl * 4; n_lim = p.N_k; }
    else { const uint tl = tgpig - tq - tk; w_tile = Wv + tl * p.n_k2; y_out = V_out; row_base = tl * 4; n_lim = p.N_v; is_v_direct = (p.v_direct_f16 != 0); }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k2 = simd_id; k2 < p.n_k2; k2 += n_sg) {
        device const half4* xp = (device const half4*)(X + k2 * 512 + lane * 16);
        accum_tile_q8_0(w_tile[k2], lane, float4(xp[0]), float4(xp[1]), float4(xp[2]), float4(xp[3]), acc);
    }
    const float4 partial = float4(simd_sum(acc[0]), simd_sum(acc[1]), simd_sum(acc[2]), simd_sum(acc[3]));
    threadgroup float4 tg_sum[8];
    if (lane == 0) tg_sum[simd_id] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && lane == 0) {
        float4 tot = tg_sum[0];
        for (uint sg = 1; sg < n_sg; ++sg) tot += tg_sum[sg];
        store_qkv_tile4(y_out, row_base, n_lim, is_v_direct, p.pos, p.kv_stride_slots, tot);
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
    uint start_pos;
    uint kv_stride_slots;
    uint v_cache_mode; // 0=FP32 v_buf, 1=FP16 head-major V_cache, 2=Q8_0 head-major V_cache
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
          bool FusedGeGLU,
          int VCacheMode = 0>
static inline void matmul_mma_db_8x8_32x64x32_f16x_impl(
    device const TileT* W,
    device const half* X,
    device OutT* Y,
    uint M, uint N, uint K, uint n_k2,
    uint m_blk, uint n_blk,
    threadgroup uint4* shmem_raw,
    uint tid, uint lane, uint simd_id,
    uint v_start_pos = 0,
    uint v_kv_stride = 0)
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

    if (VCacheMode == 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g    = n0 + sg_n + lane;
        const uint hv     = n_g >> 8;
        const uint d_off  = n_g & 255;
        const uint m_base = m0 + sg_m;
        const uint m_cnt  = (m_base < M) ? min(16u, M - m_base) : 0u;
        device half* V_head = ((device half*)Y) + (ulong)hv * v_kv_stride * 256;
        for (uint r_loc = 0; r_loc < m_cnt; ++r_loc) {
            V_head[(ulong)(v_start_pos + m_base + r_loc) * 256 + d_off] = half(sg_out[r_loc * 32 + lane]);
        }
    } else if (VCacheMode == 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* sg_out = ((threadgroup float*)shmem_raw) + simd_id * (16 * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(mc[0][j], sg_out + j * 8,          32, 0, false);
            simdgroup_store(mc[1][j], sg_out + 8 * 32 + j * 8, 32, 0, false);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_g    = n0 + sg_n + lane;
        const uint hv     = n_g >> 8;
        const uint d_off  = n_g & 255;
        const uint sb     = d_off >> 5;
        const uint m_base = m0 + sg_m;
        const uint m_cnt  = (m_base < M) ? min(16u, M - m_base) : 0u;
        const ulong q_reg = (ulong)(N >> 8) * v_kv_stride * 256;
        device char* V_q  = ((device char*)Y) + (ulong)hv * v_kv_stride * 256;
        device half* V_s  = (device half*)(((device char*)Y) + q_reg) + (ulong)hv * v_kv_stride * 8;
        for (uint r_loc = 0; r_loc < m_cnt; ++r_loc) {
            const float val = sg_out[r_loc * 32 + lane];
            const float amax = simd_max(fabs(val));
            const half d = half(amax * (1.0f / 127.0f));
            const float id = (float(d) > 0.0f) ? (1.0f / float(d)) : 0.0f;
            const ulong pos_g = (ulong)(v_start_pos + m_base + r_loc);
            V_q[pos_g * 256 + d_off] = char(clamp(rint(val * id), -127.0f, 127.0f));
            if (lane == 0) {
                V_s[pos_g * 8 + sb] = d;
            }
        }
    } else if (FusedGeGLU) {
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

#define DEFINE_MMA_DB_8x8_32_QKV_SAME_KERNEL(KNAME, TILE_T, DEQ_FN) \
kernel void KNAME( \
    device const TILE_T* Wq [[buffer(0)]], \
    device const TILE_T* Wk [[buffer(1)]], \
    device const TILE_T* Wv [[buffer(2)]], \
    device const half* X [[buffer(3)]], \
    device float* Q_out [[buffer(4)]], \
    device float* K_out [[buffer(5)]], \
    device uchar* V_out [[buffer(6)]], \
    constant FusedQKVPrefillParams& p [[buffer(7)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup uint4 shmem_raw[12288/16]; \
    const uint bq = (p.N_q + 63) >> 6; \
    const uint bk = (p.N_k + 63) >> 6; \
    const uint nb = tgpig.y; \
    if (nb < bq) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TILE_T, DEQ_FN, float, false, 0>(Wq, X, Q_out, p.M, p.N_q, p.K, p.n_k2, tgpig.x, nb, shmem_raw, tid, lane, simd_id); \
    } else if (nb < bq + bk) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TILE_T, DEQ_FN, float, false, 0>(Wk, X, K_out, p.M, p.N_k, p.K, p.n_k2, tgpig.x, nb - bq, shmem_raw, tid, lane, simd_id); \
    } else if (p.v_cache_mode == 1) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TILE_T, DEQ_FN, half,  false, 1>(Wv, X, (device half*)V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id, p.start_pos, p.kv_stride_slots); \
    } else if (p.v_cache_mode == 2) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TILE_T, DEQ_FN, char,  false, 2>(Wv, X, (device char*)V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id, p.start_pos, p.kv_stride_slots); \
    } else { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TILE_T, DEQ_FN, float, false, 0>(Wv, X, (device float*)V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id); \
    } \
}

#define DEFINE_MMA_DB_8x8_32_QKV_MIXED_KERNEL(KNAME) \
kernel void KNAME( \
    device const TileQ4_K* Wq [[buffer(0)]], \
    device const TileQ4_K* Wk [[buffer(1)]], \
    device const TileQ6_K* Wv [[buffer(2)]], \
    device const half* X [[buffer(3)]], \
    device float* Q_out [[buffer(4)]], \
    device float* K_out [[buffer(5)]], \
    device uchar* V_out [[buffer(6)]], \
    constant FusedQKVPrefillParams& p [[buffer(7)]], \
    uint3 tgpig [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simd_id [[simdgroup_index_in_threadgroup]]) \
{ \
    threadgroup uint4 shmem_raw[12288/16]; \
    const uint bq = (p.N_q + 63) >> 6; \
    const uint bk = (p.N_k + 63) >> 6; \
    const uint nb = tgpig.y; \
    if (nb < bq) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TileQ4_K, dequant16_tile_q4_k, float, false, 0>(Wq, X, Q_out, p.M, p.N_q, p.K, p.n_k2, tgpig.x, nb, shmem_raw, tid, lane, simd_id); \
    } else if (nb < bq + bk) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TileQ4_K, dequant16_tile_q4_k, float, false, 0>(Wk, X, K_out, p.M, p.N_k, p.K, p.n_k2, tgpig.x, nb - bq, shmem_raw, tid, lane, simd_id); \
    } else if (p.v_cache_mode == 1) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TileQ6_K, dequant16_tile_q6_k, half,  false, 1>(Wv, X, (device half*)V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id, p.start_pos, p.kv_stride_slots); \
    } else if (p.v_cache_mode == 2) { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TileQ6_K, dequant16_tile_q6_k, char,  false, 2>(Wv, X, (device char*)V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id, p.start_pos, p.kv_stride_slots); \
    } else { \
        matmul_mma_db_8x8_32x64x32_f16x_impl<TileQ6_K, dequant16_tile_q6_k, float, false, 0>(Wv, X, (device float*)V_out, p.M, p.N_v, p.K, p.n_k2, tgpig.x, nb - bq - bk, shmem_raw, tid, lane, simd_id); \
    } \
}

DEFINE_MMA_DB_8x8_32_QKV_SAME_KERNEL(matmul_mma_db_8x8_32x64x32_qkv_q4k_q4k_q4k, TileQ4_K, dequant16_tile_q4_k)
DEFINE_MMA_DB_8x8_32_QKV_MIXED_KERNEL(matmul_mma_db_8x8_32x64x32_qkv_q4k_q4k_q6k)
DEFINE_MMA_DB_8x8_32_QKV_SAME_KERNEL(matmul_mma_db_8x8_32x64x32_qkv_q8_0_q8_0_q8_0, TileQ8_0, dequant16_tile_q8_0)
