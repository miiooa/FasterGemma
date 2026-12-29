#include "gemma3_model.hpp"
#include "metal_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <sys/mman.h>
#include <thread>
#include <vector>

namespace gemma {

namespace {

constexpr int kMaxPrefillChunk = 2048;
constexpr uint32_t kMaxAttnSplits = 64;
constexpr uint32_t kArgmaxGroups = 256;
constexpr uint32_t kMaxArgmaxGroups = 4096;
constexpr uint32_t kArgmaxAtomicBuckets = 256;
constexpr uint32_t kArgmaxAtomicStride  = 16; // 128-byte cache-line stride -> ZERO false sharing!
constexpr float kLog2E = 1.44269504088896340736f;

// ============================================================================
// Host-side Super-Tile Structs (exact byte-match with shaders/gemma3.metal)
// ============================================================================

struct HostTileQ8_0 {
    uint32_t qs[4][32][4]; // 2048 B
    uint16_t d[4][16];     //  128 B
};
static_assert(sizeof(HostTileQ8_0) == 2176, "HostTileQ8_0 must be 2176 bytes");

struct HostTileQ4_K {
    uint32_t qs[4][32][2]; // 1024 B
    uint8_t  sm[4][16][2]; //  128 B
    uint16_t dd[4][2][2];  //   32 B
};
static_assert(sizeof(HostTileQ4_K) == 1184, "HostTileQ4_K must be 1184 bytes");

struct HostTileQ6_K {
    uint32_t ql[4][32][2]; // 1024 B
    uint32_t qh[4][32];    //  512 B
    int8_t   sc[4][32];    //  128 B
    uint16_t d[4][2];      //   16 B
};
static_assert(sizeof(HostTileQ6_K) == 1680, "HostTileQ6_K must be 1680 bytes");

struct ArgmaxPair {
    float val;
    uint32_t idx;
};

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

inline size_t tile_byte_size(GGMLType type) {
    switch (type) {
        case GGMLType::Q8_0: return sizeof(HostTileQ8_0);
        case GGMLType::Q4_K: return sizeof(HostTileQ4_K);
        case GGMLType::Q6_K: return sizeof(HostTileQ6_K);
        default:             return 0;
    }
}

inline size_t repacked_tensor_bytes(GGMLType type, uint64_t ne0, uint64_t ne1) {
    const uint64_t n_tiles = (ne1 + 3) / 4;
    const uint64_t n_k2    = (ne0 + 511) / 512;
    return static_cast<size_t>(n_tiles * n_k2) * tile_byte_size(type);
}

inline size_t repacked_interleaved_gu_bytes(GGMLType type, uint64_t ne0, uint64_t ne1) {
    const uint64_t n_tiles = (ne1 + 1) / 2; // 2 gate rows + 2 up rows per 4-row tile
    const uint64_t n_k2    = (ne0 + 511) / 512;
    return static_cast<size_t>(n_tiles * n_k2) * tile_byte_size(type);
}

inline void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}

inline void repack_one_row_q8_0(const uint8_t* row_ptr, uint64_t nb, uint64_t k2,
                                HostTileQ8_0& out, uint64_t r) {
    for (uint64_t b = 0; b < 16; ++b) {
        const uint64_t ib = k2 * 16 + b;
        if (ib >= nb) {
            out.d[r][b] = 0;
            std::memset(out.qs[r][2 * b], 0, 32);
            continue;
        }
        const uint8_t* bp = row_ptr + ib * 34;
        std::memcpy(&out.d[r][b], bp, 2);
        std::memcpy(out.qs[r][2 * b],     bp + 2,      16);
        std::memcpy(out.qs[r][2 * b + 1], bp + 2 + 16, 16);
    }
}

inline void repack_one_row_q4_k(const uint8_t* row_ptr, uint64_t nb, uint64_t k2,
                                HostTileQ4_K& out, uint64_t r) {
    for (uint64_t blk = 0; blk < 2; ++blk) {
        const uint64_t ib = k2 * 2 + blk;
        if (ib >= nb) {
            out.dd[r][blk][0] = 0;
            out.dd[r][blk][1] = 0;
            std::memset(&out.sm[r][blk * 8], 0, 16);
            std::memset(&out.qs[r][blk * 16], 0, 128);
            continue;
        }
        const uint8_t* bp = row_ptr + ib * 144;
        std::memcpy(&out.dd[r][blk][0], bp, 4);
        const uint8_t* scales = bp + 4;
        const uint8_t* qs = bp + 16;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_host(2 * g + 0, scales, sc0, m0);
            get_scale_min_k4_host(2 * g + 1, scales, sc1, m1);
            out.sm[r][blk * 8 + 2 * g + 0][0] = sc0;
            out.sm[r][blk * 8 + 2 * g + 0][1] = m0;
            out.sm[r][blk * 8 + 2 * g + 1][0] = sc1;
            out.sm[r][blk * 8 + 2 * g + 1][1] = m1;

            const int sb0 = 2 * g;
            const int sb1 = 2 * g + 1;
            for (int h = 0; h < 2; ++h) {
                const uint8_t* src_q = qs + 32 * g + 16 * h;

                uint8_t* d0 = reinterpret_cast<uint8_t*>(out.qs[r][blk * 16 + sb0 * 2 + h]);
                for (int i = 0; i < 4; ++i) {
                    d0[i]     = (src_q[i]     & 0x0F) | ((src_q[i + 4]  & 0x0F) << 4);
                    d0[i + 4] = (src_q[i + 8] & 0x0F) | ((src_q[i + 12] & 0x0F) << 4);
                }

                uint8_t* d1 = reinterpret_cast<uint8_t*>(out.qs[r][blk * 16 + sb1 * 2 + h]);
                for (int i = 0; i < 4; ++i) {
                    d1[i]     = (src_q[i]     >> 4) | (src_q[i + 4]  & 0xF0);
                    d1[i + 4] = (src_q[i + 8] >> 4) | (src_q[i + 12] & 0xF0);
                }
            }
        }
    }
}

void repack_q8_0_range(const uint8_t* src, HostTileQ8_0* dst,
                       uint64_t K, uint64_t N,
                       uint64_t tile_begin, uint64_t tile_end) {
    const uint64_t nb = K / 32;
    const uint64_t n_k2 = (K + 511) / 512;
    const size_t row_bytes = static_cast<size_t>(nb) * 34;

    for (uint64_t tile = tile_begin; tile < tile_end; ++tile) {
        for (uint64_t k2 = 0; k2 < n_k2; ++k2) {
            HostTileQ8_0& out = dst[tile * n_k2 + k2];
            for (uint64_t r = 0; r < 4; ++r) {
                const uint64_t row = tile * 4 + r;
                if (row >= N) {
                    std::memset(out.qs[r], 0, sizeof(out.qs[r]));
                    std::memset(out.d[r], 0, sizeof(out.d[r]));
                    continue;
                }
                repack_one_row_q8_0(src + row * row_bytes, nb, k2, out, r);
            }
        }
    }
}

void repack_q4_k_range(const uint8_t* src, HostTileQ4_K* dst,
                       uint64_t K, uint64_t N,
                       uint64_t tile_begin, uint64_t tile_end) {
    const uint64_t nb = K / 256;
    const uint64_t n_k2 = (K + 511) / 512;
    const size_t row_bytes = static_cast<size_t>(nb) * 144;

    for (uint64_t tile = tile_begin; tile < tile_end; ++tile) {
        for (uint64_t k2 = 0; k2 < n_k2; ++k2) {
            HostTileQ4_K& out = dst[tile * n_k2 + k2];
            for (uint64_t r = 0; r < 4; ++r) {
                const uint64_t row = tile * 4 + r;
                if (row >= N) {
                    std::memset(out.qs[r], 0, sizeof(out.qs[r]));
                    std::memset(out.sm[r], 0, sizeof(out.sm[r]));
                    std::memset(out.dd[r], 0, sizeof(out.dd[r]));
                    continue;
                }
                repack_one_row_q4_k(src + row * row_bytes, nb, k2, out, r);
            }
        }
    }
}

void repack_q6_k_range(const uint8_t* src, HostTileQ6_K* dst,
                       uint64_t K, uint64_t N,
                       uint64_t tile_begin, uint64_t tile_end) {
    const uint64_t nb = K / 256;
    const uint64_t n_k2 = (K + 511) / 512;
    const size_t row_bytes = static_cast<size_t>(nb) * 210;

    uint8_t u[256];
    for (uint64_t tile = tile_begin; tile < tile_end; ++tile) {
        for (uint64_t k2 = 0; k2 < n_k2; ++k2) {
            HostTileQ6_K& out = dst[tile * n_k2 + k2];
            for (uint64_t r = 0; r < 4; ++r) {
                const uint64_t row = tile * 4 + r;
                if (row >= N) {
                    std::memset(out.ql[r], 0, sizeof(out.ql[r]));
                    std::memset(out.qh[r], 0, sizeof(out.qh[r]));
                    std::memset(out.sc[r], 0, sizeof(out.sc[r]));
                    std::memset(out.d[r], 0, sizeof(out.d[r]));
                    continue;
                }
                const uint8_t* row_ptr = src + row * row_bytes;
                for (uint64_t blk = 0; blk < 2; ++blk) {
                    const uint64_t ib = k2 * 2 + blk;
                    if (ib >= nb) {
                        out.d[r][blk] = 0;
                        std::memset(&out.sc[r][blk * 16], 0, 16);
                        std::memset(&out.ql[r][blk * 16], 0, 128);
                        std::memset(&out.qh[r][blk * 16], 0, 64);
                        continue;
                    }
                    const uint8_t* bp = row_ptr + ib * 210;
                    const uint8_t* ql_in = bp;
                    const uint8_t* qh_in = bp + 128;
                    const int8_t*  sc_in = reinterpret_cast<const int8_t*>(bp + 192);
                    std::memcpy(&out.d[r][blk], bp + 208, 2);
                    std::memcpy(&out.sc[r][blk * 16], sc_in, 16);

                    for (int h = 0; h < 2; ++h) {
                        const uint8_t* ql = ql_in + 64 * h;
                        const uint8_t* qh = qh_in + 32 * h;
                        for (int l = 0; l < 32; ++l) {
                            const uint8_t ql0 = ql[l];
                            const uint8_t ql1 = ql[l + 32];
                            const uint8_t qhv = qh[l];
                            u[128 * h + l +  0] = (ql0 & 0x0F) | (((qhv >> 0) & 3) << 4);
                            u[128 * h + l + 32] = (ql1 & 0x0F) | (((qhv >> 2) & 3) << 4);
                            u[128 * h + l + 64] = (ql0 >> 4)   | (((qhv >> 4) & 3) << 4);
                            u[128 * h + l + 96] = (ql1 >> 4)   | (((qhv >> 6) & 3) << 4);
                        }
                    }

                    for (int sb = 0; sb < 16; ++sb) {
                        const uint8_t* us = u + sb * 16;
                        const uint64_t lane = blk * 16 + sb;
                        uint8_t* ql_dst = reinterpret_cast<uint8_t*>(out.ql[r][lane]);
                        uint8_t* qh_dst = reinterpret_cast<uint8_t*>(&out.qh[r][lane]);
                        for (int i = 0; i < 4; ++i) {
                            ql_dst[i]     = (us[i]     & 0x0F) | ((us[i + 4]  & 0x0F) << 4);
                            ql_dst[i + 4] = (us[i + 8] & 0x0F) | ((us[i + 12] & 0x0F) << 4);
                            qh_dst[i]     = ((us[i]     >> 4) & 3)
                                          | (((us[i + 4]  >> 4) & 3) << 2)
                                          | (((us[i + 8]  >> 4) & 3) << 4)
                                          | (((us[i + 12] >> 4) & 3) << 6);
                        }
                    }
                }
            }
        }
    }
}

// Interleaved Gate+Up repacker: tile t holds [gate(2t), gate(2t+1), up(2t), up(2t+1)]
void repack_interleaved_gu_q4_k_range(const uint8_t* src_g, const uint8_t* src_u,
                                      HostTileQ4_K* dst,
                                      uint64_t K, uint64_t N,
                                      uint64_t tile_begin, uint64_t tile_end) {
    const uint64_t nb = K / 256;
    const uint64_t n_k2 = (K + 511) / 512;
    const size_t row_bytes = static_cast<size_t>(nb) * 144;

    for (uint64_t tile = tile_begin; tile < tile_end; ++tile) {
        for (uint64_t k2 = 0; k2 < n_k2; ++k2) {
            HostTileQ4_K& out = dst[tile * n_k2 + k2];
            for (uint64_t pair = 0; pair < 2; ++pair) {
                const uint64_t row = tile * 2 + pair;
                if (row >= N) {
                    std::memset(out.qs[pair],     0, sizeof(out.qs[pair]));
                    std::memset(out.sm[pair],     0, sizeof(out.sm[pair]));
                    std::memset(out.dd[pair],     0, sizeof(out.dd[pair]));
                    std::memset(out.qs[pair + 2], 0, sizeof(out.qs[pair + 2]));
                    std::memset(out.sm[pair + 2], 0, sizeof(out.sm[pair + 2]));
                    std::memset(out.dd[pair + 2], 0, sizeof(out.dd[pair + 2]));
                    continue;
                }
                repack_one_row_q4_k(src_g + row * row_bytes, nb, k2, out, pair);
                repack_one_row_q4_k(src_u + row * row_bytes, nb, k2, out, pair + 2);
            }
        }
    }
}

void repack_interleaved_gu_q8_0_range(const uint8_t* src_g, const uint8_t* src_u,
                                      HostTileQ8_0* dst,
                                      uint64_t K, uint64_t N,
                                      uint64_t tile_begin, uint64_t tile_end) {
    const uint64_t nb = K / 32;
    const uint64_t n_k2 = (K + 511) / 512;
    const size_t row_bytes = static_cast<size_t>(nb) * 34;

    for (uint64_t tile = tile_begin; tile < tile_end; ++tile) {
        for (uint64_t k2 = 0; k2 < n_k2; ++k2) {
            HostTileQ8_0& out = dst[tile * n_k2 + k2];
            for (uint64_t pair = 0; pair < 2; ++pair) {
                const uint64_t row = tile * 2 + pair;
                if (row >= N) {
                    std::memset(out.qs[pair],     0, sizeof(out.qs[pair]));
                    std::memset(out.d[pair],      0, sizeof(out.d[pair]));
                    std::memset(out.qs[pair + 2], 0, sizeof(out.qs[pair + 2]));
                    std::memset(out.d[pair + 2],  0, sizeof(out.d[pair + 2]));
                    continue;
                }
                repack_one_row_q8_0(src_g + row * row_bytes, nb, k2, out, pair);
                repack_one_row_q8_0(src_u + row * row_bytes, nb, k2, out, pair + 2);
            }
        }
    }
}

// ============================================================================
// Shader Parameter Structs (exact match to shaders/gemma3.metal)
// ============================================================================

struct EmbedParams {
    uint32_t n_tok;
    uint32_t K;
    uint32_t n_k2;
    float scale;
};

struct EmbedRMSNormParams {
    uint32_t n_tok;
    uint32_t K;
    uint32_t n_k2;
    float scale;
    float eps;
};

struct RMSNormParams {
    uint32_t D;
    float eps;
};

struct QKRopeKVParams {
    uint32_t start_pos;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t kv_stride_slots;
    uint32_t skip_v;
    uint32_t q_mode;
    float eps;
    float scale_log2e;
};

struct SplitKAttnParams {
    uint32_t pos;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t num_splits;
    uint32_t kv_stride_slots;
    float scale_log2e;
};

struct PrefillAttnParams {
    uint32_t start_pos;
    uint32_t n_tok;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t sliding_window;
    uint32_t kv_stride_slots;
    float scale_log2e;
};

struct MatmulParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t n_k2;
};

struct LMHeadArgmaxParams {
    uint32_t N;
    uint32_t K;
    uint32_t n_k2;
    uint32_t forbid_id0;
    uint32_t forbid_id1;
};

struct FusedQKVParams {
    uint32_t N_q;
    uint32_t N_k;
    uint32_t N_v;
    uint32_t K;
    uint32_t n_k2;
    uint32_t pos;
    uint32_t kv_stride_slots;
    uint32_t v_direct_f16;
};

struct FusedQKVPrefillParams {
    uint32_t M;
    uint32_t N_q;
    uint32_t N_k;
    uint32_t N_v;
    uint32_t K;
    uint32_t n_k2;
    uint32_t start_pos;
    uint32_t kv_stride_slots;
    uint32_t v_cache_mode;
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
    WeightRef ffn_gate_up; // interleaved 2-gate + 2-up Super-Tiles!
    WeightRef ffn_down;
    WeightRef post_ffw_norm;
};

struct RepackJob {
    const GGUFTensorInfo* info = nullptr;
    const GGUFTensorInfo* info2 = nullptr; // non-null for interleaved gate+up
    WeightRef* dst_ref = nullptr;
    uint8_t* dst_ptr = nullptr;
    uint64_t tile_begin = 0;
    uint64_t tile_end = 0;
};

// State-tracking compute command encoder wrapper:
// - Eliminates redundant setComputePipelineState / setBuffer calls across 34 layers
// - Uses cheap setBufferOffset when buffer handle matches (single weight/norm arena!)
// - Supports both setBytes and persistent 64 KB param_buf slab
struct FastEncoder {
    id<MTLComputeCommandEncoder> enc = nil;
    bool concurrent = false;
    bool use_param_buf = false;
    id<MTLBuffer> param_buf = nil;
    uint8_t* param_base = nullptr;
    size_t param_off = 0;
    size_t param_cap = 0;

    id<MTLComputePipelineState> cur_pso = nil;
    id<MTLBuffer> cur_buf[10] = {};
    size_t cur_off[10] = {};
    uint32_t dispatch_count = 0;

    void reset(id<MTLComputeCommandEncoder> e, bool conc, bool pbuf,
               id<MTLBuffer> pb, uint8_t* pbase, size_t pcap) {
        enc = e;
        concurrent = conc;
        use_param_buf = pbuf;
        param_buf = pb;
        param_base = pbase;
        param_off = 0;
        param_cap = pcap;
        cur_pso = nil;
        for (int i = 0; i < 10; ++i) {
            cur_buf[i] = nil;
            cur_off[i] = ~size_t(0);
        }
        dispatch_count = 0;
    }

    inline void set_pso(id<MTLComputePipelineState> pso) {
        if (cur_pso != pso) {
            [enc setComputePipelineState:pso];
            cur_pso = pso;
        }
    }

    inline void set_buf(id<MTLBuffer> b, size_t off, uint32_t idx) {
        if (cur_buf[idx] == b) {
            if (cur_off[idx] != off) {
                [enc setBufferOffset:off atIndex:idx];
                cur_off[idx] = off;
            }
        } else {
            [enc setBuffer:b offset:off atIndex:idx];
            cur_buf[idx] = b;
            cur_off[idx] = off;
        }
    }

    inline void set_params(const void* data, size_t len, uint32_t idx) {
        if (use_param_buf && param_off + len <= param_cap) {
            const size_t off = param_off;
            std::memcpy(param_base + off, data, len);
            param_off = (off + len + 15u) & ~size_t(15u);
            set_buf(param_buf, off, idx);
        } else {
            [enc setBytes:data length:len atIndex:idx];
            cur_buf[idx] = nil;
            cur_off[idx] = ~size_t(0);
        }
    }

    inline void dispatch(MTLSize grid, MTLSize tg) {
        if (concurrent && dispatch_count > 0) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        ++dispatch_count;
    }
};

} // namespace

struct Gemma3Model::Impl {
    MetalRuntime* runtime = nil;
    id residency_set = nil; // id<MTLResidencySet> on macOS 15+

    // Repacked unified weight arena(s), F32 norm buffer, and precomputed RoPE inv_freq
    std::vector<id<MTLBuffer>> weight_arenas;
    id<MTLBuffer> norm_weights_buf = nil;
    id<MTLBuffer> rope_inv_freq_local_buf = nil;
    id<MTLBuffer> rope_inv_freq_global_buf = nil;

    WeightRef token_embd;
    WeightRef output_norm;
    WeightRef output_weight; // tied to token_embd if absent
    std::vector<LayerWeights> layers;

    // Tunable dispatch geometry (can be overridden via env vars for fast sweeps)
    uint32_t sk_qkv = 5;   // Intra-TG Split-K for QKV (n_k2=5 -> 1 iter/SG!)
    uint32_t sk_o = 4;     // Intra-TG Split-K for O-proj (n_k2=4 -> 1 iter/SG!)
    uint32_t sk_down = 0;  // Auto: 5 for Q4_K_M, 10 for Q8_0 (override via GEMMA_SK_DOWN)
    uint32_t sk_gu = 5;    // Intra-TG Split-K for Gate+Up (n_k2=5 -> 1 iter/SG!)
    uint32_t sk_lm = 5;    // Intra-TG Split-K for LM head (n_k2=5 -> 1 iter/SG!)
    uint32_t nsg_gu = 1;   // SGs/TG when sk_gu == 1
    uint32_t nsg_lm = 1;   // SGs/TG for LM head when sk_lm == 0
    uint32_t mma_mode = 10; // 8=DB-8x8 64x64x32, 9=DB-8x8 32x64x32, 10=DB-8x8 hybrid(QKV/O=32,FFN=64), 11=DB-8x8(GU=64,rest=32)
    uint32_t fa_prefill = 5; // 0=gqa2, 1=FA2(BQ16), 2=FA2-D64(head-major,LKF), 5=FA2-sQ-D64(15KB,2-TG/core,LKF)
    uint32_t decode_attn_mode = 2; // 0=legacy splitk, 2=single_8tg + 2x-unrolled s1_nsg + s2_fast
    uint32_t decode_single_thresh = 64;
    uint32_t decode_single_nsg = 4;
    uint32_t decode_split_div = 64;
    uint32_t decode_nsg = 4;
    uint32_t enc_mode = 0;         // 0=MTLDispatchTypeSerial, 1=MTLDispatchTypeConcurrent + barriers
    uint32_t param_mode = 1;       // 0=setBytes, 1=persistent 64KB param_buf + setBufferOffset
    uint32_t use_unretained_cb = 1;// 1=commandBufferWithUnretainedReferences
    uint32_t use_private_mem = 1;  // 1=MTLStorageModePrivate for weights/KV/GPU scratch
    uint32_t use_residency_set = 1;// 1=MTLResidencySet on MTLCommandQueue (macOS 15+)
    uint32_t use_fcv = 1;          // 1=MTLFunctionConstantValues specialization for hot decode kernels
    uint32_t prefill_chunk = 2048;
    uint32_t stats_enabled = 0;
    uint32_t qk_fused_prefill = 1; // 1=token-centric fused QK-norm+RoPE+KV (n_tok>=64), 0=head-parallel
    uint32_t lm_mode = 1;      // 0=logits+argmax2stage, 1=fused sk5_atomic, 2=fused sk5_4t, 3=fused 1r_4sg
    uint32_t lm_tgs = 2048;    // grid size for lm_mode 2/3
    uint32_t qkv_mode = 0;     // 0=sk, 1=1r_4sg (zero-barrier)
    uint32_t o_mode = 0;       // 0=sk, 1=1r_4sg (zero-barrier)
    uint32_t gu_mode = 0;      // 0=sk, 1=2sg_nobar (zero-barrier)
    uint32_t down_mode = 0;    // 0=sk, 1=1r_4sg, 2=1r_8sg_sk2
    uint32_t norm_640 = 1;     // 1=zero-loop 640t decode norm, 0=128t
    uint32_t decode_f16x = 0;  // 1=FP16 activations for decode QKV/GU/Down, 0=FP32
    KVQuantType kv_quant = KVQuantType::FP16;
    uint32_t kv_stride_slots = 0;

    // Precompiled PSOs
    id<MTLComputePipelineState> pso_embed_q6_k = nil;
    id<MTLComputePipelineState> pso_embed_q8_0 = nil;
    id<MTLComputePipelineState> pso_embed_rmsnorm_q6_k_f32 = nil;
    id<MTLComputePipelineState> pso_embed_rmsnorm_q6_k_f16 = nil;
    id<MTLComputePipelineState> pso_embed_rmsnorm_q8_0_f32 = nil;
    id<MTLComputePipelineState> pso_embed_rmsnorm_q8_0_f16 = nil;
    id<MTLComputePipelineState> pso_embed_rmsnorm_q6_k_d2560 = nil;
    id<MTLComputePipelineState> pso_embed_rmsnorm_q8_0_d2560 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_rmsnorm_d2560_640t = nil;
    id<MTLComputePipelineState> pso_rmsnorm_d2560_640t_f16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm_f16 = nil;
    id<MTLComputePipelineState> pso_post_norm_add = nil;
    id<MTLComputePipelineState> pso_post_norm_add_rmsnorm = nil;
    id<MTLComputePipelineState> pso_post_norm_add_rmsnorm_d2560_640t = nil;
    id<MTLComputePipelineState> pso_post_norm_add_rmsnorm_d2560_640t_f16 = nil;
    id<MTLComputePipelineState> pso_post_norm_add_rmsnorm_f16 = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_f16_q32 = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_q8_q32 = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_f16_q16 = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_q8_q16 = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_prefill_f16 = nil;
    id<MTLComputePipelineState> pso_qk_rope_kv_prefill_q8 = nil;
    id<MTLComputePipelineState> pso_attn_splitk_s1_f16 = nil;
    id<MTLComputePipelineState> pso_attn_splitk_s1_q8 = nil;
    id<MTLComputePipelineState> pso_attn_splitk_s2 = nil;
    id<MTLComputePipelineState> pso_attn_single_8tg_f16 = nil;
    id<MTLComputePipelineState> pso_attn_single_8tg_q8 = nil;
    id<MTLComputePipelineState> pso_attn_splitk_s1_nsg_f16 = nil;
    id<MTLComputePipelineState> pso_attn_splitk_s1_nsg_q8 = nil;
    id<MTLComputePipelineState> pso_attn_splitk_s2_fast = nil;
    id<MTLComputePipelineState> pso_attn_prefill_gqa2_f16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_gqa2_q8 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_d64_f16kv_of16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_d64_f16kv_of32 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_d64_q8kv_of16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_d64_q8kv_of32 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_sq_d64_f16kv_of16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_sq_d64_f16kv_of32 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_sq_d64_q8kv_of16 = nil;
    id<MTLComputePipelineState> pso_attn_prefill_fa2_sq_d64_q8kv_of32 = nil;
    id<MTLComputePipelineState> pso_cast_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_argmax_stage1 = nil;
    id<MTLComputePipelineState> pso_argmax_stage2 = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0 = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k_sk = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k_sk = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0_sk = nil;
    id<MTLComputePipelineState> pso_matvec_o_q4_k_sk = nil;
    id<MTLComputePipelineState> pso_matvec_o_q6_k_sk = nil;
    id<MTLComputePipelineState> pso_matvec_o_q8_0_sk = nil;
    id<MTLComputePipelineState> pso_matvec_down_q4_k_sk = nil;
    id<MTLComputePipelineState> pso_matvec_down_q6_k_sk = nil;
    id<MTLComputePipelineState> pso_matvec_down_q8_0_sk = nil;
    id<MTLComputePipelineState> pso_qkv_sk_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_qkv_sk_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_qkv_sk_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_gu_geglu_q4_k_sk = nil;
    id<MTLComputePipelineState> pso_gu_geglu_q8_0_sk = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k_1r_4sg = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k_1r_4sg = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0_1r_4sg = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k_1r_8sg_sk2 = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k_1r_8sg_sk2 = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0_1r_8sg_sk2 = nil;
    id<MTLComputePipelineState> pso_qkv_1r_4sg_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_qkv_1r_4sg_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_qkv_1r_4sg_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_gu_geglu_2sg_q4_k = nil;
    id<MTLComputePipelineState> pso_gu_geglu_2sg_q8_0 = nil;
    id<MTLComputePipelineState> pso_lm_argmax_q6_k_sk5_atomic = nil;
    id<MTLComputePipelineState> pso_lm_argmax_q8_0_sk5_atomic = nil;
    id<MTLComputePipelineState> pso_lm_argmax_q6_k_sk5_4t = nil;
    id<MTLComputePipelineState> pso_lm_argmax_q8_0_sk5_4t = nil;
    id<MTLComputePipelineState> pso_lm_argmax_q6_k_1r_4sg = nil;
    id<MTLComputePipelineState> pso_lm_argmax_q8_0_1r_4sg = nil;
    id<MTLComputePipelineState> pso_matvec_q4_k_sk_f16x = nil;
    id<MTLComputePipelineState> pso_matvec_q6_k_sk_f16x = nil;
    id<MTLComputePipelineState> pso_matvec_q8_0_sk_f16x = nil;
    id<MTLComputePipelineState> pso_gu_geglu_q4_k_sk_f16x = nil;
    id<MTLComputePipelineState> pso_gu_geglu_q8_0_sk_f16x = nil;
    id<MTLComputePipelineState> pso_qkv_sk_f16x_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_qkv_sk_f16x_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_qkv_sk_f16x_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_matmul_q4_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q6_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_q8_0_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_gu_geglu_q4_k_m8 = nil;
    id<MTLComputePipelineState> pso_matmul_gu_geglu_q8_0_m8 = nil;
    id<MTLComputePipelineState> pso_mma_64x64x32_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_64x64x32_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_64x64x32_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_64x64x32_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_64x64x32_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_32x64x32_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_32x64x32_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_32x64x32_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_32x64x32_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_32x64x32_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_64x64x64_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_64x64x64_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_64x64x64_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_64x64x64_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_64x64x64_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_qkv_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_qkv_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_qkv_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_qkv_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_qkv_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_mma_db_32x64x32_qkv_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_qkv_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_qkv_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_mma_db_64x64x32_8sg_qkv_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_qkv_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_qkv_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_64x64x32_qkv_q8_0_q8_0_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_q6_k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_gu_geglu_q4_k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_gu_geglu_q8_0 = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_qkv_q4k_q4k_q4k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_qkv_q4k_q4k_q6k = nil;
    id<MTLComputePipelineState> pso_mma_db_8x8_32x64x32_qkv_q8_0_q8_0_q8_0 = nil;

    // Scratch buffers
    id<MTLBuffer> tokens_buf = nil;
    id<MTLBuffer> x_buf = nil;
    id<MTLBuffer> norm_buf = nil;
    id<MTLBuffer> x_f16_buf = nil;
    id<MTLBuffer> q_buf = nil;
    id<MTLBuffer> q_f16_buf = nil;
    id<MTLBuffer> k_buf = nil;
    id<MTLBuffer> v_buf = nil;
    id<MTLBuffer> attn_out_buf = nil;
    id<MTLBuffer> attn_partial_ml_buf = nil;
    id<MTLBuffer> attn_partial_o_buf = nil;
    id<MTLBuffer> proj_buf = nil;
    id<MTLBuffer> gate_buf = nil;
    id<MTLBuffer> logits_buf = nil;
    id<MTLBuffer> argmax_buf = nil;
    id<MTLBuffer> argmax_atomic_buf = nil;
    id<MTLBuffer> argmax_token_buf = nil; // 4-byte GPU argmax stage-2 output
    id<MTLBuffer> param_buf = nil;        // 64 KB persistent parameter slab
    uint8_t* param_base = nullptr;
    bool argmax_valid = false;
    bool argmax_used_atomic = false;
    uint32_t active_argmax_groups = kArgmaxGroups;

    // Async pipelined decode state + instrumentation
    id<MTLCommandBuffer> pending_cb = nil;
    int32_t pending_token_id = 0;
    int pending_pos = -1;
    uint32_t last_decode_dispatches = 0;
    uint32_t last_prefill_dispatches = 0;
    uint64_t decode_encode_ns_sum = 0;
    uint64_t decode_encode_calls = 0;

    // KV Cache per layer (FP16, [max_ctx, n_kv_heads, head_dim])
    std::vector<id<MTLBuffer>> k_cache;
    std::vector<id<MTLBuffer>> v_cache;

    // Prefix cache tracking
    std::vector<int32_t> cached_tokens;

    id<MTLComputePipelineState> matmul_pso(GGMLType t, uint32_t M, bool use_sk = false) const {
        if (M == 1) {
            if (use_sk) {
                switch (t) {
                    case GGMLType::Q4_K: return pso_matvec_q4_k_sk;
                    case GGMLType::Q6_K: return pso_matvec_q6_k_sk;
                    case GGMLType::Q8_0: return pso_matvec_q8_0_sk;
                    default: return nil;
                }
            } else {
                switch (t) {
                    case GGMLType::Q4_K: return pso_matvec_q4_k;
                    case GGMLType::Q6_K: return pso_matvec_q6_k;
                    case GGMLType::Q8_0: return pso_matvec_q8_0;
                    default: return nil;
                }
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

    void encode_matmul(FastEncoder& fe,
                       const WeightRef& w,
                       id<MTLBuffer> x_b, size_t x_off,
                       id<MTLBuffer> y_b, size_t y_off,
                       uint32_t M,
                       uint32_t sk_factor = 0,
                       uint32_t nsg_regular = 1,
                       id<MTLComputePipelineState> sk_pso_override = nil) {
        const uint32_t N = static_cast<uint32_t>(w.ne1);
        const uint32_t K = static_cast<uint32_t>(w.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        MatmulParams mp{M, N, K, n_k2};

        if (M == 1 && sk_factor > 0) {
            id<MTLComputePipelineState> pso = sk_pso_override ? sk_pso_override : matmul_pso(w.type, 1, true);
            const uint32_t n_tiles = (N + 3) / 4;
            const uint32_t eff_sk = std::min(sk_factor, std::min(20u, n_k2));
            fe.set_pso(pso);
            fe.set_buf(w.buf, w.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(y_b, y_off, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(32 * eff_sk, 1, 1));
        } else if (M == 1) {
            id<MTLComputePipelineState> pso = matmul_pso(w.type, 1, false);
            const uint32_t n_tiles = (N + 3) / 4;
            fe.set_pso(pso);
            fe.set_buf(w.buf, w.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(y_b, y_off, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake((n_tiles + nsg_regular - 1) / nsg_regular, 1, 1),
                        MTLSizeMake(32 * nsg_regular, 1, 1));
        } else if (M >= 8) {
            uint32_t kind = 0; // 0: 64x64x32 (128t), 1: 32x64x32 (128t), 2: 64x64x64 (256t)
            if (M <= 32 || mma_mode == 1) {
                kind = 1;
            } else if (mma_mode == 2) {
                kind = 2;
            } else if (mma_mode == 3) {
                kind = (N >= 2560) ? 2 : 1;
            } else {
                kind = 0;
            }

            id<MTLComputePipelineState> pso = nil;
            uint32_t bm = 64;
            uint32_t tg_threads = 128;
            if (kind == 0) {
                bm = 64; tg_threads = 128;
                switch (w.type) {
                    case GGMLType::Q4_K: pso = pso_mma_64x64x32_q4_k; break;
                    case GGMLType::Q6_K: pso = pso_mma_64x64x32_q6_k; break;
                    case GGMLType::Q8_0: pso = pso_mma_64x64x32_q8_0; break;
                    default: break;
                }
            } else if (kind == 1) {
                bm = 32; tg_threads = 128;
                switch (w.type) {
                    case GGMLType::Q4_K: pso = pso_mma_32x64x32_q4_k; break;
                    case GGMLType::Q6_K: pso = pso_mma_32x64x32_q6_k; break;
                    case GGMLType::Q8_0: pso = pso_mma_32x64x32_q8_0; break;
                    default: break;
                }
            } else {
                bm = 64; tg_threads = 256;
                switch (w.type) {
                    case GGMLType::Q4_K: pso = pso_mma_64x64x64_q4_k; break;
                    case GGMLType::Q6_K: pso = pso_mma_64x64x64_q6_k; break;
                    case GGMLType::Q8_0: pso = pso_mma_64x64x64_q8_0; break;
                    default: break;
                }
            }
            fe.set_pso(pso);
            fe.set_buf(w.buf, w.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(y_b, y_off, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake((M + bm - 1) / bm, (N + 63) / 64, 1),
                        MTLSizeMake(tg_threads, 1, 1));
        } else {
            id<MTLComputePipelineState> pso = matmul_pso(w.type, M, false);
            fe.set_pso(pso);
            fe.set_buf(w.buf, w.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(y_b, y_off, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake((N + 3) / 4, (M + 7) / 8, 1),
                        MTLSizeMake(128, 1, 1));
        }
    }

    void encode_matvec_decode(FastEncoder& fe,
                              const WeightRef& w,
                              id<MTLBuffer> x_b, size_t x_off,
                              id<MTLBuffer> y_b, size_t y_off,
                              uint32_t mode,
                              uint32_t sk_factor,
                              id<MTLComputePipelineState> fcv_sk_pso = nil) {
        const uint32_t N = static_cast<uint32_t>(w.ne1);
        const uint32_t K = static_cast<uint32_t>(w.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        const uint32_t n_tiles = (N + 3) / 4;
        MatmulParams mp{1, N, K, n_k2};
        if (mode == 1) {
            id<MTLComputePipelineState> pso = nil;
            switch (w.type) {
                case GGMLType::Q4_K: pso = pso_matvec_q4_k_1r_4sg; break;
                case GGMLType::Q6_K: pso = pso_matvec_q6_k_1r_4sg; break;
                case GGMLType::Q8_0: pso = pso_matvec_q8_0_1r_4sg; break;
                default: break;
            }
            fe.set_pso(pso);
            fe.set_buf(w.buf, w.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(y_b, y_off, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(128, 1, 1));
        } else if (mode == 2) {
            id<MTLComputePipelineState> pso = nil;
            switch (w.type) {
                case GGMLType::Q4_K: pso = pso_matvec_q4_k_1r_8sg_sk2; break;
                case GGMLType::Q6_K: pso = pso_matvec_q6_k_1r_8sg_sk2; break;
                case GGMLType::Q8_0: pso = pso_matvec_q8_0_1r_8sg_sk2; break;
                default: break;
            }
            fe.set_pso(pso);
            fe.set_buf(w.buf, w.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(y_b, y_off, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(256, 1, 1));
        } else {
            encode_matmul(fe, w, x_b, x_off, y_b, y_off, 1, sk_factor, 1, fcv_sk_pso);
        }
    }

    bool encode_fused_qkv(FastEncoder& fe,
                          const LayerWeights& lw,
                          id<MTLBuffer> x_b, size_t x_off,
                          id<MTLBuffer> v_cache_buf,
                          uint32_t pos) {
        id<MTLComputePipelineState> pso = nil;
        const bool use_1r = (qkv_mode == 1);
        if (lw.attn_q.type == GGMLType::Q4_K && lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q4_K) {
            pso = use_1r ? pso_qkv_1r_4sg_q4k_q4k_q4k : pso_qkv_sk_q4k_q4k_q4k;
        } else if (lw.attn_q.type == GGMLType::Q4_K && lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q6_K) {
            pso = use_1r ? pso_qkv_1r_4sg_q4k_q4k_q6k : pso_qkv_sk_q4k_q4k_q6k;
        } else if (lw.attn_q.type == GGMLType::Q8_0 && lw.attn_k.type == GGMLType::Q8_0 && lw.attn_v.type == GGMLType::Q8_0) {
            pso = use_1r ? pso_qkv_1r_4sg_q8_0_q8_0_q8_0 : pso_qkv_sk_q8_0_q8_0_q8_0;
        }

        if (!pso) {
            encode_matmul(fe, lw.attn_q, x_b, x_off, q_buf, 0, 1, sk_qkv);
            encode_matmul(fe, lw.attn_k, x_b, x_off, k_buf, 0, 1, sk_qkv);
            encode_matmul(fe, lw.attn_v, x_b, x_off, v_buf, 0, 1, sk_qkv);
            return false;
        }

        const uint32_t Nq = static_cast<uint32_t>(lw.attn_q.ne1);
        const uint32_t Nk = static_cast<uint32_t>(lw.attn_k.ne1);
        const uint32_t Nv = static_cast<uint32_t>(lw.attn_v.ne1);
        const uint32_t K  = static_cast<uint32_t>(lw.attn_q.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        const bool direct_v = (kv_quant == KVQuantType::FP16);
        FusedQKVParams fp{Nq, Nk, Nv, K, n_k2, pos, kv_stride_slots, direct_v ? 1u : 0u};

        const uint32_t total_tiles = (Nq + 3) / 4 + (Nk + 3) / 4 + (Nv + 3) / 4;
        const uint32_t tg_threads = use_1r ? 128u : (32u * std::min(sk_qkv, std::min(8u, n_k2)));

        fe.set_pso(pso);
        fe.set_buf(lw.attn_q.buf, lw.attn_q.offset, 0);
        fe.set_buf(lw.attn_k.buf, lw.attn_k.offset, 1);
        fe.set_buf(lw.attn_v.buf, lw.attn_v.offset, 2);
        fe.set_buf(x_b, x_off, 3);
        fe.set_buf(q_buf, 0, 4);
        fe.set_buf(k_buf, 0, 5);
        fe.set_buf(direct_v ? v_cache_buf : v_buf, 0, 6);
        fe.set_params(&fp, sizeof(fp), 7);
        fe.dispatch(MTLSizeMake(total_tiles, 1, 1), MTLSizeMake(tg_threads, 1, 1));
        return direct_v;
    }

    void encode_interleaved_gate_up_geglu(FastEncoder& fe,
                                          const LayerWeights& lw,
                                          id<MTLBuffer> x_b, size_t x_off,
                                          uint32_t M) {
        const uint32_t N = static_cast<uint32_t>(lw.ffn_gate_up.ne1);
        const uint32_t K = static_cast<uint32_t>(lw.ffn_gate_up.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        MatmulParams mp{M, N, K, n_k2};
        const uint32_t n_tiles = (N + 1) / 2;

        if (M == 1 && gu_mode == 1) {
            id<MTLComputePipelineState> pso = (lw.ffn_gate_up.type == GGMLType::Q4_K)
                                              ? pso_gu_geglu_2sg_q4_k : pso_gu_geglu_2sg_q8_0;
            constexpr uint32_t nsg = 4; // 128t/TG = 2 tiles/TG, ZERO barriers!
            fe.set_pso(pso);
            fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(gate_buf, 0, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake((N + nsg - 1) / nsg, 1, 1), MTLSizeMake(32 * nsg, 1, 1));
        } else if (M == 1 && sk_gu > 1) {
            id<MTLComputePipelineState> pso = (lw.ffn_gate_up.type == GGMLType::Q4_K)
                                              ? pso_gu_geglu_q4_k_sk : pso_gu_geglu_q8_0_sk;
            const uint32_t eff_sk = std::min(sk_gu, std::min(8u, n_k2));
            fe.set_pso(pso);
            fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(gate_buf, 0, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(32 * eff_sk, 1, 1));
        } else if (M == 1) {
            id<MTLComputePipelineState> pso = (lw.ffn_gate_up.type == GGMLType::Q4_K)
                                              ? pso_gu_geglu_q4_k : pso_gu_geglu_q8_0;
            fe.set_pso(pso);
            fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(gate_buf, 0, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake((n_tiles + nsg_gu - 1) / nsg_gu, 1, 1),
                        MTLSizeMake(32 * nsg_gu, 1, 1));
        } else if (M >= 8) {
            uint32_t kind = 0; // 0: 64x64x32, 1: 32x64x32, 2: 64x64x64
            if (M <= 32 || mma_mode == 1) {
                kind = 1;
            } else if (mma_mode == 2 || mma_mode == 3) {
                kind = 2;
            } else {
                kind = 0;
            }
            id<MTLComputePipelineState> pso = nil;
            uint32_t bm = 64;
            uint32_t tg_threads = 128;
            const bool is_q4k = (lw.ffn_gate_up.type == GGMLType::Q4_K);
            if (kind == 0) {
                bm = 64; tg_threads = 128;
                pso = is_q4k ? pso_mma_64x64x32_gu_geglu_q4_k : pso_mma_64x64x32_gu_geglu_q8_0;
            } else if (kind == 1) {
                bm = 32; tg_threads = 128;
                pso = is_q4k ? pso_mma_32x64x32_gu_geglu_q4_k : pso_mma_32x64x32_gu_geglu_q8_0;
            } else {
                bm = 64; tg_threads = 256;
                pso = is_q4k ? pso_mma_64x64x64_gu_geglu_q4_k : pso_mma_64x64x64_gu_geglu_q8_0;
            }
            fe.set_pso(pso);
            fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(gate_buf, 0, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake((M + bm - 1) / bm, (N + 31) / 32, 1),
                        MTLSizeMake(tg_threads, 1, 1));
        } else {
            id<MTLComputePipelineState> pso = (lw.ffn_gate_up.type == GGMLType::Q4_K)
                                              ? pso_matmul_gu_geglu_q4_k_m8
                                              : pso_matmul_gu_geglu_q8_0_m8;
            fe.set_pso(pso);
            fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
            fe.set_buf(x_b, x_off, 1);
            fe.set_buf(gate_buf, 0, 2);
            fe.set_params(&mp, sizeof(mp), 3);
            fe.dispatch(MTLSizeMake(n_tiles, (M + 7) / 8, 1), MTLSizeMake(128, 1, 1));
        }
    }

    void encode_cast_f32_to_f16(FastEncoder& fe,
                                id<MTLBuffer> src, size_t src_off,
                                id<MTLBuffer> dst, size_t dst_off,
                                uint32_t n_elems) {
        const uint32_t n4 = n_elems >> 2;
        fe.set_pso(pso_cast_f32_to_f16);
        fe.set_buf(src, src_off, 0);
        fe.set_buf(dst, dst_off, 1);
        fe.set_params(&n4, sizeof(n4), 2);
        fe.dispatch(MTLSizeMake((n4 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void encode_matmul_db_f16x(FastEncoder& fe,
                               const WeightRef& w,
                               id<MTLBuffer> x_f16_b, size_t x_off,
                               id<MTLBuffer> y_b, size_t y_off,
                               uint32_t M,
                               bool prefer_32m = false) {
        const uint32_t N = static_cast<uint32_t>(w.ne1);
        const uint32_t K = static_cast<uint32_t>(w.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        MatmulParams mp{M, N, K, n_k2};

        const bool use_8x8 = (mma_mode >= 8);
        const bool use_32m = (M <= 32) || (mma_mode == 5) || (mma_mode == 9)
                          || ((mma_mode == 6 || mma_mode == 10) && prefer_32m)
                          || (mma_mode == 11);
        const bool use_8sg = (!use_32m) && (mma_mode == 7);
        const uint32_t bm = use_32m ? 32u : 64u;
        const uint32_t tg_threads = use_8sg ? 256u : 128u;
        id<MTLComputePipelineState> pso = nil;
        if (use_8x8) {
            if (use_32m) {
                switch (w.type) {
                    case GGMLType::Q4_K: pso = pso_mma_db_8x8_32x64x32_q4_k; break;
                    case GGMLType::Q6_K: pso = pso_mma_db_8x8_32x64x32_q6_k; break;
                    case GGMLType::Q8_0: pso = pso_mma_db_8x8_32x64x32_q8_0; break;
                    default: break;
                }
            } else {
                switch (w.type) {
                    case GGMLType::Q4_K: pso = pso_mma_db_8x8_64x64x32_q4_k; break;
                    case GGMLType::Q6_K: pso = pso_mma_db_8x8_64x64x32_q6_k; break;
                    case GGMLType::Q8_0: pso = pso_mma_db_8x8_64x64x32_q8_0; break;
                    default: break;
                }
            }
        } else if (use_32m) {
            switch (w.type) {
                case GGMLType::Q4_K: pso = pso_mma_db_32x64x32_q4_k; break;
                case GGMLType::Q6_K: pso = pso_mma_db_32x64x32_q6_k; break;
                case GGMLType::Q8_0: pso = pso_mma_db_32x64x32_q8_0; break;
                default: break;
            }
        } else if (use_8sg) {
            switch (w.type) {
                case GGMLType::Q4_K: pso = pso_mma_db_64x64x32_8sg_q4_k; break;
                case GGMLType::Q6_K: pso = pso_mma_db_64x64x32_8sg_q6_k; break;
                case GGMLType::Q8_0: pso = pso_mma_db_64x64x32_8sg_q8_0; break;
                default: break;
            }
        } else {
            switch (w.type) {
                case GGMLType::Q4_K: pso = pso_mma_db_64x64x32_q4_k; break;
                case GGMLType::Q6_K: pso = pso_mma_db_64x64x32_q6_k; break;
                case GGMLType::Q8_0: pso = pso_mma_db_64x64x32_q8_0; break;
                default: break;
            }
        }
        fe.set_pso(pso);
        fe.set_buf(w.buf, w.offset, 0);
        fe.set_buf(x_f16_b, x_off, 1);
        fe.set_buf(y_b, y_off, 2);
        fe.set_params(&mp, sizeof(mp), 3);
        fe.dispatch(MTLSizeMake((M + bm - 1) / bm, (N + 63) / 64, 1),
                    MTLSizeMake(tg_threads, 1, 1));
    }

    bool encode_fused_qkv_prefill_f16x(FastEncoder& fe,
                                       const LayerWeights& lw,
                                       id<MTLBuffer> x_f16_b, size_t x_off,
                                       id<MTLBuffer> v_cache_buf,
                                       uint32_t start_pos,
                                       uint32_t M) {
        const bool use_8x8 = (mma_mode >= 8);
        const bool use_32m = (M <= 32) || (mma_mode == 5) || (mma_mode == 6) || (mma_mode == 9) || (mma_mode == 10) || (mma_mode == 11);
        const bool use_8sg = (!use_32m) && (mma_mode == 7);
        const uint32_t bm = use_32m ? 32u : 64u;
        const uint32_t tg_threads = use_8sg ? 256u : 128u;
        id<MTLComputePipelineState> pso = nil;
        if (lw.attn_q.type == GGMLType::Q4_K && lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q4_K) {
            pso = use_8x8
                ? (use_32m ? pso_mma_db_8x8_32x64x32_qkv_q4k_q4k_q4k : pso_mma_db_8x8_64x64x32_qkv_q4k_q4k_q4k)
                : (use_32m ? pso_mma_db_32x64x32_qkv_q4k_q4k_q4k
                           : (use_8sg ? pso_mma_db_64x64x32_8sg_qkv_q4k_q4k_q4k : pso_mma_db_64x64x32_qkv_q4k_q4k_q4k));
        } else if (lw.attn_q.type == GGMLType::Q4_K && lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q6_K) {
            pso = use_8x8
                ? (use_32m ? pso_mma_db_8x8_32x64x32_qkv_q4k_q4k_q6k : pso_mma_db_8x8_64x64x32_qkv_q4k_q4k_q6k)
                : (use_32m ? pso_mma_db_32x64x32_qkv_q4k_q4k_q6k
                           : (use_8sg ? pso_mma_db_64x64x32_8sg_qkv_q4k_q4k_q6k : pso_mma_db_64x64x32_qkv_q4k_q4k_q6k));
        } else if (lw.attn_q.type == GGMLType::Q8_0 && lw.attn_k.type == GGMLType::Q8_0 && lw.attn_v.type == GGMLType::Q8_0) {
            pso = use_8x8
                ? (use_32m ? pso_mma_db_8x8_32x64x32_qkv_q8_0_q8_0_q8_0 : pso_mma_db_8x8_64x64x32_qkv_q8_0_q8_0_q8_0)
                : (use_32m ? pso_mma_db_32x64x32_qkv_q8_0_q8_0_q8_0
                           : (use_8sg ? pso_mma_db_64x64x32_8sg_qkv_q8_0_q8_0_q8_0 : pso_mma_db_64x64x32_qkv_q8_0_q8_0_q8_0));
        }
        if (!pso) {
            encode_matmul_db_f16x(fe, lw.attn_q, x_f16_b, x_off, q_buf, 0, M, true);
            encode_matmul_db_f16x(fe, lw.attn_k, x_f16_b, x_off, k_buf, 0, M, true);
            encode_matmul_db_f16x(fe, lw.attn_v, x_f16_b, x_off, v_buf, 0, M, true);
            return false;
        }
        const uint32_t Nq = static_cast<uint32_t>(lw.attn_q.ne1);
        const uint32_t Nk = static_cast<uint32_t>(lw.attn_k.ne1);
        const uint32_t Nv = static_cast<uint32_t>(lw.attn_v.ne1);
        const uint32_t K  = static_cast<uint32_t>(lw.attn_q.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        const bool direct_v = (use_8x8 && use_32m);
        const uint32_t v_mode = direct_v ? ((kv_quant == KVQuantType::Q8_0) ? 2u : 1u) : 0u;
        FusedQKVPrefillParams fp{M, Nq, Nk, Nv, K, n_k2, start_pos, kv_stride_slots, v_mode};
        const uint32_t total_n_blks = (Nq + 63) / 64 + (Nk + 63) / 64 + (Nv + 63) / 64;

        fe.set_pso(pso);
        fe.set_buf(lw.attn_q.buf, lw.attn_q.offset, 0);
        fe.set_buf(lw.attn_k.buf, lw.attn_k.offset, 1);
        fe.set_buf(lw.attn_v.buf, lw.attn_v.offset, 2);
        fe.set_buf(x_f16_b, x_off, 3);
        fe.set_buf(q_buf, 0, 4);
        fe.set_buf(k_buf, 0, 5);
        fe.set_buf(direct_v ? v_cache_buf : v_buf, 0, 6);
        fe.set_params(&fp, sizeof(fp), 7);
        fe.dispatch(MTLSizeMake((M + bm - 1) / bm, total_n_blks, 1),
                    MTLSizeMake(tg_threads, 1, 1));
        return direct_v;
    }

    void encode_gu_geglu_db_f16x(FastEncoder& fe,
                                 const LayerWeights& lw,
                                 id<MTLBuffer> x_f16_b, size_t x_off,
                                 id<MTLBuffer> y_f16_b,
                                 uint32_t M) {
        const uint32_t N = static_cast<uint32_t>(lw.ffn_gate_up.ne1);
        const uint32_t K = static_cast<uint32_t>(lw.ffn_gate_up.ne0);
        const uint32_t n_k2 = (K + 511) / 512;
        MatmulParams mp{M, N, K, n_k2};
        const bool use_8x8 = (mma_mode >= 8);
        const bool use_32m = (M <= 32) || (mma_mode == 5) || (mma_mode == 9);
        const bool use_8sg = (!use_32m) && (mma_mode == 7);
        const uint32_t bm = use_32m ? 32u : 64u;
        const uint32_t tg_threads = use_8sg ? 256u : 128u;
        const bool is_q4k = (lw.ffn_gate_up.type == GGMLType::Q4_K);
        id<MTLComputePipelineState> pso = use_8x8
            ? (use_32m
                ? (is_q4k ? pso_mma_db_8x8_32x64x32_gu_geglu_q4_k : pso_mma_db_8x8_32x64x32_gu_geglu_q8_0)
                : (is_q4k ? pso_mma_db_8x8_64x64x32_gu_geglu_q4_k : pso_mma_db_8x8_64x64x32_gu_geglu_q8_0))
            : (use_32m
                ? (is_q4k ? pso_mma_db_32x64x32_gu_geglu_q4_k : pso_mma_db_32x64x32_gu_geglu_q8_0)
                : (use_8sg
                    ? (is_q4k ? pso_mma_db_64x64x32_8sg_gu_geglu_q4_k : pso_mma_db_64x64x32_8sg_gu_geglu_q8_0)
                    : (is_q4k ? pso_mma_db_64x64x32_gu_geglu_q4_k : pso_mma_db_64x64x32_gu_geglu_q8_0)));

        fe.set_pso(pso);
        fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
        fe.set_buf(x_f16_b, x_off, 1);
        fe.set_buf(y_f16_b, 0, 2);
        fe.set_params(&mp, sizeof(mp), 3);
        fe.dispatch(MTLSizeMake((M + bm - 1) / bm, (N + 31) / 32, 1),
                    MTLSizeMake(tg_threads, 1, 1));
    }

    bool wait_pending_cb() {
        if (!pending_cb) return true;
        id<MTLCommandBuffer> cb = pending_cb;
        pending_cb = nil;
        [cb waitUntilCompleted];
        if (cb.error) {
            std::fprintf(stderr, "[Metal Error] Async CommandBuffer failed: %s\n",
                         cb.error.localizedDescription.UTF8String);
            cached_tokens.clear();
            pending_pos = -1;
            return false;
        }
        if (pending_pos >= 0) {
            const size_t p = static_cast<size_t>(pending_pos);
            if (p == cached_tokens.size()) {
                cached_tokens.push_back(pending_token_id);
            } else if (p < cached_tokens.size()) {
                cached_tokens.resize(p);
                cached_tokens.push_back(pending_token_id);
            }
            pending_pos = -1;
        }
        return true;
    }

    // Run a single forward chunk [start_pos .. start_pos + n_tok - 1] inside ONE
    // MTLCommandBuffer + ONE FastEncoder (when !prof).
    bool run_chunk(const Gemma3Config& cfg,
                   const int32_t* tok_ids,
                   uint32_t n_tok,
                   uint32_t start_pos,
                   bool compute_logits,
                   bool greedy_only = false,
                   int32_t forbid_eog0 = -1,
                   int32_t forbid_eog1 = -1,
                   bool async_submit = false) {
        @autoreleasepool {
            if (!wait_pending_cb()) return false;
            std::memcpy(tokens_buf.contents, tok_ids, n_tok * sizeof(int32_t));
            argmax_valid = false;
            argmax_used_atomic = false;
            const bool use_fused_lm_argmax = compute_logits && greedy_only && (lm_mode > 0)
                                          && (output_weight.type == GGMLType::Q6_K || output_weight.type == GGMLType::Q8_0);
            if (use_fused_lm_argmax && lm_mode == 1) {
                std::memset(argmax_atomic_buf.contents, 0, kArgmaxAtomicBuckets * kArgmaxAtomicStride * sizeof(uint64_t));
            }

            const bool prof = runtime->profile_enabled();
            const bool do_async = async_submit && !prof;
            id<MTLCommandQueue> queue = runtime->impl()->queue;
            id<MTLCommandBuffer> cb = nil;
            FastEncoder fe;
            uint32_t total_dispatches = 0;

            auto t_enc_start = std::chrono::steady_clock::now();

            auto begin_stage = [&]() {
                if (prof || !cb) {
                    cb = (use_unretained_cb && !prof)
                         ? [queue commandBufferWithUnretainedReferences]
                         : [queue commandBuffer];
                    id<MTLComputeCommandEncoder> e = (enc_mode == 1 && !prof)
                        ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                        : [cb computeCommandEncoder];
                    fe.reset(e, (enc_mode == 1 && !prof), (param_mode == 1 && !prof),
                             param_buf, param_base, 65536);
                }
            };
            auto end_stage = [&](const char* tag) {
                if (prof) {
                    total_dispatches += fe.dispatch_count;
                    [fe.enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (ms < 0.0) ms = 0.0;
                    runtime->record_profile(tag, ms);
                    cb = nil;
                    fe.enc = nil;
                }
            };

            const uint32_t H = static_cast<uint32_t>(cfg.hidden_size);
            const uint32_t NH = static_cast<uint32_t>(cfg.n_heads);
            const uint32_t NKV = static_cast<uint32_t>(cfg.n_kv_heads);
            const uint32_t HD = static_cast<uint32_t>(cfg.head_dim);
            const bool use_db_f16x = (mma_mode >= 4);
            const bool dec_f16x = (n_tok == 1 && H == 2560 && decode_f16x != 0);

            // 1. Fused Token Embedding Lookup + Scale + Initial Layer 0 RMSNorm (1 dispatch for BOTH decode & prefill!)
            begin_stage();
            {
                const uint32_t n_k2 = (H + 511) / 512;
                const bool out_f16 = (use_db_f16x && n_tok >= 8) || dec_f16x;
                EmbedRMSNormParams ep{n_tok, H, n_k2, std::sqrt(static_cast<float>(H)), cfg.rms_norm_eps};
                id<MTLComputePipelineState> pso = nil;
                if (token_embd.type == GGMLType::Q6_K) {
                    pso = out_f16 ? pso_embed_rmsnorm_q6_k_f16 : pso_embed_rmsnorm_q6_k_f32;
                } else {
                    pso = out_f16 ? pso_embed_rmsnorm_q8_0_f16 : pso_embed_rmsnorm_q8_0_f32;
                }
                fe.set_pso(pso);
                fe.set_buf(token_embd.buf, token_embd.offset, 0);
                fe.set_buf(tokens_buf, 0, 1);
                fe.set_buf(x_buf, 0, 2);
                fe.set_buf(layers[0].attn_norm.buf, layers[0].attn_norm.offset, 3);
                fe.set_buf(out_f16 ? x_f16_buf : norm_buf, 0, 4);
                fe.set_params(&ep, sizeof(ep), 5);
                fe.dispatch(MTLSizeMake(n_tok, 1, 1), MTLSizeMake(32 * n_k2, 1, 1));
            }
            end_stage("01_embed_rmsnorm");

            // 2. Transformer Layers (0..33)
            for (int il = 0; il < cfg.n_layers; ++il) {
                const auto& lw = layers[il];
                const bool is_global = cfg.is_global_layer(il);

                // 2a. Q, K, V Projections (Fused + Direct Head-Major V_cache Write!)
                bool v_written_directly = false;
                if (n_tok == 1 && dec_f16x) {
                    begin_stage();
                    id<MTLComputePipelineState> pso = nil;
                    if (lw.attn_q.type == GGMLType::Q4_K && lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q4_K)
                        pso = pso_qkv_sk_f16x_q4k_q4k_q4k;
                    else if (lw.attn_q.type == GGMLType::Q4_K && lw.attn_k.type == GGMLType::Q4_K && lw.attn_v.type == GGMLType::Q6_K)
                        pso = pso_qkv_sk_f16x_q4k_q4k_q6k;
                    else if (lw.attn_q.type == GGMLType::Q8_0 && lw.attn_k.type == GGMLType::Q8_0 && lw.attn_v.type == GGMLType::Q8_0)
                        pso = pso_qkv_sk_f16x_q8_0_q8_0_q8_0;
                    const uint32_t Nq = static_cast<uint32_t>(lw.attn_q.ne1);
                    const uint32_t Nk = static_cast<uint32_t>(lw.attn_k.ne1);
                    const uint32_t Nv = static_cast<uint32_t>(lw.attn_v.ne1);
                    const uint32_t K  = static_cast<uint32_t>(lw.attn_q.ne0);
                    const uint32_t n_k2 = (K + 511) / 512;
                    const bool direct_v = (kv_quant == KVQuantType::FP16);
                    FusedQKVParams fp{Nq, Nk, Nv, K, n_k2, start_pos, kv_stride_slots, direct_v ? 1u : 0u};
                    const uint32_t total_tiles = (Nq + 3) / 4 + (Nk + 3) / 4 + (Nv + 3) / 4;
                    const uint32_t eff_sk = std::min(sk_qkv, std::min(8u, n_k2));
                    fe.set_pso(pso);
                    fe.set_buf(lw.attn_q.buf, lw.attn_q.offset, 0);
                    fe.set_buf(lw.attn_k.buf, lw.attn_k.offset, 1);
                    fe.set_buf(lw.attn_v.buf, lw.attn_v.offset, 2);
                    fe.set_buf(x_f16_buf, 0, 3);
                    fe.set_buf(q_buf, 0, 4);
                    fe.set_buf(k_buf, 0, 5);
                    fe.set_buf(direct_v ? v_cache[il] : v_buf, 0, 6);
                    fe.set_params(&fp, sizeof(fp), 7);
                    fe.dispatch(MTLSizeMake(total_tiles, 1, 1), MTLSizeMake(32 * eff_sk, 1, 1));
                    v_written_directly = direct_v;
                    end_stage("03_qkv_fused");
                } else if (n_tok == 1) {
                    begin_stage();
                    v_written_directly = encode_fused_qkv(fe, lw, norm_buf, 0, v_cache[il], start_pos);
                    end_stage("03_qkv_fused");
                } else if (use_db_f16x && n_tok >= 8) {
                    begin_stage();
                    v_written_directly = encode_fused_qkv_prefill_f16x(fe, lw, x_f16_buf, 0, v_cache[il], start_pos, n_tok);
                    end_stage("03_qkv_fused_mma");
                } else {
                    begin_stage();
                    encode_matmul(fe, lw.attn_q, norm_buf, 0, q_buf, 0, n_tok);
                    end_stage("03_q_proj");

                    begin_stage();
                    encode_matmul(fe, lw.attn_k, norm_buf, 0, k_buf, 0, n_tok);
                    end_stage("04_k_proj");

                    begin_stage();
                    encode_matmul(fe, lw.attn_v, norm_buf, 0, v_buf, 0, n_tok);
                    end_stage("05_v_proj");
                }

                const bool is_q8_kv = (kv_quant == KVQuantType::Q8_0);
                const bool last_layer_skip = !compute_logits && (il == cfg.n_layers - 1);
                const bool last_layer_trim = compute_logits && (il == cfg.n_layers - 1) && (n_tok > 1);
                const bool use_fa2_hm = ((fa_prefill == 2 || fa_prefill == 5) && n_tok >= 8 && !last_layer_trim && !last_layer_skip);
                const uint32_t eff_tok = last_layer_trim ? 1u : n_tok;
                const bool attn_direct_f16_out = use_fa2_hm && use_db_f16x && (eff_tok >= 8);
                const float scale_log2e = cfg.attn_scale * kLog2E;
                const uint32_t q_mode = last_layer_skip ? 2u : (last_layer_trim ? 1u : 0u);

                // 2b. Fused QK-Norm + NeoX RoPE (Precomputed inv_freq) + Head-Major KV Store (+ FP16 Q for FA2)
                begin_stage();
                {
                    id<MTLBuffer> inv_freq_buf = is_global ? rope_inv_freq_global_buf : rope_inv_freq_local_buf;
                    QKRopeKVParams qp{start_pos, n_tok, NH, NKV, HD, kv_stride_slots,
                                      v_written_directly ? 1u : 0u, q_mode, cfg.rms_norm_eps, scale_log2e};
                    const bool use_tok_fused = (use_fa2_hm || last_layer_trim || last_layer_skip)
                                               && (qk_fused_prefill != 0) && (n_tok >= 64);
                    id<MTLComputePipelineState> pso = nil;
                    if (use_tok_fused) {
                        pso = is_q8_kv ? pso_qk_rope_kv_prefill_q8 : pso_qk_rope_kv_prefill_f16;
                    } else if (use_fa2_hm) {
                        pso = is_q8_kv ? pso_qk_rope_kv_q8_q16 : pso_qk_rope_kv_f16_q16;
                    } else {
                        pso = is_q8_kv ? pso_qk_rope_kv_q8_q32 : pso_qk_rope_kv_f16_q32;
                    }
                    fe.set_pso(pso);
                    fe.set_buf(q_buf, 0, 0);
                    fe.set_buf(k_buf, 0, 1);
                    fe.set_buf(v_buf, 0, 2);
                    fe.set_buf(lw.attn_q_norm.buf, lw.attn_q_norm.offset, 3);
                    fe.set_buf(lw.attn_k_norm.buf, lw.attn_k_norm.offset, 4);
                    fe.set_buf(k_cache[il], 0, 5);
                    fe.set_buf(v_cache[il], 0, 6);
                    fe.set_buf(inv_freq_buf, 0, 7);
                    fe.set_buf(q_f16_buf, 0, 8);
                    fe.set_params(&qp, sizeof(qp), 9);
                    if (use_tok_fused) {
                        fe.dispatch(MTLSizeMake(n_tok, 1, 1), MTLSizeMake(32, 1, 1));
                    } else {
                        const uint32_t head_tgs = v_written_directly ? (NH + NKV) : (NH + 2 * NKV);
                        fe.dispatch(MTLSizeMake(head_tgs, n_tok, 1), MTLSizeMake(HD / 2, 1, 1));
                    }
                }
                end_stage("06_qk_norm_rope_kv");

                // Skip layer 33 attention/O/FFN completely on non-final prefill chunks (KV cache already populated!)
                if (last_layer_skip) {
                    break;
                }

                // 2c. Scaled Dot-Product GQA-2 Attention (Head-Major FP16 / Q8_0 KV)
                begin_stage();
                {
                    uint32_t swa = is_global ? 0u : static_cast<uint32_t>(cfg.sliding_window);
                    if (n_tok == 1 || last_layer_trim) {
                        const uint32_t q_pos = start_pos + (last_layer_trim ? (n_tok - 1u) : 0u);
                        const size_t q_off_bytes = last_layer_trim
                                                   ? (size_t(n_tok - 1u) * NH * HD * sizeof(float))
                                                   : 0u;
                        const uint32_t k_start = (swa > 0u && q_pos >= swa) ? (q_pos - swa + 1u) : 0u;
                        const uint32_t kv_len = q_pos - k_start + 1u;

                        if (decode_attn_mode == 0) {
                            const uint32_t num_splits = (kv_len <= 64u)
                                                        ? 1u
                                                        : std::min(32u, (kv_len + 31u) / 32u);
                            SplitKAttnParams ap{q_pos, NH, NKV, HD, swa, num_splits, kv_stride_slots, scale_log2e};
                            fe.set_pso(is_q8_kv ? pso_attn_splitk_s1_q8 : pso_attn_splitk_s1_f16);
                            fe.set_buf(q_buf, q_off_bytes, 0);
                            fe.set_buf(k_cache[il], 0, 1);
                            fe.set_buf(v_cache[il], 0, 2);
                            fe.set_buf(attn_out_buf, 0, 3);
                            fe.set_buf(attn_partial_ml_buf, 0, 4);
                            fe.set_buf(attn_partial_o_buf, 0, 5);
                            fe.set_params(&ap, sizeof(ap), 6);
                            fe.dispatch(MTLSizeMake(NKV, num_splits, 1), MTLSizeMake(128, 1, 1));

                            if (num_splits > 1u) {
                                fe.set_pso(pso_attn_splitk_s2);
                                fe.set_buf(attn_partial_ml_buf, 0, 0);
                                fe.set_buf(attn_partial_o_buf, 0, 1);
                                fe.set_buf(attn_out_buf, 0, 2);
                                fe.set_params(&ap, sizeof(ap), 3);
                                fe.dispatch(MTLSizeMake(NH, 1, 1), MTLSizeMake(32, 1, 1));
                            }
                        } else if (decode_single_thresh > 0u && kv_len <= decode_single_thresh) {
                            // Single-launch 8-TG decode (2x cores active vs 4-TG GQA-2, ZERO Stage 2!)
                            const uint32_t nsg = std::min(decode_single_nsg, std::max(1u, (kv_len + 3u) / 4u));
                            SplitKAttnParams ap{q_pos, NH, NKV, HD, swa, 1u, kv_stride_slots, scale_log2e};
                            fe.set_pso(is_q8_kv ? pso_attn_single_8tg_q8 : pso_attn_single_8tg_f16);
                            fe.set_buf(q_buf, q_off_bytes, 0);
                            fe.set_buf(k_cache[il], 0, 1);
                            fe.set_buf(v_cache[il], 0, 2);
                            fe.set_buf(attn_out_buf, 0, 3);
                            fe.set_params(&ap, sizeof(ap), 4);
                            fe.dispatch(MTLSizeMake(NH, 1, 1), MTLSizeMake(32u * nsg, 1, 1));
                        } else {
                            const uint32_t s1_nsg = std::min(4u, std::max(2u, decode_nsg));
                            uint32_t num_splits = std::max(1u, std::min(kMaxAttnSplits,
                                                           (kv_len + decode_split_div - 1u) / decode_split_div));
                            if (num_splits == 1u && kv_len > 32u) num_splits = 2u;

                            SplitKAttnParams ap{q_pos, NH, NKV, HD, swa, num_splits, kv_stride_slots, scale_log2e};
                            fe.set_pso(is_q8_kv ? pso_attn_splitk_s1_nsg_q8 : pso_attn_splitk_s1_nsg_f16);
                            fe.set_buf(q_buf, q_off_bytes, 0);
                            fe.set_buf(k_cache[il], 0, 1);
                            fe.set_buf(v_cache[il], 0, 2);
                            fe.set_buf(attn_out_buf, 0, 3);
                            fe.set_buf(attn_partial_ml_buf, 0, 4);
                            fe.set_buf(attn_partial_o_buf, 0, 5);
                            fe.set_params(&ap, sizeof(ap), 6);
                            fe.dispatch(MTLSizeMake(NKV, num_splits, 1), MTLSizeMake(32u * s1_nsg, 1, 1));

                            if (num_splits > 1u) {
                                fe.set_pso(pso_attn_splitk_s2_fast);
                                fe.set_buf(attn_partial_ml_buf, 0, 0);
                                fe.set_buf(attn_partial_o_buf, 0, 1);
                                fe.set_buf(attn_out_buf, 0, 2);
                                fe.set_params(&ap, sizeof(ap), 3);
                                fe.dispatch(MTLSizeMake(NH, 2, 1), MTLSizeMake(128, 1, 1));
                            }
                        }
                    } else if (use_fa2_hm) {
                        PrefillAttnParams ap{start_pos, n_tok, NH, NKV, HD, swa, kv_stride_slots, scale_log2e};
                        id<MTLComputePipelineState> pso = nil;
                        if (fa_prefill == 5) {
                            pso = is_q8_kv
                                ? (attn_direct_f16_out ? pso_attn_prefill_fa2_sq_d64_q8kv_of16 : pso_attn_prefill_fa2_sq_d64_q8kv_of32)
                                : (attn_direct_f16_out ? pso_attn_prefill_fa2_sq_d64_f16kv_of16 : pso_attn_prefill_fa2_sq_d64_f16kv_of32);
                        } else {
                            pso = is_q8_kv
                                ? (attn_direct_f16_out ? pso_attn_prefill_fa2_d64_q8kv_of16 : pso_attn_prefill_fa2_d64_q8kv_of32)
                                : (attn_direct_f16_out ? pso_attn_prefill_fa2_d64_f16kv_of16 : pso_attn_prefill_fa2_d64_f16kv_of32);
                        }
                        fe.set_pso(pso);
                        fe.set_buf(q_f16_buf, 0, 0);
                        fe.set_buf(k_cache[il], 0, 1);
                        fe.set_buf(v_cache[il], 0, 2);
                        fe.set_buf(attn_direct_f16_out ? x_f16_buf : attn_out_buf, 0, 3);
                        fe.set_params(&ap, sizeof(ap), 4);
                        fe.dispatch(MTLSizeMake(NKV, (n_tok + 7) / 8, 1), MTLSizeMake(128, 1, 1));
                    } else if (fa_prefill == 1 && n_tok >= 8 && !is_q8_kv) {
                        PrefillAttnParams ap{start_pos, n_tok, NH, NKV, HD, swa, kv_stride_slots, scale_log2e};
                        fe.set_pso(pso_attn_prefill_fa);
                        fe.set_buf(q_buf, 0, 0);
                        fe.set_buf(k_cache[il], 0, 1);
                        fe.set_buf(v_cache[il], 0, 2);
                        fe.set_buf(attn_out_buf, 0, 3);
                        fe.set_params(&ap, sizeof(ap), 4);
                        fe.dispatch(MTLSizeMake(NKV, (n_tok + 15) / 16, 1), MTLSizeMake(128, 1, 1));
                    } else {
                        PrefillAttnParams ap{start_pos, n_tok, NH, NKV, HD, swa, kv_stride_slots, scale_log2e};
                        fe.set_pso(is_q8_kv ? pso_attn_prefill_gqa2_q8 : pso_attn_prefill_gqa2_f16);
                        fe.set_buf(q_buf, 0, 0);
                        fe.set_buf(k_cache[il], 0, 1);
                        fe.set_buf(v_cache[il], 0, 2);
                        fe.set_buf(attn_out_buf, 0, 3);
                        fe.set_params(&ap, sizeof(ap), 4);
                        fe.dispatch(MTLSizeMake(NKV, (n_tok + 3) / 4, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                end_stage("09_attention");

                const size_t attn_off = 0; // last_layer_trim decode kernel writes directly to offset 0!
                const size_t x_off    = last_layer_trim ? (size_t(n_tok - 1) * H * sizeof(float)) : 0;

                // 2d. Attention Output Projection (zero-cast when FA2 wrote FP16 directly into x_f16_buf!)
                begin_stage();
                if (use_db_f16x && eff_tok >= 8) {
                    if (!attn_direct_f16_out) {
                        encode_cast_f32_to_f16(fe, attn_out_buf, attn_off, x_f16_buf, 0, eff_tok * NH * HD);
                    }
                    encode_matmul_db_f16x(fe, lw.attn_output, x_f16_buf, 0, proj_buf, 0, eff_tok, true);
                } else if (eff_tok == 1) {
                    id<MTLComputePipelineState> fcv_o = nil;
                    if (use_fcv) {
                        switch (lw.attn_output.type) {
                            case GGMLType::Q4_K: fcv_o = pso_matvec_o_q4_k_sk; break;
                            case GGMLType::Q6_K: fcv_o = pso_matvec_o_q6_k_sk; break;
                            case GGMLType::Q8_0: fcv_o = pso_matvec_o_q8_0_sk; break;
                            default: break;
                        }
                    }
                    encode_matvec_decode(fe, lw.attn_output, attn_out_buf, attn_off, proj_buf, 0, o_mode, sk_o, fcv_o);
                } else {
                    encode_matmul(fe, lw.attn_output, attn_out_buf, attn_off, proj_buf, 0, eff_tok, sk_o);
                }
                end_stage("10_o_proj");

                // 2e. Fused float4 Post-Attention Norm + Residual Add + Pre-FFN Norm (640t zero-loop on decode!)
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    const bool out_f16 = (use_db_f16x && eff_tok >= 8);
                    const bool use_640_f16 = (!out_f16 && eff_tok == 1 && dec_f16x);
                    const bool use_640 = (!out_f16 && !use_640_f16 && eff_tok == 1 && H == 2560 && norm_640 != 0);
                    fe.set_pso(out_f16 ? pso_post_norm_add_rmsnorm_f16
                               : (use_640_f16 ? pso_post_norm_add_rmsnorm_d2560_640t_f16
                               : (use_640 ? pso_post_norm_add_rmsnorm_d2560_640t : pso_post_norm_add_rmsnorm)));
                    fe.set_buf(proj_buf, 0, 0);
                    fe.set_buf(lw.post_attn_norm.buf, lw.post_attn_norm.offset, 1);
                    fe.set_buf(x_buf, x_off, 2);
                    fe.set_buf(lw.ffn_norm.buf, lw.ffn_norm.offset, 3);
                    fe.set_buf((out_f16 || use_640_f16) ? x_f16_buf : norm_buf, 0, 4);
                    fe.set_params(&np, sizeof(np), 5);
                    fe.dispatch(MTLSizeMake(eff_tok, 1, 1),
                                MTLSizeMake((use_640 || use_640_f16) ? 640u : 128u, 1, 1));
                }
                end_stage("11_post_attn_fused_norm");

                // 2f. Fused Interleaved Gate + Up + GeGLU (BOTH decode & prefill!)
                begin_stage();
                if (use_db_f16x && eff_tok >= 8) {
                    encode_gu_geglu_db_f16x(fe, lw, x_f16_buf, 0, gate_buf, eff_tok);
                } else if (eff_tok == 1 && dec_f16x) {
                    const uint32_t N = static_cast<uint32_t>(lw.ffn_gate_up.ne1);
                    const uint32_t K = static_cast<uint32_t>(lw.ffn_gate_up.ne0);
                    const uint32_t n_k2 = (K + 511) / 512;
                    MatmulParams mp{1, N, K, n_k2};
                    const uint32_t n_tiles = (N + 1) / 2;
                    const uint32_t eff_sk = std::min(sk_gu, std::min(8u, n_k2));
                    id<MTLComputePipelineState> pso = (lw.ffn_gate_up.type == GGMLType::Q4_K)
                                                      ? pso_gu_geglu_q4_k_sk_f16x : pso_gu_geglu_q8_0_sk_f16x;
                    fe.set_pso(pso);
                    fe.set_buf(lw.ffn_gate_up.buf, lw.ffn_gate_up.offset, 0);
                    fe.set_buf(x_f16_buf, 0, 1);
                    fe.set_buf(gate_buf, 0, 2);
                    fe.set_params(&mp, sizeof(mp), 3);
                    fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(32 * eff_sk, 1, 1));
                } else {
                    encode_interleaved_gate_up_geglu(fe, lw, norm_buf, 0, eff_tok);
                }
                end_stage("13_ffn_gate_up_geglu");

                // 2g. FFN Down Projection (Intra-TG Split-K with FCV specialization!)
                begin_stage();
                if (use_db_f16x && eff_tok >= 8) {
                    encode_matmul_db_f16x(fe, lw.ffn_down, gate_buf, 0, proj_buf, 0, eff_tok, false);
                } else if (eff_tok == 1 && dec_f16x) {
                    const uint32_t N = static_cast<uint32_t>(lw.ffn_down.ne1);
                    const uint32_t K = static_cast<uint32_t>(lw.ffn_down.ne0);
                    const uint32_t n_k2 = (K + 511) / 512;
                    MatmulParams mp{1, N, K, n_k2};
                    const uint32_t n_tiles = (N + 3) / 4;
                    const uint32_t eff_sk = std::min(sk_down, std::min(20u, n_k2));
                    id<MTLComputePipelineState> pso = nil;
                    switch (lw.ffn_down.type) {
                        case GGMLType::Q4_K: pso = pso_matvec_q4_k_sk_f16x; break;
                        case GGMLType::Q6_K: pso = pso_matvec_q6_k_sk_f16x; break;
                        case GGMLType::Q8_0: pso = pso_matvec_q8_0_sk_f16x; break;
                        default: break;
                    }
                    fe.set_pso(pso);
                    fe.set_buf(lw.ffn_down.buf, lw.ffn_down.offset, 0);
                    fe.set_buf(gate_buf, 0, 1);
                    fe.set_buf(proj_buf, 0, 2);
                    fe.set_params(&mp, sizeof(mp), 3);
                    fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(32 * eff_sk, 1, 1));
                } else if (eff_tok == 1) {
                    id<MTLComputePipelineState> fcv_down = nil;
                    if (use_fcv) {
                        switch (lw.ffn_down.type) {
                            case GGMLType::Q4_K: fcv_down = pso_matvec_down_q4_k_sk; break;
                            case GGMLType::Q6_K: fcv_down = pso_matvec_down_q6_k_sk; break;
                            case GGMLType::Q8_0: fcv_down = pso_matvec_down_q8_0_sk; break;
                            default: break;
                        }
                    }
                    encode_matvec_decode(fe, lw.ffn_down, gate_buf, 0, proj_buf, 0, down_mode, sk_down, fcv_down);
                } else {
                    encode_matmul(fe, lw.ffn_down, gate_buf, 0, proj_buf, 0, eff_tok, sk_down);
                }
                end_stage("16_ffn_down");

                // 2h. Fused float4 Post-FFN Norm + Residual Add + Next Pre-Norm (or Output Norm)
                begin_stage();
                {
                    RMSNormParams np{H, cfg.rms_norm_eps};
                    if (il + 1 < cfg.n_layers || compute_logits) {
                        const auto& next_norm = (il + 1 < cfg.n_layers) ? layers[il + 1].attn_norm : output_norm;
                        const bool out_f16 = (il + 1 < cfg.n_layers) && use_db_f16x && (eff_tok >= 8);
                        const bool use_640_f16 = (!out_f16 && (il + 1 < cfg.n_layers) && eff_tok == 1 && dec_f16x);
                        const bool use_640 = (!out_f16 && !use_640_f16 && eff_tok == 1 && H == 2560 && norm_640 != 0);
                        fe.set_pso(out_f16 ? pso_post_norm_add_rmsnorm_f16
                                   : (use_640_f16 ? pso_post_norm_add_rmsnorm_d2560_640t_f16
                                   : (use_640 ? pso_post_norm_add_rmsnorm_d2560_640t : pso_post_norm_add_rmsnorm)));
                        fe.set_buf(proj_buf, 0, 0);
                        fe.set_buf(lw.post_ffw_norm.buf, lw.post_ffw_norm.offset, 1);
                        fe.set_buf(x_buf, x_off, 2);
                        fe.set_buf(next_norm.buf, next_norm.offset, 3);
                        fe.set_buf((out_f16 || use_640_f16) ? x_f16_buf : norm_buf, 0, 4);
                        fe.set_params(&np, sizeof(np), 5);
                        fe.dispatch(MTLSizeMake(eff_tok, 1, 1),
                                    MTLSizeMake((use_640 || use_640_f16) ? 640u : 128u, 1, 1));
                    } else {
                        fe.set_pso(pso_post_norm_add);
                        fe.set_buf(proj_buf, 0, 0);
                        fe.set_buf(lw.post_ffw_norm.buf, lw.post_ffw_norm.offset, 1);
                        fe.set_buf(x_buf, x_off, 2);
                        fe.set_params(&np, sizeof(np), 3);
                        fe.dispatch(MTLSizeMake(eff_tok, 1, 1), MTLSizeMake(128, 1, 1));
                    }
                }
                end_stage("17_post_ffn_fused_norm");
            }

            // 3. Tied LM Head (+ Fused 262k Atomic Argmax on greedy decode — ZERO 1.05 MiB DRAM traffic!)
            if (compute_logits) {
                if (use_fused_lm_argmax) {
                    const uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
                    const uint32_t K = static_cast<uint32_t>(output_weight.ne0);
                    const uint32_t n_k2 = (K + 511) / 512;
                    const uint32_t f0 = (forbid_eog0 >= 0) ? static_cast<uint32_t>(forbid_eog0) : 0xFFFFFFFFu;
                    const uint32_t f1 = (forbid_eog1 >= 0) ? static_cast<uint32_t>(forbid_eog1) : 0xFFFFFFFFu;
                    LMHeadArgmaxParams lp{V, K, n_k2, f0, f1};
                    const bool is_q6 = (output_weight.type == GGMLType::Q6_K);

                    begin_stage();
                    if (lm_mode == 1) {
                        const uint32_t n_tiles = (V + 3) / 4;
                        const uint32_t eff_sk = std::min(sk_lm > 0 ? sk_lm : 5u, std::min(8u, n_k2));
                        fe.set_pso(is_q6 ? pso_lm_argmax_q6_k_sk5_atomic : pso_lm_argmax_q8_0_sk5_atomic);
                        fe.set_buf(output_weight.buf, output_weight.offset, 0);
                        fe.set_buf(norm_buf, 0, 1);
                        fe.set_buf(argmax_atomic_buf, 0, 2);
                        fe.set_params(&lp, sizeof(lp), 3);
                        fe.dispatch(MTLSizeMake(n_tiles, 1, 1), MTLSizeMake(32 * eff_sk, 1, 1));
                        argmax_used_atomic = true;
                    } else if (lm_mode == 2 && n_k2 == 5) {
                        const uint32_t n_tg = std::clamp(lm_tgs, 256u, kMaxArgmaxGroups);
                        fe.set_pso(is_q6 ? pso_lm_argmax_q6_k_sk5_4t : pso_lm_argmax_q8_0_sk5_4t);
                        fe.set_buf(output_weight.buf, output_weight.offset, 0);
                        fe.set_buf(norm_buf, 0, 1);
                        fe.set_buf(argmax_buf, 0, 2);
                        fe.set_params(&lp, sizeof(lp), 3);
                        fe.dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(160, 1, 1));
                        active_argmax_groups = n_tg;
                    } else {
                        const uint32_t n_tg = std::clamp(lm_tgs, 256u, kMaxArgmaxGroups);
                        fe.set_pso(is_q6 ? pso_lm_argmax_q6_k_1r_4sg : pso_lm_argmax_q8_0_1r_4sg);
                        fe.set_buf(output_weight.buf, output_weight.offset, 0);
                        fe.set_buf(norm_buf, 0, 1);
                        fe.set_buf(argmax_buf, 0, 2);
                        fe.set_params(&lp, sizeof(lp), 3);
                        fe.dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(128, 1, 1));
                        active_argmax_groups = n_tg;
                    }
                    end_stage("19_lm_head_argmax");
                    argmax_valid = true;
                } else {
                    begin_stage();
                    encode_matmul(fe, output_weight, norm_buf, 0, logits_buf, 0, 1, sk_lm, nsg_lm);
                    end_stage("19_lm_head");

                    begin_stage();
                    {
                        uint32_t V = static_cast<uint32_t>(cfg.vocab_size);
                        fe.set_pso(pso_argmax_stage1);
                        fe.set_buf(logits_buf, 0, 0);
                        fe.set_buf(argmax_buf, 0, 1);
                        fe.set_params(&V, sizeof(V), 2);
                        fe.dispatch(MTLSizeMake(kArgmaxGroups, 1, 1), MTLSizeMake(256, 1, 1));

                        fe.set_pso(pso_argmax_stage2);
                        fe.set_buf(argmax_buf, 0, 0);
                        fe.set_buf(argmax_token_buf, 0, 1);
                        fe.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
                    }
                    end_stage("20_argmax_2stage");
                    active_argmax_groups = kArgmaxGroups;
                    argmax_valid = true;
                }
            }

            if (!prof && cb) {
                total_dispatches = fe.dispatch_count;
                [fe.enc endEncoding];
                [cb commit];
                auto t_enc_end = std::chrono::steady_clock::now();
                if (n_tok == 1) {
                    decode_encode_ns_sum += static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::nanoseconds>(t_enc_end - t_enc_start).count());
                    ++decode_encode_calls;
                    if (stats_enabled && (decode_encode_calls == 1 || (decode_encode_calls % 64) == 0)) {
                        double avg_us = (static_cast<double>(decode_encode_ns_sum) / decode_encode_calls) / 1000.0;
                        std::fprintf(stderr,
                                     "[Stats] decode_calls=%llu, pos=%u, dispatches=%u, avg_cpu_encode=%.1f us "
                                     "(private=%u, rset=%u, fcv=%u, fa=%u, dec_attn=%u, lm=%u)\n",
                                     static_cast<unsigned long long>(decode_encode_calls),
                                     start_pos, total_dispatches, avg_us,
                                     use_private_mem, use_residency_set, use_fcv,
                                     fa_prefill, decode_attn_mode, lm_mode);
                        std::fflush(stderr);
                    }
                }
                if (do_async) {
                    pending_cb = cb;
                } else {
                    [cb waitUntilCompleted];
                    if (cb.error) {
                        std::fprintf(stderr, "[Metal Error] CommandBuffer failed: %s\n",
                                     cb.error.localizedDescription.UTF8String);
                        return false;
                    }
                }
            }

            if (n_tok == 1) {
                last_decode_dispatches = total_dispatches;
            } else {
                last_prefill_dispatches = total_dispatches;
            }
            return true;
        }
    }
};

Gemma3Model::Gemma3Model() : impl_(std::make_unique<Impl>()) {}
Gemma3Model::~Gemma3Model() {
    if (impl_) {
        impl_->wait_pending_cb();
        if (impl_->residency_set && impl_->runtime && impl_->runtime->impl()) {
            if (@available(macOS 15.0, *)) {
                id<MTLResidencySet> rset = (id<MTLResidencySet>)impl_->residency_set;
                [impl_->runtime->impl()->queue removeResidencySet:rset];
                [rset endResidency];
            }
            impl_->residency_set = nil;
        }
        if (impl_->stats_enabled && impl_->decode_encode_calls > 0) {
            double avg_us = (static_cast<double>(impl_->decode_encode_ns_sum) / impl_->decode_encode_calls) / 1000.0;
            std::fprintf(stderr,
                         "[Stats] decode_calls=%llu, last_decode_dispatches=%u, last_prefill_dispatches=%u, "
                         "avg_cpu_encode=%.1f us (private=%u, rset=%u, fcv=%u, fa=%u, dec_attn=%u, lm=%u)\n",
                         static_cast<unsigned long long>(impl_->decode_encode_calls),
                         impl_->last_decode_dispatches,
                         impl_->last_prefill_dispatches,
                         avg_us,
                         impl_->use_private_mem, impl_->use_residency_set, impl_->use_fcv,
                         impl_->fa_prefill, impl_->decode_attn_mode, impl_->lm_mode);
        }
    }
}

bool Gemma3Model::load(const GGUFFile& gguf,
                       MetalRuntime& runtime,
                       int max_ctx,
                       std::string* err_out,
                       KVQuantType kv_quant) {
    auto t_load_start = std::chrono::steady_clock::now();
    max_ctx_ = max_ctx;
    impl_->runtime = &runtime;
    impl_->kv_quant = kv_quant;
    impl_->kv_stride_slots = static_cast<uint32_t>(align_up(static_cast<size_t>(max_ctx_), 32) + 32);

    auto read_env_u32 = [](const char* name, uint32_t& dst, uint32_t lo, uint32_t hi) {
        if (const char* s = std::getenv(name)) {
            int v = std::atoi(s);
            if (v >= static_cast<int>(lo) && v <= static_cast<int>(hi)) {
                dst = static_cast<uint32_t>(v);
            }
        }
    };
    read_env_u32("GEMMA_SK_QKV",  impl_->sk_qkv,  1, 8);
    read_env_u32("GEMMA_SK_O",    impl_->sk_o,    1, 8);
    read_env_u32("GEMMA_SK_DOWN", impl_->sk_down, 1, 20);
    read_env_u32("GEMMA_SK_GU",   impl_->sk_gu,   1, 8);
    read_env_u32("GEMMA_SK_LM",   impl_->sk_lm,   0, 8);
    read_env_u32("GEMMA_NSG_GU",  impl_->nsg_gu,  1, 8);
    read_env_u32("GEMMA_NSG_LM",  impl_->nsg_lm,  1, 8);
    read_env_u32("GEMMA_MMA_MODE", impl_->mma_mode, 0, 11);
    read_env_u32("GEMMA_FA_PREFILL", impl_->fa_prefill, 0, 5);
    read_env_u32("GEMMA_DECODE_ATTN", impl_->decode_attn_mode, 0, 2);
    read_env_u32("GEMMA_DECODE_SINGLE_THRESH", impl_->decode_single_thresh, 0, 512);
    read_env_u32("GEMMA_DECODE_SINGLE_NSG", impl_->decode_single_nsg, 1, 8);
    read_env_u32("GEMMA_DECODE_SPLIT_DIV", impl_->decode_split_div, 4, 256);
    read_env_u32("GEMMA_DECODE_NSG", impl_->decode_nsg, 2, 4);
    read_env_u32("GEMMA_ENC_MODE", impl_->enc_mode, 0, 1);
    read_env_u32("GEMMA_PARAM_MODE", impl_->param_mode, 0, 1);
    read_env_u32("GEMMA_UNRETAINED_CB", impl_->use_unretained_cb, 0, 1);
    read_env_u32("GEMMA_PRIVATE_MEM", impl_->use_private_mem, 0, 1);
    read_env_u32("GEMMA_RESIDENCY_SET", impl_->use_residency_set, 0, 1);
    read_env_u32("GEMMA_FCV", impl_->use_fcv, 0, 1);
    read_env_u32("GEMMA_STATS", impl_->stats_enabled, 0, 1);
    read_env_u32("GEMMA_CHUNK",    impl_->prefill_chunk, 64, static_cast<uint32_t>(kMaxPrefillChunk));
    read_env_u32("GEMMA_QK_FUSED", impl_->qk_fused_prefill, 0, 1);
    read_env_u32("GEMMA_LM_MODE",  impl_->lm_mode,   0, 3);
    read_env_u32("GEMMA_LM_TGS",   impl_->lm_tgs,    256, kMaxArgmaxGroups);
    read_env_u32("GEMMA_QKV_MODE", impl_->qkv_mode,  0, 1);
    read_env_u32("GEMMA_O_MODE",   impl_->o_mode,    0, 1);
    read_env_u32("GEMMA_GU_MODE",  impl_->gu_mode,   0, 1);
    read_env_u32("GEMMA_DOWN_MODE",impl_->down_mode, 0, 2);
    read_env_u32("GEMMA_NORM_640", impl_->norm_640,  0, 1);
    read_env_u32("GEMMA_DECODE_F16X", impl_->decode_f16x, 0, 1);

    // Parse hyperparameters from GGUF KV metadata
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

    if (cfg_.head_dim != 256 || cfg_.n_heads != 2 * cfg_.n_kv_heads) {
        if (err_out) *err_out = "Unsupported head_dim or GQA ratio for iter5_merged_fcv kernels";
        return false;
    }

    // Determine vocab_size and output quant type early so FCV + sk_down are finalized before PSO creation!
    const auto* embd_info_early = gguf.get_tensor("token_embd.weight");
    const auto* out_info_early  = gguf.get_tensor("output.weight");
    if (!embd_info_early) {
        if (err_out) *err_out = "Missing required GGUF tensor: token_embd.weight";
        return false;
    }
    cfg_.vocab_size = static_cast<int>((embd_info_early->n_dims >= 2) ? embd_info_early->dims[1] : 262144);
    const GGMLType out_type_early = out_info_early ? out_info_early->type : embd_info_early->type;
    if (impl_->sk_down == 0) {
        impl_->sk_down = (out_type_early == GGMLType::Q8_0) ? 10u : 5u;
    }

    @autoreleasepool {
        auto* rt = runtime.impl();

        auto make_fcv = [&](uint32_t fc_k, uint32_t fc_n, uint32_t fc_nk2, uint32_t fc_sk) -> MTLFunctionConstantValues* {
            if (!impl_->use_fcv) return nil;
            MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
            uint32_t v_h   = static_cast<uint32_t>(cfg_.hidden_size);
            uint32_t v_ff  = static_cast<uint32_t>(cfg_.intermediate_size);
            uint32_t v_hd  = static_cast<uint32_t>(cfg_.head_dim);
            uint32_t v_nh  = static_cast<uint32_t>(cfg_.n_heads);
            uint32_t v_nkv = static_cast<uint32_t>(cfg_.n_kv_heads);
            uint32_t v_v   = static_cast<uint32_t>(cfg_.vocab_size);
            [fcv setConstantValue:&v_h   type:MTLDataTypeUInt atIndex:0];
            [fcv setConstantValue:&v_ff  type:MTLDataTypeUInt atIndex:1];
            [fcv setConstantValue:&v_hd  type:MTLDataTypeUInt atIndex:2];
            [fcv setConstantValue:&v_nh  type:MTLDataTypeUInt atIndex:3];
            [fcv setConstantValue:&v_nkv type:MTLDataTypeUInt atIndex:4];
            [fcv setConstantValue:&v_v   type:MTLDataTypeUInt atIndex:5];
            [fcv setConstantValue:&fc_k   type:MTLDataTypeUInt atIndex:6];
            [fcv setConstantValue:&fc_n   type:MTLDataTypeUInt atIndex:7];
            [fcv setConstantValue:&fc_nk2 type:MTLDataTypeUInt atIndex:8];
            [fcv setConstantValue:&fc_sk  type:MTLDataTypeUInt atIndex:9];
            return fcv;
        };

        const uint32_t H_u = static_cast<uint32_t>(cfg_.hidden_size);
        const uint32_t FF_u = static_cast<uint32_t>(cfg_.intermediate_size);
        const uint32_t QDIM_u = static_cast<uint32_t>(cfg_.n_heads * cfg_.head_dim);
        const uint32_t h_nk2 = (H_u + 511u) / 512u;
        const uint32_t o_nk2 = (QDIM_u + 511u) / 512u;
        const uint32_t ff_nk2 = (FF_u + 511u) / 512u;
        const uint32_t eff_sk_qkv  = std::min(impl_->sk_qkv, std::min(8u, h_nk2));
        const uint32_t eff_sk_gu   = std::min(impl_->sk_gu, std::min(8u, h_nk2));
        const uint32_t eff_sk_o    = std::min(impl_->sk_o, std::min(20u, o_nk2));
        const uint32_t eff_sk_down = std::min(impl_->sk_down, std::min(20u, ff_nk2));
        const uint32_t eff_sk_lm   = std::min(impl_->sk_lm > 0 ? impl_->sk_lm : 5u, std::min(8u, h_nk2));

        MTLFunctionConstantValues* fcv_generic = make_fcv(0, 0, 0, 0);
        MTLFunctionConstantValues* fcv_qkv     = make_fcv(H_u, QDIM_u, h_nk2, eff_sk_qkv);
        MTLFunctionConstantValues* fcv_gu      = make_fcv(H_u, FF_u, h_nk2, eff_sk_gu);
        MTLFunctionConstantValues* fcv_o       = make_fcv(QDIM_u, H_u, o_nk2, eff_sk_o);
        MTLFunctionConstantValues* fcv_down    = make_fcv(FF_u, H_u, ff_nk2, eff_sk_down);
        MTLFunctionConstantValues* fcv_lm      = make_fcv(H_u, static_cast<uint32_t>(cfg_.vocab_size), h_nk2, eff_sk_lm);

        auto load_pso = [&](const char* name, __strong id<MTLComputePipelineState>& out,
                            MTLFunctionConstantValues* fcv = nil, const char* suffix = "") -> bool {
            out = rt->get_pso(name, err_out, fcv, suffix);
            return out != nil;
        };
        if (!load_pso("embed_repacked_q6_k", impl_->pso_embed_q6_k) ||
            !load_pso("embed_repacked_q8_0", impl_->pso_embed_q8_0) ||
            !load_pso("embed_rmsnorm_q6_k_f32", impl_->pso_embed_rmsnorm_q6_k_f32) ||
            !load_pso("embed_rmsnorm_q6_k_f16", impl_->pso_embed_rmsnorm_q6_k_f16) ||
            !load_pso("embed_rmsnorm_q8_0_f32", impl_->pso_embed_rmsnorm_q8_0_f32) ||
            !load_pso("embed_rmsnorm_q8_0_f16", impl_->pso_embed_rmsnorm_q8_0_f16) ||
            !load_pso("embed_rmsnorm_q6_k_d2560", impl_->pso_embed_rmsnorm_q6_k_d2560) ||
            !load_pso("embed_rmsnorm_q8_0_d2560", impl_->pso_embed_rmsnorm_q8_0_d2560) ||
            !load_pso("rmsnorm_f32", impl_->pso_rmsnorm) ||
            !load_pso("rmsnorm_d2560_640t", impl_->pso_rmsnorm_d2560_640t) ||
            !load_pso("rmsnorm_d2560_640t_f16", impl_->pso_rmsnorm_d2560_640t_f16) ||
            !load_pso("rmsnorm_f32_to_f16", impl_->pso_rmsnorm_f16) ||
            !load_pso("post_norm_add_f32", impl_->pso_post_norm_add) ||
            !load_pso("post_norm_add_rmsnorm_f32", impl_->pso_post_norm_add_rmsnorm) ||
            !load_pso("post_norm_add_rmsnorm_d2560_640t", impl_->pso_post_norm_add_rmsnorm_d2560_640t) ||
            !load_pso("post_norm_add_rmsnorm_d2560_640t_f16", impl_->pso_post_norm_add_rmsnorm_d2560_640t_f16) ||
            !load_pso("post_norm_add_rmsnorm_f16", impl_->pso_post_norm_add_rmsnorm_f16) ||
            !load_pso("qk_norm_rope_kv_store_f16_q32", impl_->pso_qk_rope_kv_f16_q32) ||
            !load_pso("qk_norm_rope_kv_store_q8_q32", impl_->pso_qk_rope_kv_q8_q32) ||
            !load_pso("qk_norm_rope_kv_store_f16_q16", impl_->pso_qk_rope_kv_f16_q16) ||
            !load_pso("qk_norm_rope_kv_store_q8_q16", impl_->pso_qk_rope_kv_q8_q16) ||
            !load_pso("qk_norm_rope_kv_prefill_f16", impl_->pso_qk_rope_kv_prefill_f16) ||
            !load_pso("qk_norm_rope_kv_prefill_q8", impl_->pso_qk_rope_kv_prefill_q8) ||
            !load_pso("attention_decode_splitk_s1_f16", impl_->pso_attn_splitk_s1_f16) ||
            !load_pso("attention_decode_splitk_s1_q8", impl_->pso_attn_splitk_s1_q8) ||
            !load_pso("attention_decode_splitk_s2", impl_->pso_attn_splitk_s2) ||
            !load_pso("attention_decode_single_8tg_f16", impl_->pso_attn_single_8tg_f16) ||
            !load_pso("attention_decode_single_8tg_q8", impl_->pso_attn_single_8tg_q8) ||
            !load_pso("attention_decode_splitk_s1_nsg_f16", impl_->pso_attn_splitk_s1_nsg_f16) ||
            !load_pso("attention_decode_splitk_s1_nsg_q8", impl_->pso_attn_splitk_s1_nsg_q8) ||
            !load_pso("attention_decode_splitk_s2_fast", impl_->pso_attn_splitk_s2_fast) ||
            !load_pso("attention_prefill_gqa2_f16", impl_->pso_attn_prefill_gqa2_f16) ||
            !load_pso("attention_prefill_gqa2_q8", impl_->pso_attn_prefill_gqa2_q8) ||
            !load_pso("attention_prefill_fa_f32", impl_->pso_attn_prefill_fa) ||
            !load_pso("attention_prefill_fa2_d64_f16kv_of16", impl_->pso_attn_prefill_fa2_d64_f16kv_of16) ||
            !load_pso("attention_prefill_fa2_d64_f16kv_of32", impl_->pso_attn_prefill_fa2_d64_f16kv_of32) ||
            !load_pso("attention_prefill_fa2_d64_q8kv_of16", impl_->pso_attn_prefill_fa2_d64_q8kv_of16) ||
            !load_pso("attention_prefill_fa2_d64_q8kv_of32", impl_->pso_attn_prefill_fa2_d64_q8kv_of32) ||
            !load_pso("attention_prefill_fa2_sq_d64_f16kv_of16", impl_->pso_attn_prefill_fa2_sq_d64_f16kv_of16) ||
            !load_pso("attention_prefill_fa2_sq_d64_f16kv_of32", impl_->pso_attn_prefill_fa2_sq_d64_f16kv_of32) ||
            !load_pso("attention_prefill_fa2_sq_d64_q8kv_of16", impl_->pso_attn_prefill_fa2_sq_d64_q8kv_of16) ||
            !load_pso("attention_prefill_fa2_sq_d64_q8kv_of32", impl_->pso_attn_prefill_fa2_sq_d64_q8kv_of32) ||
            !load_pso("cast_f32_to_f16", impl_->pso_cast_f32_to_f16) ||
            !load_pso("argmax_stage1_f32", impl_->pso_argmax_stage1) ||
            !load_pso("argmax_stage2_f32", impl_->pso_argmax_stage2) ||
            !load_pso("matvec_tile_q4_k", impl_->pso_matvec_q4_k) ||
            !load_pso("matvec_tile_q6_k", impl_->pso_matvec_q6_k) ||
            !load_pso("matvec_tile_q8_0", impl_->pso_matvec_q8_0) ||
            !load_pso("matvec_tile_q4_k_sk", impl_->pso_matvec_q4_k_sk, fcv_generic, "gen") ||
            !load_pso("matvec_tile_q6_k_sk", impl_->pso_matvec_q6_k_sk, fcv_generic, "gen") ||
            !load_pso("matvec_tile_q8_0_sk", impl_->pso_matvec_q8_0_sk, fcv_generic, "gen") ||
            !load_pso("matvec_tile_q4_k_sk", impl_->pso_matvec_o_q4_k_sk, fcv_o, "o") ||
            !load_pso("matvec_tile_q6_k_sk", impl_->pso_matvec_o_q6_k_sk, fcv_o, "o") ||
            !load_pso("matvec_tile_q8_0_sk", impl_->pso_matvec_o_q8_0_sk, fcv_o, "o") ||
            !load_pso("matvec_tile_q4_k_sk", impl_->pso_matvec_down_q4_k_sk, fcv_down, "down") ||
            !load_pso("matvec_tile_q6_k_sk", impl_->pso_matvec_down_q6_k_sk, fcv_down, "down") ||
            !load_pso("matvec_tile_q8_0_sk", impl_->pso_matvec_down_q8_0_sk, fcv_down, "down") ||
            !load_pso("matvec_qkv_sk_q4k_q4k_q4k", impl_->pso_qkv_sk_q4k_q4k_q4k, fcv_qkv, "qkv") ||
            !load_pso("matvec_qkv_sk_q4k_q4k_q6k", impl_->pso_qkv_sk_q4k_q4k_q6k, fcv_qkv, "qkv") ||
            !load_pso("matvec_qkv_sk_q8_0_q8_0_q8_0", impl_->pso_qkv_sk_q8_0_q8_0_q8_0, fcv_qkv, "qkv") ||
            !load_pso("matvec_interleaved_gate_up_geglu_q4_k", impl_->pso_gu_geglu_q4_k) ||
            !load_pso("matvec_interleaved_gate_up_geglu_q8_0", impl_->pso_gu_geglu_q8_0) ||
            !load_pso("matvec_interleaved_gate_up_geglu_q4_k_sk", impl_->pso_gu_geglu_q4_k_sk, fcv_gu, "gu") ||
            !load_pso("matvec_interleaved_gate_up_geglu_q8_0_sk", impl_->pso_gu_geglu_q8_0_sk, fcv_gu, "gu") ||
            !load_pso("matvec_tile_q4_k_1r_4sg", impl_->pso_matvec_q4_k_1r_4sg) ||
            !load_pso("matvec_tile_q6_k_1r_4sg", impl_->pso_matvec_q6_k_1r_4sg) ||
            !load_pso("matvec_tile_q8_0_1r_4sg", impl_->pso_matvec_q8_0_1r_4sg) ||
            !load_pso("matvec_tile_q4_k_1r_8sg_sk2", impl_->pso_matvec_q4_k_1r_8sg_sk2) ||
            !load_pso("matvec_tile_q6_k_1r_8sg_sk2", impl_->pso_matvec_q6_k_1r_8sg_sk2) ||
            !load_pso("matvec_tile_q8_0_1r_8sg_sk2", impl_->pso_matvec_q8_0_1r_8sg_sk2) ||
            !load_pso("matvec_qkv_1r_4sg_q4k_q4k_q4k", impl_->pso_qkv_1r_4sg_q4k_q4k_q4k) ||
            !load_pso("matvec_qkv_1r_4sg_q4k_q4k_q6k", impl_->pso_qkv_1r_4sg_q4k_q4k_q6k) ||
            !load_pso("matvec_qkv_1r_4sg_q8_0_q8_0_q8_0", impl_->pso_qkv_1r_4sg_q8_0_q8_0_q8_0) ||
            !load_pso("matvec_gu_geglu_2sg_q4_k", impl_->pso_gu_geglu_2sg_q4_k) ||
            !load_pso("matvec_gu_geglu_2sg_q8_0", impl_->pso_gu_geglu_2sg_q8_0) ||
            !load_pso("lmhead_argmax_q6_k_sk5_atomic", impl_->pso_lm_argmax_q6_k_sk5_atomic, fcv_lm, "lm") ||
            !load_pso("lmhead_argmax_q8_0_sk5_atomic", impl_->pso_lm_argmax_q8_0_sk5_atomic, fcv_lm, "lm") ||
            !load_pso("lmhead_argmax_q6_k_sk5_4t", impl_->pso_lm_argmax_q6_k_sk5_4t) ||
            !load_pso("lmhead_argmax_q8_0_sk5_4t", impl_->pso_lm_argmax_q8_0_sk5_4t) ||
            !load_pso("lmhead_argmax_q6_k_1r_4sg", impl_->pso_lm_argmax_q6_k_1r_4sg) ||
            !load_pso("lmhead_argmax_q8_0_1r_4sg", impl_->pso_lm_argmax_q8_0_1r_4sg) ||
            !load_pso("matvec_tile_q4_k_sk_f16x", impl_->pso_matvec_q4_k_sk_f16x) ||
            !load_pso("matvec_tile_q6_k_sk_f16x", impl_->pso_matvec_q6_k_sk_f16x) ||
            !load_pso("matvec_tile_q8_0_sk_f16x", impl_->pso_matvec_q8_0_sk_f16x) ||
            !load_pso("matvec_interleaved_gate_up_geglu_q4_k_sk_f16x", impl_->pso_gu_geglu_q4_k_sk_f16x) ||
            !load_pso("matvec_interleaved_gate_up_geglu_q8_0_sk_f16x", impl_->pso_gu_geglu_q8_0_sk_f16x) ||
            !load_pso("matvec_qkv_sk_f16x_q4k_q4k_q4k", impl_->pso_qkv_sk_f16x_q4k_q4k_q4k) ||
            !load_pso("matvec_qkv_sk_f16x_q4k_q4k_q6k", impl_->pso_qkv_sk_f16x_q4k_q4k_q6k) ||
            !load_pso("matvec_qkv_sk_f16x_q8_0_q8_0_q8_0", impl_->pso_qkv_sk_f16x_q8_0_q8_0_q8_0) ||
            !load_pso("matmul_tile_q4_k_m8", impl_->pso_matmul_q4_k_m8) ||
            !load_pso("matmul_tile_q6_k_m8", impl_->pso_matmul_q6_k_m8) ||
            !load_pso("matmul_tile_q8_0_m8", impl_->pso_matmul_q8_0_m8) ||
            !load_pso("matmul_interleaved_gate_up_geglu_q4_k_m8", impl_->pso_matmul_gu_geglu_q4_k_m8) ||
            !load_pso("matmul_interleaved_gate_up_geglu_q8_0_m8", impl_->pso_matmul_gu_geglu_q8_0_m8) ||
            !load_pso("matmul_mma_64x64x32_q4_k", impl_->pso_mma_64x64x32_q4_k) ||
            !load_pso("matmul_mma_64x64x32_q6_k", impl_->pso_mma_64x64x32_q6_k) ||
            !load_pso("matmul_mma_64x64x32_q8_0", impl_->pso_mma_64x64x32_q8_0) ||
            !load_pso("matmul_mma_64x64x32_gu_geglu_q4_k", impl_->pso_mma_64x64x32_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_64x64x32_gu_geglu_q8_0", impl_->pso_mma_64x64x32_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_32x64x32_q4_k", impl_->pso_mma_32x64x32_q4_k) ||
            !load_pso("matmul_mma_32x64x32_q6_k", impl_->pso_mma_32x64x32_q6_k) ||
            !load_pso("matmul_mma_32x64x32_q8_0", impl_->pso_mma_32x64x32_q8_0) ||
            !load_pso("matmul_mma_32x64x32_gu_geglu_q4_k", impl_->pso_mma_32x64x32_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_32x64x32_gu_geglu_q8_0", impl_->pso_mma_32x64x32_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_64x64x64_q4_k", impl_->pso_mma_64x64x64_q4_k) ||
            !load_pso("matmul_mma_64x64x64_q6_k", impl_->pso_mma_64x64x64_q6_k) ||
            !load_pso("matmul_mma_64x64x64_q8_0", impl_->pso_mma_64x64x64_q8_0) ||
            !load_pso("matmul_mma_64x64x64_gu_geglu_q4_k", impl_->pso_mma_64x64x64_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_64x64x64_gu_geglu_q8_0", impl_->pso_mma_64x64x64_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_db_64x64x32_q4_k", impl_->pso_mma_db_64x64x32_q4_k) ||
            !load_pso("matmul_mma_db_64x64x32_q6_k", impl_->pso_mma_db_64x64x32_q6_k) ||
            !load_pso("matmul_mma_db_64x64x32_q8_0", impl_->pso_mma_db_64x64x32_q8_0) ||
            !load_pso("matmul_mma_db_64x64x32_gu_geglu_q4_k", impl_->pso_mma_db_64x64x32_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_db_64x64x32_gu_geglu_q8_0", impl_->pso_mma_db_64x64x32_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_db_32x64x32_q4_k", impl_->pso_mma_db_32x64x32_q4_k) ||
            !load_pso("matmul_mma_db_32x64x32_q6_k", impl_->pso_mma_db_32x64x32_q6_k) ||
            !load_pso("matmul_mma_db_32x64x32_q8_0", impl_->pso_mma_db_32x64x32_q8_0) ||
            !load_pso("matmul_mma_db_32x64x32_gu_geglu_q4_k", impl_->pso_mma_db_32x64x32_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_db_32x64x32_gu_geglu_q8_0", impl_->pso_mma_db_32x64x32_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_db_64x64x32_qkv_q4k_q4k_q4k", impl_->pso_mma_db_64x64x32_qkv_q4k_q4k_q4k) ||
            !load_pso("matmul_mma_db_64x64x32_qkv_q4k_q4k_q6k", impl_->pso_mma_db_64x64x32_qkv_q4k_q4k_q6k) ||
            !load_pso("matmul_mma_db_64x64x32_qkv_q8_0_q8_0_q8_0", impl_->pso_mma_db_64x64x32_qkv_q8_0_q8_0_q8_0) ||
            !load_pso("matmul_mma_db_32x64x32_qkv_q4k_q4k_q4k", impl_->pso_mma_db_32x64x32_qkv_q4k_q4k_q4k) ||
            !load_pso("matmul_mma_db_32x64x32_qkv_q4k_q4k_q6k", impl_->pso_mma_db_32x64x32_qkv_q4k_q4k_q6k) ||
            !load_pso("matmul_mma_db_32x64x32_qkv_q8_0_q8_0_q8_0", impl_->pso_mma_db_32x64x32_qkv_q8_0_q8_0_q8_0) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_q4_k", impl_->pso_mma_db_64x64x32_8sg_q4_k) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_q6_k", impl_->pso_mma_db_64x64x32_8sg_q6_k) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_q8_0", impl_->pso_mma_db_64x64x32_8sg_q8_0) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_gu_geglu_q4_k", impl_->pso_mma_db_64x64x32_8sg_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_gu_geglu_q8_0", impl_->pso_mma_db_64x64x32_8sg_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_qkv_q4k_q4k_q4k", impl_->pso_mma_db_64x64x32_8sg_qkv_q4k_q4k_q4k) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_qkv_q4k_q4k_q6k", impl_->pso_mma_db_64x64x32_8sg_qkv_q4k_q4k_q6k) ||
            !load_pso("matmul_mma_db_64x64x32_8sg_qkv_q8_0_q8_0_q8_0", impl_->pso_mma_db_64x64x32_8sg_qkv_q8_0_q8_0_q8_0) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_q4_k", impl_->pso_mma_db_8x8_64x64x32_q4_k) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_q6_k", impl_->pso_mma_db_8x8_64x64x32_q6_k) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_q8_0", impl_->pso_mma_db_8x8_64x64x32_q8_0) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_gu_geglu_q4_k", impl_->pso_mma_db_8x8_64x64x32_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_gu_geglu_q8_0", impl_->pso_mma_db_8x8_64x64x32_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_qkv_q4k_q4k_q4k", impl_->pso_mma_db_8x8_64x64x32_qkv_q4k_q4k_q4k) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_qkv_q4k_q4k_q6k", impl_->pso_mma_db_8x8_64x64x32_qkv_q4k_q4k_q6k) ||
            !load_pso("matmul_mma_db_8x8_64x64x32_qkv_q8_0_q8_0_q8_0", impl_->pso_mma_db_8x8_64x64x32_qkv_q8_0_q8_0_q8_0) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_q4_k", impl_->pso_mma_db_8x8_32x64x32_q4_k) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_q6_k", impl_->pso_mma_db_8x8_32x64x32_q6_k) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_q8_0", impl_->pso_mma_db_8x8_32x64x32_q8_0) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_gu_geglu_q4_k", impl_->pso_mma_db_8x8_32x64x32_gu_geglu_q4_k) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_gu_geglu_q8_0", impl_->pso_mma_db_8x8_32x64x32_gu_geglu_q8_0) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_qkv_q4k_q4k_q4k", impl_->pso_mma_db_8x8_32x64x32_qkv_q4k_q4k_q4k) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_qkv_q4k_q4k_q6k", impl_->pso_mma_db_8x8_32x64x32_qkv_q4k_q4k_q6k) ||
            !load_pso("matmul_mma_db_8x8_32x64x32_qkv_q8_0_q8_0_q8_0", impl_->pso_mma_db_8x8_32x64x32_qkv_q8_0_q8_0_q8_0)) {
            return false;
        }

        // Precompute RoPE inv_freq * freq_scale tables in FP64 -> FP32 (zero pow() on GPU!)
        const int half_dim = cfg_.head_dim / 2;
        const size_t rope_bytes = static_cast<size_t>(half_dim) * sizeof(float);
        id<MTLBuffer> rope_local_stage  = rt->create_shared_buffer(rope_bytes);
        id<MTLBuffer> rope_global_stage = rt->create_shared_buffer(rope_bytes);
        float* inv_loc = static_cast<float*>(rope_local_stage.contents);
        float* inv_glb = static_cast<float*>(rope_global_stage.contents);
        for (int i = 0; i < half_dim; ++i) {
            double exp_arg = -static_cast<double>(2 * i) / static_cast<double>(cfg_.head_dim);
            inv_loc[i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_freq_base_local), exp_arg));
            inv_glb[i] = static_cast<float>(std::pow(static_cast<double>(cfg_.rope_freq_base_global), exp_arg)
                                            * static_cast<double>(cfg_.rope_freq_scale_global));
        }

        // Plan all tensors: F32 norms, standard quantized matrices, and interleaved Gate+Up pairs
        struct TensorPlan {
            const GGUFTensorInfo* info;
            const GGUFTensorInfo* info2; // non-null for interleaved gate+up
            WeightRef* ref;
            size_t repacked_bytes;
            size_t raw_bytes;
            size_t arena_idx;
            size_t arena_off;
        };
        std::vector<TensorPlan> quant_plans;
        std::vector<TensorPlan> norm_plans;

        auto plan_tensor = [&](const std::string& name, WeightRef& ref, bool required) -> bool {
            const auto* info = gguf.get_tensor(name);
            if (!info) {
                if (required && err_out) *err_out = "Missing required GGUF tensor: " + name;
                return !required;
            }
            ref.type = info->type;
            ref.ne0 = info->dims[0];
            ref.ne1 = (info->n_dims >= 2) ? info->dims[1] : 1;
            if (info->type == GGMLType::F32) {
                norm_plans.push_back({info, nullptr, &ref, info->n_bytes, info->n_bytes, 0, 0});
            } else if (info->type == GGMLType::Q4_K || info->type == GGMLType::Q6_K || info->type == GGMLType::Q8_0) {
                size_t rb = repacked_tensor_bytes(info->type, ref.ne0, ref.ne1);
                quant_plans.push_back({info, nullptr, &ref, rb, info->n_bytes, 0, 0});
            } else {
                if (err_out) *err_out = "Unsupported quant type for tensor " + name;
                return false;
            }
            return true;
        };

        auto plan_interleaved_gu = [&](const std::string& g_name, const std::string& u_name, WeightRef& ref) -> bool {
            const auto* ig = gguf.get_tensor(g_name);
            const auto* iu = gguf.get_tensor(u_name);
            if (!ig || !iu) {
                if (err_out) *err_out = "Missing required FFN gate/up tensor: " + g_name;
                return false;
            }
            if (ig->type != iu->type || ig->dims[0] != iu->dims[0] || ig->dims[1] != iu->dims[1] ||
                (ig->type != GGMLType::Q4_K && ig->type != GGMLType::Q8_0)) {
                if (err_out) *err_out = "Gate/Up quant or shape mismatch: " + g_name;
                return false;
            }
            ref.type = ig->type;
            ref.ne0 = ig->dims[0];
            ref.ne1 = ig->dims[1];
            size_t rb = repacked_interleaved_gu_bytes(ig->type, ref.ne0, ref.ne1);
            quant_plans.push_back({ig, iu, &ref, rb, ig->n_bytes + iu->n_bytes, 0, 0});
            return true;
        };

        if (!plan_tensor("token_embd.weight", impl_->token_embd, true)) return false;
        if (!plan_tensor("output_norm.weight", impl_->output_norm, true)) return false;
        const bool has_output_weight = (gguf.get_tensor("output.weight") != nullptr);
        if (has_output_weight) {
            if (!plan_tensor("output.weight", impl_->output_weight, true)) return false;
        }

        cfg_.vocab_size = static_cast<int>(impl_->token_embd.ne1);

        impl_->layers.resize(cfg_.n_layers);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            auto& lw = impl_->layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            if (!plan_tensor(p + "attn_norm.weight", lw.attn_norm, true) ||
                !plan_tensor(p + "attn_q.weight", lw.attn_q, true) ||
                !plan_tensor(p + "attn_k.weight", lw.attn_k, true) ||
                !plan_tensor(p + "attn_v.weight", lw.attn_v, true) ||
                !plan_tensor(p + "attn_q_norm.weight", lw.attn_q_norm, true) ||
                !plan_tensor(p + "attn_k_norm.weight", lw.attn_k_norm, true) ||
                !plan_tensor(p + "attn_output.weight", lw.attn_output, true) ||
                !plan_tensor(p + "post_attention_norm.weight", lw.post_attn_norm, true) ||
                !plan_tensor(p + "ffn_norm.weight", lw.ffn_norm, true) ||
                !plan_interleaved_gu(p + "ffn_gate.weight", p + "ffn_up.weight", lw.ffn_gate_up) ||
                !plan_tensor(p + "ffn_down.weight", lw.ffn_down, true) ||
                !plan_tensor(p + "post_ffw_norm.weight", lw.post_ffw_norm, true)) {
                return false;
            }
        }

        // 1. Copy all F32 norm tensors into a single compact staging MTLBuffer
        size_t norm_total = 0;
        for (auto& np : norm_plans) {
            np.arena_off = align_up(norm_total, 256);
            norm_total = np.arena_off + np.repacked_bytes;
        }
        id<MTLBuffer> norm_stage = rt->create_shared_buffer(norm_total);
        uint8_t* norm_base = static_cast<uint8_t*>(norm_stage.contents);
        for (auto& np : norm_plans) {
            std::memcpy(norm_base + np.arena_off, gguf.tensor_data(*np.info), np.info->n_bytes);
            np.ref->buf = norm_stage;
            np.ref->offset = np.arena_off;
        }

        // 2. Plan arena allocation(s) for repacked quantized weights
        const size_t max_buf = std::min(runtime.max_buffer_length(), size_t(16ULL << 30));
        std::vector<size_t> arena_sizes;
        arena_sizes.push_back(0);
        size_t raw_quant_bytes = 0;
        size_t total_repacked_bytes = 0;

        for (auto& qp : quant_plans) {
            raw_quant_bytes += qp.raw_bytes;
            size_t off = align_up(arena_sizes.back(), 256);
            if (off + qp.repacked_bytes > max_buf && arena_sizes.back() > 0) {
                arena_sizes.push_back(0);
                off = 0;
            }
            qp.arena_idx = arena_sizes.size() - 1;
            qp.arena_off = off;
            arena_sizes.back() = off + qp.repacked_bytes;
            total_repacked_bytes += qp.repacked_bytes;
        }

        auto t_repack_start = std::chrono::steady_clock::now();

        std::vector<id<MTLBuffer>> weight_stages(arena_sizes.size(), nil);
        std::vector<uint8_t*> arena_ptrs(arena_sizes.size(), nullptr);
        for (size_t i = 0; i < arena_sizes.size(); ++i) {
            weight_stages[i] = rt->create_shared_buffer(arena_sizes[i]);
            if (!weight_stages[i]) {
                if (err_out) *err_out = "Failed to allocate repacked weight arena buffer";
                return false;
            }
            arena_ptrs[i] = static_cast<uint8_t*>(weight_stages[i].contents);
        }

        std::vector<RepackJob> jobs;
        jobs.reserve(quant_plans.size() + 128);
        constexpr uint64_t kTilesPerJob = 512;

        for (auto& qp : quant_plans) {
            qp.ref->buf = weight_stages[qp.arena_idx];
            qp.ref->offset = qp.arena_off;
            uint8_t* dst = arena_ptrs[qp.arena_idx] + qp.arena_off;
            const uint64_t n_tiles = qp.info2 ? ((qp.ref->ne1 + 1) / 2) : ((qp.ref->ne1 + 3) / 4);
            for (uint64_t t0 = 0; t0 < n_tiles; t0 += kTilesPerJob) {
                uint64_t t1 = std::min(n_tiles, t0 + kTilesPerJob);
                jobs.push_back({qp.info, qp.info2, qp.ref, dst, t0, t1});
            }
        }

        const unsigned hw_threads = std::thread::hardware_concurrency();
        const unsigned n_threads = std::max(1u, std::min(12u, hw_threads ? hw_threads : 8u));
        std::atomic<size_t> next_job{0};

        auto worker = [&]() {
            while (true) {
                size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                if (idx >= jobs.size()) break;
                const auto& job = jobs[idx];
                const uint8_t* src = gguf.tensor_data(*job.info);
                const uint64_t K = job.dst_ref->ne0;
                const uint64_t N = job.dst_ref->ne1;
                if (job.info2) {
                    const uint8_t* src2 = gguf.tensor_data(*job.info2);
                    if (job.dst_ref->type == GGMLType::Q4_K) {
                        repack_interleaved_gu_q4_k_range(src, src2, reinterpret_cast<HostTileQ4_K*>(job.dst_ptr),
                                                         K, N, job.tile_begin, job.tile_end);
                    } else {
                        repack_interleaved_gu_q8_0_range(src, src2, reinterpret_cast<HostTileQ8_0*>(job.dst_ptr),
                                                         K, N, job.tile_begin, job.tile_end);
                    }
                } else {
                    switch (job.dst_ref->type) {
                        case GGMLType::Q8_0:
                            repack_q8_0_range(src, reinterpret_cast<HostTileQ8_0*>(job.dst_ptr),
                                              K, N, job.tile_begin, job.tile_end);
                            break;
                        case GGMLType::Q4_K:
                            repack_q4_k_range(src, reinterpret_cast<HostTileQ4_K*>(job.dst_ptr),
                                              K, N, job.tile_begin, job.tile_end);
                            break;
                        case GGMLType::Q6_K:
                            repack_q6_k_range(src, reinterpret_cast<HostTileQ6_K*>(job.dst_ptr),
                                              K, N, job.tile_begin, job.tile_end);
                            break;
                        default:
                            break;
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve(n_threads);
        for (unsigned ti = 0; ti < n_threads; ++ti) {
            pool.emplace_back(worker);
        }
        for (auto& th : pool) {
            th.join();
        }

        // Release raw mmap'd GGUF pages from RSS so memory delta is strictly the repacked delta!
        if (gguf.mutable_data() && gguf.mapped_size() > 0) {
            madvise(gguf.mutable_data(), gguf.mapped_size(), MADV_DONTNEED);
        }

        auto t_repack_end = std::chrono::steady_clock::now();
        double repack_ms = std::chrono::duration<double, std::milli>(t_repack_end - t_repack_start).count();

        // 3. Blit repacked weights + norms + RoPE tables into MTLStorageModePrivate via one-shot GPU blit!
        double blit_ms = 0.0;
        impl_->weight_arenas.resize(arena_sizes.size());
        if (impl_->use_private_mem) {
            auto t_blit_start = std::chrono::steady_clock::now();
            impl_->norm_weights_buf = rt->create_private_buffer(norm_total);
            impl_->rope_inv_freq_local_buf = rt->create_private_buffer(rope_bytes);
            impl_->rope_inv_freq_global_buf = rt->create_private_buffer(rope_bytes);
            for (size_t i = 0; i < arena_sizes.size(); ++i) {
                impl_->weight_arenas[i] = rt->create_private_buffer(arena_sizes[i]);
                if (!impl_->weight_arenas[i]) {
                    if (err_out) *err_out = "Failed to allocate private weight arena buffer";
                    return false;
                }
            }
            id<MTLCommandBuffer> bcb = [rt->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
            [blit copyFromBuffer:norm_stage sourceOffset:0 toBuffer:impl_->norm_weights_buf destinationOffset:0 size:norm_total];
            [blit copyFromBuffer:rope_local_stage sourceOffset:0 toBuffer:impl_->rope_inv_freq_local_buf destinationOffset:0 size:rope_bytes];
            [blit copyFromBuffer:rope_global_stage sourceOffset:0 toBuffer:impl_->rope_inv_freq_global_buf destinationOffset:0 size:rope_bytes];
            for (size_t i = 0; i < arena_sizes.size(); ++i) {
                [blit copyFromBuffer:weight_stages[i] sourceOffset:0 toBuffer:impl_->weight_arenas[i] destinationOffset:0 size:arena_sizes[i]];
            }
            [blit endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            if (bcb.error) {
                if (err_out) *err_out = std::string("Private weight blit failed: ") + bcb.error.localizedDescription.UTF8String;
                return false;
            }
            for (auto& np : norm_plans) {
                np.ref->buf = impl_->norm_weights_buf;
            }
            for (auto& qp : quant_plans) {
                qp.ref->buf = impl_->weight_arenas[qp.arena_idx];
            }
            auto t_blit_end = std::chrono::steady_clock::now();
            blit_ms = std::chrono::duration<double, std::milli>(t_blit_end - t_blit_start).count();
        } else {
            impl_->norm_weights_buf = norm_stage;
            impl_->rope_inv_freq_local_buf = rope_local_stage;
            impl_->rope_inv_freq_global_buf = rope_global_stage;
            for (size_t i = 0; i < arena_sizes.size(); ++i) {
                impl_->weight_arenas[i] = weight_stages[i];
            }
        }
        weight_stages.clear();
        norm_stage = nil;
        rope_local_stage = nil;
        rope_global_stage = nil;

        if (!has_output_weight) {
            impl_->output_weight = impl_->token_embd;
        }

        double raw_gib = raw_quant_bytes / (1024.0 * 1024.0 * 1024.0);
        double rep_gib = total_repacked_bytes / (1024.0 * 1024.0 * 1024.0);
        double delta_mib = (static_cast<double>(total_repacked_bytes) - static_cast<double>(raw_quant_bytes)) / (1024.0 * 1024.0);
        double delta_pct = raw_quant_bytes ? (100.0 * (static_cast<double>(total_repacked_bytes) - static_cast<double>(raw_quant_bytes)) / static_cast<double>(raw_quant_bytes)) : 0.0;

        std::fprintf(stderr,
                     "[Model] Repacked %zu quantized tensors (34 interleaved Gate+Up) across %u threads in %.1f ms "
                     "(%.3f GiB -> %.3f GiB, delta %+.1f MiB / %+.2f%%, sk=%u/%u/%u/%u/%u, private=%u blit=%.1f ms, fcv=%u)\n",
                     quant_plans.size() + 34, n_threads, repack_ms,
                     raw_gib, rep_gib, delta_mib, delta_pct,
                     impl_->sk_qkv, impl_->sk_o, impl_->sk_down, impl_->sk_gu, impl_->sk_lm,
                     impl_->use_private_mem, blit_ms, impl_->use_fcv);

        // Allocate scratch buffers (GPU-only buffers in MTLStorageModePrivate when enabled!)
        auto alloc_gpu_buf = [&](size_t bytes) -> id<MTLBuffer> {
            return impl_->use_private_mem ? rt->create_private_buffer(bytes) : rt->create_shared_buffer(bytes);
        };
        const size_t H = static_cast<size_t>(cfg_.hidden_size);
        const size_t FF = static_cast<size_t>(cfg_.intermediate_size);
        const size_t QDIM = static_cast<size_t>(cfg_.n_heads) * cfg_.head_dim;
        const size_t KVDIM = static_cast<size_t>(cfg_.n_kv_heads) * cfg_.head_dim;

        impl_->tokens_buf          = rt->create_shared_buffer(kMaxPrefillChunk * sizeof(int32_t));
        impl_->x_buf               = alloc_gpu_buf(kMaxPrefillChunk * H * sizeof(float));
        impl_->norm_buf            = alloc_gpu_buf(kMaxPrefillChunk * H * sizeof(float));
        impl_->x_f16_buf           = alloc_gpu_buf(kMaxPrefillChunk * H * sizeof(uint16_t));
        impl_->q_buf               = alloc_gpu_buf(kMaxPrefillChunk * QDIM * sizeof(float));
        impl_->q_f16_buf           = alloc_gpu_buf(kMaxPrefillChunk * QDIM * sizeof(uint16_t));
        impl_->k_buf               = alloc_gpu_buf(kMaxPrefillChunk * KVDIM * sizeof(float));
        impl_->v_buf               = alloc_gpu_buf(kMaxPrefillChunk * KVDIM * sizeof(float));
        impl_->attn_out_buf        = alloc_gpu_buf(kMaxPrefillChunk * QDIM * sizeof(float));
        impl_->attn_partial_ml_buf = alloc_gpu_buf(static_cast<size_t>(cfg_.n_heads) * kMaxAttnSplits * 2 * sizeof(float));
        impl_->attn_partial_o_buf  = alloc_gpu_buf(static_cast<size_t>(cfg_.n_heads) * kMaxAttnSplits * cfg_.head_dim * sizeof(float));
        impl_->proj_buf            = alloc_gpu_buf(kMaxPrefillChunk * H * sizeof(float));
        impl_->gate_buf            = alloc_gpu_buf(kMaxPrefillChunk * FF * sizeof(float));
        impl_->logits_buf          = rt->create_shared_buffer(static_cast<size_t>(cfg_.vocab_size) * sizeof(float));
        impl_->argmax_buf          = rt->create_shared_buffer(kMaxArgmaxGroups * sizeof(ArgmaxPair));
        impl_->argmax_atomic_buf   = rt->create_shared_buffer(kArgmaxAtomicBuckets * kArgmaxAtomicStride * sizeof(uint64_t));
        impl_->argmax_token_buf    = rt->create_shared_buffer(sizeof(uint32_t));
        impl_->param_buf           = rt->create_shared_buffer(65536);
        impl_->param_base          = static_cast<uint8_t*>(impl_->param_buf.contents);

        // Allocate Coalesced Head-Major KV caches in MTLStorageModePrivate: [n_kv_heads, kv_stride_slots, head_dim]
        const size_t slots_total = static_cast<size_t>(cfg_.n_kv_heads) * impl_->kv_stride_slots;
        const size_t kv_bytes_per_layer = (impl_->kv_quant == KVQuantType::Q8_0)
            ? (slots_total * (static_cast<size_t>(cfg_.head_dim) * sizeof(int8_t) + 8 * sizeof(uint16_t)))
            : (slots_total * static_cast<size_t>(cfg_.head_dim) * sizeof(uint16_t));
        impl_->k_cache.resize(cfg_.n_layers);
        impl_->v_cache.resize(cfg_.n_layers);
        for (int il = 0; il < cfg_.n_layers; ++il) {
            impl_->k_cache[il] = alloc_gpu_buf(kv_bytes_per_layer);
            impl_->v_cache[il] = alloc_gpu_buf(kv_bytes_per_layer);
        }

        // 4. Attach MTLResidencySet (macOS 15+) to MTLCommandQueue so weights, KV cache & scratch stay resident!
        size_t resident_count = 0;
        if (impl_->use_residency_set) {
            if (@available(macOS 15.0, *)) {
                MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
                rdesc.label = @"Gemma3ModelResidencySet";
                rdesc.initialCapacity = impl_->weight_arenas.size() + 2 * cfg_.n_layers + 32;
                NSError* rerr = nil;
                id<MTLResidencySet> rset = [rt->device newResidencySetWithDescriptor:rdesc error:&rerr];
                if (rset) {
                    auto add_res = [&](id<MTLBuffer> b) {
                        if (b) {
                            [rset addAllocation:b];
                            ++resident_count;
                        }
                    };
                    for (auto& arena : impl_->weight_arenas) add_res(arena);
                    add_res(impl_->norm_weights_buf);
                    add_res(impl_->rope_inv_freq_local_buf);
                    add_res(impl_->rope_inv_freq_global_buf);
                    for (int il = 0; il < cfg_.n_layers; ++il) {
                        add_res(impl_->k_cache[il]);
                        add_res(impl_->v_cache[il]);
                    }
                    add_res(impl_->tokens_buf);
                    add_res(impl_->x_buf);
                    add_res(impl_->norm_buf);
                    add_res(impl_->x_f16_buf);
                    add_res(impl_->q_buf);
                    add_res(impl_->q_f16_buf);
                    add_res(impl_->k_buf);
                    add_res(impl_->v_buf);
                    add_res(impl_->attn_out_buf);
                    add_res(impl_->attn_partial_ml_buf);
                    add_res(impl_->attn_partial_o_buf);
                    add_res(impl_->proj_buf);
                    add_res(impl_->gate_buf);
                    add_res(impl_->logits_buf);
                    add_res(impl_->argmax_buf);
                    add_res(impl_->argmax_atomic_buf);
                    add_res(impl_->argmax_token_buf);
                    add_res(impl_->param_buf);

                    [rset commit];
                    [rset requestResidency];
                    [rt->queue addResidencySet:rset];
                    impl_->residency_set = rset;
                } else if (rerr) {
                    std::fprintf(stderr, "[Metal Warning] Failed to create MTLResidencySet: %s\n",
                                 rerr.localizedDescription.UTF8String);
                }
            }
        }

        auto t_load_end = std::chrono::steady_clock::now();
        double total_load_ms = std::chrono::duration<double, std::milli>(t_load_end - t_load_start).count();
        std::fprintf(stderr,
                     "[Model] Allocated %s Head-Major KV cache (%s): %.2f MiB (%d layers x %d heads x %u padded slots) | "
                     "MTLResidencySet=%zu bufs | total load=%.1f ms\n",
                     impl_->kv_quant == KVQuantType::Q8_0 ? "Q8_0" : "FP16",
                     impl_->use_private_mem ? "Private" : "Shared",
                     (2.0 * cfg_.n_layers * kv_bytes_per_layer) / (1024.0 * 1024.0),
                     cfg_.n_layers, cfg_.n_kv_heads, impl_->kv_stride_slots,
                     resident_count, total_load_ms);
    }

    return true;
}

void Gemma3Model::reset_kv_cache() {
    impl_->wait_pending_cb();
    impl_->cached_tokens.clear();
}

const float* Gemma3Model::prefill(const std::vector<int32_t>& tokens,
                                  bool cache_prompt,
                                  int* reused_prefix_out,
                                  bool greedy_only,
                                  int32_t forbid_eog0,
                                  int32_t forbid_eog1) {
    if (tokens.empty() || static_cast<int>(tokens.size()) > max_ctx_) {
        return nullptr;
    }
    if (!impl_->wait_pending_cb()) return nullptr;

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
        size_t chunk_len = std::min(static_cast<size_t>(impl_->prefill_chunk), total - pos);
        bool is_last_chunk = (pos + chunk_len == total);
        if (!impl_->run_chunk(cfg_, tokens.data() + pos,
                              static_cast<uint32_t>(chunk_len),
                              static_cast<uint32_t>(pos),
                              is_last_chunk,
                              greedy_only,
                              forbid_eog0,
                              forbid_eog1,
                              false)) {
            impl_->cached_tokens.clear();
            return nullptr;
        }
        pos += chunk_len;
    }

    impl_->cached_tokens = tokens;
    return static_cast<const float*>(impl_->logits_buf.contents);
}

const float* Gemma3Model::decode_step(int32_t token_id, int pos,
                                      bool greedy_only,
                                      int32_t forbid_eog0,
                                      int32_t forbid_eog1) {
    if (pos < 0 || pos >= max_ctx_) return nullptr;

    if (!impl_->run_chunk(cfg_, &token_id, 1, static_cast<uint32_t>(pos), true,
                          greedy_only, forbid_eog0, forbid_eog1, false)) {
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

bool Gemma3Model::decode_step_submit(int32_t token_id, int pos,
                                     bool greedy_only,
                                     int32_t forbid_eog0,
                                     int32_t forbid_eog1) {
    if (pos < 0 || pos >= max_ctx_) return false;
    if (!impl_->run_chunk(cfg_, &token_id, 1, static_cast<uint32_t>(pos), true,
                          greedy_only, forbid_eog0, forbid_eog1, true)) {
        impl_->cached_tokens.clear();
        return false;
    }
    impl_->pending_token_id = token_id;
    impl_->pending_pos = pos;
    return true;
}

const float* Gemma3Model::decode_step_wait() {
    if (!impl_->wait_pending_cb()) return nullptr;
    return static_cast<const float*>(impl_->logits_buf.contents);
}

void Gemma3Model::wait_pending() {
    impl_->wait_pending_cb();
}

int32_t Gemma3Model::greedy_argmax() const {
    if (!impl_->argmax_valid) return -1;
    if (impl_->argmax_used_atomic && impl_->argmax_atomic_buf) {
        const auto* buckets = static_cast<const uint64_t*>(impl_->argmax_atomic_buf.contents);
        uint64_t best_key = 0;
        for (uint32_t b = 0; b < kArgmaxAtomicBuckets; ++b) {
            const uint64_t k = buckets[b * kArgmaxAtomicStride];
            if (k > best_key) best_key = k;
        }
        if (best_key == 0) return -1;
        return static_cast<int32_t>(0xFFFFFFFFu - static_cast<uint32_t>(best_key & 0xFFFFFFFFu));
    }
    if (impl_->argmax_token_buf && impl_->lm_mode == 0) {
        return static_cast<int32_t>(*static_cast<const uint32_t*>(impl_->argmax_token_buf.contents));
    }
    if (!impl_->argmax_buf) return -1;
    const auto* pairs = static_cast<const ArgmaxPair*>(impl_->argmax_buf.contents);
    float best_v = pairs[0].val;
    uint32_t best_i = pairs[0].idx;
    const uint32_t n_groups = impl_->active_argmax_groups;
    for (uint32_t g = 1; g < n_groups; ++g) {
        if (pairs[g].val > best_v || (pairs[g].val == best_v && pairs[g].idx < best_i)) {
            best_v = pairs[g].val;
            best_i = pairs[g].idx;
        }
    }
    return static_cast<int32_t>(best_i);
}

uint32_t Gemma3Model::last_decode_dispatches() const {
    return impl_->last_decode_dispatches;
}

uint32_t Gemma3Model::last_prefill_dispatches() const {
    return impl_->last_prefill_dispatches;
}

} // namespace gemma
