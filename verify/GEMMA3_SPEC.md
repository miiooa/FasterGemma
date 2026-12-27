# Gemma 3 4B-IT Verified Architecture, GGUF & Quantization Specification

Verified directly against:
- `models/gemma-3-4b-it-Q4_K_M.gguf` (2,489,757,856 B, 444 tensors, GGUF v3)
- `models/gemma-3-4b-it-Q8_0.gguf` (4,130,226,336 B, 444 tensors, GGUF v3)
- `third_party/llama.cpp/src/models/gemma3.cpp`
- `third_party/llama.cpp/src/llama-model.cpp`, `llama-hparams.cpp`, `llama-hparams.h`, `llama-graph.cpp`, `llama-context.cpp`, `llama-vocab.cpp`
- `third_party/llama.cpp/ggml/src/ggml-common.h`, `ggml-quants.c`, `ggml-metal/kernels/{dequantize.h,rope.metal,norm.metal,unary.metal,common.h}`

---

## 1. Model Hyperparameters (Gemma 3 4B-IT Text Backbone)

| Parameter | GGUF Metadata Key | Value | Notes |
|---|---|---|---|
| Architecture | `general.architecture` | `"gemma3"` | Text backbone only (no vision tensors in GGUF) |
| Layers (`n_layer`) | `gemma3.block_count` | `34` | `LLM_TYPE_4B` |
| Hidden size (`n_embd`) | `gemma3.embedding_length` | `2560` | Residual stream dimension |
| FFN intermediate (`n_ff`) | `gemma3.feed_forward_length` | `10240` | `4 * hidden_size` |
| Query heads (`n_head`) | `gemma3.attention.head_count` | `8` | `n_head * head_dim = 2048` (**!= `n_embd`!**) |
| KV heads (`n_head_kv`) | `gemma3.attention.head_count_kv` | `4` | GQA group size `n_gqa = 2` (`hk = hq / 2`) |
| Head dim (`n_embd_head`) | `gemma3.attention.key_length` / `value_length` | `256` | `Q` proj out = `2048`, `K`/`V` proj out = `1024`, `O` proj in = `2048` |
| Vocab size (`n_vocab`) | `token_embd.weight` `ne[1]` / `tokenizer.ggml.tokens` len | **`262144`** | **WARNING:** HF `config.json` says `262208`, but BOTH GGUF files have `262144` rows. Always use `token_embd.weight` `ne[1]`! |
| Context length | `gemma3.context_length` | `131072` | Engine default `--ctx-size 8192` |
| RMSNorm epsilon | `gemma3.attention.layer_norm_rms_epsilon` | `1e-6f` | Exact float32 in GGUF: `9.999999974752427e-07` |
| Embedding scale | Hardcoded in `gemma3.cpp:89` | `sqrtf(2560.0f)` | `= 50.59644256269407f` |
| Attention scale (`query_pre_attn_scalar`) | Hardcoded in `gemma3.cpp:29-31` | `1.0f / sqrtf(256.0f)` | `= 0.0625f` (`1/16`); for 4B uses `1/sqrt(head_dim)` |
| Sliding window (`n_swa`) | `gemma3.attention.sliding_window` | `1024` | `LLAMA_SWA_TYPE_STANDARD` |
| SWA layer pattern | `load_swa_pattern(ml, 6, dense_first=false)` | `5:1` local:global | Global iff `il % 6 == 5` (see §2.4) |
| Global RoPE freq base | `gemma3.rope.freq_base` | `1000000.0f` | Applied on global layers only |
| Global RoPE linear scale | `gemma3.rope.scaling.type="linear"`, `.factor=8.0` | `freq_scale = 0.125f` | `1.0f / 8.0f`, applied on **global layers only** |
| Local (SWA) RoPE freq base | Default `llama-hparams.h:173` (NOT in GGUF KV!) | `10000.0f` | `rope_freq_base_train_swa = 10000.0f` |
| Local (SWA) RoPE scale | Default `llama-hparams.h:175` | `freq_scale = 1.0f` | **NO linear scaling** on local SWA layers! |
| RoPE style | `llama-model.cpp:3577,3633` | **NEOX (`LLAMA_ROPE_TYPE_NEOX`)** | Half-split pairs `(d, d + 128)`, NOT interleaved! |
| Attention biases | None | `false` | Zero bias tensors in model |
| Attention logit softcapping | None | Disabled (`0.0f`) | Not used in Gemma 3 |
| Final logit softcapping | `gemma3.final_logit_softcapping` (absent) | Disabled (`0.0f`) | Confirmed absent in GGUF KV & `config.json` |
| Output LM head | `output.weight` absent (`gemma3.cpp:44-46`) | **Tied to `token_embd.weight`** | Shape `[2560, 262144]` |

---

## 2. Exact Forward-Pass Graph Order (`gemma3.cpp:82-199`)

> **GGML Dimension & Matrix Multiply Convention:**
> GGUF tensor dimensions are stored in GGML order `[ne0, ne1]` where `ne0` is the contiguous/innermost row length (`K`, input dimension) and `ne1` is the number of rows (`N`, output dimension).
> Every linear layer computes `y[n] = sum_{k=0..ne0-1} W[n, k] * x[k]` for `n in 0..ne1-1`.

### 2.1 Token Embedding Lookup & Scaling
```text
x = dequantize_row(token_embd.weight, token_id) * sqrtf(2560.0f)   // shape [2560], FP32
```
- `token_embd.weight` is `Q6_K` in `Q4_K_M`, `Q8_0` in `Q8_0`.
- Scaling factor is `sqrtf(float(n_embd)) = 50.59644256269407f`.

### 2.2 RMSNorm Formula (`+1.0` IS ALREADY FOLDED IN GGUF!)
Verified BOTH from `gemma3.cpp` + `norm.metal:155-168` (`LLM_NORM_RMS` multiplies directly by `w`) AND empirically from all 205 F32 norm tensors in both GGUFs:

| Norm Tensor Role | Count | Shape | Mean | Median | `frac > 0.5` | Verdict |
|---|---:|---|---:|---:|---:|---|
| `attn_norm` | 34 | `[2560]` | `+9.6705` | `+6.8750` | `0.999` | `+1.0` folded |
| `post_attention_norm` | 34 | `[2560]` | `+38.1455` | `+16.8750` | `0.917` | `+1.0` folded |
| `ffn_norm` | 34 | `[2560]` | `+7.1597` | `+4.3750` | `0.997` | `+1.0` folded |
| `post_ffw_norm` | 34 | `[2560]` | `+58.9542` | `+21.5000` | `0.998` | `+1.0` folded |
| `attn_q_norm` | 34 | `[256]` | `+1.4744` | `+1.5078` | `0.937` | `+1.0` folded |
| `attn_k_norm` | 34 | `[256]` | `+1.7137` | `+1.5977` | `0.903` | `+1.0` folded |
| `output_norm` | 1 | `[2560]` | `+10.9893` | `+8.1875` | `0.999` | `+1.0` folded |

**DO NOT add `+1.0` to norm weights!** Use standard FP32 RMSNorm:
```cpp
float mean_sq = (1.0f / float(D)) * sum_{i=0..D-1} (x[i] * x[i]);
float inv_rms = 1.0f / sqrt(mean_sq + 1e-6f);
y[i] = (x[i] * inv_rms) * w[i];
```

### 2.3 Transformer Layer Block (`for il = 0; il < 34; ++il`)

```text
// 1. Pre-Attention RMSNorm
h = RMSNorm(x, blk.{il}.attn_norm.weight)                       // [2560]

// 2. Q, K, V Projections (no bias)
Q = blk.{il}.attn_q.weight @ h                                  // [2048] -> [8, 256]
K = blk.{il}.attn_k.weight @ h                                  // [1024] -> [4, 256]
V = blk.{il}.attn_v.weight @ h                                  // [1024] -> [4, 256]

// 3. Per-Head QK-Norm (BEFORE RoPE!)
for hq in 0..7: Q[hq] = RMSNorm(Q[hq], blk.{il}.attn_q_norm.weight)  // [256]
for hk in 0..3: K[hk] = RMSNorm(K[hk], blk.{il}.attn_k_norm.weight)  // [256]

// 4. NeoX RoPE (AFTER QK-Norm! Different base & scale for local vs global!)
Q = RoPE_NEOX(Q, pos, freq_base(il), freq_scale(il))            // [8, 256]
K = RoPE_NEOX(K, pos, freq_base(il), freq_scale(il))            // [4, 256]

// 5. Append K, V to layer il KV cache at position `pos`

// 6. Scaled Dot-Product GQA Attention (scale = 0.0625f = 1/sqrt(256))
//    Query head hq attends to KV head hk = hq / 2
//    Valid key positions p_k for query position p_q:
//      - Global layer:  0 <= p_k <= p_q
//      - Local SWA:     max(0, p_q - 1023) <= p_k <= p_q  (window of 1024 keys inclusive)
for hq in 0..7:
    hk = hq / 2
    scores[p_k] = (dot(Q[hq], K_cache[il][p_k][hk]) * 0.0625f)  // for valid p_k, else -inf
    probs       = softmax_fp32(scores)
    O[hq]       = sum_{p_k} probs[p_k] * V_cache[il][p_k][hk]   // [256]
// Concatenate O[0..7] -> [2048]

// 7. Attention Output Projection + Post-Attention Norm + Residual
attn_out = blk.{il}.attn_output.weight @ O                      // [2560]
attn_out = RMSNorm(attn_out, blk.{il}.post_attention_norm.weight)
sa_out   = x + attn_out                                         // [2560]

// 8. Pre-FFN RMSNorm
f = RMSNorm(sa_out, blk.{il}.ffn_norm.weight)                   // [2560]

// 9. GeGLU FFN (tanh-approximated GELU!)
gate    = blk.{il}.ffn_gate.weight @ f                          // [10240]
up      = blk.{il}.ffn_up.weight   @ f                          // [10240]
act[i]  = gelu_tanh(gate[i]) * up[i]                            // [10240]
ffn_out = blk.{il}.ffn_down.weight @ act                        // [2560]

// 10. Post-FFN Norm + Residual
ffn_out = RMSNorm(ffn_out, blk.{il}.post_ffw_norm.weight)       // [2560]
x       = sa_out + ffn_out                                      // [2560]
```

### 2.4 Hybrid Local (SWA) vs Global Layer Indices & RoPE Parameters
From `gemma3.cpp:7` (`load_swa_pattern(ml, 6)` -> `dense_first = false`) and `llama-hparams.cpp:15`:
```cpp
bool is_swa(int il)    { return (il % 6) < 5; }
bool is_global(int il) { return (il % 6) == 5; }
```

- **Global (full-attention) layers (5 layers)**: **`il ∈ {5, 11, 17, 23, 29}`**
  - Attention mask: Causal only (`0 <= p_k <= p_q`).
  - RoPE: `freq_base = 1000000.0f`, `freq_scale = 0.125f` (`1.0f / 8.0f`, linear scaling; `ext_factor = 0.0f`, `mscale = 1.0f`).
- **Local (SWA) layers (29 layers)**: **`il ∈ {0..4, 6..10, 12..16, 18..22, 24..28, 30..33}`**
  - Attention mask (`llama-hparams.h:587-592`): Masked iff `p_k > p_q` OR `(p_q - p_k) >= 1024`.
    - Equivalently, attend ONLY to `p_k ∈ [max(0, p_q - 1023), p_q]` (up to **1024** tokens including self: e.g., at `p_q = 1024`, key `p_k = 0` IS masked because `1024 - 0 = 1024 >= 1024`, while `p_k = 1` is attended!).
  - RoPE: `freq_base = 10000.0f`, `freq_scale = 1.0f` (**unscaled!**).

### 2.5 Exact NeoX RoPE Math (`rope.metal:106-161`)
For each head vector `v[0..255]` at token position `pos` (`int32_t`), with `n_dims = 256`, `half_dim = 128`:
```cpp
for (int ic = 0; ic < 128; ++ic) {
    // iw = 2 * ic
    float inv_freq = pow(freq_base, -(float)(2 * ic) / 256.0f);
    float theta    = (float)pos * inv_freq * freq_scale;
    float c = cos(theta);
    float s = sin(theta);
    float x0 = v[ic];
    float x1 = v[ic + 128];
    v[ic]       = x0 * c - x1 * s;
    v[ic + 128] = x0 * s + x1 * c;
}
```
> **Note on `llama.cpp` linear scaling (`llama-context.cpp:318-322`):** For `LLAMA_ROPE_SCALING_TYPE_LINEAR`, `yarn_ext_factor = 0.0f` and `yarn_attn_factor = 1.0f`, so `rope_yarn()` simplifies cleanly to `theta = freq_scale * theta_extrap`, `cos_theta = cos(theta)`, `sin_theta = sin(theta)`.

### 2.6 Exact GeGLU Formula (`gemma3.cpp:163`, `unary.metal:314`, `common.h:165-167`)
Gemma 3 uses `LLM_FFN_GELU` (`gelu_pytorch_tanh`), **NOT** `erf`:
```cpp
constexpr float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
constexpr float GELU_COEF_A    = 0.044715f;

inline float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + precise::tanh(SQRT_2_OVER_PI * x * (1.0f + GELU_COEF_A * x * x)));
}

// GeGLU output:
float act = gelu_tanh(gate) * up;
```
*(In MSL, use `precise::tanh(...)` or clamp the tanh argument to `[-10.0f, 10.0f]` to avoid `NaN` from `exp(inf)/exp(inf)` under fast-math!)*

### 2.7 Final Norm & Tied Output Head (`gemma3.cpp:181-198`)
```text
x_final = RMSNorm(x, output_norm.weight)                        // [2560]
logits  = token_embd.weight @ x_final                           // [262144], FP32
```
- During prefill of `N` tokens, you only need to compute `output_norm` and `token_embd.weight @ x_final` for the **last token** (unless full-sequence logits are requested).

---

## 3. Exact GGUF Tensor Inventory & Quant Types

Both GGUF files have **444 tensors** (`34 * 13 + 2`), `GGUF v3`, `general.alignment = 32`, `data_offset = 6539424` bytes.

### 3.1 Unique GGML Quant Types Across BOTH Models
Only **4 tensor types** are needed across BOTH `Q4_K_M` and `Q8_0`:

| Type ID | Name | Elements/Block | Bytes/Block | Bits/Weight | Used in `Q4_K_M` | Used in `Q8_0` |
|---:|---|---:|---:|---:|---|---|
| `0` | `F32` | `1` | `4` | `32.0` | 205 tensors (1.40 MiB, 0.06%) | 205 tensors (1.40 MiB, 0.04%) |
| `8` | `Q8_0` | `32` | `34` | `8.5` | — | **239 tensors (3.839 GiB, 99.96%)** |
| `12` | `Q4_K` | `256` | `144` | `4.5` | **204 tensors (1.424 GiB, 61.58%)** | — |
| `14` | `Q6_K` | `256` | `210` | `6.5625` | **35 tensors (908.50 MiB, 38.36%)** | — |

### 3.2 Per-Role Tensor Map (`[ne0, ne1]` GGML order)

| Tensor Name | Count | Shape `[ne0, ne1]` | `Q4_K_M` Type(s) & Bytes | `Q8_0` Type & Bytes |
|---|---:|---|---|---|
| `token_embd.weight` | 1 | `[2560, 262144]` | **`Q6_K`** (525.00 MiB) | `Q8_0` (680.00 MiB) |
| `output_norm.weight` | 1 | `[2560]` | `F32` (10 KiB) | `F32` (10 KiB) |
| `blk.{i}.attn_norm.weight` | 34 | `[2560]` | `F32` (340 KiB) | `F32` (340 KiB) |
| `blk.{i}.attn_q_norm.weight` | 34 | `[256]` | `F32` (34 KiB) | `F32` (34 KiB) |
| `blk.{i}.attn_k_norm.weight` | 34 | `[256]` | `F32` (34 KiB) | `F32` (34 KiB) |
| `blk.{i}.post_attention_norm.weight` | 34 | `[2560]` | `F32` (340 KiB) | `F32` (340 KiB) |
| `blk.{i}.ffn_norm.weight` | 34 | `[2560]` | `F32` (340 KiB) | `F32` (340 KiB) |
| `blk.{i}.post_ffw_norm.weight` | 34 | `[2560]` | `F32` (340 KiB) | `F32` (340 KiB) |
| `blk.{i}.attn_q.weight` | 34 | `[2560, 2048]` | `Q4_K` ×34 (95.62 MiB) | `Q8_0` ×34 (180.62 MiB) |
| `blk.{i}.attn_k.weight` | 34 | `[2560, 1024]` | `Q4_K` ×34 (47.81 MiB) | `Q8_0` ×34 (90.31 MiB) |
| `blk.{i}.attn_v.weight` | 34 | `[2560, 1024]` | **`Q6_K` ×17 + `Q4_K` ×17** (58.77 MiB)* | `Q8_0` ×34 (90.31 MiB) |
| `blk.{i}.attn_output.weight` | 34 | `[2048, 2560]` | `Q4_K` ×34 (95.62 MiB) | `Q8_0` ×34 (180.62 MiB) |
| `blk.{i}.ffn_gate.weight` | 34 | `[2560, 10240]` | `Q4_K` ×34 (478.12 MiB) | `Q8_0` ×34 (903.12 MiB) |
| `blk.{i}.ffn_up.weight` | 34 | `[2560, 10240]` | `Q4_K` ×34 (478.12 MiB) | `Q8_0` ×34 (903.12 MiB) |
| `blk.{i}.ffn_down.weight` | 34 | `[10240, 2560]` | **`Q6_K` ×17 + `Q4_K` ×17** (587.69 MiB)* | `Q8_0` ×34 (903.12 MiB) |

*\*In `Q4_K_M`, `attn_v` and `ffn_down` are `Q6_K` on layers `{0, 1, 2, 3, 6, 9, 12, 15, 18, 21, 24, 27, 29, 30, 31, 32, 33}` and `Q4_K` on layers `{4, 5, 7, 8, 10, 11, 13, 14, 16, 17, 19, 20, 22, 23, 25, 26, 28}`. Dispatch per-tensor by `tensor.type_id` rather than hardcoding layer lists!*

**Dimension divisibility note:** Every `ne0` (`2560`, `2048`, `10240`) is an exact multiple of `256` (`10`, `8`, `40` super-blocks of 256) and of `32` (`80`, `64`, `320` blocks of 32). Zero remainder handling is needed for K-dimension loops!

---

## 4. Exact C / MSL Block Byte Layouts & Dequantization Formulas

> **CRITICAL ALIGNMENT NOTE FOR MSL / C++:**
> `sizeof(block_q8_0) = 34` and `sizeof(block_q6_K) = 210` are **2-byte aligned, NOT 4-byte aligned**!
> Never cast a `block_q8_0*` or `block_q6_K*` interior pointer to `uint32_t*` without `packed` or unaligned byte/half/uint16 loads. `sizeof(block_q4_K) = 144` IS 16-byte aligned (and `general.alignment = 32`).

### 4.1 `Q8_0` (type_id = 8, `QK8_0 = 32`, `34` bytes/block)

**Struct (`ggml-common.h:276-281`):**
```cpp
struct block_q8_0 {
    half   d;       // 2 bytes: IEEE 754 fp16 delta (offset 0)
    int8_t qs[32];  // 32 bytes: signed int8 quants (offset 2..33)
}; // total: 34 bytes
```

**Exact Dequantization (`ggml-quants.c:556-570`):**
```cpp
// Element j in 0..31 of block b:
float val = float(b.d) * float(b.qs[j]);
```
*(In MSL, `device const packed_char4 *qs = (device const packed_char4 *)b->qs;` loads 4 int8s safely despite 2-byte alignment.)*

### 4.2 `Q4_K` (type_id = 12, `QK_K = 256`, `144` bytes/block)

**Struct (`ggml-common.h:361-372`):**
```cpp
struct block_q4_K {
    half    d;          // 2 bytes: super-block scale for quantized scales (offset 0)
    half    dmin;       // 2 bytes: super-block scale for quantized mins   (offset 2)
    uint8_t scales[12]; // 12 bytes: 8×6-bit scales + 8×6-bit mins packed  (offset 4..15)
    uint8_t qs[128];    // 128 bytes: 256×4-bit unsigned quants            (offset 16..143)
}; // total: 144 bytes
```

**Scale/Min Unpacking (`ggml-quants.c:889-896`, for sub-block `j ∈ 0..7`):**
```cpp
inline void get_scale_min_k4(int j, device const uint8_t *q, thread uint8_t &sc, thread uint8_t &m) {
    if (j < 4) {
        sc = q[j]     & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4);
    }
}
```

**Exact Dequantization (`ggml-quants.c:1539-1561`):**
A 256-element super-block consists of **4 chunks of 64 elements** (`g = 0, 1, 2, 3`). Each chunk reads 32 bytes `q = qs + 32*g` and produces 64 outputs:
- Elements `64*g + 0..31` (sub-block `is = 2*g + 0`): **low nibbles** `q[l] & 0x0F`
- Elements `64*g + 32..63` (sub-block `is = 2*g + 1`): **high nibbles** `q[l] >> 4`

```cpp
float d    = float(b.d);
float dmin = float(b.dmin);
for (int g = 0; g < 4; ++g) {
    uint8_t sc0, m0, sc1, m1;
    get_scale_min_k4(2*g + 0, b.scales, sc0, m0);
    get_scale_min_k4(2*g + 1, b.scales, sc1, m1);
    float d0 = d * float(sc0), min0 = dmin * float(m0);
    float d1 = d * float(sc1), min1 = dmin * float(m1);
    device const uint8_t *q = b.qs + 32 * g;
    for (int l = 0; l < 32; ++l) {
        y[64*g + l]      = d0 * float(q[l] & 0x0F) - min0;
        y[64*g + 32 + l] = d1 * float(q[l] >> 4)   - min1;
    }
}
```
> **Watch the sign!** It is `d * sc * q - dmin * m` (**MINUS** `min`!).

### 4.3 `Q6_K` (type_id = 14, `QK_K = 256`, `210` bytes/block)

**Struct (`ggml-common.h:400-406`):**
```cpp
struct block_q6_K {
    uint8_t ql[128];    // 128 bytes: lower 4 bits of quants (offset 0..127)
    uint8_t qh[64];     // 64 bytes:  upper 2 bits of quants (offset 128..191)
    int8_t  scales[16]; // 16 bytes:  signed int8 sub-block scales (offset 192..207)
    half    d;          // 2 bytes:   super-block fp16 scale (offset 208..209) -- AT THE END!
}; // total: 210 bytes
```

**Exact Dequantization (`ggml-quants.c:1949-1978`):**
A 256-element super-block consists of **2 halves of 128 elements** (`h = 0, 1`):
- `ql_h = b.ql + 64*h` (64 bytes)
- `qh_h = b.qh + 32*h` (32 bytes)
- `sc_h = b.scales + 8*h` (8 signed `int8_t` scales, one per 16 elements)
- For `l in 0..31` (with `is = l / 16` ∈ `{0, 1}`):
```cpp
float d = float(b.d);
for (int h = 0; h < 2; ++h) {
    device const uint8_t *ql = b.ql     + 64 * h;
    device const uint8_t *qh = b.qh     + 32 * h;
    device const int8_t  *sc = b.scales +  8 * h;
    for (int l = 0; l < 32; ++l) {
        int is = l >> 4; // 0 for l=0..15, 1 for l=16..31
        int q1 = int((ql[l +  0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
        int q2 = int((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
        int q3 = int((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
        int q4 = int((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
        y[128*h + l +  0] = d * float(sc[is + 0]) * float(q1);
        y[128*h + l + 32] = d * float(sc[is + 2]) * float(q2);
        y[128*h + l + 64] = d * float(sc[is + 4]) * float(q3);
        y[128*h + l + 96] = d * float(sc[is + 6]) * float(q4);
    }
}
```

---

## 5. Tokenizer & Chat Template Specification (`llama-vocab.cpp`)

### 5.1 GGUF Tokenizer Metadata
| Key | Value | Meaning |
|---|---|---|
| `tokenizer.ggml.model` | `"llama"` | SentencePiece BPE (`LLAMA_VOCAB_TYPE_SPM`) |
| `tokenizer.ggml.pre` | `"default"` | Standard SPM |
| `tokenizer.ggml.tokens` | `string[262144]` | Vocabulary strings (spaces escaped as `▁` = UTF-8 `0xE2 0x96 0x81`) |
| `tokenizer.ggml.scores` | `float32[262144]` | Merge priority scores (higher = merged earlier; normal tokens range `0.0` down to `-255504.0`) |
| `tokenizer.ggml.token_type` | `int32[262144]` | `1`=NORMAL (255,474), `3`=CONTROL (6,251), `4`=USER_DEFINED (163), `6`=BYTE (256) |
| `tokenizer.ggml.bos_token_id` | `2` | `<bos>` |
| `tokenizer.ggml.eos_token_id` | `1` | `<eos>` |
| `tokenizer.ggml.unknown_token_id` | `3` | `<unk>` |
| `tokenizer.ggml.padding_token_id` | `0` | `<pad>` |
| `tokenizer.ggml.add_bos_token` | `true` | Prepend `<bos>` (ID `2`) when `add_special=true` |
| `tokenizer.ggml.add_eos_token` | `false` | Do not append `<eos>` |
| `tokenizer.ggml.add_space_prefix` | **`false`** | **CRITICAL:** Do **NOT** prepend `▁` at the start of text (unlike Llama 2)! |

### 5.2 Key Special / Control / User-Defined / Byte Tokens
- `0`: `<pad>` (type 3)
- `1`: `<eos>` (type 3, **EOG**)
- `2`: `<bos>` (type 3)
- `3`: `<unk>` (type 3)
- `105`: `<start_of_turn>` (type 3)
- `106`: `<end_of_turn>` (type 3, **EOG!** Both `1` and `106` MUST stop generation unless `ignore_eos=true`)
- `107..`: `\n`, `\n\n`, ... (runs of `\n` and `\t`, plus HTML tags `<table>`, `<code>`, etc., **163 `USER_DEFINED` type 4 tokens**)
- `238..493`: `<0x00>` .. `<0xFF>` (256 `BYTE` type 6 tokens: byte `b` -> token ID `238 + (uint8_t)b`)
- `255999`: `<start_of_image>` (type 3), `256000`: `<end_of_image>` (type 3)

### 5.3 Exact Tokenization Algorithm (Matching `llama-vocab.cpp:114-245, 3993-4219`)
1. **Special / User-Defined Partitioning (`tokenizer_st_partition`)**:
   - Collect all tokens with `token_type ∈ {3 (CONTROL), 4 (USER_DEFINED)}` (and `2` if any) into `special_tokens`, sorted by **descending string length** (so `\n\n\n` matches before `\n\n` before `\n`, and `<start_of_turn>` matches whole).
   - Iterate `special_tokens`: if `!parse_special`, skip `CONTROL` (type 3) tokens — **still match `USER_DEFINED` (type 4) tokens!** (This is crucial for `\n`, `\n\n`, `\t` matching `llama.cpp`!)
   - Split raw text fragments around matched occurrences into `[raw_text | token_id]` fragments.
2. **Prepend `<bos>` (ID `2`)** if `add_special && add_bos` (note: if the formatted chat prompt already starts with `<bos>` and `parse_special=true`, do NOT emit a duplicate `<bos>`!).
3. **For each raw text fragment**:
   - Replace every ASCII space `' '` (`0x20`) with `'▁'` (`"\xE2\x96\x81"`). Do **NOT** prepend `'▁'` (`add_space_prefix == false`).
   - Split UTF-8 text into initial UTF-8 character symbols linked as a doubly-linked list (`prev`, `next`, `text`, `n`).
   - Seed a max-heap priority queue with every adjacent pair `(left, right)` whose concatenation exists in `token_to_id`.
   - **Priority queue ordering (`llama-vocab.cpp:98-100`)**: highest `score` first; tie-break by **smallest `left` index** first!
   - Repeatedly pop top bigram `(left, right)`:
     - Skip if `symbols[left].n == 0 || symbols[right].n == 0 || symbols[left].n + symbols[right].n != bigram.size`.
     - Merge `right` into `left`, unlink `right`, and push newly formed pairs `(left.prev, left)` and `(left, left.next)` if in vocab.
   - Walk remaining symbols: look up `token_to_id(sym)`:
     - If found, emit `token_id`.
     - Otherwise, emit raw UTF-8 bytes as byte-fallback tokens `238 + uint8_t(byte)` (or recursively resegment via `rev_merge`).
4. **Detokenization (for streaming/non-streaming output)**:
   - `NORMAL` (type 1): replace `"▁"` (`\xE2\x96\x81`) with `" "`.
   - `USER_DEFINED` (type 4): emit `token_str` verbatim (e.g. `"\n"`, `"\n\n"`, `"\t"`).
   - `BYTE` (type 6): emit single raw byte `(char)(id - 238)` (buffer incomplete UTF-8 multi-byte sequences across SSE chunks!).
   - `CONTROL` (type 3): emit `""` (empty) in normal output.

### 5.4 Gemma 3 Chat Template (from `tokenizer.chat_template` in GGUF)
```text
<bos><start_of_turn>user
{system_content + "\n\n" if system message present}{user_content_trimmed}<end_of_turn>
<start_of_turn>model
{assistant_content_trimmed}<end_of_turn>
<start_of_turn>user
{next_user_content_trimmed}<end_of_turn>
<start_of_turn>model
```
- Leading/trailing whitespace is trimmed (`| trim`) on message content (`user` and `assistant`, NOT on `system` prefix which appends `"\n\n"`).
- Role `"assistant"` maps to `"model"`.
- If the first message has `role == "system"`, its content + `"\n\n"` is prepended inside the first `<start_of_turn>user\n` turn.
- End with `<start_of_turn>model\n` when `add_generation_prompt=true` (always true for `/v1/chat/completions`).
- **Important for `llama-benchy`**:
  - Coherence test sends `POST /v1/chat/completions` with `messages=[{"role": "user", "content": "What is the capital of France? Please reply with one word only"}]`, `max_tokens=100` (non-streaming!) and checks `'paris' in content.lower()`.
  - Benchmark requests send `stream: true`, `stream_options: {"include_usage": true}`, `return_token_ids: true`, and optionally `cache_prompt: false`, `ignore_eos: true`. Always emit a final SSE chunk with `usage: {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...}` and `data: [DONE]`.
