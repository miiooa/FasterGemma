# FasterGemma

Hardware-specific, maximum-performance local inference engines for **Google Gemma 3 4B-IT** (GGUF `Q4_K_M` and `Q8_0`), organized by machine target so each platform's optimizations, iteration history, and [`eugr/llama-benchy`](https://github.com/eugr/llama-benchy) benchmarks live side by side.

## Headline Results — Apple M4 Max (40-core GPU, 128 GB unified memory)

Pure custom Metal C++/Obj-C++ engine with runtime-compiled MSL (no Xcode / `xcrun metal` required), beating `llama.cpp` Metal FlashAttention on **every metric** for both `Q4_K_M` and `Q8_0`:

| Metric | Quant | `llama.cpp` Metal FA | Baseline | Best FasterGemma | vs `llama.cpp` FA | Variant |
|:---|:---|---:|---:|---:|---:|:---|
| **`pp512`** | `Q4_K_M` | 1608.37 t/s | 122.33 t/s | **2043.53 t/s** | **+27.1%** | `iter5_merged_fcv` (q8 KV) |
| **`pp2048`** | `Q4_K_M` | 1654.21 t/s | — | **2023.57 t/s** | **+22.3%** | `iter5_merged_fcv` (fp16 KV) |
| **`tg128@d0`** | `Q4_K_M` | 108.45 t/s | 33.24 t/s | **148.15 t/s** | **+36.6%** | `iter5_merged_fcv` (fp16 KV) |
| **`tg128@d1024`** | `Q4_K_M` | 106.62 t/s | 22.75 t/s | **144.06 t/s** | **+35.1%** | `iter5_merged_fcv` (fp16 KV) |
| **`pp512`** | `Q8_0` | 1634.33 t/s | 69.76 t/s | **2033.07 t/s** | **+24.4%** | `iter5_merged_fcv` (fp16 KV) |
| **`pp2048`** | `Q8_0` | 1695.79 t/s | — | **2033.30 t/s** | **+19.9%** | `iter5_merged_fcv` (fp16 KV) |
| **`tg128@d0`** | `Q8_0` | 80.75 t/s | 33.13 t/s | **102.10 t/s** | **+26.4%** | `iter5_merged_fcv` (q8 KV) |
| **`tg128@d1024`** | `Q8_0` | 78.87 t/s | 22.75 t/s | **100.23 t/s** | **+27.1%** | `iter5_merged_fcv` (q8 KV) |

See the full engineering report, `llama.cpp` 4-backend matrix (`Metal+FA`, `Metal-noFA`, `CPU Accelerate`, `CPU KleidiAI SME2`), roofline analysis, and iteration-by-iteration breakdown in **[`targets/apple-m4-max/BENCHMARK_REPORT.md`](targets/apple-m4-max/BENCHMARK_REPORT.md)**.

## Repository Layout

```text
FasterGemma/
├── scripts/
│   └── setup.sh              # One-command isolated setup (uv, models, llama.cpp backends)
├── benchmarks/
│   └── run_bench.py          # Standardized llama-benchy server launcher & JSON/MD collector
├── verify/
│   ├── GEMMA3_SPEC.md        # Verified Gemma 3 4B-IT math, GGUF layout & tokenizer spec
│   ├── inspect_gguf.py       # GGUF metadata, tensor shapes & quant-type inspector
│   ├── verify_engine.py      # Exactness & cosine-similarity harness vs golden references
│   ├── ref_Q4_K_M.json       # Cached llama.cpp golden reference (Q4_K_M)
│   └── ref_Q8_0.json         # Cached llama.cpp golden reference (Q8_0)
├── targets/
│   ├── README.md             # How to add new machine targets (M5 Max, DGX Spark, ...)
│   └── apple-m4-max/
│       ├── machine.json      # Hardware & compiler profile
│       ├── metal_info.mm     # Metal GPU capabilities & simdgroup_matrix probe
│       ├── BENCHMARK_REPORT.md
│       ├── engine/
│       │   ├── baseline/     # Initial verified pure-Metal engine
│       │   └── champion/     # Promoted best engine (iter5_merged_fcv)
│       ├── variants/         # All 11 optimization experiments (iter1_* .. iter5_*)
│       └── results/          # All 36 llama-benchy JSONs, baselines & progress.md
├── pyproject.toml            # Local uv environment (cmake, ninja, hf-hub, llama-benchy)
└── uv.lock
```

Large runtime assets (`models/`, `third_party/llama.cpp/`, `.venv/`, compiled binaries) are gitignored and recreated by `./scripts/setup.sh`.

## Prerequisites

- **macOS (Apple Silicon — M4 Max, M5 Max, etc.):**
  - macOS Command Line Tools (`xcode-select --install`) — full Xcode is **not** required
  - `git` and [`uv`](https://docs.astral.sh/uv/getting-started/installation/)
- **Linux (e.g., NVIDIA DGX Spark / GB10):**
  - `git`, `g++`/`clang++`, CUDA toolkit (`nvcc` for GPU builds), and [`uv`](https://docs.astral.sh/uv/getting-started/installation/)

## Quick Start

### 1. Run isolated setup (no global installs)
```bash
git clone https://github.com/miiooa/FasterGemma.git
cd FasterGemma
./scripts/setup.sh
```
This installs `cmake`, `ninja`, `huggingface-hub`, `transformers`, `sentencepiece`, and `eugr/llama-benchy` into `.venv/`, downloads public ungated `ggml-org/gemma-3-4b-it-GGUF` (`Q4_K_M` + `Q8_0`) and offline tokenizer files into `models/`, caches the `llama-benchy` corpus, and builds host-appropriate `llama.cpp` reference backends inside `third_party/llama.cpp/`.

Useful flags:
- `./scripts/setup.sh --models-only` — download models, tokenizer, and corpus only
- `./scripts/setup.sh --no-models` — set up `.venv` and `llama.cpp` without downloading models
- `./scripts/setup.sh --no-llamacpp` — set up `.venv` and models without building `llama.cpp`
- `./scripts/setup.sh --quants "Q4_K_M"` — download only `Q4_K_M`

### 2. Build the Apple M4 Max champion engine
```bash
(cd targets/apple-m4-max/engine/champion && ./build.sh)
```

### 3. Verify correctness against golden `llama.cpp` outputs
```bash
uv run python verify/verify_engine.py \
  --model models/gemma-3-4b-it-Q8_0.gguf \
  --ref-cache verify/ref_Q8_0.json \
  --target-cmd "./targets/apple-m4-max/engine/champion/gemma3_server --model models/gemma-3-4b-it-Q8_0.gguf --port 18080"
```

### 4. Benchmark with `eugr/llama-benchy`
```bash
uv run python benchmarks/run_bench.py \
  --name champion_q4_k_m \
  --cmd "./targets/apple-m4-max/engine/champion/gemma3_server --model models/gemma-3-4b-it-Q4_K_M.gguf --ctx-size 8192 --kv-quant q8_0 --port 18080" \
  --pp 512 2048 --tg 128 --depth 0 1024 --runs 3
```

## Multi-Machine Roadmap

- **`targets/apple-m4-max/`** — Complete (Baseline + Iterations 1–4, 9 variants)
- **`targets/apple-m5-max/`** — Planned (Metal 4 / `MTLTensor` cooperative tensors, `MTLResidencySet`, merged `fa=5` + fused atomic LM-head)
- **`targets/nvidia-dgx-spark/`** — Planned (CUDA / CUTLASS / NVFP4 Tensor Cores, Grace-Blackwell unified memory)

See [`targets/README.md`](targets/README.md) for the exact layout and workflow to contribute a new target.
