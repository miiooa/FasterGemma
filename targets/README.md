# Machine Targets

Each subdirectory under `targets/` contains a self-contained backend implementation, its optimization history (`variants/`), raw `llama-benchy` JSON results (`results/`), a machine specification (`machine.json`), and a standalone engineering report (`BENCHMARK_REPORT.md`).

All targets share the **same**:
- GGUF models & offline tokenizer (`models/`)
- Verified Gemma 3 4B-IT math & GGUF spec ([`verify/GEMMA3_SPEC.md`](../verify/GEMMA3_SPEC.md))
- Correctness & logit verification harness ([`verify/verify_engine.py`](../verify/verify_engine.py))
- Standardized `llama-benchy` runner ([`benchmarks/run_bench.py`](../benchmarks/run_bench.py))

## Existing Targets

| Target | Hardware | Backend | Peak `pp512` (Q4 / Q8) | Peak `tg128@d0` (Q4 / Q8) | Report |
|:---|:---|:---|---:|---:|:---|
| [`apple-m4-max/`](apple-m4-max/) | Apple M4 Max (40-core GPU, 128 GB, 546 GB/s) | Pure Metal C++/Obj-C++ (runtime MSL) | **1998 / 2016 t/s** | **144.1 / 101.3 t/s** | [BENCHMARK_REPORT.md](apple-m4-max/BENCHMARK_REPORT.md) |

## Adding a New Machine Target

Examples: `targets/apple-m5-max/`, `targets/nvidia-dgx-spark/`.

1. **Create the target directory structure:**
   ```text
   targets/<slug>/
   ├── machine.json          # Exact SoC/GPU/CPU cores, memory BW, OS, compiler, ISA extensions
   ├── engine/
   │   ├── baseline/         # Initial verified engine for this platform
   │   └── champion/         # Best engine promoted from variants/
   ├── variants/             # Parallel optimization experiments (iter1_*, iter2_*, ...)
   ├── results/              # llama.cpp reference baselines + per-run JSONs + progress.md
   └── BENCHMARK_REPORT.md   # Full multi-backend comparison, analysis, and conclusions
   ```

2. **Bootstrap prerequisites & reference `llama.cpp` backends:**
   ```bash
   ./scripts/setup.sh
   ```
   The script automatically selects host-appropriate backends (`build-metal` + `build-kleidiai` on Apple Silicon; `build-cuda` + `build-cpu` on Linux with `nvcc`).

3. **Benchmark `llama.cpp` on the new machine first** into `targets/<slug>/results/`:
   ```bash
   # Example (NVIDIA DGX Spark / CUDA)
   uv run python benchmarks/run_bench.py \
     --name llamacpp_cuda_fa_q4_k_m \
     --cmd "./third_party/llama.cpp/build-cuda/bin/llama-server -m models/gemma-3-4b-it-Q4_K_M.gguf -ngl 99 -fa on -c 8192 --host 127.0.0.1 --port 18080" \
     --pp 512 2048 --tg 128 --depth 0 1024 --runs 3 \
     --save-json targets/<slug>/results/llamacpp_cuda_fa_q4_k_m.json
   ```

4. **Implement & verify** your OpenAI-compatible server against [`verify/verify_engine.py`](../verify/verify_engine.py):
   - Required endpoints: `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE + `usage`), `POST /v1/completions`, `POST /tokenize` (and optional `POST /logits` for exact top-k verification).
   - Reference contract: [`verify/GEMMA3_SPEC.md`](../verify/GEMMA3_SPEC.md).

5. **Iterate & log every experiment** under `targets/<slug>/variants/` and `targets/<slug>/results/`, noting both wins and rejected hypotheses in `BENCHMARK_REPORT.md`.

### Ideas for Upcoming Targets
- **Apple M5 Max (`targets/apple-m5-max/`):** Start from `targets/apple-m4-max/engine/champion/`, merge `iter4_single_enc_fuse`'s FA2 `fa=5` + async SSE pipelining, explore Metal 4 / `MTLTensor` cooperative tensors to push past M4 Max's `~14.5 TFLOPS` `simdgroup_matrix` ceiling, and pin weights via `MTLResidencySet`.
- **NVIDIA DGX Spark / GB10 (`targets/nvidia-dgx-spark/`):** Custom CUDA/CUTLASS/Triton engine targeting NVFP4/FP8/BF16 Tensor Cores, unified CPU/GPU memory (Grace-Blackwell coherent fabric), `cp.async`/TMA pipelining, and FlashAttention-3/FA-2 for Gemma 3's hybrid 5:1 SWA=1024 layout.
