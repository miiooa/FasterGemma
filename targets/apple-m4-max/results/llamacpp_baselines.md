# llama.cpp Baseline Matrix — Gemma 3 4B-IT (Apple M4 Max)

- **Generated:** 2026-12-25T22:09:51.567542+00:00
- **Hardware:** Apple M4 Max (12 P-cores, 128 GB unified memory)
- **Context size:** `-c 8192` for all runs
- **Corpus / Tokenizer:** Cached Sherlock corpus (`~/.cache/llama-benchy/`) with offline `models/tokenizer`
- **Run configurations:**
  - **Metal runs:** `--pp 512 2048 --tg 128 --depth 0 1024 --runs 3 --latency-mode api`
  - **CPU runs:** `--pp 512 --tg 64 --depth 0 --runs 1 --latency-mode api` (reduced sweep for turnaround; decode column reports `tg64`, `pp2048`/`d1024` omitted)

## Summary Table

| Run | Quant | Backend | Config | pp512 (t/s) | pp2048 (t/s) | tg @ d0 (t/s) | pp512@d1024 (t/s) | tg@d1024 (t/s) | pp2048@d1024 (t/s) | est_ppt pp512 (ms) | e2e_ttft pp512 (ms) | Startup (s) | Coherence |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `llamacpp_metal_fa_q4_k_m` | Q4_K_M | Metal + FA on | pp512/2048 tg128 d0/1024 (3x) | 1608.37 ± 3.93 | 1654.21 ± 5.96 | 108.45 ± 0.41 | 1642.27 ± 9.37 | 106.62 ± 0.37 | 1657.76 ± 9.68 | 318.96 | 319.50 | 0.52 | PASS |
| `llamacpp_metal_nofa_q4_k_m` | Q4_K_M | Metal + FA off | pp512/2048 tg128 d0/1024 (3x) | 1546.02 ± 3.54 | 1588.81 ± 1.89 | 109.94 ± 0.31 | 1572.79 ± 3.68 | 100.35 ± 0.25 | 1558.82 ± 3.42 | 331.82 | 332.41 | 0.52 | PASS |
| `llamacpp_cpu_accelerate_q4_k_m` | Q4_K_M | CPU Accelerate (-t 12) | pp512 tg64 d0 (1x) | 340.11 | — | 59.38 (tg64) | — | — | — | 1508.35 | 1508.82 | 1.29 | PASS |
| `llamacpp_cpu_kleidiai_q4_k_m` | Q4_K_M | CPU KleidiAI SME2 (-t 12) | pp512 tg64 d0 (1x) | 241.41 | — | 43.34 (tg64) | — | — | — | 2125.01 | 2125.51 | 4.10 | PASS |
| `llamacpp_metal_fa_q8_0` | Q8_0 | Metal + FA on | pp512/2048 tg128 d0/1024 (3x) | 1634.33 ± 15.55 | 1695.79 ± 8.17 | 80.75 ± 0.34 | 1692.05 ± 10.39 | 78.87 ± 0.02 | 1729.70 ± 10.58 | 313.92 | 314.46 | 0.77 | PASS |
| `llamacpp_metal_nofa_q8_0` | Q8_0 | Metal + FA off | pp512/2048 tg128 d0/1024 (3x) | 1580.99 ± 12.30 | 1657.24 ± 9.12 | 83.08 ± 0.69 | 1651.42 ± 3.14 | 78.27 ± 0.18 | 1654.64 ± 4.83 | 324.50 | 325.00 | 0.52 | PASS |
| `llamacpp_cpu_accelerate_q8_0` | Q8_0 | CPU Accelerate (-t 12) | pp512 tg64 d0 (1x) | 430.89 | — | 44.67 (tg64) | — | — | — | 1190.56 | 1191.07 | 1.54 | PASS |
| `llamacpp_cpu_kleidiai_q8_0` | Q8_0 | CPU KleidiAI SME2 (-t 12) | pp512 tg64 d0 (1x) | 804.80 | — | 44.70 (tg64) | — | — | — | 637.42 | 638.03 | 8.40 | PASS |

## Additional Metal Decode Metrics (`pp2048` prompt size)

| Run | Quant | tg128 after pp2048 @ d0 (t/s) | tg128 after pp2048 @ d1024 (t/s) | API latency (ms) |
|:---|:---|---:|---:|---:|
| `llamacpp_metal_fa_q4_k_m` | Q4_K_M | 105.89 ± 0.06 | 105.33 | 0.54 |
| `llamacpp_metal_nofa_q4_k_m` | Q4_K_M | 97.14 ± 0.18 | 92.70 | 0.58 |
| `llamacpp_metal_fa_q8_0` | Q8_0 | 78.86 ± 0.10 | 79.13 | 0.54 |
| `llamacpp_metal_nofa_q8_0` | Q8_0 | 75.62 ± 0.25 | 72.84 | 0.50 |

## Key Observations

- **All 8 runs passed coherence (`PASS`).**
- **Metal FA vs NoFA:** Flash Attention consistently improves prefill and deep-context decode (`pp2048 @ d1024`: **+6.3%** on Q4_K_M, **+4.5%** on Q8_0; `tg128 @ d1024` after `pp2048`: **+13.6%** on Q4_K_M [105.33 vs 92.70 t/s], **+8.6%** on Q8_0 [79.13 vs 72.84 t/s]).
- **Q4_K_M vs Q8_0 on Metal:** Prefill is slightly faster on `Q8_0` (`pp2048`: 1695.79 vs 1654.21 t/s; `pp2048@d1024`: 1729.70 vs 1657.76 t/s), while memory-bandwidth-bound decode is faster on `Q4_K_M` (`tg128`: 108.45 vs 80.75 t/s).
- **CPU KleidiAI SME2:** Massive speedup on `Q8_0` prefill (**804.80 vs 430.89 t/s**, **1.87x** over Accelerate), matching ~49% of Metal GPU `pp512`. On `Q4_K_M`, KleidiAI build was slower than Accelerate (`pp512`: 241.41 vs 340.11 t/s; `tg64`: 43.34 vs 59.38 t/s). Startup is longer for KleidiAI (4.10s Q4 / 8.40s Q8) vs Accelerate (1.29s / 1.54s) and Metal (0.52s–0.77s) due to weight repacking.
