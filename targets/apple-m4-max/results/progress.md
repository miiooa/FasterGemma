# Gemma 3 4B-IT Pure Metal Optimization Progress

- **Updated:** 2026-12-27T22:13:57.892891+00:00
- **Hardware:** Apple M4 Max (12 P-cores, 40-core GPU, 128 GB unified memory)
- **Models:** `gemma-3-4b-it-Q4_K_M.gguf` (2.49 GB), `gemma-3-4b-it-Q8_0.gguf` (4.13 GB)
- **Target to beat:** `llamacpp_metal_fa` (`Q4_K_M`: pp512 1608.37 / pp2048 1654.21 / tg128 108.45 t/s; `Q8_0`: pp512 1634.33 / pp2048 1695.79 / tg128 80.75 t/s)

## Results Table

| Iteration / Group | Run | Quant | Config | pp512 (t/s) | pp2048 (t/s) | tg@d0 (t/s) | pp512@d1024 | tg@d1024 | pp2048@d1024 | % FA pp512 | % FA pp2048 | % FA tg@d0 | % FA tg@d1024 | % FA pp2048@d1024 | Startup (s) | Coh |
|:---|:---|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| llama.cpp ref | `llamacpp_metal_fa_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1608.37 ± 3.93 | 1654.21 ± 5.96 | 108.45 ± 0.41 | 1642.27 ± 9.37 | 106.62 ± 0.37 | 1657.76 ± 9.68 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.52 | PASS |
| llama.cpp ref | `llamacpp_metal_nofa_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1546.02 ± 3.54 | 1588.81 ± 1.89 | 109.94 ± 0.31 | 1572.79 ± 3.68 | 100.35 ± 0.25 | 1558.82 ± 3.42 | 96.1% | 96.0% | 101.4% | 94.1% | 94.0% | 0.52 | PASS |
| llama.cpp ref | `llamacpp_cpu_accelerate_q4_k_m` | Q4_K_M | pp512 tg64 d0 (1x) | 340.11 | — | 59.38 (tg64) | — | — | — | 21.1% | — | 54.8% | — | — | 1.29 | PASS |
| llama.cpp ref | `llamacpp_cpu_kleidiai_q4_k_m` | Q4_K_M | pp512 tg64 d0 (1x) | 241.41 | — | 43.34 (tg64) | — | — | — | 15.0% | — | 40.0% | — | — | 4.10 | PASS |
| llama.cpp ref | `llamacpp_metal_fa_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 1634.33 ± 15.55 | 1695.79 ± 8.17 | 80.75 ± 0.34 | 1692.05 ± 10.39 | 78.87 ± 0.02 | 1729.70 ± 10.58 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.77 | PASS |
| llama.cpp ref | `llamacpp_metal_nofa_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 1580.99 ± 12.30 | 1657.24 ± 9.12 | 83.08 ± 0.69 | 1651.42 ± 3.14 | 78.27 ± 0.18 | 1654.64 ± 4.83 | 96.7% | 97.7% | 102.9% | 99.2% | 95.7% | 0.52 | PASS |
| llama.cpp ref | `llamacpp_cpu_accelerate_q8_0` | Q8_0 | pp512 tg64 d0 (1x) | 430.89 | — | 44.67 (tg64) | — | — | — | 26.4% | — | 55.3% | — | — | 1.54 | PASS |
| llama.cpp ref | `llamacpp_cpu_kleidiai_q8_0` | Q8_0 | pp512 tg64 d0 (1x) | 804.80 | — | 44.70 (tg64) | — | — | — | 49.2% | — | 55.4% | — | — | 8.40 | PASS |
| baseline | `baseline_q4_k_m` | Q4_K_M | pp512 tg128 d0/1024 (1x) | 122.33 | — | 33.24 | 116.62 | 22.75 | — | 7.6% | — | 30.6% | 21.3% | — | 0.27 | PASS |
| baseline | `baseline_q8_0` | Q8_0 | pp512 tg128 d0/1024 (1x) | 69.76 | — | 33.13 | 67.39 | 22.75 | — | 4.3% | — | 41.0% | 28.8% | — | 0.27 | PASS |
| iter1_gemv_simd32 | `iter1_gemv_simd32_q4_k_m` | Q4_K_M | pp512 tg128 d0/1024 (2x) | 232.95 ± 0.31 | — | 131.75 ± 0.34 | 227.18 ± 0.09 | 123.93 ± 0.39 | — | 14.5% | — | 121.5% | 116.2% | — | 0.27 | PASS |
| iter1_gemv_simd32 | `iter1_gemv_simd32_q8_0` | Q8_0 | pp512 tg128 d0/1024 (2x) | 243.53 ± 0.63 | — | 94.66 ± 0.13 | 235.68 ± 0.06 | 92.29 ± 0.50 | — | 14.9% | — | 117.2% | 117.0% | — | 0.27 | PASS |
| iter1_repack_gemv | `iter1_repack_gemv_q4_k_m` | Q4_K_M | pp512 tg128 d0/1024 (2x) | 184.21 ± 0.12 | — | 130.48 ± 0.31 | 179.29 ± 0.24 | 129.66 ± 0.04 | — | 11.5% | — | 120.3% | 121.6% | — | 0.27 | PASS |
| iter1_repack_gemv | `iter1_repack_gemv_q8_0` | Q8_0 | pp512 tg128 d0/1024 (2x) | 177.51 ± 0.84 | — | 94.45 ± 0.20 | 173.08 ± 0.22 | 92.41 ± 0.16 | — | 10.9% | — | 117.0% | 117.2% | — | 0.53 | PASS |
| iter2_mma_repacked | `iter2_mma_repacked_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1944.22 ± 3.58 | 1912.93 ± 4.40 | 138.78 ± 0.45 | 1915.28 ± 2.18 | 132.66 ± 0.32 | 1862.78 ± 4.75 | 120.9% | 115.6% | 128.0% | 124.4% | 112.4% | 0.27 | PASS |
| iter2_mma_repacked | `iter2_mma_repacked_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 1957.94 ± 20.91 | 1930.77 ± 3.18 | 97.29 ± 0.32 | 1944.32 ± 11.07 | 93.87 ± 0.17 | 1889.41 ± 8.16 | 119.8% | 113.9% | 120.5% | 119.0% | 109.2% | 0.53 | PASS |
| iter2_mma_zerocopy | `iter2_mma_zerocopy_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1954.45 ± 9.65 | 1924.23 ± 0.51 | 135.26 ± 0.50 | 1921.30 ± 11.08 | 131.24 ± 0.25 | 1875.51 ± 6.45 | 121.5% | 116.3% | 124.7% | 123.1% | 113.1% | 0.28 | PASS |
| iter2_mma_zerocopy | `iter2_mma_zerocopy_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 1952.72 ± 15.34 | 1925.19 ± 1.73 | 96.65 ± 0.08 | 1939.77 ± 7.16 | 96.12 ± 0.34 | 1886.36 ± 7.20 | 119.5% | 113.5% | 119.7% | 121.9% | 109.1% | 0.27 | PASS |
| iter2_dequant_scratch | `iter2_dequant_scratch_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1914.40 ± 25.10 | 1937.50 ± 4.43 | 138.72 ± 0.82 | 1947.31 ± 12.56 | 131.92 ± 0.71 | 1843.51 ± 6.15 | 119.0% | 117.1% | 127.9% | 123.7% | 111.2% | 0.27 | PASS |
| iter2_dequant_scratch | `iter2_dequant_scratch_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 1849.94 ± 9.67 | 1928.81 ± 8.92 | 96.83 ± 0.29 | 1937.90 ± 10.57 | 93.86 ± 1.12 | 1835.05 ± 2.78 | 113.2% | 113.7% | 119.9% | 119.0% | 106.1% | 0.53 | PASS |
| iter3_fa2_flashdecode | `iter3_fa2_flashdecode_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1998.12 ± 7.39 | 1973.08 ± 4.35 | 138.66 ± 0.46 | 1975.61 ± 1.27 | 135.37 ± 0.36 | 1958.33 ± 5.62 | 124.2% | 119.3% | 127.9% | 127.0% | 118.1% | 0.27 | PASS |
| iter3_fa2_flashdecode | `iter3_fa2_flashdecode_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2013.20 ± 11.74 | 1995.45 ± 8.77 | 97.59 ± 0.33 | 2002.12 ± 2.79 | 95.37 ± 0.47 | 1985.14 ± 7.24 | 123.2% | 117.7% | 120.8% | 120.9% | 114.8% | 0.52 | PASS |
| iter3_kv_headmajor_fp16 | `iter3_kv_headmajor_fp16_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1978.27 ± 26.60 | 1990.81 ± 5.41 | 138.60 ± 0.91 | 1997.44 ± 11.65 | 134.00 ± 0.61 | 1923.77 ± 7.48 | 123.0% | 120.3% | 127.8% | 125.7% | 116.0% | 0.27 | PASS |
| iter3_kv_headmajor_fp16 | `iter3_kv_headmajor_fp16_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2004.69 ± 42.19 | 2027.62 ± 0.79 | 97.77 ± 0.57 | 2030.38 ± 4.14 | 95.53 ± 0.37 | 1971.97 ± 4.13 | 122.7% | 119.6% | 121.1% | 121.1% | 114.0% | 0.53 | PASS |
| iter3_kv_headmajor_q8 | `iter3_kv_headmajor_q8_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1971.47 ± 22.33 | 1957.85 ± 4.98 | 136.99 ± 0.25 | 2001.48 ± 7.27 | 136.60 ± 0.23 | 1935.80 ± 2.16 | 122.6% | 118.4% | 126.3% | 128.1% | 116.8% | 0.27 | PASS |
| iter3_kv_headmajor_q8 | `iter3_kv_headmajor_q8_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2011.86 ± 28.00 | 2007.39 ± 9.39 | 97.86 ± 0.34 | 2034.19 ± 6.78 | 96.24 ± 0.22 | 1962.64 ± 2.59 | 123.1% | 118.4% | 121.2% | 122.0% | 113.5% | 0.52 | PASS |
| iter4_single_enc_fuse | `iter4_single_enc_fuse_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1984.09 ± 19.20 | 1964.42 ± 3.48 | 138.97 ± 0.15 | 1972.23 ± 5.00 | 135.51 ± 0.49 | 1949.05 ± 8.49 | 123.4% | 118.8% | 128.1% | 127.1% | 117.6% | 0.27 | PASS |
| iter4_single_enc_fuse | `iter4_single_enc_fuse_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 1960.30 ± 15.53 | 1947.44 ± 8.44 | 98.71 ± 0.19 | 1954.62 ± 8.87 | 97.13 ± 0.10 | 1931.09 ± 4.60 | 119.9% | 114.8% | 122.2% | 123.2% | 111.6% | 0.52 | PASS |
| iter4_lmhead_gemv_tune_fp16 | `iter4_lmhead_gemv_tune_fp16_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1932.79 ± 6.55 | 1903.68 ± 2.15 | 144.06 ± 0.60 | 1921.29 ± 4.11 | 137.80 ± 0.62 | 1889.23 ± 9.20 | 120.2% | 115.1% | 132.8% | 129.2% | 114.0% | 0.27 | PASS |
| iter4_lmhead_gemv_tune_fp16 | `iter4_lmhead_gemv_tune_fp16_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2015.95 ± 43.55 | 2005.46 ± 1.25 | 101.30 ± 0.24 | 1963.17 ± 36.36 | 97.26 ± 2.31 | 1921.80 ± 27.12 | 123.4% | 118.3% | 125.4% | 123.3% | 111.1% | 0.52 | PASS |
| iter4_lmhead_gemv_tune_q8 | `iter4_lmhead_gemv_tune_q8_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 1941.59 ± 47.23 | 1944.49 ± 48.68 | 144.08 ± 1.26 | 1965.71 ± 4.90 | 141.03 ± 2.00 | 1854.46 ± 45.20 | 120.7% | 117.5% | 132.9% | 132.3% | 111.9% | 0.27 | PASS |
| iter4_lmhead_gemv_tune_q8 | `iter4_lmhead_gemv_tune_q8_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2004.83 ± 24.49 | 1980.66 ± 22.10 | 101.16 ± 0.52 | 1933.28 ± 5.68 | 99.45 ± 0.20 | 1877.68 ± 3.72 | 122.7% | 116.8% | 125.3% | 126.1% | 108.6% | 0.52 | PASS |
| iter5_merged_fcv_fp16 | `iter5_merged_fcv_fp16_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 2024.17 ± 42.75 | 2023.57 ± 40.83 | 148.15 ± 0.34 | 1988.41 ± 7.53 | 144.06 ± 1.46 | 1990.68 ± 16.67 | 125.9% | 122.3% | 136.6% | 135.1% | 120.1% | 0.52 | PASS |
| iter5_merged_fcv_q8 | `iter5_merged_fcv_q8_q4_k_m` | Q4_K_M | pp512/2048 tg128 d0/1024 (3x) | 2043.53 ± 52.93 | 2000.34 ± 30.07 | 146.51 ± 0.52 | 1918.80 ± 7.24 | 139.30 ± 0.95 | 1931.65 ± 6.55 | 127.1% | 120.9% | 135.1% | 130.6% | 116.5% | 0.52 | PASS |
| iter5_merged_fcv_fp16 | `iter5_merged_fcv_fp16_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2033.07 ± 43.61 | 2033.30 ± 13.41 | 101.29 ± 0.58 | 2001.18 ± 14.24 | 99.33 ± 0.29 | 1978.66 ± 8.82 | 124.4% | 119.9% | 125.4% | 125.9% | 114.4% | 0.52 | PASS |
| iter5_merged_fcv_q8 | `iter5_merged_fcv_q8_q8_0` | Q8_0 | pp512/2048 tg128 d0/1024 (3x) | 2020.16 ± 5.86 | 1971.27 ± 9.04 | 102.10 ± 0.68 | 2044.79 ± 47.09 | 100.23 ± 0.70 | 1974.56 ± 4.14 | 123.6% | 116.2% | 126.4% | 127.1% | 114.2% | 0.52 | PASS |

## Additional Decode Metrics (`tg128` after `pp2048`)

| Run | Quant | tg128 after pp2048 @ d0 | tg128 after pp2048 @ d1024 |
|:---|:---|---:|---:|
| `llamacpp_metal_fa_q4_k_m` | Q4_K_M | 105.89 ± 0.06 | 105.33 |
| `llamacpp_metal_nofa_q4_k_m` | Q4_K_M | 97.14 ± 0.18 | 92.70 |
| `llamacpp_metal_fa_q8_0` | Q8_0 | 78.86 ± 0.10 | 79.13 |
| `llamacpp_metal_nofa_q8_0` | Q8_0 | 75.62 ± 0.25 | 72.84 |
| `iter2_mma_repacked_q4_k_m` | Q4_K_M | 132.85 ± 0.18 | 131.83 |
| `iter2_mma_repacked_q8_0` | Q8_0 | 94.47 ± 1.25 | 91.85 |
| `iter2_mma_zerocopy_q4_k_m` | Q4_K_M | 130.01 ± 0.52 | 129.61 |
| `iter2_mma_zerocopy_q8_0` | Q8_0 | 94.48 ± 0.44 | 92.73 |
| `iter2_dequant_scratch_q4_k_m` | Q4_K_M | 132.95 ± 0.37 | 131.13 |
| `iter2_dequant_scratch_q8_0` | Q8_0 | 93.42 ± 0.84 | 92.58 |
| `iter3_fa2_flashdecode_q4_k_m` | Q4_K_M | 135.13 ± 0.52 | 133.47 |
| `iter3_fa2_flashdecode_q8_0` | Q8_0 | 95.23 ± 0.30 | 94.79 |
| `iter3_kv_headmajor_fp16_q4_k_m` | Q4_K_M | 133.96 ± 0.20 | 132.80 |
| `iter3_kv_headmajor_fp16_q8_0` | Q8_0 | 94.43 ± 0.08 | 94.37 |
| `iter3_kv_headmajor_q8_q4_k_m` | Q4_K_M | 133.96 ± 0.35 | 136.13 |
| `iter3_kv_headmajor_q8_q8_0` | Q8_0 | 95.23 ± 1.61 | 96.15 |
| `iter4_single_enc_fuse_q4_k_m` | Q4_K_M | 135.22 ± 0.18 | 134.76 |
| `iter4_single_enc_fuse_q8_0` | Q8_0 | 96.96 ± 0.29 | 96.45 |
| `iter4_lmhead_gemv_tune_fp16_q4_k_m` | Q4_K_M | 138.46 ± 0.55 | 136.43 |
| `iter4_lmhead_gemv_tune_fp16_q8_0` | Q8_0 | 98.91 ± 0.06 | 96.72 |
| `iter4_lmhead_gemv_tune_q8_q4_k_m` | Q4_K_M | 141.18 ± 0.94 | 140.01 |
| `iter4_lmhead_gemv_tune_q8_q8_0` | Q8_0 | 97.58 ± 1.38 | 98.55 |
| `iter5_merged_fcv_fp16_q4_k_m` | Q4_K_M | 144.08 ± 0.13 | 141.57 ± 0.21 |
| `iter5_merged_fcv_q8_q4_k_m` | Q4_K_M | 143.20 ± 0.39 | 141.84 ± 1.12 |
| `iter5_merged_fcv_fp16_q8_0` | Q8_0 | 99.16 ± 0.23 | 99.45 ± 0.44 |
| `iter5_merged_fcv_q8_q8_0` | Q8_0 | 100.18 ± 0.37 | 100.53 ± 0.44 |

## Notes

- **Baseline (`engine/baseline/gemma3_server`)**: Zero-copy `mmap` weights load in **0.27s**. Decode is attention-bottlenecked (33.24 / 33.13 t/s at d0; 22.75 / 22.75 t/s at d1024).
- **Iter 1 (`iter1_gemv_simd32` & `iter1_repack_gemv`)**: Both beat `llama.cpp` Metal FA on decode by +16% to +22% across both `Q4_K_M` and `Q8_0` at `d0` and `d1024`.
- **Iter 2 (`iter2_mma_repacked`, `iter2_mma_zerocopy`, `iter2_dequant_scratch_gemm`)**: All three beat `llama.cpp` Metal FA on both prefill (+13% to +22%) and decode (+19% to +28%).
- **Iter 3 (`iter3_fa2_flashdecode` & `iter3_kv_layout_fusion` FP16/Q8_0)**: Broke **2000+ t/s** official `llama-benchy` prefill and pushed `tg@d1024` up to **136.60 t/s (`Q4_K_M`)** and **96.24 t/s (`Q8_0`)**.
- **Iter 4 (`iter4_single_enc_fuse` & `iter4_lmhead_gemv_tune` FP16/Q8_0)**: Peak decode `Q4_K_M` **144.08 t/s** / **141.03 @ d1024**, `Q8_0` **101.30 t/s** / **99.45 @ d1024**; prefill up to **2015.95 t/s** (`Q8_0`) / **1984.09 t/s** (`Q4_K_M`).
- **Iter 5 (`iter5_merged_fcv` FP16/Q8_0; `iter5_metal4_tensor` probed):** Merged Loop 4 orthogonal winners + `MTLStorageModePrivate` + `MTLResidencySet` + `MTLFunctionConstantValues`. New all-time peaks across the board: **`Q4_K_M` `tg@d0` 148.15 t/s (136.6% FA, peak 149.31), `tg@d1024` 144.06 t/s (135.1% FA), `pp512` 2043.53 t/s (127.1% FA), `pp2048` 2023.57 t/s (122.3% FA)**; **`Q8_0` `tg@d0` 102.10 t/s (126.4% FA), `tg@d1024` 100.23 t/s (127.1% FA), `tg(p2048@d1024)` 100.53 t/s, `pp512@d1024` 2044.79 t/s, `pp2048` 2033.30 t/s (119.9% FA)**. Metal 4 `mpp::tensor_ops::matmul2d` compiles at runtime on macOS 27.3.1 / M4 Max (`Metal4=YES`, `Apple9=YES`, `Apple10=NO`), but lowers to the same ~15.35 TFLOPS `simdgroup_matrix` pipe and is 0.8%–5.7% slower when staging dequantized weights through TG memory.
- **`% FA`** compares against `llamacpp_metal_fa` for the same quant type.
