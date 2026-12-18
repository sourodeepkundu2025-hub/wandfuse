# `wandfuse` v0.3 Reproducible Benchmark & `/autoresearch` Ablation Report

> **Strict Provenance & Reproducibility Receipts (`v0.3-gate6-hardening`)**
> - **Hardware Profile:** AMD Ryzen 7 5700U (8C/16T Zen 2, AVX2/FMA/POPCNT, 16 GB DDR4-3200), Rust `1.100.1` (`--release`, `opt-level=3`, thin LTO).
> - **Unified Engine Lock:** All 6 workloads (`scifact`/`nfcorpus` BGE-small Neural, `scifact`/`nfcorpus`/`fiqa` Local, `wandfuse-synth-50k` Track S) execute on the identical `v0.3-gate6-hardening` engine: `BP + BMM` lexical index, `HNSW(M=16, ef_construction=64, ef_search=200, seed=42)`, overflow-safe `i64` SQ8 dot product, unclamped `BQ1+2K/4K` rescoring, active HNSW `ef_eff(r)` contraction (`200 -> 10`), and exact `MiB = bytes / 1,048,576`.
> - **Model Backends (Never Pooled):**
>   - Track R-Neural: `"onnx_bge_small_en_v1_5"` (`Xenova/bge-small-en-v1.5`, `onnx/model_quantized.onnx`, 384-d CLS L2-normalized).
>   - Track R-Local & Track S: `"deterministic_local"` (`char_ngram_3_5 + random_indexing_ctx_w4 + word_bigram`, `dim = 256`).
> - **Latency Protocol:** Interleaved round-robin repetition scheduling (1 warmup pass + 5 timed reps in `H1/H2`, 7 timed reps in `H5` after a 2s thermal cooldown) reported strictly as `median ± IQR` (`Q3 - Q1`) plus physical peak RSS (`MiB`). Wall-clock SLA accuracy (`H4`) is coupled directly to the median-`p99` warm repetition.
> - **Significance Protocol:** Paired query-unit bootstrap (`B = 10,000` resamples, deterministic seed `42`) for 95% percentile CIs, paired two-sided sign-flip randomization test (`p_min = 1 / 10,001 = 0.0001`), and step-down **Holm-Bonferroni** family-wise adjustment (`p_HB`).
> - **Artifact Receipts:** Every number below is sourced verbatim from [`results/baseline_receipt.json`](../results/baseline_receipt.json), [`results/track_r_bp_report.json`](../results/track_r_bp_report.json), [`results/track_r_neural_report.json`](../results/track_r_neural_report.json), [`results/track_r_report.json`](../results/track_r_report.json), [`results/track_s_report.json`](../results/track_s_report.json), and [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl), verified in [`results/SHA256SUMS.json`](../results/SHA256SUMS.json).

---

## 1. Frozen Baseline Receipts (`B0`: Exhaustive BM25+ + FP32 HNSW `ef=200` + `RRF(k=60)`)

| Dataset | Backend | Docs | Queries | `index_logical_hash` | Corpus SHA-256 | B0 nDCG@10 | B0 R@100 | B0 `p50` (ms) | B0 `p95` (ms) | B0 `p99` (ms) | B0 QPS | B0 / Sweep RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `onnx_bge_small_en_v1_5` | 5,183 | 300 | `928f068028ad0cc6` | `dec31c8182f3d744` | 0.7183 | 0.9683 | `0.442 ± 0.003` | `0.720 ± 0.047` | `1.045 ± 0.067` | `2,167 ± 45` | `59.9` / `84.9` MiB |
| **`nfcorpus`** | `onnx_bge_small_en_v1_5` | 3,633 | 323 | `86765e914cbdfefd` | `10cc83ef1826b142` | 0.3644 | 0.3094 | `0.326 ± 0.011` | `0.563 ± 0.007` | `0.770 ± 0.098` | `2,818 ± 113` | `48.2` / `68.9` MiB |
| **`scifact`** | `deterministic_local` | 5,183 | 300 | `a092a0d2a546a6d2` | `dec31c8182f3d744` | 0.5930 | 0.9080 | `0.410 ± 0.026` | `0.876 ± 0.238` | `1.086 ± 0.098` | `2,143 ± 384` | `51.1` / `71.9` MiB |
| **`nfcorpus`** | `deterministic_local` | 3,633 | 323 | `441bd2ab85be2a1b` | `10cc83ef1826b142` | 0.2964 | 0.2512 | `0.214 ± 0.001` | `0.389 ± 0.036` | `0.561 ± 0.018` | `4,254 ± 7` | `43.9` / `65.7` MiB |
| **`fiqa`** | `deterministic_local` | 57,638 | 648 | `b2489c2832be244e` | `ff593e4df9933955` | 0.1806 | 0.5299 | `1.129 ± 0.008` | `1.625 ± 0.050` | `2.094 ± 0.151` | `863 ± 11` | `277.3` / `397.8` MiB |
| **`wandfuse-synth-50k`** | `deterministic_local` | 50,000 | 1,000 | `9fa5a34f9d561fa4` | `ea40fcf453c0ac1f` | 0.3449 | 0.8929 | `0.593 ± 0.003` | `0.955 ± 0.020` | `1.255 ± 0.065` | `1,620 ± 7` | `200.2` / `330.5` MiB |

---

## 2. Hypothesis H5 / H1 — Interleaved 6-Mode `BP` DocID Reordering & `BMW`/`BMM` (`k=10` & `k=100`)

Sourced verbatim from [`results/track_r_bp_report.json`](../results/track_r_bp_report.json) (7 interleaved warm reps per mode after a 2s post-build thermal cooldown). All `2,271 / 2,271` queries across all 6 modes achieve **`0.00e0` exact top-10 parity** at both `k = 10` and `k = 100`.

| Dataset (Build, Log-Gap, Payload) | Mode (`k = 10`) | `p50` (ms) | `p95` (ms) | `p99` (ms) | `p50` / `p95` / `p99` vs. Unsorted Exh | Blk Dec / Skip | Posting Red. | `k=100` `p95` Speedup |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (`299 ms`, `-13.72%`, `-1.66%`) | `unsorted_exhaustive` | `0.0343 ± 0.0007` | `0.0709 ± 0.0033` | `0.0966 ± 0.0096` | `1.00×` / `1.00×` / `1.00×` | `30.2` / `0.0` | `1.00×` | `1.00×` |
| *(5,183 docs / 300 q, 46.0 MiB)* | `bp_exhaustive` | `0.0348 ± 0.0009` | `0.0687 ± 0.0046` | `0.0929 ± 0.0218` | `0.99×` / `1.03×` / `1.04×` | `30.2` / `0.0` | `1.00×` | `1.13×` |
| | `unsorted_bmw` / `bp_bmw` | `0.0613` / `0.0546` | `0.2111` / `0.1827` | `0.3156` / `0.2685` | `0.56×/0.34×` vs `0.63×/0.39×` | `27.8` / `0.9` *(BP)* | `7.96×` | `0.39×` |
| | `unsorted_bmm` / **`bp_bmm`** | `0.0374` / `0.0385` | `0.1117` / `0.1124` | `0.1540` / `0.1738` | `0.92×/0.63×` vs `0.89×/0.63×` | `25.5` / `1.8` *(BP)* | `3.45×` | `0.60×` |
| **`nfcorpus`** (`190 ms`, `-5.75%`, `-0.75%`) | `unsorted_exhaustive` | `0.0058 ± 0.0008` | `0.0248 ± 0.0063` | `0.0362 ± 0.0138` | `1.00×` / `1.00×` / `1.00×` | `5.8` / `0.0` | `1.00×` | `1.00×` |
| *(3,633 docs / 323 q, 36.5 MiB)* | `bp_exhaustive` | `0.0058 ± 0.0019` | `0.0249 ± 0.0117` | `0.0375 ± 0.0179` | `1.00×` / `1.00×` / `0.96×` | `5.8` / `0.0` | `1.00×` | `0.97×` |
| | `bp_bmw` / **`bp_bmm`** | `0.0077` / `0.0070` | `0.0360` / `0.0291` | `0.0506` / `0.0397` | `0.75×/0.69×` vs `0.83×/0.85×` | `5.3` / `0.2` *(BMM)* | `2.69×` | `0.65×` |
| **`fiqa`** (`2,770 ms`, `-14.75%`, `-2.27%`) | `unsorted_exhaustive` | `0.1728 ± 0.0089` | `0.4485 ± 0.0103` | `0.5718 ± 0.0356` | `1.00×` / `1.00×` / `1.00×` | `162.0` / `0.0` | `1.00×` | `1.00×` |
| *(57,638 docs / 648 q, 178.9 MiB)* | `bp_exhaustive` | `0.1709 ± 0.0037` | `0.4308 ± 0.0069` | `0.5997 ± 0.0539` | `1.01×` / `1.04×` / `0.95×` | `162.0` / `0.0` | `1.00×` | `0.99×` |
| | `unsorted_bmw` / `bp_bmw` | `0.2781` / `0.2290` | `1.0456` / `0.8866` | `1.4842` / `1.2345` | `0.62×/0.43×` vs `0.75×/0.51×` | `145.8` / `13.9` *(BP)* | **`16.48×`** | `0.39×` |
| | `unsorted_bmm` / **`bp_bmm`** | `0.1537` / **`0.1445`** | `0.5067` / `0.5065` | `0.6499` / `0.6413` | `1.12×/0.89×` vs **`1.20×`**/`0.89×`/`0.89×` | **`119.5` / `34.7`** *(BP)* | `3.74×` | `0.65×` |
| **`wandfuse-synth-50k`** (`1,045 ms`, **`-28.15%`**, **`-6.14%`**) | `unsorted_exhaustive` | `0.1754 ± 0.0102` | `0.4004 ± 0.0579` | `0.5114 ± 0.1189` | `1.00×` / `1.00×` / `1.00×` | `174.1` / `0.0` | `1.00×` | `1.00×` |
| *(50,000 docs / 1,000 q, 119.2 MiB)* | `bp_exhaustive` | `0.1770 ± 0.0040` | `0.4061 ± 0.0107` | `0.5426 ± 0.0917` | `0.99×` / `0.99×` / `0.94×` | `174.1` / `0.0` | `1.00×` | `0.97×` |
| | **`unsorted_bmw`** | `0.0707 ± 0.0018` | **`0.1302 ± 0.0175`** | **`0.2107 ± 0.0580`** | **`2.48×` / `3.08×` / `2.43×`** | `75.9` / `48.4` | **`13.41×`** | `0.60×` |
| | **`bp_bmw`** | **`0.0646 ± 0.0010`** | `0.2324 ± 0.0128` | `0.3343 ± 0.0315` | **`2.72×` / `1.72×` / `1.53×`** | **`40.1` / `58.0`** | `10.87×` | `0.65×` |
| | `bp_bmm` | `0.0794 ± 0.0016` | `0.4454 ± 0.0312` | `0.6044 ± 0.0567` | **`2.21×`** / `0.90×` / `0.85×` | `73.4` / `58.1` | `3.23×` | `0.59×` |

**Honest Systems Phase Boundary:** Eliminating thermal throttling via interleaved scheduling reveals a clean, consistent hardware phase boundary (matching `H1` in both `track_r_neural_report.json` and `track_r_report.json` within `<5%`): on small L2-resident corpora (`3.6K–5.2K` docs) and at deep `k = 100` candidate depth, linear TAAT array accumulation outperforms DAAT block-skipping (`0.59×–0.92×` at `k=10`; `0.59×–0.65×` at `k=100`). At `50K–57.6K` docs and `k = 10`, DAAT pruning crosses over: `bp_bmm` hits `1.20×` median speedup on `fiqa` (`34.7` skipped blocks/q), while `bp_bmw` achieves `2.72×` median / `1.72×` `p95` speedup (`77%` fewer decoded blocks, `-28.15%` log-gap, `-6.14%` bytes) and `unsorted_bmw` achieves `3.08×` `p95` speedup on `wandfuse-synth-50k`.

---

## 3. Hypothesis H2 — Matched-`ef` Three-Tier Quantized HNSW (All 6 Workloads)

All tiers (`FP32`, `SQ8`, `BQ1 raw`, `BQ1+2K SQ8`, `BQ1+2K FP32`) run at **100% matched `ef_base = 200`** (`200` rescore candidates for `2K`), while unclamped **`BQ1+4K` (`400` rescore candidates, `ef_base = 400`)** is compared against matched **`FP32 (ef = 400)`** — all timed with interleaved 8-mode scheduling and exact `MiB = bytes / 1,048,576`.

| Workload (Verdict) | Tier (`ef_base`, rescore) | Dense nDCG@10 | Dense R@100 | $\Delta$ vs. FP32 (`p_HB`) | $\Delta$ vs. `FP32 ef=400` | Nav RAM (MiB, Comp.) | Dense `p95` (ms, `median ± IQR`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact` BGE** *(PASS)* | `fp32` (`200`, 0) | 0.7107 | 0.9533 | baseline | — | `7.59 MiB` (`1.00×`) | `0.654 ± 0.182` |
| | **`sq8`** (`200`, 0) | **0.7106** | **0.9533** | `-0.0002` (`p_HB=1.000`) | — | **`1.90 MiB`** (`3.99×`) | `0.495 ± 0.185` (`1.32×` faster) |
| | `bq1_no_rescore` (`200`, 0) | 0.6179 | 0.8970 | `-0.0928` (`p_HB=0.0006`) | — | `0.24 MiB` (`31.80×`) | `0.146 ± 0.048` |
| | **`bq1_sq8_2k`** (`200`, 200) | **0.7105** | 0.9377 | `-0.0002` (`p_HB=1.000`) | — | **`0.24 MiB`** (`31.80×`) | **`0.249 ± 0.135`** (`2.63×` faster) |
| | **`bq1_sq8_4k`** (`400`, 400) | **0.7106** | **0.9583** | `-0.0002` (`p_HB=1.000`) | `-0.0002` (`p=1.000`) | **`0.24 MiB`** (`31.80×`) | **`0.327 ± 0.015`** (`3.47×` vs `ef400`) |
| | `fp32_ef400` (`400`, 0) | 0.7107 | 0.9533 | `+0.0000` | baseline | `7.59 MiB` (`1.00×`) | `1.135 ± 0.302` |
| **`nfcorpus` BGE** *(PASS)* | `fp32` (`200`, 0) | 0.3454 | 0.3046 | baseline | — | `5.32 MiB` (`1.00×`) | `0.434 ± 0.012` |
| | **`sq8`** (`200`, 0) | **0.3450** | **0.3049** | `-0.0004` (`p_HB=0.451`) | — | **`1.33 MiB`** (`3.99×`) | `0.445 ± 0.046` |
| | `bq1_no_rescore` (`200`, 0) | 0.2797 | 0.2556 | `-0.0657` (`p_HB=0.0006`) | — | `0.17 MiB` (`31.72×`) | `0.098 ± 0.004` |
| | **`bq1_sq8_2k`** (`200`, 200) | **0.3398** | 0.2935 | `-0.0055` (`p_HB=0.191`) | — | **`0.17 MiB`** (`31.72×`) | **`0.142 ± 0.059`** (`3.06×` faster) |
| | **`bq1_sq8_4k`** (`400`, 400) | **0.3431** | **0.3102** | `-0.0023` (`p_HB=0.324`) | `-0.0023` (`p=0.108`) | **`0.17 MiB`** (`31.72×`) | **`0.267 ± 0.023`** (`2.79×` vs `ef400`) |
| | `fp32_ef400` (`400`, 0) | 0.3454 | 0.3047 | `+0.0000` | baseline | `5.32 MiB` (`1.00×`) | `0.746 ± 0.007` |
| **`scifact` Local** *(PASS)* | `fp32` / `sq8` (`200`, 0) | 0.4658 / 0.4665 | 0.8028 / 0.8028 | `+0.0007` (`p_HB=0.654`) | — | `5.06` / `1.27 MiB` (`3.99×`) | `0.535 ± 0.136` / `0.517 ± 0.256` |
| | `bq1_sq8_2k` / `4k` | 0.4558 / 0.4551 | 0.7237 / 0.7677 | `-0.0099` / `-0.0107` (`p_HB=0.632`) | `-0.0163` (`p=0.008`) | `0.16 MiB` (`31.80×`) | `0.205 ± 0.046` / `0.298 ± 0.013` |
| **`nfcorpus` Local** *(PARTIAL)* | `fp32` / `sq8` (`200`, 0) | 0.2298 / 0.2285 | 0.1954 / 0.1951 | `-0.0013` (`p_HB=0.228`) | — | `3.55` / `0.89 MiB` (`3.99×`) | `0.428 ± 0.121` / `0.459 ± 0.137` |
| *(BQ1 trade-off)* | `bq1_sq8_2k` / `4k` | 0.1968 / 0.2154 | 0.1377 / 0.1622 | `-0.0330` (`p_HB=0.0006`) / `-0.0144` | `-0.0119` (`p=0.028`) | `0.11 MiB` (`31.72×`) | `0.187 ± 0.026` / `0.275 ± 0.089` |
| **`fiqa` Local** *(PASS)* | `fp32` / `sq8` (`200`, 0) | 0.1117 / 0.1073 | 0.3317 / 0.3312 | `-0.0044` (`p_HB=0.0154`) | — | `56.29` / `14.07 MiB` (`4.00×`) | `1.409 ± 0.155` / `1.361 ± 0.168` |
| | `bq1_sq8_2k` / `4k` | 0.0902 / 0.0951 | 0.1777 / 0.2159 | `-0.0215` / `-0.0167` (`p_HB<=0.0027`) | `-0.0173` (`p=0.0002`) | `1.76 MiB` (`31.98×`) | `0.721 ± 0.194` / `1.287 ± 0.093` |
| **`synth-50k`** *(PASS)* | `fp32` / `sq8` (`200`, 0) | 0.4346 / 0.4296 | 0.7543 / 0.7405 | `-0.0050` (`p_HB=0.402`) | — | `48.83` / `12.21 MiB` (`4.00×`) | `0.621 ± 0.054` / `0.571 ± 0.119` |
| | `bq1_sq8_2k` / `4k` | **0.4852** / **0.4946** | **0.8323** / **0.8872** | **`+0.0506`** / **`+0.0601`** (`p_HB=0.0006`) | **`+0.0196`** (`p=0.0001`) | `1.53 MiB` (`31.98×`) | `0.273 ± 0.057` / `0.555 ± 0.085` |

---

## 4. Hypothesis H3 / H6 — Fusion Grid, 5-Variant EDAF Signal Ablation & Tie-Respecting `S_idf` Strata

### 4.1 Complete Comparative Fusion Table Across All 6 Workloads (`nDCG@10` / `Recall@100`)

| Method | `scifact` BGE | `nfcorpus` BGE | `scifact` Local | `nfcorpus` Local | `fiqa` Local | `synth-50k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `lexical_bm25_plus` | 0.6821 / 0.9169 | 0.3228 / 0.2429 | **0.6821** / 0.9169 | 0.3228 / 0.2429 | 0.2448 / 0.5463 | 0.3899 / 0.6000 |
| `dense_fp32_hnsw` | 0.7107 / 0.9533 | 0.3454 / 0.3046 | 0.4658 / 0.8028 | 0.2298 / 0.1954 | 0.1117 / 0.3317 | **0.4346** / 0.7543 |
| `rrf_k10` | 0.7344 / 0.9683 | 0.3678 / 0.3094 | 0.6222 / 0.9080 | 0.3041 / 0.2512 | 0.2069 / 0.5299 | 0.3958 / 0.8929 |
| `rrf_k60` *(B0)* | 0.7183 / 0.9683 | 0.3644 / 0.3094 | 0.5930 / 0.9080 | 0.2964 / 0.2512 | 0.1806 / 0.5299 | 0.3449 / 0.8929 |
| `dbsf_a0.5` | 0.7170 / 0.9683 | 0.3623 / 0.3067 | 0.6026 / 0.9080 | 0.2897 / 0.2509 | 0.1860 / 0.5320 | 0.3556 / 0.8496 |
| Best Static `CC` *(oracle)* | **0.7426** (`MM 0.5`) | **0.3679** (`MM 0.5`) | 0.6781 (`MM 0.9`) | **0.3254** (`TMM 0.9`) | **0.2480** (`MM 0.9`) | 0.4032 (`TMM 0.1`) |
| **`edaf` (zero-ML)** | 0.7174 / 0.9532 | 0.3655 / 0.2994 | 0.6331 / 0.9252 | 0.3081 / 0.2539 | 0.1962 / 0.5217 | 0.3859 / 0.6000 |
| `EDAF` vs. `RRF(60)` (`p_HB`) | `-0.0010` (`1.000`) | `+0.0012` (`1.000`) | **`+0.0401`** (`0.0016`) | **`+0.0116`** (`0.0028`) | **`+0.0155`** (`0.0006`) | **`+0.0410`** (`0.0006`) |
| `EDAF` vs. `RRF(10)` (`p_HB`) | `-0.0171` (`0.084`) | `-0.0023` (`1.000`) | `+0.0109` (`0.194`) | `+0.0039` (`0.178`) | `-0.0107` (`0.0020`) | `-0.0099` (`0.0018`) |
| `EDAF` vs. `BM25+` (`p_HB`) | **`+0.0353`** (`0.011`) | **`+0.0427`** (`0.0006`) | `-0.0490` (`0.0016`) | `-0.0148` (`0.0162`) | `-0.0487` (`0.0006`) | `-0.0040` (`0.0300`) |
| `EDAF` Overhead `p50` (`% B0`) / `p99` | `9.0 µs` (`2.03%`) / `22.4 µs` | `8.9 µs` (`2.73%`) / `14.9 µs` | `8.7 µs` (`2.12%`) / `11.1 µs` | `8.8 µs` (`4.11%`) / `28.3 µs` | `12.9 µs` (`1.14%`) / `17.3 µs` | `9.2 µs` (`1.55%`) / `19.2 µs` |

### 4.2 Five-Variant `EDAF` Signal Ablation (`C_m` vs. `G_m` vs. `S_idf`)

| Variant | `scifact` BGE | `nfcorpus` BGE | `scifact` Local | `nfcorpus` Local | `fiqa` Local | `synth-50k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`edaf_full`** (`w_c=1.0, w_g=0.65, w_i=1.25`) | 0.7174 | 0.3655 | 0.6331 | 0.3081 | **0.1962** | 0.3859 |
| `edaf_sidf_only` (`w_i=1.25` only) | 0.7171 (`-0.0002`, NS) | 0.3653 (`-0.0002`, NS) | 0.6329 (`-0.0002`, NS) | 0.3069 (`-0.0012`, NS) | 0.1938 (`-0.0024`, **`p_HB=0.0042`**) | 0.3853 (`-0.0006`, NS) |
| `edaf_cm_gm_no_sidf` (`w_i=0.0`) | 0.7165 (`-0.0009`, NS) | 0.3646 (`-0.0010`, NS) | 0.6109 (`-0.0222`, `p_HB=0.002`) | 0.2963 (`-0.0118`, `p_HB=0.0004`) | 0.1885 (`-0.0077`, `p_HB=0.0042`) | 0.3564 (`-0.0295`, `p_HB=0.0004`) |
| `edaf_cm_only` (`w_c=1.0` only) | 0.7162 | 0.3652 | 0.6110 | 0.2986 | 0.1878 | 0.3552 |
| `edaf_gm_only` (`w_g=0.65` only) | 0.7168 | 0.3616 | 0.6109 | 0.2894 | 0.1878 | 0.3549 |

**Diagnostic Finding:** `S_idf(q)` drives `85%–99%` of `EDAF`'s macro gains on asymmetric collections (`scifact`, `nfcorpus`, `synth-50k`), while adding Boltzmann concentration $C_m$ and top-gap dispersion $G_m$ yields a small consistent refinement that reaches Holm-Bonferroni significance on `fiqa` (`+0.0024` over `S_idf`-only, `p_HB = 0.0042`).

### 4.3 Tie-Respecting `S_idf(q)` Strata (`S_max (S_idf=1.0)` Undivided) & `Synth-50K` Intent Slices

| Workload | Stratum (`n`, `[S_idf min, max]`) | Mean $\lambda$ | `RRF(10)` | `RRF(60)` | `DBSF` | `Best CC` | **`EDAF`** | Best Overall Method (All 18) | $\Delta(\text{EDAF}-\text{RRF60})$ (`p_HB`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **`scifact` BGE** | `S_max` (`n=73`, `[1.000,1.000]`) | `0.756` | 0.8135 | 0.7922 | 0.7999 | 0.8149 | 0.8113 | `cc_minmax_a0.7` (`0.8202`) | `+0.0191 [-0.0117,+0.0581]` (`1.000`) |
| **`nfcorpus` BGE** | `S_max` (`n=27`, `[1.000,1.000]`) | `0.805` | 0.2439 | 0.2458 | 0.2311 | 0.2440 | **0.2552** | `cc_minmax_a0.9` / **`edaf`** (`0.2552`) | `+0.0094 [-0.0043,+0.0269]` (`1.000`) |
| **`scifact` Local** | `S_max` (`n=73`, `[1.000,1.000]`) | `0.756` | 0.6886 | 0.6376 | 0.6787 | 0.7998 | 0.7189 | `lexical_bm25_plus` (`0.8054`) | **`+0.0813 [+0.0362,+0.1320]` (`0.0045`)** |
| **`nfcorpus` Local** | `S3` (`n=84`, `[0.718,0.859]`) | `0.647` | 0.3374 | 0.3244 | 0.3230 | 0.3651 | 0.3483 | `cc_tmm_a0.9` (`0.3651`) | **`+0.0239 [+0.0102,+0.0403]` (`0.0030`)** |
| | `S_max` (`n=27`, `[1.000,1.000]`) | `0.805` | 0.1886 | 0.1845 | 0.1549 | 0.2170 | 0.2091 | `lexical_bm25_plus` (`0.2196`) | `+0.0247 [+0.0037,+0.0517]` (`0.188`) |
| **`fiqa` Local** | `S4` (`n=158`, `[0.641,0.952]`) | `0.629` | 0.2273 | 0.1731 | 0.1847 | 0.3072 | 0.2275 | `cc_minmax_a0.9` (`0.3072`) | **`+0.0544 [+0.0331,+0.0770]` (`0.0005`)** |
| | `S_max` (`n=9`, `[1.000,1.000]`) | `0.753` | 0.1577 | 0.1541 | 0.1792 | 0.2320 | **0.2353** | **`edaf`** (`0.2353`) | `+0.0812 [+0.0000,+0.2174]` (`0.984`) |

**`wandfuse-synth-50k` Full 3-Intent Slice Breakdown (Transparent Rare-Distractor Failure Diagnosis):**

| Intent Slice (`n`) | Mean $S_{\text{idf}}$ | Mean $\lambda$ | `BM25+` | `Dense` | `RRF(10)` | `RRF(60)` (`R@100`) | `DBSF` | `Best CC` | **`EDAF`** (`R@100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exact_entity` (`400`) | `0.920` | `0.722` | 0.9748 | 0.7014 | 0.9219 | 0.8343 (`1.0000`) | 0.8506 | 0.8228 | **0.9593** (`1.0000`) |
| `hybrid_multi_concept` (`200`) | `0.859` | `0.691` | 0.0000 | 0.3945 | 0.1085 | 0.0313 (`0.9850`) | 0.0561 | 0.3154 | 0.0109 (`1.0000`) |
| `semantic_paraphrase` (`400`) | `0.859` | **`0.722`** | 0.0000 | 0.1878 | 0.0133 | 0.0123 (`0.7398`) | 0.0105 | 0.0276 | **`0.0000`** (`0.0000`) |

On `semantic_paraphrase` (`40%` of `Synth-50K`), rare bridge/distractor query tokens trigger `S_idf = 0.859` and sharp false BM25+ peaks, pushing `EDAF` to `lambda = 0.722` and collapsing both `nDCG@10` and `Recall@100` to `0.0000` — demonstrating the fundamental failure mode of unsupervised IDF/sharpness routing when rare query terms are non-relevant distractors.

---

## 5. Hypothesis H4 — Active Anytime SLA Controller vs. Controlled Hard-Cutoff Baseline

All 6 workloads run on the unified `BP+BMM + SQ8 HNSW (ef_base = 200, ef_floor = 10) + EDAF` stack. Wall-clock accuracy is coupled to the median-`p99` warm repetition; zero queries trigger the `0.25 ms` floor and zero empty results occur across all 6 workloads.

| Workload (`uncon p95 / p99 ms`) | Budget / SLA | Smooth Ret% (`ef_final`, `ctr%`) | Hard-Cutoff Ret% (`ef_final`) | Smooth `p99` (`median ± IQR`) vs. Hard `p99` | Smooth Viol% (`5%` / `0%`) vs. Hard (`5%`) | Smooth vs. Hard $\Delta$ (`p`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`scifact` BGE** (`0.652 / 0.971`) | `work 75%` | **`93.90%`** (`90.6`, `100%`) | `76.23%` (`200.0`) | — | — | **`+0.1268`** (`p=0.0001`) |
| | `work 50%` | **`47.84%`** (`73.0`, `100%`) | `29.65%` (`200.0`) | — | — | **`+0.1305`** (`p=0.0001`) |
| | `wall 1.00×` (`0.652ms`) | **`99.59%`** (`100%` ctr) | `99.39%` | `0.518 ± 0.028` vs. `0.614` | **`0.00%` / `0.00%`** vs. `0.40%` | — |
| | `wall 0.50×` (`0.326ms`) | **`94.27%`** (`100%` ctr) | `91.85%` | `0.342 ± 0.038` vs. `0.379` | **`0.87%` / `1.13%`** vs. `3.73%` | — |
| **`nfcorpus` BGE** (`0.537 / 0.836`) | `work 75%` | **`99.17%`** (`89.2`, `100%`) | `95.37%` (`200.0`) | — | — | **`+0.0139`** (`p=0.0036`) |
| | `work 50%` | **`93.56%`** (`73.0`, `100%`) | `87.57%` (`200.0`) | — | — | **`+0.0219`** (`p=0.0003`) |
| | `wall 1.00×` (`0.537ms`) | **`100.15%`** (`100%` ctr) | `99.49%` | `0.341 ± 0.041` vs. `0.410` | **`0.00%` / `0.00%`** vs. `0.06%` | — |
| | `wall 0.50×` (`0.268ms`) | `99.20%` (`100%` ctr) | `99.52%` | `0.280 ± 0.046` vs. `0.280` | **`0.99%` / `1.30%`** vs. `1.42%` | — |
| **`scifact` Local** (`0.646 / 0.934`) | `work 75%` / `50%` | **`92.27%`** / **`44.46%`** | `74.98%` / `28.75%` | — | — | **`+0.1098`** / **`+0.0997`** (`p=0.0001`) |
| | `wall 1.00×` / `0.50×` | `97.37%` / **`91.89%`** | `99.08%` / `91.71%` | `0.525` / `0.325` vs. `0.618` / `0.389` | **`0.00%` / `0.73%`** vs. `0.27%` / `4.00%` | — |
| **`nfcorpus` Local** (`0.813 / 0.942`) | `work 75%` / `50%` | **`99.65%`** / **`93.73%`** | `94.98%` / `87.36%` | — | — | **`+0.0144`** / **`+0.0196`** (`p<=0.0009`) |
| | `wall 1.00×` / `0.50×` | `99.46%` / `98.38%` | `99.93%` / `99.34%` | `0.372` / `0.311` vs. `0.530` / `0.343` | **`0.00%` / `0.19%`** vs. `0.12%` / `0.43%` | — |
| **`fiqa` Local** (`2.117 / 2.511`) | `work 75%` / `50%` | **`96.78%`** / **`73.29%`** | `87.91%` / `55.24%` | — | — | **`+0.0173`** / **`+0.0352`** (`p=0.0001`) |
| | `wall 1.00×` (`2.117ms`) | **`99.76%`** (`99.1%` ctr) | `99.01%` | `1.364 ± 0.071` vs. `1.907` | **`0.06%` / `0.06%`** vs. `0.19%` | — |
| | `wall 0.50×` (`1.059ms`) | **`92.85%`** (`100%` ctr) | `89.58%` | `0.946 ± 0.123` vs. `1.004` | **`0.09%` / `0.22%`** vs. `0.25%` | — |
| **`synth-50k`** (`1.215 / 1.593`) | `work 50%` / `25%` | `98.23%` / **`99.55%`** | `98.55%` / `95.93%` | — | — | `-0.0012` / **`+0.0140`** (`p=0.0001`) |
| *(H4 PASS)* | `wall 1.00×` (`1.215ms`) | **`98.67%`** (`90.4%` ctr) | `96.00%` | `0.800 ± 0.014` vs. `1.115` | **`0.06%` / `0.06%`** vs. `0.10%` | — |
| | `wall 0.75×` (`0.911ms`) | **`97.03%`** (`99.9%` ctr) | `86.18%` | `0.685 ± 0.023` vs. `0.867` | **`0.00%` / `0.00%`** vs. `0.14%` | — |
| | `wall 0.50×` (`0.607ms`) | **`80.84%`** (`100%` ctr) | `70.38%` | `0.548 ± 0.040` vs. `0.613` | **`0.26%` / `0.30%`** vs. `0.54%` | — |

---

## 6. Integrity Checksums (`results/SHA256SUMS.json`)

| Artifact | SHA-256 |
| :--- | :--- |
| `results/HYPOTHESIS_LOG.jsonl` | `6beea58158000885ed7697355c6f68324b2b4ec9df3790f35c2a92ff961af34a` |
| `results/baseline_receipt.json` | `e653a4dd14d2f1957c605d3bc3e06958b69af490dfacf33e690ce86ad48f5d34` |
| `results/track_r_bp_report.json` | `55f88b9e8449dbbc7966ce866b6d6c67e1f5c2831db762c6732f5784f88fd857` |
| `results/track_r_neural_report.json` | `9c0e9fde69abe299003304dee69b00b90dc40bb0489eb2a17b3edf255d499609` |
| `results/track_r_report.json` | `1fee836a0624df8d1e5eecefa54813aad21f37f215a283a8865e7e7b0a0febdb` |
| `results/track_s_report.json` | `b9b72efbc543257f52cf4ff071ecc20483395b8e9310f4520d715c2d7c20ca89` |
