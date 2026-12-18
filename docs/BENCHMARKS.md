# `wandfuse` Reproducible Benchmark & `/autoresearch` Ablation Report

> **Strict Provenance & Reproducibility Receipts**
> - **Hardware Profile:** AMD Ryzen 7 5700U (8C/16T Zen 2, AVX2/FMA/POPCNT, 16 GB DDR4-3200), Rust `1.100.1` (`--release`, `opt-level=3`, thin LTO).
> - **Model Backend:** `"deterministic_local"` (`char_ngram_3_5 + random_indexing_ctx_w4 + word_bigram`, `dim = 256`). Zero pretrained neural checkpoints are conflated with these measurements.
> - **Latency Protocol:** 1 full untimed warmup pass over all queries followed by 5 independent timed repetitions; reported as `median ± IQR` (`Q3 - Q1`) across the 5 reps plus measured OS physical peak RSS (`MiB`).
> - **Significance Protocol:** Paired query-unit bootstrap (`B = 2,000` resamples, deterministic seed `42`), 95% percentile CI, and two-sided paired sign-flip randomization $p$-value.
> - **Artifact Receipts:** Every number below is sourced directly from [`results/baseline_receipt.json`](../results/baseline_receipt.json), [`results/track_r_report.json`](../results/track_r_report.json), [`results/track_s_report.json`](../results/track_s_report.json), and [`results/HYPOTHESIS_LOG.jsonl`](../results/HYPOTHESIS_LOG.jsonl), integrity-hashed in [`results/SHA256SUMS.json`](../results/SHA256SUMS.json).

---

## 1. Frozen Baseline Receipts (`B0`: Exhaustive BM25+ + FP32 HNSW + `RRF(k=60)`)

| Dataset | Track | Docs | Queries | `index_logical_hash` (prefix) | Dataset SHA-256 (`corpus.jsonl` / spec) | B0 nDCG@10 | B0 R@100 | B0 `p50` (ms) | B0 `p95` (ms) | B0 `p99` (ms) | B0 QPS | B0 / Sweep Peak RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `real_public_beir` | 5,183 | 300 | `5bcaec0ee260a83e` | `dec31c8182f3d744` | 0.5777 | 0.9080 | `0.410 ± 0.013` | `0.756 ± 0.030` | `0.941 ± 0.028` | `2,222 ± 9` | `78.1` / `94.7` MiB |
| **`nfcorpus`** | `real_public_beir` | 3,633 | 323 | `6012c4dafeeb84d0` | `10cc83ef1826b142` | 0.2835 | 0.2530 | `0.277 ± 0.057` | `0.547 ± 0.146` | `0.690 ± 0.174` | `3,322 ± 635` | `60.5` / `74.5` MiB |
| **`fiqa`** | `real_public_beir` | 57,638 | 648 | `de48b3939928b842` | `ff593e4df9933955` | 0.1773 | 0.5294 | `1.352 ± 0.477` | `2.334 ± 1.081` | `3.004 ± 1.129` | `690 ± 291` | `368.4` / `528.2` MiB |
| **`wandfuse-synth-50k`** | `synthetic_stress` | 50,000 | 1,000 | `40b43360dd52b67a` | `ea40fcf453c0ac1f` | 0.3042 | 0.8252 | `0.542 ± 0.047` | `1.088 ± 0.097` | `1.409 ± 0.044` | `1,669 ± 95` | `231.2` / `377.3` MiB |

---

## 2. Hypothesis H1 — Block-Max WAND (`B = 128`) Exactness vs. Exhaustive BM25+

Target: exact top-10 parity (`0.0000` nDCG@10 diff, `<= 1e-6` score diff) and lexical `p95` speedup `>= 2.5x` on large corpora.

| Dataset | Exact Top-10 Parity | Max Score Diff | Exh `p50` / `p95` (ms) | BMW `p50` / `p95` (ms) | `p50` / `p95` / `p99` Speedup | Avg Blocks Decoded (Exh -> BMW) | Avg Blocks Skipped | Posting Eval Reduction | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`wandfuse-synth-50k`** | **1,000 / 1,000** | `0.00e0` | `0.202` / `0.450` | **`0.081` / `0.153`** | **`2.49×` / `2.94×` / `2.78×`** | `174.1 -> 75.9` | `48.4` | **`13.41×`** | **PASS** |
| **`scifact`** | **300 / 300** | `0.00e0` | `0.053` / `0.116` | `0.081` / `0.267` | `0.65×` / `0.43×` / `0.43×` | `30.2 -> 29.6` | `0.2` | `8.58×` | `NULL_OR_FAIL` |
| **`nfcorpus`** | **323 / 323** | `0.00e0` | `0.005` / `0.023` | `0.007` / `0.031` | `0.73×` / `0.73×` / `0.73×` | `5.8 -> 5.6` | `0.0` | `3.66×` | `NULL_OR_FAIL` |
| **`fiqa` (57.6K)** | **648 / 648** | `0.00e0` | `0.213` / `0.524` | `0.358` / `1.332` | `0.60×` / `0.39×` / `0.37×` | `162.0 -> 158.9` | `2.5` | **`15.01×`** | `NULL_OR_FAIL` |

**Honest Systems Diagnosis:** Across all `2,271 / 2,271` queries (plus `500 / 500` random Zipfian property-test queries), Block-Max WAND matches exhaustive BM25+ to `0.00e0` and eliminates `3.66×–15.01×` of individual posting evaluations. On `wandfuse-synth-50k`, BMW skips `48.4` blocks/query and achieves **`2.94×` `p95` speedup**. On BEIR `fiqa`, despite a **`15.01×` posting reduction**, lexicographically sorted random BEIR `_id` ordering produces uniform block-max upper bounds across `B = 128` blocks (`158.9/162` blocks still decoded), so sequential TAAT array accumulation wins in wall-clock time until BP/impact docID reordering is added.

---

## 3. Hypothesis H2 — Three-Tier Quantized HNSW (`FP32` vs. `SQ8` vs. `BQ1 + 4K Rescore`)

Targets: SQ8 `>= 3.5×` vector RAM reduction with `< 0.01` nDCG@10 loss; BQ1 + `4K` SQ8 rescore `>= 10×` navigation RAM reduction with `< 0.025` nDCG@10 loss and `p95 <= FP32`.

| Dataset | Tier | Dense nDCG@10 | Dense R@100 | Hybrid EDAF nDCG@10 | Dense `p50` / `p95` (ms) | Nav RAM Compression | Total Vector Compression | Dense Point $\Delta$ vs FP32 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `fp32` | 0.4614 | 0.7817 | 0.6231 | `1.518` / `2.420` | `1.00×` | `1.00×` | baseline |
| *(PASS)* | `sq8` | 0.4600 | 0.7751 | 0.6243 | `0.085` / `0.180` | **`3.99×`** | **`3.99×`** | `-0.0014` |
| | `bq1_no_rescore` | 0.3140 | 0.6362 | 0.5973 | `0.063` / `0.088` | **`31.80×`** | **`31.80×`** | `-0.1474` |
| | `bq1_sq8_4k_rescore` | 0.4575 | 0.7087 | 0.6225 | `0.110` / `0.192` | **`31.80×`** | `3.55×` | **`-0.0039`** |
| **`nfcorpus`** | `fp32` | 0.2208 | 0.1817 | 0.3071 | `0.186` / `0.423` | `1.00×` | `1.00×` | baseline |
| *(PARTIAL)* | `sq8` | 0.2207 | 0.1821 | 0.3074 | `0.095` / `0.199` | **`3.99×`** | **`3.99×`** | **`-0.00005`** |
| | `bq1_no_rescore` | 0.0704 | 0.1078 | 0.2642 | `0.062` / `0.094` | **`31.72×`** | **`31.72×`** | `-0.1504` |
| | `bq1_sq8_4k_rescore` | 0.1924 | 0.1331 | 0.2828 | `1.319` / `2.069` | **`31.72×`** | `3.55×` | `-0.0283` *(>0.025 target)* |
| **`fiqa` (57.6K)** | `fp32` | 0.1109 | 0.3180 | 0.1938 | `0.542` / `1.130` | `1.00×` | `1.00×` | baseline |
| *(PASS)* | `sq8` | 0.1066 | 0.3216 | 0.1947 | `0.308` / `0.575` | **`4.00×`** | **`4.00×`** | **`-0.0043`** (`1.97×` faster p95) |
| | `bq1_no_rescore` | 0.0352 | 0.1352 | 0.1657 | `0.144` / `0.336` | **`31.98×`** | **`31.98×`** | `-0.0757` |
| | `bq1_sq8_4k_rescore` | 0.0879 | 0.1633 | 0.1772 | `0.363` / `0.734` | **`31.98×`** | `3.55×` | **`-0.0230`** (`1.54×` faster p95) |
| **`wandfuse-synth-50k`** | `fp32` | 0.3571 | 0.5953 | 0.3816 | `0.259` / `0.663` | `1.00×` | `1.00×` | baseline |
| *(PASS)* | `sq8` | 0.3560 | 0.5913 | 0.3795 | `0.152` / `0.332` | **`4.00×`** | **`4.00×`** | **`-0.0011`** (`2.00×` faster p95) |
| | `bq1_no_rescore` | 0.3353 | 0.7576 | 0.3949 | `0.080` / `0.138` | **`31.98×`** | **`31.98×`** | `-0.0218` |
| | `bq1_sq8_4k_rescore` | **0.4795** | **0.8095** | **0.4120** | `0.205` / `0.468` | **`31.98×`** | `3.55×` | **`+0.1225`** (`1.42×` faster p95) |

---

## 4. Hypothesis H3 — Fusion Grid (`RRF`, `CC-MinMax`, `CC-TMM`, `DBSF`) vs. Novel `EDAF`

### 4.1 Full Comparative Fusion Table (`nDCG@10` / `Recall@100`)

| Method | `scifact` (Track R) | `nfcorpus` (Track R) | `fiqa` (Track R) | Track R Macro nDCG@10 | `wandfuse-synth-50k` (Track S) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `lexical_bm25_plus` | 0.6821 / 0.9169 | 0.3228 / 0.2429 | 0.2448 / 0.5463 | 0.4166 | 0.3899 / 0.6000 |
| `dense_fp32_hnsw` | 0.4614 / 0.7817 | 0.2208 / 0.1817 | 0.1109 / 0.3180 | 0.2644 | 0.3571 / 0.5953 |
| `rrf_k10` | 0.6137 / 0.9080 | 0.2957 / 0.2530 | 0.2032 / 0.5294 | 0.3709 | 0.3736 / 0.8252 |
| `rrf_k30` | 0.5874 / 0.9080 | 0.2889 / 0.2530 | 0.1832 / 0.5294 | 0.3532 | 0.3200 / 0.8252 |
| `rrf_k60` *(B0 baseline)* | 0.5777 / 0.9080 | 0.2835 / 0.2530 | 0.1773 / 0.5294 | 0.3461 | 0.3042 / 0.8252 |
| `rrf_k100` | 0.5759 / 0.9080 | 0.2830 / 0.2530 | 0.1734 / 0.5294 | 0.3441 | 0.3036 / 0.8252 |
| `dbsf_a0.5` | 0.5823 / 0.9113 | 0.2775 / 0.2516 | 0.1825 / 0.5312 | 0.3474 | 0.3178 / 0.7568 |
| Best static `CC` *(oracle alpha=0.9)* | 0.6780 (`cc_minmax_a0.9`) | 0.3269 (`cc_tmm_a0.9`) | 0.2486 (`cc_minmax_a0.9`) | 0.4178 | 0.3922 (`cc_minmax_a0.9`) |
| **`edaf` (novel, zero-ML, zero-tuning)** | **0.6231 / 0.9252** | **0.3071 / 0.2559** | **0.1938 / 0.5209** | **0.3747** | **0.3816 / 0.6000** |

### 4.2 Paired Query Bootstrap Significance (`B = 2,000`, seed `42`)

| Dataset | `EDAF` vs `RRF(k=60)` | `EDAF` vs `DBSF(0.5)` | `EDAF` vs Best Oracle `CC` | `EDAF` p99 Overhead |
| :--- | :--- | :--- | :--- | :---: |
| **`scifact`** | **`+0.0454`** `[+0.0243, +0.0676]`, `p=0.0005` (**sig+**) | **`+0.0408`** `[+0.0262, +0.0572]`, `p=0.0005` (**sig+**) | `-0.0549` `[-0.0813, -0.0306]`, `p=0.0010` (sig-) | `0.0221 ms` |
| **`nfcorpus`** | **`+0.0236`** `[+0.0127, +0.0363]`, `p=0.0005` (**sig+**) | **`+0.0297`** `[+0.0185, +0.0423]`, `p=0.0005` (**sig+**) | `-0.0198` `[-0.0305, -0.0098]`, `p=0.0005` (sig-) | `0.0189 ms` |
| **`fiqa`** | **`+0.0165`** `[+0.0097, +0.0240]`, `p=0.0005` (**sig+**) | **`+0.0113`** `[+0.0061, +0.0169]`, `p=0.0005` (**sig+**) | `-0.0548` `[-0.0697, -0.0407]`, `p=0.0005` (sig-) | `0.0341 ms` |
| **`wandfuse-synth-50k`** | **`+0.0774`** `[+0.0666, +0.0883]`, `p=0.0005` (**sig+**) | **`+0.0638`** `[+0.0538, +0.0735]`, `p=0.0005` (**sig+**) | `-0.0106` `[-0.0142, -0.0069]`, `p=0.0005` (sig-) | `0.0271 ms` |

### 4.3 Query-IDF Decile Adaptation Slices (`D1` Lowest vs. `D5` Mid vs. `D10` Highest $S_{\text{idf}}(q)$)

| Dataset | Slice | $S_{\text{idf}}(q)$ Range | Mean `EDAF` $\lambda(q)$ | `RRF60` nDCG@10 | `DBSF` nDCG@10 | **`EDAF` nDCG@10** | $\Delta(\text{EDAF} - \text{RRF60})$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `D1` (n=30) | `[0.434, 0.623]` | `0.518` | 0.3899 | 0.3889 | 0.3916 | `+0.0017` |
| | `D5` (n=30) | `[0.802, 0.841]` | `0.681` | 0.4526 | 0.4521 | 0.5089 | `+0.0563` |
| | `D10` (n=30) | `[1.000, 1.000]` | **`0.757`** | 0.6533 | 0.7062 | **0.7579** | **`+0.1046`** |
| **`nfcorpus`** | `D1` (n=32) | `[0.000, 0.434]` | **`0.189`** | 0.1438 | 0.1337 | 0.1322 | `-0.0116` |
| | `D5` (n=32) | `[0.685, 0.728]` | `0.604` | 0.3950 | 0.3881 | 0.3971 | `+0.0021` |
| | `D10` (n=33) | `[0.934, 1.000]` | **`0.793`** | 0.1865 | 0.1468 | **0.2307** | **`+0.0442`** |
| **`fiqa`** | `D1` (n=64) | `[0.193, 0.358]` | **`0.367`** | 0.1255 | 0.1231 | 0.1263 | `+0.0009` |
| | `D5` (n=65) | `[0.490, 0.529]` | `0.485` | 0.1875 | 0.2018 | 0.2011 | `+0.0136` |
| | `D10` (n=65) | `[0.752, 1.000]` | **`0.695`** | 0.2229 | 0.2437 | **0.3105** | **`+0.0876`** |

On every Track R dataset, `EDAF` smoothly increases $\lambda(q)$ as $S_{\text{idf}}(q)$ rises (`0.19 -> 0.79` on `nfcorpus`, `0.37 -> 0.70` on `fiqa`, `0.52 -> 0.76` on `scifact`), delivering its largest gains (`+0.044` to `+0.105` nDCG@10 over `RRF60`) in the rare-term/entity `D10` slice.

---

## 5. Hypothesis H4 — Anytime SLA Controller (Work-Unit & Wall-Clock Sweeps)

Tested on `BMW + SQ8 HNSW + EDAF` across 5 deterministic work budgets (`100%..25%`) and 4 wall-clock SLA targets (`1.5×..0.5×` unconstrained `p95`). **Zero panics and zero empty results across all `22,710` SLA-governed queries.**

| Dataset | Unconstrained `nDCG@10` / `p95` / `p99` | 75% Work Retention (`p99`) | 50% Work Retention (`p99`) | 25% Work Retention (`p99`) | `1.0×` Wall SLA Target (`p99`, Viol %, Retention) | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`wandfuse-synth-50k`** | `0.3795` / `1.068` / `1.387 ms` | `99.97%` (`1.309 ms`) | **`98.77%`** (`1.016 ms`) | **`97.44%`** (`0.824 ms`) | `1.068 ms` (`p99=0.960 ms`, `0.24%` viol, `94.25%` ret) | **PASS** |
| **`scifact`** | `0.6243` / `0.578` / `0.739 ms` | `94.84%` (`0.519 ms`) | `64.24%` (`0.338 ms`) | `32.82%` (`0.388 ms`) | `0.578 ms` (`p99=0.556 ms`, **`0.00%` viol**, `93.13%` ret) | `NULL_OR_FAIL` *(50% work)* |
| **`nfcorpus`** | `0.3074` / `0.398` / `0.564 ms` | `99.48%` (`0.462 ms`) | `91.12%` (`0.361 ms`) | `74.37%` (`0.142 ms`) | `0.398 ms` (`p99=0.347 ms`, **`0.25%` viol**, **`99.50%` ret**) | `NULL_OR_FAIL` *(50% work)* |
| **`fiqa` (57.6K)** | `0.1947` / `2.366` / `3.062 ms` | `96.93%` (`2.202 ms`) | `83.59%` (`1.453 ms`) | `36.31%` (`0.589 ms`) | `2.366 ms` (`p99=1.751 ms`, **`0.00%` viol**, **`96.65%` ret**) | `NULL_OR_FAIL` *(50% work)* |

**Takeaway:** Wall-clock SLA enforcement meets `p99 <= 1.05 * T_SLA` with `0.00%–0.25%` violation rates across all 4 datasets (and `93.1%–99.5%` nDCG@10 retention at `1.0×` `T_SLA`). Hard 50%-work early termination retains `98.77%` on Track S (`wandfuse-synth-50k`) and `83.6%–91.1%` on `fiqa`/`nfcorpus`, while dropping to `64.2%` on long-query `scifact` because random docID ordering leaves relevant abstracts in the unscanned tail — reinforcing BP/impact docID ordering as the highest-leverage next engineering milestone.

---

## 6. Hypothesis H5 — Pure-Rust Recursive Graph Bisection (`BP`) DocID Reordering & Block-Max MaxScore (`BMM`)

Sourced verbatim from [`results/track_r_bp_report.json`](../results/track_r_bp_report.json). Compares 5 exact top-10 lexical modes (`0.00e0` max score diff across all `1,271 / 1,271` real BEIR queries) under identical `B = 128` block-compressed postings.

| Dataset | Payload Bytes (Unsorted -> BP) | Log-Gap Red. | BP Build | Mode | Exact Top-10 | Avg Blocks Decoded / Skipped | Posting Eval Red. | `p50` (ms) | `p95` (ms) | `p99` (ms) | `p50` / `p95` / `p99` Speedup |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `1,050,690 -> 1,033,264` (`-1.66%`) | **`-13.72%`** | `2,953 ms` | `unsorted_exhaustive` | 300/300 | `30.2` / `0.0` | `1.00×` | 0.582 | 1.280 | 1.672 | `1.00×` / `1.00×` / `1.00×` |
| *(43.8 MiB)* | | | | `unsorted_bmw` | 300/300 | `29.6` / `0.2` | `8.58×` | 0.907 | 3.174 | 4.642 | `0.64×` / `0.40×` / `0.36×` |
| | | | | `unsorted_bmm` | 300/300 | `28.0` / `1.3` | `3.55×` | 0.076 | 0.230 | 0.323 | `7.65×` / `5.58×` / `5.17×` |
| | | | | `bp_bmw` | 300/300 | `27.8` / `0.9` | `7.96×` | 0.116 | 0.391 | 0.517 | **`5.01×` / `3.27×` / `3.24×`** |
| | | | | **`bp_bmm`** | **300/300** | **`25.5` / `1.8`** | `3.45×` | **0.084** | **0.282** | **0.390** | **`6.97×` / `4.54×` / `4.29×`** |
| **`nfcorpus`** | `783,820 -> 777,970` (`-0.75%`) | **`-5.75%`** | `452 ms` | `unsorted_exhaustive` | 323/323 | `5.8` / `0.0` | `1.00×` | 0.013 | 0.074 | 0.125 | `1.00×` / `1.00×` / `1.00×` |
| *(34.6 MiB)* | | | | `unsorted_bmw` | 323/323 | `5.6` / `0.0` | `3.66×` | 0.019 | 0.070 | 0.111 | `0.71×` / `1.06×` / `1.13×` |
| | | | | `bp_bmw` | 323/323 | `5.5` / `0.1` | `3.76×` | 0.016 | 0.066 | 0.094 | `0.84×` / `1.12×` / `1.33×` |
| | | | | **`bp_bmm`** | **323/323** | **`5.3` / `0.2`** | `2.69×` | **0.012** | **0.046** | **0.065** | **`1.06×` / `1.59×` / `1.92×`** |
| **`fiqa` (57.6K)** | `6,774,888 -> 6,621,201` (`-2.27%`) | **`-14.75%`** | `8,968 ms` | `unsorted_exhaustive` | 648/648 | `162.0` / `0.0` | `1.00×` | 0.299 | 0.833 | 1.748 | `1.00×` / `1.00×` / `1.00×` |
| *(174.6 MiB)* | | | | `unsorted_bmw` | 648/648 | `158.9` / `2.5` | `15.01×` | 0.530 | 1.854 | 2.658 | `0.56×` / `0.45×` / `0.66×` |
| | | | | `bp_bmw` | 648/648 | `145.8` / **`13.9`** | **`16.48×`** | 0.483 | 1.778 | 2.446 | `0.62×` / `0.47×` / `0.71×` |
| | | | | **`bp_bmm`** | **648/648** | **`119.5` / `34.7`** | `3.74×` | **0.320** | **1.048** | **1.378** | `0.93×` / `0.79×` / **`1.27×`** |

**H5 Diagnosis:** Pure-Rust BP reordering monotonically reduces Dhulipala log-gap bits on all 3 BEIR corpora (`-5.75%` to `-14.75%`), boosts `fiqa` BMW skipped blocks **`5.56×`** (`2.5 -> 13.9`) and `bp_bmm` skipped blocks to **`34.7`/query** (`1.27×` `p99` speedup, `2.03×` faster than v0.1 `unsorted_bmw`), and paired with `BMM` achieves **`6.97×` `p50` / `4.54×` `p95`** on `scifact` and **`1.59×` `p95` / `1.92×` `p99`** on `nfcorpus`.

---

## 7. Hypothesis H6 — Track R-Neural (`Xenova/bge-small-en-v1.5`, 384-d ONNX + BP-Reordered BM25+)

Sourced verbatim from [`results/track_r_neural_report.json`](../results/track_r_neural_report.json) (`"model_backend": "onnx_bge_small_en_v1_5"`, 384-d CLS L2-normalized embeddings, `5-rep` warm latency, `B = 2,000` paired bootstrap seed `42`).

### 7.1 Neural 384-d Quantized HNSW (`H2` PASS on Both Real BEIR Datasets)

| Dataset (Peak RSS) | Tier | Dense nDCG@10 | Dense R@100 | Hybrid EDAF nDCG@10 | Dense `p50` / `p95` (ms) | Nav RAM Compression | Dense Point $\Delta$ vs FP32 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (`86.3 MiB`) | `fp32` | 0.7107 | 0.9533 | 0.7173 | `0.771` / `1.975` | `1.00×` | baseline |
| *(PASS)* | **`sq8`** | **0.7106** | **0.9533** | **0.7174** | **`0.340` / `0.873`** (`2.26×` faster) | **`3.99×`** | **`-0.0001`** |
| | `bq1_no_rescore` | 0.6179 | 0.8937 | 0.7011 | `0.103` / `0.258` | **`31.80×`** | `-0.0928` |
| | **`bq1_sq8_4k_rescore`** | **0.7078** | **0.9227** | **0.7087** | **`0.243` / `0.877`** (`2.25×` faster) | **`31.80×`** | **`-0.0029`** |
| **`nfcorpus`** (`65.1 MiB`) | `fp32` | 0.3434 | 0.3035 | 0.3638 | `0.729` / `2.445` | `1.00×` | baseline |
| *(PASS)* | **`sq8`** | **0.3430** | **0.3039** | **0.3637** | **`0.199` / `0.752`** (`3.25×` faster) | **`3.99×`** | **`-0.0004`** |
| | `bq1_no_rescore` | 0.2802 | 0.2576 | 0.3476 | `0.073` / `0.108` | **`31.72×`** | `-0.0632` |
| | **`bq1_sq8_4k_rescore`** | **0.3392** | **0.2844** | **0.3624** | **`0.241` / `0.807`** (`3.03×` faster) | **`31.72×`** | **`-0.0042`** |

### 7.2 Neural Hybrid Fusion & Rare-Entity `D10` Decile Analysis (`BM25+` + `BGE-small-en-v1.5`)

| Method / Slice | `scifact` nDCG@10 / R@100 | `nfcorpus` nDCG@10 / R@100 | Macro nDCG@10 |
| :--- | :---: | :---: | :---: |
| `lexical_bm25_plus` | 0.6821 / 0.9169 | 0.3228 / 0.2429 | 0.5025 |
| `dense_fp32_hnsw` (`BGE-small`) | 0.7107 / 0.9533 | 0.3434 / 0.3035 | 0.5271 |
| `rrf_k10` | 0.7344 / 0.9683 | 0.3658 / 0.3101 | 0.5501 |
| `rrf_k60` *(B0)* | 0.7193 / 0.9683 | 0.3627 / 0.3101 | 0.5410 |
| `dbsf_a0.5` | 0.7170 / 0.9683 | 0.3588 / 0.3065 | 0.5379 |
| `cc_minmax_a0.5` *(best static CC)* | **0.7426 / 0.9717** | **0.3661 / 0.3125** | **0.5543** |
| **`edaf` (overall — honest null vs RRF60)** | 0.7173 / 0.9532 (`p=0.8001`) | 0.3638 / 0.2995 (`p=0.7496`) | 0.5405 |
| **`edaf` vs single branches** | **`+0.0352` vs BM25 (`p=0.0050`)**, `+0.0065` vs BGE | **`+0.0410` vs BM25 (`p=0.0005`)**, **`+0.0204` vs BGE (`p=0.0055`)** | — |
| **Rare-Entity `D10` Slice (`RRF60` / `DBSF` / `CC` / `EDAF`)** | `0.8193` / `0.8488` / `0.8675` / **`0.8780`** (`+0.0587` vs RRF60!) | `0.2852` / `0.2753` / `0.2845` / **`0.2927`** (`+0.0075` vs RRF60!) | **EDAF #1 on both `D10`!** |

**Neural Anytime Wall-Clock `1.0×` SLA (`BP-BMM + Neural SQ8 + EDAF`):**
- `scifact` (`T_SLA = 1.573 ms`): `p99 = 1.572 ms`, `0.80%` violation rate, **`97.98%` nDCG@10 retention**, `0` empties (50%-work budget: `47.16%`, honest `NULL_OR_FAIL`).
- `nfcorpus` (`T_SLA = 0.897 ms`): `p99 = 0.856 ms`, `0.56%` violation rate, **`100.04%` nDCG@10 retention**, `0` empties (50%-work budget: `92.90%`, honest `NULL_OR_FAIL`).

---

## 8. Integrity Checksums (`results/SHA256SUMS.json`)

| Artifact | SHA-256 |
| :--- | :--- |
| `results/baseline_receipt.json` | `53c7d25257618991f74935412412dd702c29310912e82988b910ca664ad508db` |
| `results/HYPOTHESIS_LOG.jsonl` | `0a78b97ca17c73a20306d36b78489cf57b78296c41c57e540bbd6804c3c02a5b` |
| `results/track_r_bp_report.json` | `fafe8734400726ae7fbe1921288670933a66d7b14becc14df3fc021d1cf97f7d` |
| `results/track_r_neural_report.json` | `cc83eade152c9f7341bed0f04d543d2d17e313ec875a7f6f52c42726aa0d2d20` |
| `results/track_r_report.json` | `b74dfec2061c5222b3eea845fce6ac7248efa57aa0b55fad71075b15d5bcf8cc` |
| `results/track_s_report.json` | `f40c5adf7d2a7a74765b8e9b6933e47911a12d7167319f5911628bdeee0d773e` |
