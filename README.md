# `wandfuse`

**Pure-Rust (`#![forbid(unsafe_code)]`) Hybrid Lexical + Quantized-Vector + Latency-Budgeted Adaptive Fusion Engine**

`wandfuse` is a first-stage hybrid retrieval engine engineered in idiomatic Rust to model production AI-search candidate retrieval (merging sparse inverted-index matches with quantized dense ANN candidates under strict tail-latency budgets, inspired by Perplexity's Rust-based Photon retrieval architecture).

> **Scientific Honesty & Provenance Policy (`v0.3-gate6-hardening` Unified Engine)**
> - **Single Unified Engine Across All 6 Workloads:** All Track R-Neural, Track R-Local, and Track S reports are generated from one locked `v0.3-gate6-hardening` binary (`BP + BMM` lexical engine, `HNSW(M=16, ef_construction=64, ef_search=200)`, overflow-safe `i64` SQ8 dot accumulation, unclamped `BQ1+2K/4K` rescoring, active HNSW `ef_eff(r)` contraction from `200 -> 10`, interleaved multi-mode timing, and `B = 10,000` paired bootstrap + Holm-Bonferroni adjustment).
> - **Track R-Neural (Precomputed ONNX Bi-Encoder):** Official BEIR `scifact` (`5,183` docs / `300` q) and `nfcorpus` (`3,633` docs / `323` q) over 384-d CLS-normalized **`Xenova/bge-small-en-v1.5`** (`onnx/model_quantized.onnx`) embeddings (`"model_backend": "onnx_bge_small_en_v1_5"`) in [`results/track_r_neural_report.json`](results/track_r_neural_report.json).
> - **Track R-Local (Real Public BEIR + Local Distributional Embedder):** Official BEIR `scifact`, `nfcorpus`, and `fiqa` (`57,638` docs / `648` q) in [`results/track_r_report.json`](results/track_r_report.json) and interleaved 6-mode `BP` study in [`results/track_r_bp_report.json`](results/track_r_bp_report.json).
> - **Track S (Deterministic Synthetic Stress):** `wandfuse-synth-50k` (`50,000` docs / `1,000` mixed-intent queries), strictly labeled `"dataset_track": "synthetic_stress"` in [`results/track_s_report.json`](results/track_s_report.json) — never pooled with BEIR.
> - **Null & Negative Results Preserved Verbatim:** Every regime boundary — including sequential TAAT outperforming DAAT block-skipping on small L2-resident 3.6K–5.2K corpora, `EDAF`'s honest null on symmetric neural BEIR (`p_HB = 1.00`) and regression vs lexical-only `BM25+` on asymmetric workloads, `Synth-50K` `semantic_paraphrase = 0.0000` under rare-distractor IDF routing, and `NFCorpus Local` BQ1 recall trade-offs — is reported candidly in [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl) and [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Architecture

```mermaid
flowchart LR
    Q["Query Text + Vector"] --> LEX["BP-Reordered BM25+<br/>Block-Max WAND &amp; Block-Max MaxScore<br/>(B=128 delta+varint, k1=1.2, b=0.75, delta=0.5)"]
    Q --> VEC["Flat-Arena Multi-Layer HNSW (ef=200)<br/>(FP32 | SQ8 4x i64-safe | BQ1 32x + 2K/4K Rescore)"]
    SLA["Anytime SLA Controller<br/>(gamma 1.0->1.35, active HNSW ef_eff 200->10)"] -.-> LEX
    SLA -.-> VEC
    LEX --> FUS["Fusion Engine<br/>(RRF | CC MinMax/TMM | DBSF | Novel EDAF)"]
    VEC --> FUS
    FUS --> OUT["Top-K Hits + EDAF Diagnostics<br/>+ SLA Telemetry + SHA-256 logical_hash"]
```

### Core Algorithms Implemented from Scratch (`crates/wandfuse-core`, `#![forbid(unsafe_code)]`)

1. **Deterministic Lexical Analyzer (`tokenizer.rs`):** Unicode NFKC normalization, case-folding, binary-search stopword filtering, and conservative Porter-lite stemming preserving alphanumeric entity codes (e.g., `cve2024`, `il6`).
2. **Block-Compressed BM25+, Recursive Graph Bisection (`BP`), `BMW` & `BMM` (`bm25_wand/`):**
   - Exact BM25+ (`k1 = 1.2, b = 0.75, delta = 0.5`; Lv & Zhai, CIKM 2011) with non-negative IDF $\ln\frac{N+1}{\text{df}+0.5}$.
   - **Recursive Graph Bisection (`bp_reorder.rs`):** Pure-Rust bipartite log-gap docID reordering (Dhulipala et al., KDD 2016; Mackenzie et al., SIGIR 2019) with deterministic seeded Fisher-Yates initialization (`-5.75%` to `-28.15%` log-gap reduction and `-0.75%` to `-6.14%` varint payload reduction).
   - Contiguous `B = 128` LEB128 delta-varint blocks with uncompressed `(first_doc_id, last_doc_id, block_max_score)` headers powering **Block-Max WAND** (`BMW`, Ding & Suel, SIGIR 2011) and **Block-Max MaxScore** (`BMM`, Mallia et al., SIGIR 2019 — unbounded reusable scratch buffer for arbitrarily long queries `first_ess > 64`). Exact `0.00e0` top-10 parity across `2,271 / 2,271` BEIR + Track S queries and `1,000+` property-test queries.
3. **Three-Tier Quantized Flat-Arena HNSW (`vector_hnsw/`):**
   - Multi-layer HNSW (Malkov & Yashunin, IEEE TPAMI 2020) with flat contiguous neighbor arenas (`M = 16, ef_construction = 64, ef_search = 200`), Algorithm 4 heuristic pruning, deterministic `SplitMix64` level assignment, and $O(1)$-reset generation-stamped visited bitset.
   - **FP32** (8-wide unrolled), **SQ8** (`~4.00×` RAM compression, overflow-safe 8-wide `i64` asymmetric dot product tested up to `D = 1536`), and **BQ1** (`~31.8×–32.0×` navigation RAM compression, 4-wide `u64` `count_ones` Hamming) + unclamped top-$2K$ (matched `ef=200`) and top-$4K$ (`ef=400`, benchmarked against matched `FP32 ef=400`) SQ8/FP32 rescoring.
4. **Four Fusion Families Including Novel Zero-ML `EDAF` (`fusion/`):**
   - **RRF** (`k ∈ {10, 30, 60, 100}`), **Convex Combination** (`MinMax` & `TMM` across `alpha ∈ {0.1..0.9}`), **DBSF** ($\mu \pm 3\sigma$), and **Entropy-Dispersion Adaptive Fusion (`EDAF`)** — zero-ML $O(M \log M)$ per-query $\lambda(q)$ combining Boltzmann concentration $C_m(q)$, top-gap dispersion $G_m(q)$, and query specificity $S_{\text{idf}}(q)$ at `8.7–12.9 µs` median (`1.1%–4.1%` of B0 median latency), plus exact empty-branch fallback before DBSF clipping.
5. **Unified Anytime SLA Controller (`anytime.rs`):** Work-unit or wall-clock budget governor escalating WAND/BMM $\gamma(r) \in [1.0, 1.35]$ and actively contracting HNSW $ef_{\text{eff}}(r)$ from `ef_base = 200` down to `ef_floor = 10` (`90.4%–100%` active contraction rate), evaluated against a controlled `hard_cutoff_only` baseline on coupled warm repetitions with zero empty results.
6. **Canonical Dual-Build `logical_hash` (`manifest.rs`):** Deterministic SHA-256 over sorted vocabulary, BP permutation map, compressed postings, HNSW arenas, and quantized vectors.

---

## Verified v0.3 Benchmark Highlights (`median ± IQR`, `B = 10,000` Paired Bootstrap + Holm-Bonferroni)

All figures come verbatim from [`results/`](results/) (AMD Ryzen 7 5700U, 16 GB RAM, Rust `1.100.1 --release`). Full tables, 5-variant EDAF signal ablations, tie-respecting `S_idf` strata, Synth-50K intent slices, and checksums are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### 1. Track R-Neural (`H6`: Real 384-d `Xenova/bge-small-en-v1.5` ONNX + BP-Reordered BM25+)

| Dataset (`onnx_bge_small_en_v1_5`, `ef=200`) | `BM25+` | `BGE` FP32 (`Nav MiB`) | `SQ8` (4× RAM) | `BQ1+2K SQ8` (matched `ef=200`) | `BQ1+4K SQ8` (`ef=400`, vs FP32 `ef=400`) | `RRF(10)` / `RRF(60)` | `DBSF(0.5)` | `CC-MinMax(0.5)` | **`EDAF`** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (5.2K / 300, 84.9 MiB) | 0.6821 | 0.7107 (`7.59 MiB`) | **0.7106** (`1.90 MiB`, `p95=0.495ms`) | **0.7105** (`0.24 MiB`, `2.63×` faster p95) | **0.7106** (`-0.0002`, `3.47×` faster vs `ef=400`) | 0.7344 / 0.7183 | 0.7170 | **0.7426** | 0.7174 *(null vs RRF60 `p_HB=1.00`; `+0.0353` vs BM25 `p_HB=0.011`)* |
| **`nfcorpus`** (3.6K / 323, 68.9 MiB) | 0.3228 | 0.3454 (`5.32 MiB`) | **0.3450** (`1.33 MiB`, `p95=0.445ms`) | **0.3398** (`0.17 MiB`, `3.06×` faster p95) | **0.3431** (`-0.0023`, `2.79×` faster vs `ef=400`) | 0.3678 / 0.3644 | 0.3623 | **0.3679** | **0.3655** *(null vs RRF60 `p_HB=1.00`; `+0.0427` vs BM25 `p_HB=0.0006`, `+0.0201` vs BGE `p_HB=0.027`)* |

- **Matched-`ef` Neural Quantization (`H2` PASS on both):** At identical `ef=200`, `SQ8` (`3.99×` RAM) loses `0.0002–0.0004` nDCG@10 (`p_HB >= 0.45`); `BQ1+2K SQ8` (`31.7×–31.8×` nav RAM) runs **`2.63×–3.06×` faster** than FP32 with `-0.0002` / `-0.0055` nDCG@10 (`p_HB >= 0.19`). At unclamped `4K = 400` vs matched `FP32 ef=400`, `BQ1+4K SQ8` matches FP32 within `0.0002–0.0023` nDCG@10 while running **`2.79×–3.47×` faster**!
- **Honest Neural `EDAF` & Tie-Respecting `S_max (S_idf=1.0)` Finding:** On balanced neural retrieval, `EDAF` is statistically indistinguishable from `RRF(60)` and `DBSF` (`p_HB = 1.00`) and trails `RRF(10)` / `CC-MinMax(0.5)`. Grouping all tied `S_idf == 1.0` queries cleanly without ID tie-splitting (`S_max`: `n=73` SciFact, `n=27` NFCorpus) gives modest non-significant gains over `RRF(60)` (`+0.0191` SciFact, `+0.0094` NFCorpus, `p_HB = 1.00`).

### 2. Active Anytime SLA Controller (`H4`: Smooth `gamma(r) + ef_eff(r)` vs. Hard-Cutoff Control)

With `ef_base = 200 -> ef_floor = 10` active on **100%** of work-budget runs and **90.4%–100%** of `1.0×` wall-clock SLA runs (coupled warm passes, `0` empty results across all 6 workloads):

| Dataset (`BP+BMM + SQ8 ef=200 + EDAF`) | 75% Work Retention: **Smooth** vs. Hard Cutoff | 50% Work Retention: **Smooth** vs. Hard Cutoff | `1.0×` Wall SLA: **Smooth** `p99` / Viol% / Ret% vs. Hard Cutoff | `0.5×` Wall SLA: **Smooth** Viol% / Ret% vs. Hard Cutoff |
| :--- | :---: | :---: | :---: | :---: |
| **`scifact` (BGE-small)** | **`93.90%`** vs. `76.23%` (`+17.67 pp`, `p=0.0001`) | **`47.84%`** vs. `29.65%` (`+18.19 pp`, `p=0.0001`) | `0.518ms` / **`0.00%`** / **`99.59%`** vs. `0.614ms` / `0.40%` / `99.39%` | **`0.87%`** / **`94.27%`** vs. `3.73%` / `91.85%` |
| **`nfcorpus` (BGE-small)** | **`99.17%`** vs. `95.37%` (`+3.80 pp`, `p=0.0036`) | **`93.56%`** vs. `87.57%` (`+5.99 pp`, `p=0.0003`) | `0.341ms` / **`0.00%`** / **`100.15%`** vs. `0.410ms` / `0.06%` / `99.49%` | **`0.99%`** / `99.20%` vs. `1.42%` / `99.52%` |
| **`scifact` (Local)** | **`92.27%`** vs. `74.98%` (`+17.29 pp`, `p=0.0001`) | **`44.46%`** vs. `28.75%` (`+15.71 pp`, `p=0.0001`) | `0.525ms` / **`0.00%`** / `97.37%` vs. `0.618ms` / `0.27%` / `99.08%` | **`0.73%`** / **`91.89%`** vs. `4.00%` / `91.71%` |
| **`nfcorpus` (Local)** | **`99.65%`** vs. `94.98%` (`+4.67 pp`, `p=0.0009`) | **`93.73%`** vs. `87.36%` (`+6.37 pp`, `p=0.0001`) | `0.372ms` / **`0.00%`** / `99.46%` vs. `0.530ms` / `0.12%` / `99.93%` | **`0.19%`** / `98.38%` vs. `0.43%` / `99.34%` |
| **`fiqa` (57.6K Local)** | **`96.78%`** vs. `87.91%` (`+8.87 pp`, `p=0.0001`) | **`73.29%`** vs. `55.24%` (`+18.05 pp`, `p=0.0001`) | `1.364ms` / **`0.06%`** / **`99.76%`** vs. `1.907ms` / `0.19%` / `99.01%` | **`0.09%`** / **`92.85%`** vs. `0.25%` / `89.58%` |
| **`wandfuse-synth-50k`** | `98.45%` vs. `99.55%` *(at 25% work: **`99.55%`** vs. `95.93%`, `p=0.0001`)* | `98.23%` vs. `98.55%` *(at 35% work: **`98.43%`** vs. `97.06%`, `p=0.0063`)* | `0.800ms` / **`0.06%`** / **`98.67%`** vs. `1.115ms` / `0.10%` / `96.00%` | **`0.26%`** / **`80.84%`** vs. `0.54%` / `70.38%` |

### 3. Interleaved 6-Mode `BP` + `BMW` / `BMM` Phase Boundary (`H5`, 7 Interleaved Reps, `k=10`)

| Dataset | Exact Top-10 | Log-Gap Red. | Varint Payload Saved | `unsorted_exh` `p50` / `p95` (ms) | Best BP DAAT Mode `p50` / `p95` Speedup | Unsorted `BMW` `p50` / `p95` Speedup | BP Build |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (5.2K / 300) | **300/300** (`0.00e0`) | **-13.72%** | -1.66% (`1.02×`) | `0.034 ± 0.001` / `0.071 ± 0.003` | `bp_bmm`: `0.89×` / `0.63×` *(L2-resident TAAT faster)* | `0.56×` / `0.34×` | 299 ms |
| **`nfcorpus`** (3.6K / 323) | **323/323** (`0.00e0`) | **-5.75%** | -0.75% (`1.01×`) | `0.006 ± 0.001` / `0.025 ± 0.006` | `bp_bmm`: `0.83×` / `0.85×` *(L2-resident TAAT faster)* | `0.76×` / `0.71×` | 190 ms |
| **`fiqa`** (57.6K / 648) | **648/648** (`0.00e0`) | **-14.75%** | -2.27% (`1.02×`) | `0.173 ± 0.009` / `0.449 ± 0.010` | `bp_bmm`: **`1.20×`** / `0.89×` (`34.7` blk skip) | `0.62×` / `0.43×` | 2.77 s |
| **`wandfuse-synth-50k`** (50K / 1K) | **1,000/1,000** (`0.00e0`) | **-28.15%** | **-6.14%** (`1.07×`) | `0.175 ± 0.010` / `0.400 ± 0.058` | `bp_bmw`: **`2.72×` / `1.72×`** (`77%` fewer blk dec.) | **`2.48×` / `3.08×`** (`13.41×` post red.) | 1.04 s |

### 4. Track R-Local & Track S Asymmetric Fusion Summary (`H3`, Unified v0.3 Engine)

| Dataset (`deterministic_local`) | `BM25+` | `Dense` FP32 | `RRF(10)` | `RRF(60)` *(B0)* | `DBSF(0.5)` | Best Oracle `CC` | **`EDAF`** | `EDAF` vs. `RRF(60)` (95% CI, `p_HB`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (5.2K / 300) | **0.6821** | 0.4658 | 0.6222 | 0.5930 | 0.6026 | 0.6781 (`cc_minmax_a0.9`) | 0.6331 | **`+0.0401`** `[+0.0196,+0.0610]`, `p_HB=0.0016` |
| **`nfcorpus`** (3.6K / 323) | 0.3228 | 0.2298 | 0.3041 | 0.2964 | 0.2897 | **0.3254** (`cc_tmm_a0.9`) | 0.3081 | **`+0.0116`** `[+0.0048,+0.0189]`, `p_HB=0.0028` |
| **`fiqa`** (57.6K / 648) | 0.2448 | 0.1117 | 0.2069 | 0.1806 | 0.1860 | **0.2480** (`cc_minmax_a0.9`) | 0.1962 | **`+0.0155`** `[+0.0085,+0.0229]`, `p_HB=0.0006` |
| **`wandfuse-synth-50k`** (50K / 1K) | 0.3899 | **0.4346** | 0.3958 | 0.3449 | 0.3556 | 0.4032 (`cc_tmm_a0.1`) | 0.3859 | **`+0.0410`** `[+0.0327,+0.0497]`, `p_HB=0.0006` |

*(Honest negative regimes: On all 4 asymmetric workloads, `EDAF` significantly outperforms untuned `RRF(60)` and `DBSF(0.5)`, yet trails lexical-only `BM25+` (`-0.0040` to `-0.0490`, all `p_HB <= 0.030`) and `RRF(10)` on FiQA & Synth-50K; on Synth-50K's 400 `semantic_paraphrase` queries, rare distractor tokens inflate `S_idf = 0.859 -> lambda = 0.722` and collapse `EDAF` to `0.0000` nDCG@10. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for the complete 5-variant signal ablation and intent slice diagnosis.)*

---

## Quickstart & Reproducibility

```bash
# Format, strict Clippy lints, and full unit + property + Gate 6 regression suite (31/31 PASS)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build release CLI
cargo build --release -p wandfuse-cli --bin wandfuse

# Build & verify dual-build SHA-256 logical_hash determinism (with BP docID reordering)
./target/release/wandfuse build --synth-docs 2000 --dim 256 --quant sq8 --bp-reorder --out-dir ./tmp/idx_a
./target/release/wandfuse build --synth-docs 2000 --dim 256 --quant sq8 --bp-reorder --out-dir ./tmp/idx_b
./target/release/wandfuse hash-verify --index-dir ./tmp/idx_a --compare-dir ./tmp/idx_b

# H5: Interleaved 6-mode BP docID reordering ablation (k=10 & k=100) across BEIR + Synth-50K
./target/release/wandfuse bp-sweep \
  --beir-root ./datasets/beir --beir-datasets scifact,nfcorpus,fiqa --timed-reps 7 --out-dir ./results

# H6: Track R-Neural ablation using precomputed binary f32 ONNX embeddings (BGE-small-en-v1.5)
./target/release/wandfuse neural-sweep \
  --beir-root ./datasets/beir --neural-dir ./datasets/neural \
  --beir-datasets scifact,nfcorpus --model-backend onnx_bge_small_en_v1_5 --out-dir ./results
```

*(A GitHub Actions CI template is provided in [`docs/ci.workflow.yml`](docs/ci.workflow.yml).)*

---

## References

- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, FnTIR (`10.1561/1500000019`)
- Lv & Zhai (2011), *Lower-Bounding Term Frequency Normalization (BM25+)*, CIKM (`10.1145/2063576.2063584`)
- Ding & Suel (2011), *Faster Top-k Document Retrieval Using Block-Max Indexes*, SIGIR (`10.1145/2009916.2010048`)
- Dhulipala et al. (2016), *Compressing Graphs and Indexes with Recursive Graph Bisection*, KDD (`10.1145/2939672.2939862`)
- Mackenzie et al. (2019), *Compressing Inverted Indexes with Recursive Graph Bisection: A Reproducibility Study*, ECIR
- Mallia et al. (2019), *Faster BlockMax WAND with Variable-sized Blocks / PISA Block-Max MaxScore*, SIGIR
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion*, SIGIR (`10.1145/1571941.1572114`)
- Bruch, Gai & Ingber (2023), *An Analysis of Fusion Functions for Hybrid Retrieval*, ACM TOIS (`10.1145/3596512`)
- Qdrant (2024), *Distribution-Based Score Fusion (DBSF) for Hybrid Queries*
- Malkov & Yashunin (2020), *Hierarchical Navigable Small World Graphs*, IEEE TPAMI (`10.1109/TPAMI.2018.2889473`)
- Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of IR Models*, NeurIPS
- Perplexity AI Engineering (2026), *Photon: Building a Retrieval and Ranking Engine from Scratch*

## License

MIT — Copyright (c) 2026 Sourodeep Kundu. See [`LICENSE`](LICENSE).
