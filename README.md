# `wandfuse`

**Pure-Rust (`#![forbid(unsafe_code)]`) Hybrid Lexical + Quantized-Vector + Latency-Budgeted Adaptive Fusion Engine**

`wandfuse` is a first-stage hybrid retrieval engine engineered in idiomatic Rust to model production AI-search candidate retrieval (e.g., merging sparse inverted-index matches with quantized dense ANN candidates under strict tail-latency budgets, inspired by Perplexity's Rust-based Photon retrieval architecture).

> **Scientific Honesty & Provenance Policy**
> - **Track R (Real Public Benchmarks):** Official BEIR `scifact` (`5,183` docs / `300` test queries), `nfcorpus` (`3,633` docs / `323` test queries), and `fiqa` (`57,638` docs / `648` test queries), verified by SHA-256 in [`results/baseline_receipt.json`](results/baseline_receipt.json) and [`results/track_r_report.json`](results/track_r_report.json).
> - **Track S (Deterministic Synthetic Stress):** `wandfuse-synth-50k` (`50,000` docs / `1,000` mixed-intent queries), strictly labeled `"dataset_track": "synthetic_stress"` in [`results/track_s_report.json`](results/track_s_report.json) — never conflated with BEIR.
> - **Model Backend Provenance:** All reported offline numbers explicitly record `"model_backend": "deterministic_local"` (`char_ngram_3_5 + random_indexing_ctx_w4 + word_bigram`, `dim = 256`) so zero-network Rust baselines are never misrepresented as pretrained transformer checkpoints.
> - **Null & Negative Results Preserved:** Every hypothesis (`H1..H4`) that fails or partially satisfies a pre-registered threshold is preserved verbatim in [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl) with root-cause systems analysis.

---

## Architecture

```mermaid
flowchart LR
    Q["Query Text + Vector"] --> LEX["Block-Max WAND BM25+<br/>(B=128 delta+varint, k1=1.2, b=0.75, delta=0.5)"]
    Q --> VEC["Flat-Arena Multi-Layer HNSW<br/>(FP32 | SQ8 4x | BQ1 32x + 4K Rescore)"]
    SLA["Anytime SLA Controller<br/>(WAND gamma 1.0->1.35, HNSW ef_eff)"] -.-> LEX
    SLA -.-> VEC
    LEX --> FUS["Fusion Engine<br/>(RRF | CC MinMax/TMM | DBSF | Novel EDAF)"]
    VEC --> FUS
    FUS --> OUT["Top-K Hits + EDAF Diagnostics<br/>+ SLA Telemetry + SHA-256 logical_hash"]
```

### Core Algorithms Implemented from Scratch (`crates/wandfuse-core`, `#![forbid(unsafe_code)]`)

1. **Deterministic Lexical Analyzer (`tokenizer.rs`):** Unicode NFKC normalization, case-folding, binary-search stopword filtering, and conservative Porter-lite stemming that preserves alphanumeric entity codes (e.g., `cve2024`, `il6`).
2. **Block-Compressed BM25+ & Block-Max WAND (`bm25_wand/`):**
   - Exact BM25+ (`k1 = 1.2, b = 0.75, delta = 0.5`; Lv & Zhai, CIKM 2011) with non-negative IDF $\ln\frac{N+1}{\text{df}+0.5}$.
   - Postings partitioned into contiguous `B = 128` blocks with LEB128 delta-varint docIDs/TFs and uncompressed `(first_doc_id, last_doc_id, block_max_score)` headers (Ding & Suel, SIGIR 2011).
   - Zero-allocation, 48-byte cursor Block-Max WAND iterator with `f64`-accumulated exact scoring parity (`0.00e0` max diff across `2,271 / 2,271` Track R + Track S queries and `500 / 500` random property-test queries).
3. **Three-Tier Quantized Flat-Arena HNSW (`vector_hnsw/`):**
   - Multi-layer HNSW (Malkov & Yashunin, IEEE TPAMI 2020) with flat contiguous layer-0/upper-layer neighbor arenas, Algorithm 4 diversity-preserving heuristic pruning, deterministic `SplitMix64` level assignment, and $O(1)$-reset generation-stamped visited bitset.
   - **FP32**, **SQ8** (per-dimension affine `u8` with `i32` asymmetric dot accumulation, **~4.00× RAM reduction**), and **BQ1** (mean-centered `u64` bitpacked Hamming `count_ones`, **~31.9× navigation RAM reduction**) + top-$R$ SQ8/FP32 rescoring.
   - Auto-vectorized 8-wide safe-Rust distance kernels (`distance.rs`).
4. **Four Fusion Families Including Novel Zero-ML `EDAF` (`fusion/`):**
   - **RRF** (`k ∈ {10, 30, 60, 100}`; Cormack et al., SIGIR 2009)
   - **Convex Combination** (`MinMax` & `TMM` across `alpha ∈ {0.1, 0.3, 0.5, 0.7, 0.9}`; Bruch et al., ACM TOIS 2023)
   - **DBSF** ($\mu \pm 3\sigma$ score standardization; Qdrant v1.11+, 2024)
   - **Entropy-Dispersion Adaptive Fusion (`EDAF`, novel):** Zero-ML, $O(M)$ per-query lexical weight $\lambda(q) \in [\lambda_{\min}, \lambda_{\max}]$ derived from Boltzmann inverse-entropy concentration $C_m(q)$, top-gap dispersion $G_m(q)$, and query lexical specificity $S_{\text{idf}}(q) = \max_{t \in q}\text{IDF}(t)/\text{IDF}_{\max}$, blending DBSF scores at `< 0.035 ms` `p99` overhead.
5. **Unified Anytime SLA Controller (`anytime.rs`):** Enforces either deterministic work-unit budgets or wall-clock deadlines (`check_interval = 16`), escalating WAND $\gamma \in [1.0, 1.35]$ and shrinking HNSW $ef_{\text{eff}} = \max(K, \lfloor ef_{\text{base}} \cdot r_{\text{rem}} \rfloor)$ with an explicit `sla_clipped` audit flag and zero empty results.
6. **Canonical Dual-Build `logical_hash` (`manifest.rs`):** Deterministic little-endian SHA-256 hash over sorted vocabulary, compressed postings, HNSW arenas, and quantized vectors (verified bit-for-bit identical across independent clean build directories).

---

## Verified Benchmark Summary (5-Rep Warm Median ± IQR, `B = 2,000` Paired Bootstrap)

All figures below come verbatim from [`results/track_r_report.json`](results/track_r_report.json), [`results/track_s_report.json`](results/track_s_report.json), and [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl) (measured in `--release` on AMD Ryzen 7 5700U, 16 GB RAM, `deterministic_local` `dim = 256` embedder). Full tables, IDF decile slices, and SLA sweeps are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### Track R (Real Public BEIR) & Track S (Synthetic Stress) Overview

| Dataset | Track | Docs / Queries | Peak RSS | B0 (`RRF60`) nDCG@10 | `DBSF(0.5)` nDCG@10 | **`EDAF`** nDCG@10 | `EDAF` vs `RRF60` (95% CI, $p$) | `EDAF` p99 Overhead |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `real_public_beir` | 5,183 / 300 | 94.7 MiB | 0.5777 | 0.5823 | **0.6231** | **`+0.0454`** `[+0.0243, +0.0676]`, `p=0.0005` | 0.0221 ms |
| **`nfcorpus`** | `real_public_beir` | 3,633 / 323 | 74.5 MiB | 0.2835 | 0.2775 | **0.3071** | **`+0.0236`** `[+0.0127, +0.0363]`, `p=0.0005` | 0.0189 ms |
| **`fiqa`** | `real_public_beir` | 57,638 / 648 | 528.2 MiB | 0.1773 | 0.1825 | **0.1938** | **`+0.0165`** `[+0.0097, +0.0240]`, `p=0.0005` | 0.0341 ms |
| **Track R Macro** | **`real_public_beir`** | **3 datasets** | — | **0.3461** | **0.3474** | **0.3747** | **`+0.0285` macro over `RRF60`** | **< 0.035 ms** |
| **`wandfuse-synth-50k`** | `synthetic_stress` | 50,000 / 1,000 | 377.3 MiB | 0.3042 | 0.3178 | **0.3816** | **`+0.0774`** `[+0.0666, +0.0883]`, `p=0.0005` | 0.0271 ms |

### `/autoresearch` Hypothesis Ledger (`H1..H4` — Honest Outcomes)

| Hypothesis | `wandfuse-synth-50k` (Track S) | `scifact` (Track R) | `nfcorpus` (Track R) | `fiqa` 57.6K (Track R) |
| :--- | :--- | :--- | :--- | :--- |
| **H1: Block-Max WAND** | **PASS** — `1000/1000` exact (`0.00e0`), **`2.94×` p95 speedup** (`0.450 -> 0.153 ms`), `13.41×` fewer postings | **NULL (Exact)** — `300/300` exact (`0.00e0`), `8.58×` fewer postings, `0.43×` p95 (TAAT faster on 5K random-ID docs) | **NULL (Exact)** — `323/323` exact (`0.00e0`), `3.66×` fewer postings, `0.73×` p95 (3.6K corpus) | **NULL (Exact)** — `648/648` exact (`0.00e0`), `15.01×` fewer postings, `0.39×` p95 (random docID order causes `158.9/162` block decodes) |
| **H2: SQ8 & BQ1+4K HNSW** | **PASS** — SQ8 `4.00×` RAM (`0.0011` loss, `2.00×` faster p95); BQ1+4K `31.98×` nav RAM (`+0.1225` gain, `1.42×` faster) | **PASS** — SQ8 `3.99×` RAM (`0.0014` loss); BQ1+4K `31.80×` nav RAM (`0.0039` loss) | **PARTIAL** — SQ8 `3.99×` RAM (`0.00005` loss, `2.13×` faster); BQ1+4K `31.72×` nav RAM (`0.0283` loss > `0.025` target) | **PASS** — SQ8 `4.00×` RAM (`0.0043` loss, `1.97×` faster p95); BQ1+4K `31.98×` nav RAM (`0.0230` loss, `1.54×` faster) |
| **H3: Novel `EDAF`** | **PARTIAL** — Beats `RRF60` (`+0.0774`, `p=0.0005`) & `DBSF` (`+0.0638`, `p=0.0005`), `<0.03 ms`; trails oracle `CC(0.9)` (`-0.0106`) | **PARTIAL** — Beats `RRF60` (`+0.0454`, `p=0.0005`) & `DBSF` (`+0.0408`, `p=0.0005`), best `R@100=0.9252`; trails oracle `CC(0.9)` (`-0.0549`) | **PARTIAL** — Beats `RRF60` (`+0.0236`, `p=0.0005`) & `DBSF` (`+0.0297`, `p=0.0005`); trails oracle `CC-TMM(0.9)` (`-0.0198`) | **PARTIAL** — Beats `RRF60` (`+0.0165`, `p=0.0005`) & `DBSF` (`+0.0113`, `p=0.0005`); trails oracle `CC(0.9)` (`-0.0548`) |
| **H4: Anytime SLA** | **PASS** — **98.77%** retention at 50% work budget (`p99 1.387 -> 1.016 ms`), `0.24%` wall-SLA viol, `0` empties | **NULL (50% work)** — 64.24% at 50% work (unsorted docIDs); **`0.00%` wall-SLA viol** at `1.0×` (`p99=0.556 ms`, `93.13%` ret), `0` empties | **NULL (50% work)** — 91.12% at 50% work; **`0.25%` wall-SLA viol** at `1.0×` (`p99=0.347 ms`, **`99.50%` ret**), `0` empties | **NULL (50% work)** — 83.59% at 50% work; **`0.00%` wall-SLA viol** at `1.0×` (`p99=1.751 ms`, **`96.65%` ret**), `0` empties |

---

## Honest Limitations & Engineering Takeaways

1. **DocID Ordering Matters for Block-Max WAND on Natural Language Corpora:** On BEIR `fiqa` (57.6K docs), BMW proved `100%` top-10 exactness and reduced scored postings by **`15.01×`**, yet still decoded `158.9/162` blocks because lexicographic BEIR `_id` ordering distributes high-impact documents uniformly across `B = 128` blocks. Integrating Recursive Graph Bisection (BP) docID reordering (Dhulipala et al., KDD 2016) or impact-sorted blocks is the clear next step to turn that `15×` posting reduction into `>3×` wall-clock speedup on BEIR `fiqa`, while also eliminating late-docID truncation under H4 50%-work clipping.
2. **Offline Local Embedder Asymmetry (`H3`):** Under `"model_backend": "deterministic_local"`, BM25+ is substantially stronger than dense alone on Track R (`scifact`: `0.6821` vs `0.4614`; `fiqa`: `0.2448` vs `0.1109`). Consequently, post-hoc validation-tuned `CC(alpha = 0.9)` beats unsupervised `EDAF` on nDCG@10, whereas `EDAF` consistently and significantly outperforms both zero-tuning unsupervised baselines (`RRF(k=60)` and `DBSF(0.5)`) across all 4 datasets (`p = 0.0005`) while monotonically shifting $\lambda(q)$ from low-IDF (`0.19–0.52`) to rare-entity high-IDF (`0.70–0.79`) queries. Pairing `EDAF` with a neural bi-encoder (e.g., BGE/E5 via ONNX) where dense rivals or exceeds BM25+ is the natural next experiment.

---

## Workspace Layout

```text
wandfuse/
├── Cargo.toml                        # Workspace & umbrella package
├── configs/
│   ├── baseline_scifact.json         # Frozen B0 baseline config
│   └── autoresearch_grid.json        # Full H1..H4 ablation grid
├── crates/
│   ├── wandfuse-core/                # Pure library (#![forbid(unsafe_code)])
│   │   └── src/{tokenizer,anytime,manifest}.rs
│   │       └── bm25_wand/{mod,postings,scorer,bmw_iter}.rs
│   │       └── vector_hnsw/{mod,quantize,distance,hnsw}.rs
│   │       └── fusion/{mod,rrf,convex,dbsf,edaf}.rs
│   ├── wandfuse-eval/                # Track R BEIR loader, Track S synth, embedder, metrics, 5-rep latency/RSS, bootstrap
│   └── wandfuse-cli/                 # CLI (`wandfuse build | query | eval | sweep | hash-verify`)
├── docs/BENCHMARKS.md                # Full ablation tables, IDF deciles, and receipts
├── results/                          # Committed reproducible receipts + SHA256SUMS.json
└── tests/                            # wand_exactness (500 queries), hnsw_recall, dual_build_determinism, fusion_and_sla
```

---

## Quickstart & Reproducibility

```bash
# Format, strict Clippy lints, and full unit + property + integration test suite
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build release CLI
cargo build --release -p wandfuse-cli --bin wandfuse

# Build & verify dual-build SHA-256 logical_hash determinism
./target/release/wandfuse build --synth-docs 2000 --dim 256 --quant sq8 --out-dir ./tmp/idx_a
./target/release/wandfuse build --synth-docs 2000 --dim 256 --quant sq8 --out-dir ./tmp/idx_b
./target/release/wandfuse hash-verify --index-dir ./tmp/idx_a --compare-dir ./tmp/idx_b

# Run reproducible Track S + Track R /autoresearch sweep (point --beir-root at extracted BEIR dirs)
./target/release/wandfuse sweep \
  --beir-root ./datasets/beir \
  --beir-datasets scifact,nfcorpus,fiqa \
  --synth-docs 50000 --synth-queries 1000 --dim 256 --timed-reps 5 \
  --out-dir ./results
```

---

## References

- Robertson & Zaragoza (2009), *The Probabilistic Relevance Framework: BM25 and Beyond*, FnTIR (`10.1561/1500000019`)
- Lv & Zhai (2011), *Lower-Bounding Term Frequency Normalization (BM25+)*, CIKM (`10.1145/2063576.2063584`)
- Ding & Suel (2011), *Faster Top-k Document Retrieval Using Block-Max Indexes*, SIGIR (`10.1145/2009916.2010048`)
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR (`10.1145/1571941.1572114`)
- Bruch, Gai & Ingber (2023), *An Analysis of Fusion Functions for Hybrid Retrieval*, ACM TOIS (`10.1145/3596512`)
- Qdrant (2024), *Distribution-Based Score Fusion (DBSF) for Hybrid Queries*
- Malkov & Yashunin (2020), *Efficient and Robust Approximate Nearest Neighbor Search Using HNSW Graphs*, IEEE TPAMI (`10.1109/TPAMI.2018.2889473`)
- Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models*, NeurIPS (`arXiv:2104.08663`)
- Perplexity AI Engineering (2026), *Photon: Building a Retrieval and Ranking Engine from Scratch*

## License

MIT — Copyright (c) 2026 Sourodeep Kundu. See [`LICENSE`](LICENSE).
