# `wandfuse`

**Pure-Rust (`#![forbid(unsafe_code)]`) Hybrid Lexical + Quantized-Vector + Latency-Budgeted Adaptive Fusion Engine**

`wandfuse` is a first-stage hybrid retrieval engine engineered in idiomatic Rust to model production AI-search candidate retrieval (merging sparse inverted-index matches with quantized dense ANN candidates under strict tail-latency budgets, inspired by Perplexity's Rust-based Photon retrieval architecture).

> **Scientific Honesty & Provenance Policy**
> - **Track R (Real Public Benchmarks — Local Embedder):** Official BEIR `scifact` (`5,183` docs / `300` test queries), `nfcorpus` (`3,633` docs / `323` test queries), and `fiqa` (`57,638` docs / `648` test queries), verified by SHA-256 in [`results/baseline_receipt.json`](results/baseline_receipt.json), [`results/track_r_report.json`](results/track_r_report.json), and [`results/track_r_bp_report.json`](results/track_r_bp_report.json).
> - **Track R-Neural (Real Public Benchmarks — Precomputed ONNX Bi-Encoder):** Official BEIR `scifact` and `nfcorpus` evaluated over real 384-d CLS-normalized **`Xenova/bge-small-en-v1.5`** ONNX embeddings (`"model_backend": "onnx_bge_small_en_v1_5"`) in [`results/track_r_neural_report.json`](results/track_r_neural_report.json).
> - **Track S (Deterministic Synthetic Stress):** `wandfuse-synth-50k` (`50,000` docs / `1,000` mixed-intent queries), strictly labeled `"dataset_track": "synthetic_stress"` in [`results/track_s_report.json`](results/track_s_report.json) — never conflated with BEIR.
> - **Null & Negative Results Preserved:** Every hypothesis (`H1..H6`) — including honest nulls where `EDAF` CI straddles zero on overall `BGE-small` macro nDCG@10 while winning on the rare-entity `D10` slice — is preserved verbatim in [`results/HYPOTHESIS_LOG.jsonl`](results/HYPOTHESIS_LOG.jsonl).

---

## Architecture

```mermaid
flowchart LR
    Q["Query Text + Vector"] --> LEX["BP-Reordered BM25+<br/>Block-Max WAND &amp; Block-Max MaxScore<br/>(B=128 delta+varint, k1=1.2, b=0.75, delta=0.5)"]
    Q --> VEC["Flat-Arena Multi-Layer HNSW<br/>(FP32 | SQ8 4x | BQ1 32x + 4K Rescore)"]
    SLA["Anytime SLA Controller<br/>(WAND/BMM gamma 1.0->1.35, HNSW ef_eff)"] -.-> LEX
    SLA -.-> VEC
    LEX --> FUS["Fusion Engine<br/>(RRF | CC MinMax/TMM | DBSF | Novel EDAF)"]
    VEC --> FUS
    FUS --> OUT["Top-K Hits + EDAF Diagnostics<br/>+ SLA Telemetry + SHA-256 logical_hash"]
```

### Core Algorithms Implemented from Scratch (`crates/wandfuse-core`, `#![forbid(unsafe_code)]`)

1. **Deterministic Lexical Analyzer (`tokenizer.rs`):** Unicode NFKC normalization, case-folding, binary-search stopword filtering, and conservative Porter-lite stemming preserving alphanumeric entity codes (e.g., `cve2024`, `il6`).
2. **Block-Compressed BM25+, Recursive Graph Bisection (`BP`), `BMW` & `BMM` (`bm25_wand/`):**
   - Exact BM25+ (`k1 = 1.2, b = 0.75, delta = 0.5`; Lv & Zhai, CIKM 2011) with non-negative IDF $\ln\frac{N+1}{\text{df}+0.5}$.
   - **Recursive Graph Bisection (`bp_reorder.rs`, v0.2):** Pure-Rust bipartite log-gap docID reordering (Dhulipala et al., KDD 2016; Mackenzie et al., SIGIR 2019) with deterministic seeded initial symmetry breaking, shrinking log-gap bits by `5.7%–14.8%` across real BEIR corpora while mapping internal BP docIDs back to canonical corpus IDs seamlessly.
   - Contiguous `B = 128` LEB128 delta-varint blocks with uncompressed `(first_doc_id, last_doc_id, block_max_score)` headers powering both classic **Block-Max WAND** (`BMW`, Ding & Suel, SIGIR 2011) and **Block-Max MaxScore** (`BMM`, Mallia et al., SIGIR 2019 — essential/non-essential split eliminating multi-term cursor ping-ponging). Zero-allocation 48-byte cursors with `0.00e0` exactness parity across `1,000` random property-test queries and all `2,271` Track R + Track S queries.
3. **Three-Tier Quantized Flat-Arena HNSW (`vector_hnsw/`):**
   - Multi-layer HNSW (Malkov & Yashunin, IEEE TPAMI 2020) with flat contiguous neighbor arenas, Algorithm 4 heuristic pruning, deterministic `SplitMix64` level assignment, and $O(1)$-reset generation-stamped visited bitset.
   - **FP32**, **SQ8** (`~4.00×` RAM compression, `i32` asymmetric dot), and **BQ1** (`~31.9×` navigation RAM compression, `u64` `count_ones` Hamming) + top-$R$ SQ8/FP32 rescoring, auto-vectorized in safe Rust (`distance.rs`).
4. **Four Fusion Families Including Novel Zero-ML `EDAF` (`fusion/`):**
   - **RRF** (`k ∈ {10, 30, 60, 100}`), **Convex Combination** (`MinMax` & `TMM` across `alpha ∈ {0.1..0.9}`), **DBSF** ($\mu \pm 3\sigma$), and **Entropy-Dispersion Adaptive Fusion (`EDAF`)** — zero-ML $O(M)$ per-query $\lambda(q)$ from Boltzmann concentration $C_m(q)$, top-gap dispersion $G_m(q)$, and query specificity $S_{\text{idf}}(q)$ at `< 0.047 ms` `p99` overhead.
5. **Unified Anytime SLA Controller (`anytime.rs`):** Deterministic work-unit or wall-clock budget governor escalating WAND/BMM $\gamma \in [1.0, 1.35]$ and shrinking HNSW $ef_{\text{eff}}$ with `sla_clipped` telemetry and zero empty results.
6. **Canonical Dual-Build `logical_hash` (`manifest.rs`):** Deterministic SHA-256 over sorted vocabulary, BP permutation map, compressed postings, HNSW arenas, and quantized vectors.

---

## Verified Benchmark Highlights (5-Rep Warm Median ± IQR, `B = 2,000` Paired Bootstrap)

All figures come verbatim from [`results/`](results/) (AMD Ryzen 7 5700U, 16 GB RAM, Rust `1.100.1 --release`). Full tables, IDF deciles, and checksums are in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

### 1. Track R-Neural (`H6`: Real 384-d `Xenova/bge-small-en-v1.5` ONNX + BP-Reordered BM25+)

| Dataset (`onnx_bge_small_en_v1_5`) | `BM25+` | `BGE-small` FP32 | `SQ8` (4× RAM) | `BQ1+4K SQ8` (32× nav RAM) | `RRF(60)` | `DBSF(0.5)` | `CC-MinMax(0.5)` | **`EDAF`** | `EDAF` on Rare-Entity `D10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (5.2K / 300, 86.3 MiB) | 0.6821 | 0.7107 | **0.7106** (`2.26×` faster p95) | **0.7078** (`2.25×` faster p95) | 0.7193 | 0.7170 | **0.7426** | 0.7173 *(null vs RRF60, `p=0.80`)* | **0.8780** (`+0.0587` vs RRF60, `+0.0105` vs CC!) |
| **`nfcorpus`** (3.6K / 323, 65.1 MiB) | 0.3228 | 0.3434 | **0.3430** (`3.25×` faster p95) | **0.3392** (`3.03×` faster p95) | 0.3627 | 0.3588 | **0.3661** | **0.3638** *(+0.0410 vs BM25, +0.0204 vs BGE)* | **0.2927** (`+0.0075` vs RRF60, `+0.0082` vs CC!) |

- **384-d Neural HNSW Quantization (`H2` PASS on both datasets):** `SQ8` (`3.99×` RAM) loses only `0.0001–0.0004` nDCG@10 while cutting `p95` latency **`2.26×–3.25×`**; `BQ1 + 4K SQ8` (`31.7×–31.8×` nav RAM) loses only `0.0029–0.0042` nDCG@10 while cutting `p95` latency **`2.25×–3.03×`**!
- **Regime Insight on `EDAF` (`H6`):** On overall neural macro nDCG@10 (`0.5405` vs `0.5410` RRF60), `EDAF` records an honest null (`p = 0.75–0.80`) because its fixed `idf_pivot = 0.55` slightly over-weights BM25+ when `BGE-small` outperforms BM25+. Yet in the high-IDF rare-entity **`D10`** decile, `EDAF` beats **every** static method — including `RRF60`, `DBSF`, and oracle `CC-MinMax(0.5)` — on **both** `scifact` (`0.8780` vs `0.8193`/`0.8675`) and `nfcorpus` (`0.2927` vs `0.2852`/`0.2845`).
- **Neural Anytime Wall-Clock `1.0×` SLA:** `scifact` achieves **`97.98%` retention** (`0.80%` violation rate, `p99 = 1.572 ms <= 1.573 ms`); `nfcorpus` achieves **`100.04%` retention** (`0.56%` violation rate, `p99 = 0.856 ms <= 0.897 ms`), with `0` empty results.

### 2. Recursive Graph Bisection (`H5`: Pure-Rust BP DocID Reordering + `BMM` on Track R BEIR)

| Dataset | Exact Top-10 | Log-Gap Red. | Payload Saved | Unsorted `BMW` `p95` Speedup | **`BP + BMW`** `p95` Speedup | **`BP + BMM`** `p50` / `p95` / `p99` Speedup | BP Build |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** (5.2K / 300) | **300 / 300** (`0.00e0`) | **-13.72%** | -1.66% (`1.02×`) | `0.40×` | **`3.27×`** (`5.01×` p50) | **`6.97×` / `4.54×` / `4.29×`** (`0.282 ms` p95) | 2.95 s |
| **`nfcorpus`** (3.6K / 323) | **323 / 323** (`0.00e0`) | **-5.75%** | -0.75% (`1.01×`) | `1.06×` | `1.12×` | **`1.06×` / `1.59×` / `1.92×`** (`0.046 ms` p95) | 0.45 s |
| **`fiqa`** (57.6K / 648) | **648 / 648** (`0.00e0`) | **-14.75%** | -2.27% (`1.02×`) | `0.45×` (`2.5` skip) | `0.47×` (`13.9` skip, `16.48×` post red.) | `0.93×` / `0.79×` / **`1.27×`** (`34.7` skip) | 8.97 s |

### 3. Track R (`deterministic_local`) & Track S (`wandfuse-synth-50k`) Summary (`H1..H4`)

| Dataset | Track | Docs / Queries | Sweep Peak RSS | B0 (`RRF60`) nDCG@10 | `DBSF(0.5)` | **`EDAF`** | `EDAF` vs `RRF60` (95% CI, $p$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`scifact`** | `real_public_beir` | 5,183 / 300 | 94.7 MiB | 0.5777 | 0.5823 | **0.6231** | **`+0.0454`** `[+0.0243, +0.0676]`, `p=0.0005` |
| **`nfcorpus`** | `real_public_beir` | 3,633 / 323 | 74.5 MiB | 0.2835 | 0.2775 | **0.3071** | **`+0.0236`** `[+0.0127, +0.0363]`, `p=0.0005` |
| **`fiqa`** | `real_public_beir` | 57,638 / 648 | 528.2 MiB | 0.1773 | 0.1825 | **0.1938** | **`+0.0165`** `[+0.0097, +0.0240]`, `p=0.0005` |
| **Track R Macro** | **`real_public_beir`** | **3 datasets** | — | **0.3461** | **0.3474** | **0.3747** | **`+0.0285` macro over `RRF60`** |
| **`wandfuse-synth-50k`** | `synthetic_stress` | 50,000 / 1,000 | 377.3 MiB | 0.3042 | 0.3178 | **0.3816** | **`+0.0774`** `[+0.0666, +0.0883]`, `p=0.0005` |

On `wandfuse-synth-50k`, `H1` (`2.94×` p95 speedup, `1000/1000` exact), `H2` (SQ8 `4.00×` RAM + BQ1+4K `31.98×` nav RAM with `+0.1225` gain), and `H4` (**`98.77%` retention at 50% work budget**) all **PASS**.

---

## Quickstart & Reproducibility

```bash
# Format, strict Clippy lints, and full unit + property + integration test suite (23/23 PASS)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace

# Build release CLI
cargo build --release -p wandfuse-cli --bin wandfuse

# Build & verify dual-build SHA-256 logical_hash determinism (with BP docID reordering)
./target/release/wandfuse build --synth-docs 2000 --dim 256 --quant sq8 --bp-reorder --out-dir ./tmp/idx_a
./target/release/wandfuse build --synth-docs 2000 --dim 256 --quant sq8 --bp-reorder --out-dir ./tmp/idx_b
./target/release/wandfuse hash-verify --index-dir ./tmp/idx_a --compare-dir ./tmp/idx_b

# H5: Recursive Graph Bisection (BP) docID reordering ablation on Track R BEIR
./target/release/wandfuse bp-sweep \
  --beir-root ./datasets/beir --beir-datasets scifact,nfcorpus,fiqa --out-dir ./results

# H6: Track R-Neural ablation using precomputed binary f32 ONNX embeddings (e.g., BGE-small-en-v1.5)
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
- Mackenzie et al. (2019), *Compressing Inverted Indexes with Recursive Graph Bisection: A Reproducibility Study*, ECIR/SIGIR
- Mallia et al. (2019), *Faster BlockMax WAND with Variable-sized Blocks / PISA Block-Max MaxScore*, SIGIR
- Cormack, Clarke & Büttcher (2009), *Reciprocal Rank Fusion*, SIGIR (`10.1145/1571941.1572114`)
- Bruch, Gai & Ingber (2023), *An Analysis of Fusion Functions for Hybrid Retrieval*, ACM TOIS (`10.1145/3596512`)
- Qdrant (2024), *Distribution-Based Score Fusion (DBSF) for Hybrid Queries*
- Malkov & Yashunin (2020), *Hierarchical Navigable Small World Graphs*, IEEE TPAMI (`10.1109/TPAMI.2018.2889473`)
- Thakur et al. (2021), *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of IR Models*, NeurIPS (`arXiv:2104.08663`)
- Perplexity AI Engineering (2026), *Photon: Building a Retrieval and Ranking Engine from Scratch*

## License

MIT — Copyright (c) 2026 Sourodeep Kundu. See [`LICENSE`](LICENSE).
