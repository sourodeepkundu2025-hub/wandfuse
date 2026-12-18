//! Track S: Deterministic Synthetic Stress Suite (`wandfuse-synth-50k`).
//!
//! Strictly labeled `"dataset_track": "synthetic_stress"` — never conflated with real BEIR.
//! Models:
//! - Heavy-tailed Zipfian background vocabulary (authentic inverted-list block distribution)
//! - 64 semantic domains x 8 sub-concepts (`512` concepts) with dual lexical synonym registers
//!   (Register A vs Register B) linked by compact single-concept glossary bridge documents
//! - Dual-concept paired semantic paraphrase clusters (`(c1, c2)`) so target docs are uniquely
//!   retrievable via distributional dense vectors without single-concept bridge docs stealing top-K
//! - Rare exact entity identifiers (`cve24x0001`) + same-domain hard negatives
//! - 1,000 mixed-intent queries: 40% exact-entity, 40% semantic paraphrase, 20% multi-concept hybrid.

use crate::beir_loader::{CorpusDoc, DatasetTrack, EvalDataset, EvalQuery};
use std::collections::BTreeMap;
use wandfuse_core::manifest::sha256_bytes;
use wandfuse_core::SplitMix64;

const NUM_TOPICS: usize = 64;
const CONCEPTS_PER_TOPIC: usize = 8;
const ZIPF_VOCAB: usize = 1200;

/// Configuration for deterministic Track S synthetic stress benchmark generation.
#[derive(Debug, Clone, Copy)]
pub struct SynthConfig {
    pub num_docs: usize,
    pub num_queries: usize,
    pub seed: u64,
}

impl Default for SynthConfig {
    fn default() -> Self {
        Self {
            num_docs: 50_000,
            num_queries: 1_000,
            seed: 20_261_218,
        }
    }
}

/// Generate a self-contained, zero-network reproducible Track S stress dataset.
pub fn generate_synth_dataset(name: &str, cfg: SynthConfig) -> EvalDataset {
    let mut rng = SplitMix64::new(cfg.seed);

    // Precompute Zipfian cumulative distribution for realistic heavy-tailed postings
    let mut zipf_cdf = Vec::with_capacity(ZIPF_VOCAB);
    let mut sum = 0.0_f64;
    for r in 1..=ZIPF_VOCAB {
        sum += 1.0 / ((r as f64) + 2.7).powf(1.05);
        zipf_cdf.push(sum);
    }
    for v in &mut zipf_cdf {
        *v /= sum;
    }

    let num_concepts = NUM_TOPICS * CONCEPTS_PER_TOPIC;
    let n_entity = (cfg.num_queries * 40) / 100;
    let n_paraphrase = (cfg.num_queries * 40) / 100;
    let n_hybrid = cfg.num_queries.saturating_sub(n_entity + n_paraphrase);

    // Reserve dedicated document slots for:
    // (a) single-concept glossary bridge docs (link Register A <-> ctxanchor <-> Register B)
    // (b) dual-concept paraphrase target docs (Register A + ctxanchor ONLY, zero Register B)
    // (c) hybrid multi-concept target docs (qualifier + dual Register A)
    let mut doc_role: Vec<DocRole> = vec![DocRole::Background; cfg.num_docs];

    // 1. Glossary bridge docs: ~6 per concept (distributed evenly across corpus)
    let bridges_per_concept = (cfg.num_docs / (num_concepts * 16)).clamp(2, 6);
    let mut cursor = 0usize;
    for c in 0..num_concepts {
        for _ in 0..bridges_per_concept {
            if cursor < cfg.num_docs {
                doc_role[cursor] = DocRole::GlossaryBridge { concept: c };
                cursor += 1;
            }
        }
    }

    // 2. Semantic paraphrase targets: each query targets a distinct concept pair (c1, c2)
    let mut paraphrase_specs: Vec<(usize, usize, Vec<usize>)> = Vec::with_capacity(n_paraphrase);
    for p_idx in 0..n_paraphrase {
        let c1 = (p_idx * 3) % num_concepts;
        let c2 = (c1 + 7 + (p_idx % 29)) % num_concepts;
        let n_rel = 3 + (p_idx % 2); // 3..=4 target docs
        let mut rel = Vec::with_capacity(n_rel);
        for _ in 0..n_rel {
            if cursor < cfg.num_docs {
                doc_role[cursor] = DocRole::ParaphraseTarget { c1, c2 };
                rel.push(cursor);
                cursor += 1;
            }
        }
        if !rel.is_empty() {
            paraphrase_specs.push((c1, c2, rel));
        }
    }

    // 3. Hybrid multi-concept targets: combine moderate-df qualifier + concept pair (c1, c2)
    let mut hybrid_specs: Vec<(usize, usize, usize, Vec<usize>)> = Vec::with_capacity(n_hybrid);
    for h_idx in 0..n_hybrid {
        let c1 = (h_idx * 5 + 1) % num_concepts;
        let c2 = (c1 + 13 + (h_idx % 19)) % num_concepts;
        let qual = h_idx % 64;
        let n_rel = 3;
        let mut rel = Vec::with_capacity(n_rel);
        for _ in 0..n_rel {
            if cursor < cfg.num_docs {
                doc_role[cursor] = DocRole::HybridTarget { c1, c2, qual };
                rel.push(cursor);
                cursor += 1;
            }
        }
        if !rel.is_empty() {
            hybrid_specs.push((c1, c2, qual, rel));
        }
    }

    // Deterministically shuffle doc_role slots across the corpus so targets aren't clustered at doc_id 0..K
    let mut perm: Vec<usize> = (0..cfg.num_docs).collect();
    for i in (1..cfg.num_docs).rev() {
        let j = rng.next_usize(i + 1);
        perm.swap(i, j);
    }
    let mut inv_perm = vec![0usize; cfg.num_docs];
    for (new_pos, &old_pos) in perm.iter().enumerate() {
        inv_perm[old_pos] = new_pos;
    }
    let mut placed_roles = vec![DocRole::Background; cfg.num_docs];
    for (old_pos, role) in doc_role.into_iter().enumerate() {
        placed_roles[inv_perm[old_pos]] = role;
    }
    for (_, _, rels) in &mut paraphrase_specs {
        for r in rels.iter_mut() {
            *r = inv_perm[*r];
        }
    }
    for (_, _, _, rels) in &mut hybrid_specs {
        for r in rels.iter_mut() {
            *r = inv_perm[*r];
        }
    }

    // 4. Plant exact-entity IDs across background documents
    let mut doc_entities: Vec<Vec<(String, usize)>> = vec![Vec::new(); cfg.num_docs];
    let mut entity_specs: Vec<(String, usize, Vec<usize>)> = Vec::with_capacity(n_entity);
    for q_idx in 0..n_entity {
        let topic = q_idx % NUM_TOPICS;
        let code = format!("cve24x{q_idx:04}");
        let n_rel = 2 + rng.next_usize(3);
        let mut rel_docs = Vec::with_capacity(n_rel);
        for _ in 0..n_rel {
            let d = rng.next_usize(cfg.num_docs);
            if !rel_docs.contains(&d) {
                rel_docs.push(d);
                doc_entities[d].push((code.clone(), topic));
            }
        }
        entity_specs.push((code, topic, rel_docs));
    }

    // 5. Materialize corpus documents
    let mut docs = Vec::with_capacity(cfg.num_docs);
    for (doc_idx, role) in placed_roles.iter().enumerate() {
        let doc_id = format!("synth_{doc_idx:06}");
        let planted = &doc_entities[doc_idx];
        let mut tokens: Vec<String> = Vec::with_capacity(48);

        let topic = match *role {
            DocRole::GlossaryBridge { concept } => {
                // Single-concept glossary entry linking Register A & Register B via shared context
                for k in 0..4 {
                    tokens.push(format!("regalpha{concept:03}k{k}"));
                    tokens.push(format!("ctxanchor{concept:03}m{k}"));
                    tokens.push(format!("regbeta{concept:03}k{k}"));
                }
                tokens.push("glossarydef".to_string());
                concept / CONCEPTS_PER_TOPIC
            }
            DocRole::ParaphraseTarget { c1, c2 } => {
                // Target doc uses Register A + shared concept context + morphological stem (ZERO regbeta!)
                for &c in &[c1, c2] {
                    for k in 0..4 {
                        tokens.push(format!("regalpha{c:03}k{k}"));
                        tokens.push(format!("ctxanchor{c:03}m{k}"));
                    }
                    tokens.push(format!("morphc{c:03}ation"));
                }
                c1 / CONCEPTS_PER_TOPIC
            }
            DocRole::HybridTarget { c1, c2, qual } => {
                tokens.push(format!("qualtag{qual:02}"));
                for &c in &[c1, c2] {
                    for k in 0..3 {
                        tokens.push(format!("regalpha{c:03}k{k}"));
                        tokens.push(format!("ctxanchor{c:03}m{k}"));
                    }
                    tokens.push(format!("morphc{c:03}ation"));
                }
                c1 / CONCEPTS_PER_TOPIC
            }
            DocRole::Background => {
                let t = planted
                    .first()
                    .map(|&(_, tp)| tp)
                    .unwrap_or_else(|| rng.next_usize(NUM_TOPICS));
                let sub = rng.next_usize(CONCEPTS_PER_TOPIC);
                let c = t * CONCEPTS_PER_TOPIC + sub;
                for k in 0..2 {
                    tokens.push(format!("regalpha{c:03}k{k}"));
                    tokens.push(format!("ctxanchor{c:03}m{k}"));
                }
                // Sprinkle occasional qualifiers into background hard negatives
                if doc_idx % 25 == 0 {
                    tokens.push(format!("qualtag{:02}", doc_idx % 64));
                }
                t
            }
        };

        let dom_a = rng.next_usize(12);
        let dom_b = rng.next_usize(12);
        tokens.push(format!("dom{topic:02}w{dom_a:02}"));
        tokens.push(format!("dom{topic:02}w{dom_b:02}"));

        for (code, _) in planted {
            tokens.push(code.clone());
            if doc_idx % 2 == 0 {
                tokens.push(code.clone());
            }
        }

        // Heavy-tailed Zipfian filler words (realistic posting lengths for WAND H1)
        let n_zipf = 22 + rng.next_usize(18);
        for _ in 0..n_zipf {
            let u = rng.next_f64_open01();
            let rank = zipf_cdf.partition_point(|&c| c < u).min(ZIPF_VOCAB - 1);
            tokens.push(format!("zterm{rank:04}"));
        }

        let title = format!("topic{topic:02} doc{doc_idx:06}");
        docs.push(CorpusDoc {
            id: doc_id,
            title,
            text: tokens.join(" "),
        });
    }

    // 6. Materialize mixed-intent queries + qrels
    let mut queries = Vec::with_capacity(cfg.num_queries);
    let mut qrels: BTreeMap<String, BTreeMap<String, i32>> = BTreeMap::new();
    let mut q_counter = 0usize;

    // 40% Exact-entity / rare-term queries
    for (code, topic, rel_docs) in entity_specs {
        let qid = format!("sq_{q_counter:04}");
        q_counter += 1;
        let z1 = rng.next_usize(20);
        let z2 = rng.next_usize(50);
        let text = format!("{code} dom{topic:02}w00 zterm{z1:04} zterm{z2:04}");
        let entry = qrels.entry(qid.clone()).or_default();
        for d in rel_docs {
            entry.insert(docs[d].id.clone(), 2);
        }
        queries.push(EvalQuery {
            id: qid,
            text,
            intent: "exact_entity".to_string(),
        });
    }

    // 40% Semantic paraphrase queries (Register B + morphological variants, ZERO exact Register A)
    for (c1, c2, rel_docs) in paraphrase_specs {
        let qid = format!("sq_{q_counter:04}");
        q_counter += 1;
        let z1 = rng.next_usize(15);
        let text = format!(
            "regbeta{c1:03}k0 regbeta{c1:03}k1 regbeta{c2:03}k0 regbeta{c2:03}k1 morphc{c1:03}ing morphc{c2:03}ing zterm{z1:04}"
        );
        let entry = qrels.entry(qid.clone()).or_default();
        for d in rel_docs {
            entry.insert(docs[d].id.clone(), 2);
        }
        queries.push(EvalQuery {
            id: qid,
            text,
            intent: "semantic_paraphrase".to_string(),
        });
    }

    // 20% Hybrid multi-concept queries (qualifier tag + dual Register B semantic pair)
    for (c1, c2, qual, rel_docs) in hybrid_specs {
        let qid = format!("sq_{q_counter:04}");
        q_counter += 1;
        let text = format!(
            "qualtag{qual:02} regbeta{c1:03}k0 regbeta{c2:03}k0 morphc{c1:03}ing morphc{c2:03}ing"
        );
        let entry = qrels.entry(qid.clone()).or_default();
        for d in rel_docs {
            entry.insert(docs[d].id.clone(), 2);
        }
        queries.push(EvalQuery {
            id: qid,
            text,
            intent: "hybrid_multi_concept".to_string(),
        });
    }

    let spec_sig = format!(
        "track_s_v2:{name}:docs={}:queries={}:seed={}",
        docs.len(),
        queries.len(),
        cfg.seed
    );
    let mut file_sha256s = BTreeMap::new();
    file_sha256s.insert(
        "synthetic_generator_spec".to_string(),
        sha256_bytes(spec_sig.as_bytes()),
    );

    EvalDataset {
        name: name.to_string(),
        track: DatasetTrack::SyntheticStress,
        docs,
        queries,
        qrels,
        file_sha256s,
    }
}

#[derive(Clone, Copy)]
enum DocRole {
    Background,
    GlossaryBridge { concept: usize },
    ParaphraseTarget { c1: usize, c2: usize },
    HybridTarget { c1: usize, c2: usize, qual: usize },
}
