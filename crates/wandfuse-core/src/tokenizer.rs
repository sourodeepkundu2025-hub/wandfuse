//! Deterministic Unicode NFKC, lowercase, stopword, and Porter-lite analyzer.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use unicode_normalization::UnicodeNormalization;

/// Sorted static English stopword list for binary-search lookup.
const STOPWORDS: &[&str] = &[
    "a",
    "about",
    "above",
    "after",
    "again",
    "against",
    "all",
    "am",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "because",
    "been",
    "before",
    "being",
    "below",
    "between",
    "both",
    "but",
    "by",
    "can",
    "could",
    "did",
    "do",
    "does",
    "doing",
    "down",
    "during",
    "each",
    "few",
    "for",
    "from",
    "further",
    "had",
    "has",
    "have",
    "having",
    "he",
    "her",
    "here",
    "hers",
    "herself",
    "him",
    "himself",
    "his",
    "how",
    "i",
    "if",
    "in",
    "into",
    "is",
    "it",
    "its",
    "itself",
    "just",
    "me",
    "more",
    "most",
    "my",
    "myself",
    "no",
    "nor",
    "not",
    "now",
    "of",
    "off",
    "on",
    "once",
    "only",
    "or",
    "other",
    "our",
    "ours",
    "ourselves",
    "out",
    "over",
    "own",
    "s",
    "same",
    "she",
    "should",
    "so",
    "some",
    "such",
    "t",
    "than",
    "that",
    "the",
    "their",
    "theirs",
    "them",
    "themselves",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "to",
    "too",
    "under",
    "until",
    "up",
    "very",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "who",
    "whom",
    "why",
    "will",
    "with",
    "would",
    "you",
    "your",
    "yours",
    "yourself",
    "yourselves",
];

/// Configuration for the deterministic lexical text analyzer.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AnalyzerConfig {
    pub remove_stopwords: bool,
    pub stem: bool,
    pub min_token_len: usize,
}

impl Default for AnalyzerConfig {
    fn default() -> Self {
        Self {
            remove_stopwords: true,
            stem: true,
            min_token_len: 2,
        }
    }
}

/// Deterministic text analyzer: Unicode NFKC -> lowercase -> alphanumeric split ->
/// stopword removal -> conservative Porter-lite stemming.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Analyzer {
    config: AnalyzerConfig,
}

impl Default for Analyzer {
    fn default() -> Self {
        Self::new(AnalyzerConfig::default())
    }
}

impl Analyzer {
    pub fn new(config: AnalyzerConfig) -> Self {
        Self { config }
    }

    pub fn config(&self) -> &AnalyzerConfig {
        &self.config
    }

    /// Analyze input text into an ordered stream of normalized tokens.
    pub fn tokenize(&self, text: &str) -> Vec<String> {
        let normalized: String = text.nfkc().collect();
        let lower = normalized.to_lowercase();
        let mut tokens = Vec::new();
        let mut current = String::new();

        for ch in lower.chars() {
            if ch.is_alphanumeric() {
                current.push(ch);
            } else if !current.is_empty() {
                self.push_processed(&current, &mut tokens);
                current.clear();
            }
        }
        if !current.is_empty() {
            self.push_processed(&current, &mut tokens);
        }
        tokens
    }

    /// Analyze input text into deterministic sorted `(term, term_frequency)` pairs
    /// along with total token count (document length).
    pub fn term_frequencies(&self, text: &str) -> (Vec<(String, u32)>, u32) {
        let tokens = self.tokenize(text);
        let doc_len = tokens.len() as u32;
        let mut map: BTreeMap<String, u32> = BTreeMap::new();
        for tok in tokens {
            *map.entry(tok).or_insert(0) += 1;
        }
        (map.into_iter().collect(), doc_len)
    }

    fn push_processed(&self, raw: &str, out: &mut Vec<String>) {
        if raw.chars().count() < self.config.min_token_len
            && !raw.chars().all(|c| c.is_ascii_digit())
        {
            return;
        }
        if self.config.remove_stopwords && STOPWORDS.binary_search(&raw).is_ok() {
            return;
        }
        if self.config.stem {
            let stemmed = porter_lite_stem(raw);
            if stemmed.chars().count() >= self.config.min_token_len
                || stemmed.chars().all(|c| c.is_ascii_digit())
            {
                if self.config.remove_stopwords
                    && STOPWORDS.binary_search(&stemmed.as_str()).is_ok()
                {
                    return;
                }
                out.push(stemmed);
            }
        } else {
            out.push(raw.to_string());
        }
    }
}

/// Conservative ASCII Porter-lite stemmer.
/// Preserves digits, mixed alphanumeric identifiers (e.g. `cve2024`, `il6`, `h2o`),
/// and short words (`len <= 3`) so entity/acronym lookups are never corrupted.
pub fn porter_lite_stem(word: &str) -> String {
    if !word.is_ascii() || word.len() <= 3 || word.bytes().any(|b| b.is_ascii_digit()) {
        return word.to_string();
    }

    let mut s = word.to_string();

    // Step 1a: Plurals and past participles
    if s.ends_with("sses") && s.len() > 5 {
        s.truncate(s.len() - 2);
    } else if s.ends_with("ies") && s.len() > 4 {
        s.truncate(s.len() - 3);
        s.push('y');
    } else if s.ends_with('s')
        && !s.ends_with("ss")
        && !s.ends_with("us")
        && !s.ends_with("is")
        && s.len() > 3
    {
        s.pop();
    }

    // Step 1b: -ing / -ed (only if stem contains a vowel and remains >= 3 chars)
    if let Some(stem) = s.strip_suffix("ing") {
        if stem.len() >= 3 && has_vowel(stem) {
            s = clean_double_consonant(stem);
        }
    } else if let Some(stem) = s.strip_suffix("ed") {
        if stem.len() >= 3 && has_vowel(stem) {
            s = clean_double_consonant(stem);
        }
    }

    // Step 2: Common derivational suffixes (longest first)
    const SUFFIX_RULES: &[(&str, &str)] = &[
        ("ational", "ate"),
        ("ization", "ize"),
        ("tional", "tion"),
        ("fulness", "ful"),
        ("ousness", "ous"),
        ("iveness", "ive"),
        ("biliti", "ble"),
        ("ation", "ate"),
        ("ement", ""),
        ("ment", ""),
        ("ness", ""),
        ("ally", ""),
        ("ible", ""),
        ("able", ""),
        ("ity", ""),
        ("ive", ""),
        ("ful", ""),
        ("ous", ""),
        ("ly", ""),
    ];

    for &(suffix, repl) in SUFFIX_RULES {
        if let Some(stem) = s.strip_suffix(suffix) {
            if stem.len() >= 4 && has_vowel(stem) {
                let mut next = stem.to_string();
                next.push_str(repl);
                s = next;
                break;
            }
        }
    }

    s
}

fn is_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn has_vowel(s: &str) -> bool {
    s.bytes().any(is_vowel)
}

fn clean_double_consonant(stem: &str) -> String {
    let bytes = stem.as_bytes();
    if bytes.len() >= 4 {
        let last = bytes[bytes.len() - 1];
        let prev = bytes[bytes.len() - 2];
        if last == prev && !is_vowel(last) && !matches!(last, b'l' | b's' | b'z') {
            return stem[..bytes.len() - 1].to_string();
        }
    }
    stem.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nfkc_and_stopwords_and_entities() {
        let analyzer = Analyzer::default();
        // Fullwidth ASCII NFKC normalization + hyphenated CVE entity
        let toks = analyzer.tokenize("ＡＩ models & CVE-2024-3094 are running quickly!");
        assert!(toks.contains(&"ai".to_string()));
        assert!(toks.contains(&"model".to_string()));
        assert!(toks.contains(&"cve".to_string()));
        assert!(toks.contains(&"2024".to_string()));
        assert!(toks.contains(&"3094".to_string()));
        assert!(toks.contains(&"run".to_string()));
        assert!(toks.contains(&"quick".to_string()));
        assert!(!toks.contains(&"are".to_string()));
    }

    #[test]
    fn preserves_alphanumeric_codes() {
        assert_eq!(porter_lite_stem("cve2024"), "cve2024");
        assert_eq!(porter_lite_stem("sars"), "sar".to_string()); // pure alpha len 4 -> s stripped
        assert_eq!(porter_lite_stem("dna"), "dna");
        assert_eq!(porter_lite_stem("quantization"), "quantize");
    }
}
