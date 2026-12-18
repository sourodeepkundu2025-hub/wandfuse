//! Block-compressed posting lists (`B = 128`) with delta + LEB128 varint docIDs,
//! varint term frequencies, and uncompressed `(first_doc_id, last_doc_id, block_max_score)` headers.

use crate::bm25_wand::scorer::Bm25Scorer;
use serde::{Deserialize, Serialize};

/// Fixed posting block size (`B = 128`) per Ding & Suel (SIGIR 2011) and spec §4.3.
pub const BLOCK_SIZE: usize = 128;

/// Uncompressed per-block header enabling O(1) Block-Max WAND skipping without decoding varints.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct BlockMeta {
    pub first_doc_id: u32,
    pub last_doc_id: u32,
    pub block_max_score: f32,
    pub data_offset: u32,
    pub data_len: u32,
    pub count: u16,
}

/// Compressed posting list for a single vocabulary term.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PostingList {
    pub idf: f32,
    pub df: u32,
    pub list_max_score: f32,
    pub blocks: Vec<BlockMeta>,
    pub payload: Vec<u8>,
}

/// Reusable zero-allocation decoded block scratch buffer.
#[derive(Debug, Clone)]
pub struct DecodedBlock {
    pub doc_ids: [u32; BLOCK_SIZE],
    pub tfs: [u32; BLOCK_SIZE],
    pub len: usize,
}

impl Default for DecodedBlock {
    fn default() -> Self {
        Self {
            doc_ids: [0; BLOCK_SIZE],
            tfs: [0; BLOCK_SIZE],
            len: 0,
        }
    }
}

impl PostingList {
    /// Build a block-compressed posting list from strictly sorted `(doc_id, tf)` pairs.
    pub fn build(postings: &[(u32, u32)], doc_lens: &[u32], scorer: &Bm25Scorer) -> Self {
        let df = postings.len() as u32;
        let idf = Bm25Scorer::compute_idf(scorer.num_docs, df.max(1));
        let num_blocks = postings.len().div_ceil(BLOCK_SIZE);
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut payload = Vec::with_capacity(postings.len() * 2);
        let mut list_max_score = 0.0_f32;

        for chunk in postings.chunks(BLOCK_SIZE) {
            let first_doc_id = chunk[0].0;
            let last_doc_id = chunk[chunk.len() - 1].0;
            let data_offset = payload.len() as u32;

            let mut block_max = 0.0_f32;
            let mut prev_doc = 0u32;

            // Encode docID deltas (first entry is relative to 0, subsequent relative to prev_doc - 1)
            for (idx, &(doc_id, tf)) in chunk.iter().enumerate() {
                let delta = if idx == 0 {
                    doc_id
                } else {
                    debug_assert!(doc_id > prev_doc, "postings must be strictly sorted");
                    doc_id - prev_doc - 1
                };
                encode_varint(delta, &mut payload);
                // Store tf - 1 since tf >= 1 for every posting
                encode_varint(tf.saturating_sub(1), &mut payload);
                prev_doc = doc_id;

                let dl = doc_lens[doc_id as usize];
                let score = scorer.term_score(idf, tf, dl);
                if score > block_max {
                    block_max = score;
                }
            }

            if block_max > list_max_score {
                list_max_score = block_max;
            }

            let data_len = (payload.len() as u32) - data_offset;
            blocks.push(BlockMeta {
                first_doc_id,
                last_doc_id,
                block_max_score: block_max,
                data_offset,
                data_len,
                count: chunk.len() as u16,
            });
        }

        Self {
            idf,
            df,
            list_max_score,
            blocks,
            payload,
        }
    }

    /// Decode block `block_idx` into the caller-provided reusable buffer.
    #[inline]
    pub fn decode_block(&self, block_idx: usize, out: &mut DecodedBlock) {
        let meta = &self.blocks[block_idx];
        let start = meta.data_offset as usize;
        let end = start + meta.data_len as usize;
        let bytes = &self.payload[start..end];
        let count = meta.count as usize;
        let mut pos = 0usize;
        let mut prev_doc = 0u32;

        for i in 0..count {
            let delta = decode_varint(bytes, &mut pos);
            let doc_id = if i == 0 { delta } else { prev_doc + 1 + delta };
            let tf = decode_varint(bytes, &mut pos) + 1;
            out.doc_ids[i] = doc_id;
            out.tfs[i] = tf;
            prev_doc = doc_id;
        }
        out.len = count;
    }

    /// Approximate RAM footprint of this posting list in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BlockMeta>() + self.payload.len()
    }
}

#[inline]
pub fn encode_varint(mut value: u32, out: &mut Vec<u8>) {
    while value >= 0x80 {
        out.push(((value & 0x7F) as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

#[inline]
pub fn decode_varint(bytes: &[u8], pos: &mut usize) -> u32 {
    let b0 = bytes[*pos];
    *pos += 1;
    if b0 < 0x80 {
        return b0 as u32;
    }
    let mut val = (b0 & 0x7F) as u32;
    let mut shift = 7u32;
    loop {
        let b = bytes[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u32) << shift;
        if b < 0x80 {
            return val;
        }
        shift += 7;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bm25_wand::scorer::Bm25Params;

    #[test]
    fn roundtrip_multi_block_varint_postings() {
        let num_docs = 500u32;
        let doc_lens = vec![50u32; num_docs as usize];
        let scorer = Bm25Scorer::new(Bm25Params::default(), num_docs, 50.0);
        let postings: Vec<(u32, u32)> = (0..300u32).map(|i| (i + (i / 3), (i % 7) + 1)).collect();
        // Ensure strictly increasing doc_ids
        let mut strict = Vec::new();
        let mut cur = 0u32;
        for (_, tf) in postings {
            cur += 1 + (tf % 2);
            if cur < num_docs {
                strict.push((cur, tf));
            }
        }
        let pl = PostingList::build(&strict, &doc_lens, &scorer);
        assert_eq!(pl.df as usize, strict.len());
        assert_eq!(pl.blocks.len(), strict.len().div_ceil(BLOCK_SIZE));

        let mut buf = DecodedBlock::default();
        let mut reconstructed = Vec::new();
        for b in 0..pl.blocks.len() {
            pl.decode_block(b, &mut buf);
            for i in 0..buf.len {
                reconstructed.push((buf.doc_ids[i], buf.tfs[i]));
            }
        }
        assert_eq!(reconstructed, strict);
    }
}
