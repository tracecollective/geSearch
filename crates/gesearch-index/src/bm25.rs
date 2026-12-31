//! Code-aware BM25+ inverted index with camelCase and snake_case tokenization.
//!
//! Uses flat posting lists and a reusable TAAT scratch buffer for sub-millisecond
//! exact lexical search with zero heap allocations on the query hot path.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::traits::{LaneMask, ScoredDoc};

const BM25_STOP: &[&str] = &[
    "the", "a", "an", "and", "or", "for", "of", "to", "in", "on", "at", "by", "with", "is", "it",
    "be", "as", "are", "was", "were", "that", "this", "from", "not",
];

#[inline]
fn is_stop(tok: &str) -> bool {
    BM25_STOP.contains(&tok)
}

/// Code-aware tokenizer: preserves full lowercase identifiers AND emits
/// camelCase / snake_case sub-tokens.
pub fn code_tokenize(text: &str, out: &mut Vec<String>) {
    out.clear();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        while i < bytes.len() && !(bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        let start = i;
        while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        if i <= start {
            break;
        }
        let raw = &text[start..i];
        let low = raw.to_ascii_lowercase();
        if low.len() <= 1 || is_stop(&low) {
            continue;
        }
        out.push(low);

        // Split camelCase and snake_case into sub-tokens
        let rb = raw.as_bytes();
        let mut parts: Vec<String> = Vec::new();
        let mut pstart = 0usize;
        for j in 0..rb.len() {
            let b = rb[j];
            if b == b'_' {
                if j > pstart {
                    parts.push(raw[pstart..j].to_ascii_lowercase());
                }
                pstart = j + 1;
            } else if j > pstart {
                let prev = rb[j - 1];
                let next_is_lower = j + 1 < rb.len() && rb[j + 1].is_ascii_lowercase();
                let split = ((prev.is_ascii_lowercase() || prev.is_ascii_digit())
                    && b.is_ascii_uppercase())
                    || (prev.is_ascii_uppercase() && b.is_ascii_uppercase() && next_is_lower);
                if split {
                    parts.push(raw[pstart..j].to_ascii_lowercase());
                    pstart = j;
                }
            }
        }
        if pstart < rb.len() {
            parts.push(raw[pstart..].to_ascii_lowercase());
        }
        let kept_count = parts.iter().filter(|p| p.len() > 1).count();
        if kept_count > 1 {
            for p in parts {
                if p.len() > 1 && !is_stop(&p) {
                    out.push(p);
                }
            }
        }
    }
}

/// Reusable scratch buffers for zero-alloc BM25+ TAAT queries.
#[derive(Debug, Default)]
pub struct Bm25Scratch {
    acc: Vec<f32>,
    touched: Vec<u32>,
    tokens: Vec<String>,
}

/// Flat-posting BM25+ index over structural chunks.
#[derive(Debug, Serialize, Deserialize)]
pub struct Bm25Index {
    n_docs: usize,
    avgdl: f32,
    k1: f32,
    b: f32,
    delta: f32,
    vocab: HashMap<String, u32>,
    /// Flat posting arrays indexed by `term_offsets[tid]..term_offsets[tid+1]`.
    term_offsets: Vec<u32>,
    post_doc_ids: Vec<u32>,
    post_tfs: Vec<u16>,
    idf: Vec<f32>,
    doc_lens: Vec<u32>,
    doc_lanes: Vec<u8>,
}

impl Bm25Index {
    pub fn build(docs: &[&str], doc_lanes: &[u8]) -> Self {
        assert_eq!(docs.len(), doc_lanes.len());
        let n_docs = docs.len();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut temp_lists: Vec<Vec<(u32, u16)>> = Vec::new();
        let mut doc_lens = Vec::with_capacity(n_docs);
        let mut total_len = 0u64;
        let mut toks = Vec::with_capacity(128);
        let mut tf_map: HashMap<u32, u16> = HashMap::new();

        for (doc_id, &text) in docs.iter().enumerate() {
            code_tokenize(text, &mut toks);
            doc_lens.push(toks.len() as u32);
            total_len += toks.len() as u64;
            tf_map.clear();
            for t in &toks {
                let tid = if let Some(&id) = vocab.get(t.as_str()) {
                    id
                } else {
                    let id = vocab.len() as u32;
                    vocab.insert(t.clone(), id);
                    temp_lists.push(Vec::new());
                    id
                };
                let e = tf_map.entry(tid).or_insert(0);
                *e = e.saturating_add(1);
            }
            for (&tid, &tf) in &tf_map {
                temp_lists[tid as usize].push((doc_id as u32, tf));
            }
        }

        let n_terms = temp_lists.len();
        let mut term_offsets = Vec::with_capacity(n_terms + 1);
        let total_postings: usize = temp_lists.iter().map(Vec::len).sum();
        let mut post_doc_ids = Vec::with_capacity(total_postings);
        let mut post_tfs = Vec::with_capacity(total_postings);
        let mut idf = Vec::with_capacity(n_terms);

        let n_f = n_docs.max(1) as f32;
        for mut list in temp_lists {
            term_offsets.push(post_doc_ids.len() as u32);
            list.sort_unstable_by_key(|&(d, _)| d);
            let df = list.len() as f32;
            idf.push(((n_f - df + 0.5) / (df + 0.5) + 1.0).ln());
            for (d, tf) in list {
                post_doc_ids.push(d);
                post_tfs.push(tf);
            }
        }
        term_offsets.push(post_doc_ids.len() as u32);

        let avgdl = if n_docs == 0 {
            1.0
        } else {
            (total_len as f32 / n_docs as f32).max(1.0)
        };

        Self {
            n_docs,
            avgdl,
            k1: 1.5,
            b: 0.75,
            delta: 0.5,
            vocab,
            term_offsets,
            post_doc_ids,
            post_tfs,
            idf,
            doc_lens,
            doc_lanes: doc_lanes.to_vec(),
        }
    }

    pub fn save_json(&self, path: &Path) -> std::io::Result<()> {
        let f = File::create(path)?;
        let w = BufWriter::with_capacity(256 * 1024, f);
        serde_json::to_writer(w, self).map_err(std::io::Error::other)
    }

    pub fn load_json(path: &Path) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let r = BufReader::with_capacity(256 * 1024, f);
        serde_json::from_reader(r).map_err(std::io::Error::other)
    }

    #[inline]
    pub fn n_docs(&self) -> usize {
        self.n_docs
    }

    pub fn search(
        &self,
        query: &str,
        k: usize,
        lane_mask: LaneMask,
        scratch: &mut Bm25Scratch,
    ) -> Vec<ScoredDoc> {
        if self.n_docs == 0 || k == 0 {
            return Vec::new();
        }
        code_tokenize(query, &mut scratch.tokens);
        if scratch.tokens.is_empty() {
            return Vec::new();
        }
        if scratch.acc.len() < self.n_docs {
            scratch.acc.resize(self.n_docs, 0.0);
        }
        scratch.touched.clear();
        let filter_lanes = !lane_mask.is_all();

        for tok in &scratch.tokens {
            let Some(&tid) = self.vocab.get(tok.as_str()) else {
                continue;
            };
            let tid_u = tid as usize;
            let start = self.term_offsets[tid_u] as usize;
            let end = self.term_offsets[tid_u + 1] as usize;
            let term_idf = self.idf[tid_u];

            for idx in start..end {
                let doc_id = self.post_doc_ids[idx];
                let d_u = doc_id as usize;
                if filter_lanes && !lane_mask.allows_u8(self.doc_lanes[d_u]) {
                    continue;
                }
                let tf = self.post_tfs[idx] as f32;
                let dl = self.doc_lens[d_u] as f32;
                let norm = 1.0 - self.b + self.b * (dl / self.avgdl);
                let sc = term_idf * (((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)) + self.delta);
                let slot = &mut scratch.acc[d_u];
                if *slot == 0.0 {
                    scratch.touched.push(doc_id);
                }
                *slot += sc;
            }
        }

        let mut out: Vec<ScoredDoc> = Vec::with_capacity(scratch.touched.len().min(k * 2));
        for &doc_id in &scratch.touched {
            let d_u = doc_id as usize;
            let sc = scratch.acc[d_u];
            scratch.acc[d_u] = 0.0;
            if sc > 0.0 {
                out.push(ScoredDoc { doc_id, score: sc });
            }
        }
        if out.len() > k {
            out.select_nth_unstable_by(k, |a, b| b.score.total_cmp(&a.score));
            out.truncate(k);
        }
        out.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        out
    }

    /// Score a small set of candidate `doc_id`s against `query` using binary search on sorted
    /// posting lists. Returns `(doc_id, bm25_score, distinct_matched_terms)` for matching docs.
    pub fn score_subset(
        &self,
        query: &str,
        candidate_docs: &[u32],
        lane_mask: LaneMask,
    ) -> Vec<(u32, f32, usize)> {
        if self.n_docs == 0 || candidate_docs.is_empty() {
            return Vec::new();
        }
        let mut raw_tokens = Vec::new();
        code_tokenize(query, &mut raw_tokens);
        if raw_tokens.is_empty() {
            return Vec::new();
        }
        // Deduplicate query term IDs so distinct_matched_terms counts unique vocabulary hits.
        let mut term_ids: Vec<usize> = Vec::with_capacity(raw_tokens.len());
        for tok in &raw_tokens {
            if let Some(&tid) = self.vocab.get(tok.as_str()) {
                let tid_u = tid as usize;
                if !term_ids.contains(&tid_u) {
                    term_ids.push(tid_u);
                }
            }
        }
        if term_ids.is_empty() {
            return Vec::new();
        }

        let filter_lanes = !lane_mask.is_all();
        let mut out = Vec::with_capacity(candidate_docs.len());
        for &doc_id in candidate_docs {
            let d_u = doc_id as usize;
            if d_u >= self.n_docs {
                continue;
            }
            if filter_lanes && !lane_mask.allows_u8(self.doc_lanes[d_u]) {
                continue;
            }
            let dl = self.doc_lens[d_u] as f32;
            let norm = 1.0 - self.b + self.b * (dl / self.avgdl);
            let mut score = 0.0f32;
            let mut matched = 0usize;
            for &tid_u in &term_ids {
                let start = self.term_offsets[tid_u] as usize;
                let end = self.term_offsets[tid_u + 1] as usize;
                let slice = &self.post_doc_ids[start..end];
                if let Ok(rel_idx) = slice.binary_search(&doc_id) {
                    let tf = self.post_tfs[start + rel_idx] as f32;
                    let term_idf = self.idf[tid_u];
                    score +=
                        term_idf * (((tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)) + self.delta);
                    matched += 1;
                }
            }
            if matched > 0 {
                out.push((doc_id, score, matched));
            }
        }
        out
    }
}
