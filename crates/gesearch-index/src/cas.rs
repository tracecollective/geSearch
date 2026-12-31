//! Content-addressed chunk hashing (BLAKE3) for `<50 ms` incremental re-indexing.
//!
//! When a file is edited, `tree-sitter` re-chunks only that file, computes each
//! chunk's `ChunkHash`, and reuses cached sparse/dense/late vectors for every
//! unchanged AST chunk.

use std::collections::HashMap;

/// 32-byte BLAKE3 digest uniquely identifying `(header + text)` of a chunk.
pub type ChunkHash = [u8; 32];

/// Compute the deterministic content hash of a chunk's embedded representation.
#[inline]
pub fn chunk_content_hash(relpath: &str, symbol: &str, heading: &str, text: &str) -> ChunkHash {
    let mut hasher = blake3::Hasher::new();
    hasher.update(relpath.as_bytes());
    hasher.update(b"\0");
    hasher.update(symbol.as_bytes());
    hasher.update(b"\0");
    hasher.update(heading.as_bytes());
    hasher.update(b"\0");
    hasher.update(text.as_bytes());
    *hasher.finalize().as_bytes()
}

/// Result of diffing a new chunk list against an existing CAS table.
#[derive(Debug, Default)]
pub struct CasDiff {
    /// Indices into the new chunk slice whose vectors already exist at `old_doc_id`.
    pub reused: Vec<(usize, u32)>,
    /// Indices into the new chunk slice that must be newly encoded.
    pub dirty: Vec<usize>,
}

/// Partition `new_hashes` into `reused` (cache hit in `existing`) and `dirty` (cache miss).
pub fn diff_chunks(new_hashes: &[ChunkHash], existing: &HashMap<ChunkHash, u32>) -> CasDiff {
    let mut diff = CasDiff::default();
    for (idx, h) in new_hashes.iter().enumerate() {
        if let Some(&old_id) = existing.get(h) {
            diff.reused.push((idx, old_id));
        } else {
            diff.dirty.push(idx);
        }
    }
    diff
}
