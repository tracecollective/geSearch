//! Core domain types and pluggable encoder traits for `gesearch-index`.
//!
//! Defines the stable boundary between the index engine (`gesearch-index`)
//! and neural encoder backends such as `racine-cpu`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Retrieval lane for a chunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum Lane {
    Code = 0,
    Test = 1,
    Docs = 2,
    Lab = 3,
    Trace = 4,
}

impl Lane {
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Code,
            1 => Self::Test,
            2 => Self::Docs,
            3 => Self::Lab,
            _ => Self::Trace,
        }
    }

    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Code => "code",
            Self::Test => "test",
            Self::Docs => "docs",
            Self::Lab => "lab",
            Self::Trace => "trace",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "code" => Some(Self::Code),
            "test" | "tests" => Some(Self::Test),
            "docs" | "doc" => Some(Self::Docs),
            "lab" | "bench" | "eval" => Some(Self::Lab),
            "trace" | "traces" | "memory" | "memories" | "episode" | "episodes" => {
                Some(Self::Trace)
            }
            _ => None,
        }
    }

    #[inline]
    pub fn bit(self) -> u8 {
        1u8 << (self as u8)
    }
}

/// Bitmask over `Lane` values for zero-overhead query-time lane filtering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaneMask(pub u8);

impl LaneMask {
    pub const ALL: Self = Self(0b1_1111);

    #[inline]
    pub fn from_lanes(lanes: &[Lane]) -> Self {
        let mut m = 0u8;
        for &l in lanes {
            m |= l.bit();
        }
        Self(m)
    }

    pub fn parse(spec: &str) -> Self {
        let s = spec.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("all") {
            return Self::ALL;
        }
        let mut m = 0u8;
        for part in s.split(',') {
            if let Some(l) = Lane::parse(part) {
                m |= l.bit();
            }
        }
        if m == 0 { Self::ALL } else { Self(m) }
    }

    #[inline]
    pub fn allows_u8(self, lane: u8) -> bool {
        (self.0 & (1u8 << lane)) != 0
    }

    #[inline]
    pub fn is_all(self) -> bool {
        (self.0 & 0b1_1111) == 0b1_1111
    }
}

/// One sparse lexical-expansion vector (e.g. from `Racine-Sparse-XS`).
/// `indices` must be strictly ascending (`< vocab_size`) with positive `weights`.
#[derive(Debug, Clone, Default)]
pub struct SparseVec {
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
}

/// One multi-vector late-interaction representation (`n_tokens x dim` row-major f32).
#[derive(Debug, Clone, Default)]
pub struct MultiVec {
    pub dim: usize,
    pub data: Vec<f32>,
}

impl MultiVec {
    #[inline]
    pub fn n_tokens(&self) -> usize {
        self.data.len().checked_div(self.dim).unwrap_or(0)
    }
}

/// Metadata for one indexed structural chunk.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkMeta {
    pub doc_id: u32,
    pub relpath: String,
    pub lane: Lane,
    pub language: String,
    pub line_start: u32,
    pub line_end: u32,
    pub symbol: String,
    pub parent_symbol: String,
    pub heading: String,
    pub content_hash: [u8; 32],
}

/// Raw scored document returned by any single retrieval leg.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredDoc {
    pub doc_id: u32,
    pub score: f32,
}

/// Fused hit with transparent per-leg rank provenance (`why`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusedHit {
    pub doc_id: u32,
    pub score: f32,
    pub why: BTreeMap<String, usize>,
}

/// Pluggable learned sparse encoder (e.g. `racine-cpu` `Racine-Sparse-XS`).
pub trait SparseEncoder: Send + Sync {
    fn vocab_size(&self) -> usize;
    fn encode_docs(
        &self,
        texts: &[&str],
    ) -> Result<Vec<SparseVec>, Box<dyn std::error::Error + Send + Sync>>;
    fn encode_query(
        &self,
        query: &str,
    ) -> Result<SparseVec, Box<dyn std::error::Error + Send + Sync>>;
}

/// Pluggable dense encoder (e.g. `racine-cpu` `Racine-Dense-XS`).
pub trait DenseEncoder: Send + Sync {
    fn dim(&self) -> usize;
    fn encode_docs(
        &self,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error + Send + Sync>>;
    fn encode_query(
        &self,
        query: &str,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>>;
}

/// Pluggable late-interaction multi-vector encoder (e.g. `Racine-Late-XS` 64-d or `Racine-Late` 128-d).
pub trait LateEncoder: Send + Sync {
    fn dim(&self) -> usize;
    fn encode_docs(
        &self,
        texts: &[&str],
    ) -> Result<Vec<MultiVec>, Box<dyn std::error::Error + Send + Sync>>;
    fn encode_query(
        &self,
        query: &str,
    ) -> Result<MultiVec, Box<dyn std::error::Error + Send + Sync>>;
}
