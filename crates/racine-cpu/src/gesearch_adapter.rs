//! Optional `gesearch-index` trait adapter (enabled with `--features gesearch`).
//! Implements `SparseEncoder`, `DenseEncoder`, and `LateEncoder` directly on `RacineModel`.

use crate::{EncodeMode, RacineModel};
use gesearch_index::traits::{DenseEncoder, LateEncoder, MultiVec, SparseEncoder, SparseVec};

const DEFAULT_DOC_MAX_LEN: usize = 512;
const DEFAULT_QUERY_MAX_LEN: usize = 128;

impl SparseEncoder for RacineModel {
    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }

    fn encode_docs(
        &self,
        texts: &[&str],
    ) -> Result<Vec<SparseVec>, Box<dyn std::error::Error + Send + Sync>> {
        let out = self.encode_sparse_batch(texts, EncodeMode::Document, DEFAULT_DOC_MAX_LEN)?;
        Ok(out
            .into_iter()
            .map(|s| SparseVec {
                indices: s.indices,
                weights: s.weights,
            })
            .collect())
    }

    fn encode_query(
        &self,
        query: &str,
    ) -> Result<SparseVec, Box<dyn std::error::Error + Send + Sync>> {
        let s = self.encode_sparse_one(query, EncodeMode::Query, DEFAULT_QUERY_MAX_LEN)?;
        Ok(SparseVec {
            indices: s.indices,
            weights: s.weights,
        })
    }
}

impl DenseEncoder for RacineModel {
    fn dim(&self) -> usize {
        self.hidden_size()
    }

    fn encode_docs(
        &self,
        texts: &[&str],
    ) -> Result<Vec<Vec<f32>>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.encode_dense_batch(texts, EncodeMode::Document, DEFAULT_DOC_MAX_LEN)?)
    }

    fn encode_query(
        &self,
        query: &str,
    ) -> Result<Vec<f32>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.encode_dense_one(query, EncodeMode::Query, DEFAULT_QUERY_MAX_LEN)?)
    }
}

impl LateEncoder for RacineModel {
    fn dim(&self) -> usize {
        self.late_dim()
    }

    fn encode_docs(
        &self,
        texts: &[&str],
    ) -> Result<Vec<MultiVec>, Box<dyn std::error::Error + Send + Sync>> {
        let out = self.encode_late_batch(texts, EncodeMode::Document, DEFAULT_DOC_MAX_LEN)?;
        Ok(out
            .into_iter()
            .map(|m| MultiVec {
                dim: m.dim,
                data: m.data,
            })
            .collect())
    }

    fn encode_query(
        &self,
        query: &str,
    ) -> Result<MultiVec, Box<dyn std::error::Error + Send + Sync>> {
        let m = self.encode_late_one(query, EncodeMode::Query, DEFAULT_QUERY_MAX_LEN)?;
        Ok(MultiVec {
            dim: m.dim,
            data: m.data,
        })
    }
}
