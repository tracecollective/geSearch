//! `racine-cpu`: Pure-Rust AVX-512 VNNI INT8-G64 CPU inference for
//! Linkup `racine-sparse-xs`, `racine-dense-xs`, and `racine-late-xs`.

pub mod export;
pub mod fast_tok;
pub mod format;
#[cfg(feature = "gesearch")]
pub mod gesearch_adapter;
pub mod lextok;
pub mod model;
pub mod quant;

pub use fast_tok::RacineTokenizer;
pub use model::{EncodeMode, MultiVec, RacineKind, RacineModel, SparseVec, Workspace, trim_heap};
pub use quant::{Int8Backend, WeightMode, default_weight_mode, int8_backend};
