//! Unpadded varlen ModernBERT-XS 7-layer backbone + Sparse (fused tiled MLM+top-k+amax),
//! Dense (CLS + L2), and Late (64-d projection + L2 + skiplist mask) heads.
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop)]

use crate::fast_tok::RacineTokenizer;
use crate::format::{RacineFile, RacineHeader, bf16_to_f32};
use crate::quant::{
    LinearWeight, QuantScratch, WeightMode, default_weight_mode, gemm_serial, mlm_fused_topk_amax,
};
use anyhow::{Result, bail, ensure};
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RacineKind {
    Sparse,
    Dense,
    Late,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncodeMode {
    Query,
    Document,
}

/// Sparse lexical-expansion vector (strictly ascending `indices`, positive `weights`).
/// Mirrors `gesearch_index::traits::SparseVec`.
#[derive(Debug, Clone, Default)]
pub struct SparseVec {
    pub indices: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Multi-vector late-interaction representation (`n_tokens x dim`, row-major f32).
/// Mirrors `gesearch_index::traits::MultiVec`.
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

struct LayerWeights {
    attn_norm: Option<Vec<f32>>, // None for layer 0 (ModernBERT Identity)
    wqkv: LinearWeight,
    wo: LinearWeight,
    mlp_norm: Vec<f32>,
    mlp_wi: LinearWeight,
    mlp_wo: LinearWeight,
    is_sliding: bool,
}

struct SparseHeadWeights {
    dense: LinearWeight,
    norm: Vec<f32>,
    decoder: LinearWeight,
    decoder_bias_padded: Vec<f32>,
    vocab_fold: Option<Vec<i32>>,
    logit_shift: f32,
    logit_sigma: f32,
    position_top_k: usize,
}

struct LateHeadWeights {
    proj: LinearWeight,
    bias: Vec<f32>,
    dim: usize,
}

enum HeadWeights {
    Sparse(SparseHeadWeights),
    Dense,
    Late(LateHeadWeights),
}

enum EmbeddingTable {
    Bf16(Vec<u16>),
    F32(Vec<f32>),
}

impl EmbeddingTable {
    #[inline(always)]
    fn lookup_row(&self, id: usize, hidden: usize, dst: &mut [f32]) {
        let base = id * hidden;
        match self {
            Self::Bf16(v) => {
                let row = &v[base..base + hidden];
                for j in 0..hidden {
                    dst[j] = bf16_to_f32(row[j]);
                }
            }
            Self::F32(v) => {
                dst[..hidden].copy_from_slice(&v[base..base + hidden]);
            }
        }
    }
}

struct RopeTable {
    cos: Vec<f32>, // [max_len * half_dim]
    sin: Vec<f32>,
    half_dim: usize,
    max_len: usize,
}

impl RopeTable {
    fn build(head_dim: usize, theta: f64, max_len: usize) -> Self {
        let half_dim = head_dim / 2;
        let mut inv_freq = vec![0.0f64; half_dim];
        for i in 0..half_dim {
            inv_freq[i] = 1.0 / theta.powf((2 * i) as f64 / head_dim as f64);
        }
        let mut cos = vec![0.0f32; max_len * half_dim];
        let mut sin = vec![0.0f32; max_len * half_dim];
        for pos in 0..max_len {
            let p = pos as f64;
            let row = pos * half_dim;
            for i in 0..half_dim {
                let angle = p * inv_freq[i];
                cos[row + i] = angle.cos() as f32;
                sin[row + i] = angle.sin() as f32;
            }
        }
        Self {
            cos,
            sin,
            half_dim,
            max_len,
        }
    }
}

/// Reusable per-worker scratch buffers (zero heap allocs in steady state).
pub struct Workspace {
    hidden: Vec<f32>,
    norm_buf: Vec<f32>,
    qkv: Vec<f32>,
    q_heads: Vec<f32>, // [H, T, Dh]
    k_heads: Vec<f32>, // [H, T, Dh]
    v_heads: Vec<f32>, // [H, T, Dh]
    attn_ctx: Vec<f32>,
    attn_out: Vec<f32>,
    mlp_wi: Vec<f32>,
    mlp_act: Vec<f32>,
    scores: Vec<f32>,
    head_in: Vec<f32>,
    head_mid: Vec<f32>,
    quant: QuantScratch,
    amax_buf: Vec<f32>,
    touched: Vec<u32>,
}

impl Workspace {
    pub fn new(vocab_size: usize) -> Self {
        Self {
            hidden: Vec::new(),
            norm_buf: Vec::new(),
            qkv: Vec::new(),
            q_heads: Vec::new(),
            k_heads: Vec::new(),
            v_heads: Vec::new(),
            attn_ctx: Vec::new(),
            attn_out: Vec::new(),
            mlp_wi: Vec::new(),
            mlp_act: Vec::new(),
            scores: Vec::new(),
            head_in: Vec::new(),
            head_mid: Vec::new(),
            quant: QuantScratch::default(),
            amax_buf: vec![0.0f32; vocab_size],
            touched: Vec::with_capacity(256),
        }
    }
}

pub struct RacineModel {
    pub header: RacineHeader,
    pub kind: RacineKind,
    pub weight_mode: WeightMode,
    pub tokenizer: Arc<RacineTokenizer>,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    head_dim: usize,
    sliding_half_window: usize,
    norm_eps: f32,
    tok_embeddings: EmbeddingTable,
    emb_norm: Vec<f32>,
    layers: Vec<LayerWeights>,
    final_norm: Vec<f32>,
    head: HeadWeights,
    rope_global: RopeTable,
    rope_local: RopeTable,
}

impl RacineModel {
    pub fn load(model_path: &Path, tokenizer: Arc<RacineTokenizer>) -> Result<Self> {
        Self::load_with_mode(model_path, tokenizer, default_weight_mode())
    }

    pub fn load_with_mode(
        model_path: &Path,
        tokenizer: Arc<RacineTokenizer>,
        mode: WeightMode,
    ) -> Result<Self> {
        let rf = RacineFile::open(model_path)?;
        let h = rf.header.clone();
        let kind = match h.kind.as_str() {
            "sparse" => RacineKind::Sparse,
            "dense" => RacineKind::Dense,
            "late" => RacineKind::Late,
            other => bail!("unknown racine model kind {other:?}"),
        };

        let hidden = h.hidden_size;
        let inter = h.intermediate_size;
        let num_heads = h.num_attention_heads;
        ensure!(hidden % num_heads == 0, "hidden_size % num_heads != 0");
        let head_dim = hidden / num_heads;

        // Token embeddings
        let (emb_meta, emb_bytes) = rf.bytes("embeddings.tok_embeddings.weight")?;
        let tok_embeddings = match emb_meta.dtype.as_str() {
            "bf16" => {
                let n = emb_bytes.len() / 2;
                let mut v = vec![0u16; n];
                for i in 0..n {
                    v[i] = u16::from_le_bytes([emb_bytes[i * 2], emb_bytes[i * 2 + 1]]);
                }
                EmbeddingTable::Bf16(v)
            }
            "f32" => EmbeddingTable::F32(rf.tensor_f32("embeddings.tok_embeddings.weight")?),
            other => bail!("unsupported embedding dtype {other}"),
        };
        let emb_norm = rf.tensor_f32("embeddings.norm.weight")?;
        let final_norm = rf.tensor_f32("final_norm.weight")?;

        let load_linear = |name: &str, out_dim: usize, in_dim: usize| -> Result<LinearWeight> {
            let (m, raw) = rf.bytes(name)?;
            ensure!(
                m.shape == [out_dim, in_dim],
                "tensor {name} shape {:?} != [{out_dim}, {in_dim}]",
                m.shape
            );
            Ok(LinearWeight::from_raw(raw, &m.dtype, out_dim, in_dim, mode))
        };

        let mut layers = Vec::with_capacity(h.num_hidden_layers);
        for i in 0..h.num_hidden_layers {
            let attn_norm = if i == 0 {
                None
            } else {
                Some(rf.tensor_f32(&format!("layers.{i}.attn_norm.weight"))?)
            };
            let wqkv = load_linear(&format!("layers.{i}.attn.Wqkv.weight"), hidden * 3, hidden)?;
            let wo = load_linear(&format!("layers.{i}.attn.Wo.weight"), hidden, hidden)?;
            let mlp_norm = rf.tensor_f32(&format!("layers.{i}.mlp_norm.weight"))?;
            let mlp_wi = load_linear(&format!("layers.{i}.mlp.Wi.weight"), inter * 2, hidden)?;
            let mlp_wo = load_linear(&format!("layers.{i}.mlp.Wo.weight"), hidden, inter)?;
            let is_sliding = h
                .layer_types
                .get(i)
                .map(|s| s == "sliding_attention")
                .unwrap_or(false);
            layers.push(LayerWeights {
                attn_norm,
                wqkv,
                wo,
                mlp_norm,
                mlp_wi,
                mlp_wo,
                is_sliding,
            });
        }

        let head = match kind {
            RacineKind::Sparse => {
                let dense = load_linear("head.dense.weight", hidden, hidden)?;
                let norm = rf.tensor_f32("head.norm.weight")?;
                // Tied decoder weight = embeddings.tok_embeddings.weight
                let decoder =
                    load_linear("embeddings.tok_embeddings.weight", h.vocab_size, hidden)?;
                let mut dec_bias = rf.tensor_f32("decoder.bias")?;
                let pad_len = h.vocab_size.div_ceil(32) * 32;
                dec_bias.resize(pad_len, f32::NEG_INFINITY);
                let vocab_fold = if h.has_vocab_fold {
                    Some(rf.tensor_i32("vocab_fold_index")?)
                } else {
                    None
                };
                HeadWeights::Sparse(SparseHeadWeights {
                    dense,
                    norm,
                    decoder,
                    decoder_bias_padded: dec_bias,
                    vocab_fold,
                    logit_shift: h.logit_shift,
                    logit_sigma: h.logit_sigma,
                    position_top_k: h.position_top_k,
                })
            }
            RacineKind::Dense => HeadWeights::Dense,
            RacineKind::Late => {
                let dim = h.late_dim;
                let proj = load_linear("late_proj.weight", dim, hidden)?;
                let bias = rf
                    .tensor_f32("late_proj.bias")
                    .unwrap_or_else(|_| vec![0.0f32; dim]);
                HeadWeights::Late(LateHeadWeights { proj, bias, dim })
            }
        };

        let rope_cap = h.max_position_embeddings.min(8192);
        let rope_global = RopeTable::build(head_dim, h.global_rope_theta, rope_cap);
        let rope_local = RopeTable::build(head_dim, h.local_rope_theta, rope_cap);

        Ok(Self {
            vocab_size: h.vocab_size,
            hidden_size: hidden,
            intermediate_size: inter,
            num_heads,
            head_dim,
            sliding_half_window: h.local_attention / 2,
            norm_eps: h.norm_eps,
            header: h,
            kind,
            weight_mode: mode,
            tokenizer,
            tok_embeddings,
            emb_norm,
            layers,
            final_norm,
            head,
            rope_global,
            rope_local,
        })
    }

    pub fn tokenize(&self, text: &str, mode: EncodeMode, max_length: usize) -> Vec<u32> {
        let prefix = match mode {
            EncodeMode::Query => self.header.query_prefix.as_str(),
            EncodeMode::Document => self.header.document_prefix.as_str(),
        };
        let ml = max_length.min(self.header.max_position_embeddings);
        self.tokenizer.encode(
            text,
            prefix,
            self.header.normalize_level,
            self.header.add_prefix_space,
            ml,
        )
    }

    /// Run the 7-layer ModernBERT-XS backbone on unpadded `ids` into `ws.hidden` (`[T, hidden_size]`).
    fn forward_backbone(&self, ids: &[u32], ws: &mut Workspace) {
        let t = ids.len();
        let d = self.hidden_size;
        let inter = self.intermediate_size;
        let h = self.num_heads;
        let dh = self.head_dim;

        ws.hidden.resize(t * d, 0.0);
        ws.norm_buf.resize(t * d, 0.0);
        ws.qkv.resize(t * d * 3, 0.0);
        ws.q_heads.resize(h * t * dh, 0.0);
        ws.k_heads.resize(h * t * dh, 0.0);
        ws.v_heads.resize(h * t * dh, 0.0);
        ws.attn_ctx.resize(t * d, 0.0);
        ws.attn_out.resize(t * d, 0.0);
        ws.mlp_wi.resize(t * inter * 2, 0.0);
        ws.mlp_act.resize(t * inter, 0.0);
        ws.scores.resize(t, 0.0);

        // 1. Embedding lookup + embeddings.norm (LayerNorm no-bias)
        for pos in 0..t {
            let tid = (ids[pos] as usize).min(self.vocab_size - 1);
            let row = &mut ws.hidden[pos * d..(pos + 1) * d];
            self.tok_embeddings.lookup_row(tid, d, row);
            layer_norm_no_bias_inplace(row, &self.emb_norm, self.norm_eps);
        }

        let attn_scale = 1.0f32 / (dh as f32).sqrt();

        // 2. 7 ModernBERT layers
        for layer in &self.layers {
            // 2a. Pre-attention norm (Identity for layer 0)
            let attn_in: &[f32] = if let Some(ref w) = layer.attn_norm {
                for pos in 0..t {
                    layer_norm_no_bias(
                        &ws.hidden[pos * d..(pos + 1) * d],
                        w,
                        self.norm_eps,
                        &mut ws.norm_buf[pos * d..(pos + 1) * d],
                    );
                }
                &ws.norm_buf[..t * d]
            } else {
                &ws.hidden[..t * d]
            };

            // 2b. Wqkv: [T, D] -> [T, 3*D]
            gemm_serial(
                t,
                attn_in,
                d,
                &layer.wqkv,
                &mut ws.qkv,
                d * 3,
                &mut ws.quant,
            );

            // 2c. De-interleave Q, K, V into [H, T, Dh] and apply RoPE to Q and K
            let rope = if layer.is_sliding {
                &self.rope_local
            } else {
                &self.rope_global
            };
            let half = rope.half_dim;
            for pos in 0..t {
                let qkv_row = &ws.qkv[pos * 3 * d..(pos + 1) * 3 * d];
                let rope_pos = pos.min(rope.max_len - 1);
                let cos = &rope.cos[rope_pos * half..(rope_pos + 1) * half];
                let sin = &rope.sin[rope_pos * half..(rope_pos + 1) * half];

                for head in 0..h {
                    let q_src = &qkv_row[head * dh..(head + 1) * dh];
                    let k_src = &qkv_row[d + head * dh..d + (head + 1) * dh];
                    let v_src = &qkv_row[2 * d + head * dh..2 * d + (head + 1) * dh];

                    let dst_off = (head * t + pos) * dh;
                    let q_dst = &mut ws.q_heads[dst_off..dst_off + dh];
                    let k_dst = &mut ws.k_heads[dst_off..dst_off + dh];
                    let v_dst = &mut ws.v_heads[dst_off..dst_off + dh];

                    for i in 0..half {
                        let c = cos[i];
                        let s = sin[i];
                        let q0 = q_src[i];
                        let q1 = q_src[i + half];
                        q_dst[i] = q0 * c - q1 * s;
                        q_dst[i + half] = q1 * c + q0 * s;

                        let k0 = k_src[i];
                        let k1 = k_src[i + half];
                        k_dst[i] = k0 * c - k1 * s;
                        k_dst[i + half] = k1 * c + k0 * s;
                    }
                    v_dst.copy_from_slice(v_src);
                }
            }

            // 2d. Multi-head attention (global or sliding-128)
            let half_win = if layer.is_sliding {
                Some(self.sliding_half_window)
            } else {
                None
            };
            attention_heads(
                t,
                h,
                dh,
                attn_scale,
                half_win,
                &ws.q_heads,
                &ws.k_heads,
                &ws.v_heads,
                &mut ws.scores,
                &mut ws.attn_ctx,
            );

            // 2e. Wo + residual
            gemm_serial(
                t,
                &ws.attn_ctx,
                d,
                &layer.wo,
                &mut ws.attn_out,
                d,
                &mut ws.quant,
            );
            add_inplace(&mut ws.hidden[..t * d], &ws.attn_out[..t * d]);

            // 2f. MLP norm -> Wi -> GeGLU -> Wo + residual
            for pos in 0..t {
                layer_norm_no_bias(
                    &ws.hidden[pos * d..(pos + 1) * d],
                    &layer.mlp_norm,
                    self.norm_eps,
                    &mut ws.norm_buf[pos * d..(pos + 1) * d],
                );
            }
            gemm_serial(
                t,
                &ws.norm_buf,
                d,
                &layer.mlp_wi,
                &mut ws.mlp_wi,
                inter * 2,
                &mut ws.quant,
            );
            for pos in 0..t {
                let wi = &ws.mlp_wi[pos * inter * 2..(pos + 1) * inter * 2];
                let out = &mut ws.mlp_act[pos * inter..(pos + 1) * inter];
                for j in 0..inter {
                    out[j] = gelu_exact(wi[j]) * wi[inter + j];
                }
            }
            gemm_serial(
                t,
                &ws.mlp_act,
                inter,
                &layer.mlp_wo,
                &mut ws.attn_out,
                d,
                &mut ws.quant,
            );
            add_inplace(&mut ws.hidden[..t * d], &ws.attn_out[..t * d]);
        }

        // 3. Final LayerNorm
        for pos in 0..t {
            let row = &mut ws.hidden[pos * d..(pos + 1) * d];
            layer_norm_no_bias_inplace(row, &self.final_norm, self.norm_eps);
        }
    }

    pub fn encode_sparse_ids(&self, ids: &[u32], ws: &mut Workspace) -> Result<SparseVec> {
        let HeadWeights::Sparse(ref sh) = self.head else {
            bail!("encode_sparse called on non-sparse model ({:?})", self.kind);
        };
        if ids.is_empty() {
            return Ok(SparseVec::default());
        }
        self.forward_backbone(ids, ws);

        let t = ids.len();
        let d = self.hidden_size;

        // Collect pooled tokens (exclude [Q] / [D] prefix token at pos 1)
        let q_id = self.tokenizer.q_id;
        let d_id = self.tokenizer.d_id;
        ws.head_in.clear();
        let mut t_pool = 0usize;
        for pos in 0..t {
            if pos == 1 && (ids[pos] == q_id || ids[pos] == d_id) {
                continue;
            }
            ws.head_in
                .extend_from_slice(&ws.hidden[pos * d..(pos + 1) * d]);
            t_pool += 1;
        }
        if t_pool == 0 {
            return Ok(SparseVec::default());
        }

        // head.dense -> silu -> head.norm
        ws.head_mid.resize(t_pool * d, 0.0);
        gemm_serial(
            t_pool,
            &ws.head_in,
            d,
            &sh.dense,
            &mut ws.head_mid,
            d,
            &mut ws.quant,
        );
        for pos in 0..t_pool {
            let row = &mut ws.head_mid[pos * d..(pos + 1) * d];
            for v in row.iter_mut() {
                *v = silu(*v);
            }
            layer_norm_no_bias_inplace(row, &sh.norm, self.norm_eps);
        }

        // Fused tiled MLM + top-k + log1p(relu(x - shift)/sigma) + vocab_fold + amax
        let pairs = mlm_fused_topk_amax(
            t_pool,
            &ws.head_mid,
            d,
            &sh.decoder,
            &sh.decoder_bias_padded,
            sh.position_top_k,
            sh.logit_shift,
            sh.logit_sigma,
            sh.vocab_fold.as_deref(),
            &mut ws.quant,
            &mut ws.amax_buf,
            &mut ws.touched,
        );

        let mut indices = Vec::with_capacity(pairs.len());
        let mut weights = Vec::with_capacity(pairs.len());
        for (idx, w) in pairs {
            indices.push(idx);
            weights.push(w);
        }
        Ok(SparseVec { indices, weights })
    }

    pub fn encode_dense_ids(&self, ids: &[u32], ws: &mut Workspace) -> Result<Vec<f32>> {
        ensure!(
            self.kind == RacineKind::Dense,
            "encode_dense called on non-dense model ({:?})",
            self.kind
        );
        let d = self.hidden_size;
        if ids.is_empty() {
            return Ok(vec![0.0f32; d]);
        }
        self.forward_backbone(ids, ws);
        // CLS pooling (pos 0) + L2 normalize
        let mut out = ws.hidden[0..d].to_vec();
        l2_normalize_inplace(&mut out);
        Ok(out)
    }

    pub fn encode_late_ids(
        &self,
        ids: &[u32],
        mode: EncodeMode,
        ws: &mut Workspace,
    ) -> Result<MultiVec> {
        let HeadWeights::Late(ref lh) = self.head else {
            bail!("encode_late called on non-late model ({:?})", self.kind);
        };
        if ids.is_empty() {
            return Ok(MultiVec {
                dim: lh.dim,
                data: Vec::new(),
            });
        }
        self.forward_backbone(ids, ws);

        let t = ids.len();
        let d = self.hidden_size;
        let cls_id = self.tokenizer.cls_id;
        let sep_id = self.tokenizer.sep_id;
        let skip_us = mode == EncodeMode::Document;
        let us_id = self.tokenizer.underscore_space_id;

        ws.head_in.clear();
        let mut kept = 0usize;
        for pos in 0..t {
            let tid = ids[pos];
            if tid == cls_id || tid == sep_id || (skip_us && tid == us_id) {
                continue;
            }
            ws.head_in
                .extend_from_slice(&ws.hidden[pos * d..(pos + 1) * d]);
            kept += 1;
        }
        if kept == 0 {
            return Ok(MultiVec {
                dim: lh.dim,
                data: Vec::new(),
            });
        }

        let mut data = vec![0.0f32; kept * lh.dim];
        gemm_serial(
            kept,
            &ws.head_in,
            d,
            &lh.proj,
            &mut data,
            lh.dim,
            &mut ws.quant,
        );
        for pos in 0..kept {
            let row = &mut data[pos * lh.dim..(pos + 1) * lh.dim];
            for j in 0..lh.dim {
                row[j] += lh.bias[j];
            }
            l2_normalize_inplace(row);
        }
        Ok(MultiVec { dim: lh.dim, data })
    }

    pub fn encode_sparse_one(
        &self,
        text: &str,
        mode: EncodeMode,
        max_length: usize,
    ) -> Result<SparseVec> {
        let ids = self.tokenize(text, mode, max_length);
        let mut ws = Workspace::new(self.vocab_size);
        self.encode_sparse_ids(&ids, &mut ws)
    }

    pub fn encode_dense_one(
        &self,
        text: &str,
        mode: EncodeMode,
        max_length: usize,
    ) -> Result<Vec<f32>> {
        let ids = self.tokenize(text, mode, max_length);
        let mut ws = Workspace::new(0);
        self.encode_dense_ids(&ids, &mut ws)
    }

    pub fn encode_late_one(
        &self,
        text: &str,
        mode: EncodeMode,
        max_length: usize,
    ) -> Result<MultiVec> {
        let ids = self.tokenize(text, mode, max_length);
        let mut ws = Workspace::new(0);
        self.encode_late_ids(&ids, mode, &mut ws)
    }

    /// Parallel batch encode for Sparse-XS (unpadded varlen, longest-first scheduling,
    /// per-thread reusable Workspace with zero steady-state allocations).
    pub fn encode_sparse_batch(
        &self,
        texts: &[&str],
        mode: EncodeMode,
        max_length: usize,
    ) -> Result<Vec<SparseVec>> {
        ensure!(
            self.kind == RacineKind::Sparse,
            "encode_sparse_batch called on {:?}",
            self.kind
        );
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        // Tokenize in parallel
        let all_ids: Vec<Vec<u32>> = texts
            .par_iter()
            .map(|t| self.tokenize(t, mode, max_length))
            .collect();

        // Sort indices longest-first so Rayon work-stealing never tail-stalls on a long doc
        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_unstable_by(|&a, &b| all_ids[b].len().cmp(&all_ids[a].len()));

        let vocab = self.vocab_size;
        let encoded: Result<Vec<(usize, SparseVec)>> = order
            .into_par_iter()
            .map_init(
                || Workspace::new(vocab),
                |ws, idx| {
                    let sv = self.encode_sparse_ids(&all_ids[idx], ws)?;
                    Ok((idx, sv))
                },
            )
            .collect();
        let encoded = encoded?;
        let mut out = vec![SparseVec::default(); texts.len()];
        for (idx, sv) in encoded {
            out[idx] = sv;
        }
        Ok(out)
    }

    /// Parallel batch encode for Dense-XS (unpadded varlen, longest-first scheduling).
    pub fn encode_dense_batch(
        &self,
        texts: &[&str],
        mode: EncodeMode,
        max_length: usize,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(
            self.kind == RacineKind::Dense,
            "encode_dense_batch called on {:?}",
            self.kind
        );
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let all_ids: Vec<Vec<u32>> = texts
            .par_iter()
            .map(|t| self.tokenize(t, mode, max_length))
            .collect();

        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_unstable_by(|&a, &b| all_ids[b].len().cmp(&all_ids[a].len()));

        let encoded: Result<Vec<(usize, Vec<f32>)>> = order
            .into_par_iter()
            .map_init(
                || Workspace::new(0),
                |ws, idx| {
                    let v = self.encode_dense_ids(&all_ids[idx], ws)?;
                    Ok((idx, v))
                },
            )
            .collect();
        let encoded = encoded?;
        let mut out = vec![Vec::new(); texts.len()];
        for (idx, v) in encoded {
            out[idx] = v;
        }
        Ok(out)
    }

    /// Parallel batch encode for Late-XS (unpadded varlen, longest-first scheduling).
    pub fn encode_late_batch(
        &self,
        texts: &[&str],
        mode: EncodeMode,
        max_length: usize,
    ) -> Result<Vec<MultiVec>> {
        ensure!(
            self.kind == RacineKind::Late,
            "encode_late_batch called on {:?}",
            self.kind
        );
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let all_ids: Vec<Vec<u32>> = texts
            .par_iter()
            .map(|t| self.tokenize(t, mode, max_length))
            .collect();

        let mut order: Vec<usize> = (0..texts.len()).collect();
        order.sort_unstable_by(|&a, &b| all_ids[b].len().cmp(&all_ids[a].len()));

        let encoded: Result<Vec<(usize, MultiVec)>> = order
            .into_par_iter()
            .map_init(
                || Workspace::new(0),
                |ws, idx| {
                    let mv = self.encode_late_ids(&all_ids[idx], mode, ws)?;
                    Ok((idx, mv))
                },
            )
            .collect();
        let encoded = encoded?;
        let mut out = vec![MultiVec::default(); texts.len()];
        for (idx, mv) in encoded {
            out[idx] = mv;
        }
        Ok(out)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn late_dim(&self) -> usize {
        self.header.late_dim
    }
}

/// Release unused glibc heap arenas back to the OS.
pub fn trim_heap() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

// ============================================================================
// Math & SIMD helpers
// ============================================================================

#[inline(always)]
fn layer_norm_no_bias_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len() as f32;
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum / n;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var = d.mul_add(d, var);
    }
    let inv_std = 1.0f32 / (var / n + eps).sqrt();
    for j in 0..x.len() {
        x[j] = (x[j] - mean) * inv_std * weight[j];
    }
}

#[inline(always)]
fn layer_norm_no_bias(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len() as f32;
    let mut sum = 0.0f32;
    for &v in x.iter() {
        sum += v;
    }
    let mean = sum / n;
    let mut var = 0.0f32;
    for &v in x.iter() {
        let d = v - mean;
        var = d.mul_add(d, var);
    }
    let inv_std = 1.0f32 / (var / n + eps).sqrt();
    for j in 0..x.len() {
        out[j] = (x[j] - mean) * inv_std * weight[j];
    }
}

#[inline(always)]
fn add_inplace(dst: &mut [f32], src: &[f32]) {
    for i in 0..dst.len() {
        dst[i] += src[i];
    }
}

#[inline(always)]
fn l2_normalize_inplace(v: &mut [f32]) {
    let mut norm2 = 0.0f32;
    for &x in v.iter() {
        norm2 = x.mul_add(x, norm2);
    }
    let inv = 1.0f32 / norm2.sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[inline(always)]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Exact GELU: `0.5 * x * (1 + erf(x / sqrt(2)))` using Abramowitz & Stegun 7.1.26
/// (max error < 1.5e-7, matching PyTorch `nn.GELU()`).
#[inline(always)]
fn gelu_exact(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_f32(z))
}

#[inline(always)]
#[allow(clippy::excessive_precision)]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[allow(clippy::too_many_arguments)]
fn attention_heads(
    t: usize,
    num_heads: usize,
    head_dim: usize,
    scale: f32,
    sliding_half_win: Option<usize>,
    q_heads: &[f32],
    k_heads: &[f32],
    v_heads: &[f32],
    scores: &mut [f32],
    out_ctx: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    if head_dim == 64 && is_x86_feature_detected!("avx512f") {
        unsafe {
            attention_heads_avx512_64d(
                t,
                num_heads,
                scale,
                sliding_half_win,
                q_heads,
                k_heads,
                v_heads,
                scores,
                out_ctx,
            );
        }
        return;
    }

    let d = num_heads * head_dim;
    for head in 0..num_heads {
        let qh = &q_heads[head * t * head_dim..(head + 1) * t * head_dim];
        let kh = &k_heads[head * t * head_dim..(head + 1) * t * head_dim];
        let vh = &v_heads[head * t * head_dim..(head + 1) * t * head_dim];

        for i in 0..t {
            let (j0, j1) = match sliding_half_win {
                Some(hw) => (i.saturating_sub(hw), (i + hw + 1).min(t)),
                None => (0, t),
            };
            let qi = &qh[i * head_dim..(i + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for j in j0..j1 {
                let kj = &kh[j * head_dim..(j + 1) * head_dim];
                let mut dot = 0.0f32;
                for k in 0..head_dim {
                    dot = qi[k].mul_add(kj[k], dot);
                }
                let s = dot * scale;
                scores[j] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for j in j0..j1 {
                let e = (scores[j] - max_s).exp();
                scores[j] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            let dst = &mut out_ctx[i * d + head * head_dim..i * d + (head + 1) * head_dim];
            dst.fill(0.0);
            for j in j0..j1 {
                let w = scores[j] * inv_sum;
                let vj = &vh[j * head_dim..(j + 1) * head_dim];
                for k in 0..head_dim {
                    dst[k] = w.mul_add(vj[k], dst[k]);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn attention_heads_avx512_64d(
    t: usize,
    num_heads: usize,
    scale: f32,
    sliding_half_win: Option<usize>,
    q_heads: &[f32],
    k_heads: &[f32],
    v_heads: &[f32],
    scores: &mut [f32],
    out_ctx: &mut [f32],
) {
    use std::arch::x86_64::*;
    let dh = 64usize;
    let d = num_heads * dh;
    let q_ptr = q_heads.as_ptr();
    let k_ptr = k_heads.as_ptr();
    let v_ptr = v_heads.as_ptr();
    let out_ptr = out_ctx.as_mut_ptr();

    for head in 0..num_heads {
        let h_off = head * t * dh;
        let qh = q_ptr.add(h_off);
        let kh = k_ptr.add(h_off);
        let vh = v_ptr.add(h_off);

        for i in 0..t {
            let (j0, j1) = match sliding_half_win {
                Some(hw) => (i.saturating_sub(hw), (i + hw + 1).min(t)),
                None => (0, t),
            };
            let qi = qh.add(i * dh);
            let q0 = _mm512_loadu_ps(qi);
            let q1 = _mm512_loadu_ps(qi.add(16));
            let q2 = _mm512_loadu_ps(qi.add(32));
            let q3 = _mm512_loadu_ps(qi.add(48));

            let mut max_s = f32::NEG_INFINITY;
            for j in j0..j1 {
                let kj = kh.add(j * dh);
                let mut acc = _mm512_mul_ps(q0, _mm512_loadu_ps(kj));
                acc = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kj.add(16)), acc);
                acc = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kj.add(32)), acc);
                acc = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kj.add(48)), acc);
                let s = _mm512_reduce_add_ps(acc) * scale;
                *scores.get_unchecked_mut(j) = s;
                if s > max_s {
                    max_s = s;
                }
            }

            let mut sum_exp = 0.0f32;
            for j in j0..j1 {
                let e = (*scores.get_unchecked(j) - max_s).exp();
                *scores.get_unchecked_mut(j) = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;

            let mut o0 = _mm512_setzero_ps();
            let mut o1 = _mm512_setzero_ps();
            let mut o2 = _mm512_setzero_ps();
            let mut o3 = _mm512_setzero_ps();
            for j in j0..j1 {
                let w = _mm512_set1_ps(*scores.get_unchecked(j) * inv_sum);
                let vj = vh.add(j * dh);
                o0 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj), o0);
                o1 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj.add(16)), o1);
                o2 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj.add(32)), o2);
                o3 = _mm512_fmadd_ps(w, _mm512_loadu_ps(vj.add(48)), o3);
            }
            let dst = out_ptr.add(i * d + head * dh);
            _mm512_storeu_ps(dst, o0);
            _mm512_storeu_ps(dst.add(16), o1);
            _mm512_storeu_ps(dst.add(32), o2);
            _mm512_storeu_ps(dst.add(48), o3);
        }
    }
}
