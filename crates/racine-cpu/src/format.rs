//! Binary `.racine` weight file mmap loader (`RACINE01`).

use anyhow::{Context, Result, ensure};
use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

const MAGIC: &[u8; 8] = b"RACINE01";
const ALIGN: usize = 64;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RacineHeader {
    pub kind: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub local_attention: usize,
    pub norm_eps: f32,
    pub global_rope_theta: f64,
    pub local_rope_theta: f64,
    pub layer_types: Vec<String>,
    pub hidden_activation: String,
    pub classifier_activation: String,
    pub logit_shift: f32,
    pub logit_sigma: f32,
    pub position_top_k: usize,
    pub has_vocab_fold: bool,
    pub late_dim: usize,
    pub normalize_level: u8,
    pub add_prefix_space: bool,
    pub query_prefix: String,
    pub document_prefix: String,
    pub max_position_embeddings: usize,
    pub tensors: Vec<TensorMeta>,
}

pub struct RacineFile {
    mmap: Mmap,
    data_start: usize,
    pub header: RacineHeader,
    index: HashMap<String, usize>,
}

#[inline(always)]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

impl RacineFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        ensure!(mmap.len() >= 12, "truncated .racine file");
        ensure!(&mmap[0..8] == MAGIC, "invalid .racine magic");
        let hlen = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        ensure!(12 + hlen <= mmap.len(), "truncated .racine header");
        let header: RacineHeader = serde_json::from_slice(&mmap[12..12 + hlen])?;
        let preamble = 12 + hlen;
        let pad = (ALIGN - (preamble % ALIGN)) % ALIGN;
        let data_start = preamble + pad;
        let mut index = HashMap::with_capacity(header.tensors.len());
        for (i, t) in header.tensors.iter().enumerate() {
            index.insert(t.name.clone(), i);
        }
        Ok(Self {
            mmap,
            data_start,
            header,
            index,
        })
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        let &idx = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name:?}"))?;
        Ok(&self.header.tensors[idx])
    }

    pub fn bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8])> {
        let m = self.meta(name)?;
        let start = self.data_start + m.offset;
        let end = start + m.nbytes;
        ensure!(end <= self.mmap.len(), "tensor {name} out of bounds");
        Ok((m, &self.mmap[start..end]))
    }

    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (m, raw) = self.bytes(name)?;
        match m.dtype.as_str() {
            "f32" => {
                let n = raw.len() / 4;
                let mut out = vec![0.0f32; n];
                for i in 0..n {
                    out[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                }
                Ok(out)
            }
            "bf16" => {
                let n = raw.len() / 2;
                let mut out = vec![0.0f32; n];
                for i in 0..n {
                    out[i] = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
                }
                Ok(out)
            }
            other => anyhow::bail!("unexpected dtype {other} for f32 tensor {name}"),
        }
    }

    pub fn tensor_i32(&self, name: &str) -> Result<Vec<i32>> {
        let (m, raw) = self.bytes(name)?;
        ensure!(m.dtype == "i32", "expected i32 for {name}, got {}", m.dtype);
        let n = raw.len() / 4;
        let mut out = vec![0i32; n];
        for i in 0..n {
            out[i] = i32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
        }
        Ok(out)
    }
}
