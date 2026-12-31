//! Pure-Rust HuggingFace `safetensors` + `tokenizer.json` -> `.racine` / `.ractok` exporter.
//!
//! Eliminates the Python / PyTorch dependency from `geSearch` while maintaining exact
//! binary format and numerical parity with `tools/export_racine.py`.

use crate::format::{RacineHeader, TensorMeta, bf16_to_f32, f32_to_bf16};
use anyhow::{Context, Result, bail, ensure};
use memmap2::{Mmap, MmapOptions};
use serde::Deserialize;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const RACINE_MAGIC: &[u8; 8] = b"RACINE01";
const RACTOK_MAGIC: &[u8; 8] = b"RACTOK01";
const ALIGN: usize = 64;
const EMPTY_U64: u64 = u64::MAX;

/// Weight precision for 2D weight matrices in `.racine` files.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ExportDtype {
    /// Store 2D weight matrices as round-to-nearest-even BF16 (default, matches `export_racine.py`).
    #[default]
    Bf16,
    /// Store all floating-point tensors as F32.
    F32,
}

/// Summary returned after exporting a `.racine` weight file.
#[derive(Debug, Clone)]
pub struct ExportModelReport {
    pub kind: String,
    pub out_path: PathBuf,
    pub n_tensors: usize,
    pub bytes_written: u64,
}

/// Summary returned after exporting a `.ractok` tokenizer file.
#[derive(Debug, Clone)]
pub struct ExportTokenizerReport {
    pub out_path: PathBuf,
    pub n_merges: usize,
    pub merge_cap: usize,
    pub bytes_written: u64,
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust Safetensors reader (8-byte LE header len + JSON + payload)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
struct StTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Zero-copy view over a `safetensors` binary buffer.
#[derive(Debug)]
pub struct SafetensorsView<'a> {
    data: &'a [u8],
    tensors: BTreeMap<String, StTensorEntry>,
}

impl<'a> SafetensorsView<'a> {
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        ensure!(bytes.len() >= 8, "truncated safetensors file (< 8 bytes)");
        let header_len = u64::from_le_bytes(
            bytes[0..8]
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid safetensors header length"))?,
        ) as usize;
        let data_start = 8usize
            .checked_add(header_len)
            .context("safetensors header length overflow")?;
        ensure!(
            data_start <= bytes.len(),
            "truncated safetensors header: header_len={header_len}, file_len={}",
            bytes.len()
        );
        let raw_map: HashMap<String, Value> = serde_json::from_slice(&bytes[8..data_start])
            .context("parse safetensors JSON header")?;
        let data = &bytes[data_start..];
        let mut tensors = BTreeMap::new();
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let entry: StTensorEntry = serde_json::from_value(val)
                .with_context(|| format!("parse safetensors entry {name:?}"))?;
            let [start, end] = entry.data_offsets;
            ensure!(
                start <= end && end <= data.len(),
                "safetensors tensor {name:?} offsets [{start}, {end}] out of bounds (data_len={})",
                data.len()
            );
            tensors.insert(name, entry);
        }
        Ok(Self { data, tensors })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    fn entry(&self, name: &str) -> Result<(&StTensorEntry, &'a [u8])> {
        let e = self
            .tensors
            .get(name)
            .with_context(|| format!("missing safetensors tensor {name:?}"))?;
        let [start, end] = e.data_offsets;
        Ok((e, &self.data[start..end]))
    }

    fn read_tensor(&self, name: &str) -> Result<ParsedTensor> {
        let (entry, raw) = self.entry(name)?;
        let expected_elems: usize = entry.shape.iter().copied().product();
        match entry.dtype.as_str() {
            "F32" => {
                ensure!(
                    raw.len() == expected_elems * 4,
                    "F32 tensor {name:?} byte length mismatch"
                );
                let mut vals = Vec::with_capacity(expected_elems);
                for &chunk in raw.as_chunks::<4>().0 {
                    vals.push(f32::from_le_bytes(chunk));
                }
                Ok(ParsedTensor::F32 {
                    shape: entry.shape.clone(),
                    data: vals,
                })
            }
            "BF16" => {
                ensure!(
                    raw.len() == expected_elems * 2,
                    "BF16 tensor {name:?} byte length mismatch"
                );
                let mut vals = Vec::with_capacity(expected_elems);
                for &chunk in raw.as_chunks::<2>().0 {
                    vals.push(bf16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(ParsedTensor::F32 {
                    shape: entry.shape.clone(),
                    data: vals,
                })
            }
            "F16" => {
                ensure!(
                    raw.len() == expected_elems * 2,
                    "F16 tensor {name:?} byte length mismatch"
                );
                let mut vals = Vec::with_capacity(expected_elems);
                for &chunk in raw.as_chunks::<2>().0 {
                    vals.push(f16_to_f32(u16::from_le_bytes(chunk)));
                }
                Ok(ParsedTensor::F32 {
                    shape: entry.shape.clone(),
                    data: vals,
                })
            }
            "I64" => {
                ensure!(
                    raw.len() == expected_elems * 8,
                    "I64 tensor {name:?} byte length mismatch"
                );
                let mut vals = Vec::with_capacity(expected_elems);
                for &chunk in raw.as_chunks::<8>().0 {
                    vals.push(i64::from_le_bytes(chunk) as i32);
                }
                Ok(ParsedTensor::I32 {
                    shape: entry.shape.clone(),
                    data: vals,
                })
            }
            "I32" => {
                ensure!(
                    raw.len() == expected_elems * 4,
                    "I32 tensor {name:?} byte length mismatch"
                );
                let mut vals = Vec::with_capacity(expected_elems);
                for &chunk in raw.as_chunks::<4>().0 {
                    vals.push(i32::from_le_bytes(chunk));
                }
                Ok(ParsedTensor::I32 {
                    shape: entry.shape.clone(),
                    data: vals,
                })
            }
            other => bail!("unsupported safetensors dtype {other:?} for tensor {name:?}"),
        }
    }
}

/// Memory-mapped `safetensors` file handle.
struct MappedSafetensors {
    mmap: Mmap,
}

impl MappedSafetensors {
    fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: file is opened read-only and remains immutable during export.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Ok(Self { mmap })
    }

    fn view(&self) -> Result<SafetensorsView<'_>> {
        SafetensorsView::parse(&self.mmap)
    }
}

/// Convert IEEE 754 binary16 (FP16) bits to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    }
    if exp == 31 {
        let f32_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f32_exp | (mant << 13));
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

enum ParsedTensor {
    F32 { shape: Vec<usize>, data: Vec<f32> },
    I32 { shape: Vec<usize>, data: Vec<i32> },
}

impl ParsedTensor {
    fn shape(&self) -> &[usize] {
        match self {
            Self::F32 { shape, .. } | Self::I32 { shape, .. } => shape,
        }
    }
}

// ---------------------------------------------------------------------------
// Model export: HuggingFace checkpoint directory -> `.racine`
// ---------------------------------------------------------------------------

fn json_usize(v: &Value, key: &str, default: Option<usize>) -> Result<usize> {
    match v.get(key).and_then(Value::as_u64) {
        Some(n) => Ok(n as usize),
        None => default.with_context(|| format!("missing integer config key {key:?}")),
    }
}

fn json_f64(v: &Value, key: &str, default: f64) -> f64 {
    v.get(key).and_then(Value::as_f64).unwrap_or(default)
}

fn detect_kind(config: &Value, has_dense_proj: bool) -> &'static str {
    if let Some(archs) = config.get("architectures").and_then(Value::as_array)
        && archs.iter().any(|a| a.as_str() == Some("SpladeModel"))
    {
        return "sparse";
    }
    if has_dense_proj {
        return "late";
    }
    "dense"
}

/// Export a HuggingFace Racine model directory (containing `config.json`, `model.safetensors`,
/// optional `tokenizer_config.json`, optional `config_sentence_transformers.json`, and optional
/// `1_Dense/model.safetensors`) into a compact `.racine` weight file.
pub fn export_model_dir(
    model_dir: &Path,
    out_path: &Path,
    weight_dtype: ExportDtype,
) -> Result<ExportModelReport> {
    let config_bytes = fs::read(model_dir.join("config.json"))
        .with_context(|| format!("read {}/config.json", model_dir.display()))?;
    let tok_cfg_path = model_dir.join("tokenizer_config.json");
    let tok_cfg_bytes = if tok_cfg_path.exists() {
        Some(fs::read(&tok_cfg_path)?)
    } else {
        None
    };
    let st_cfg_path = model_dir.join("config_sentence_transformers.json");
    let st_cfg_bytes = if st_cfg_path.exists() {
        Some(fs::read(&st_cfg_path)?)
    } else {
        None
    };

    let main_sf = MappedSafetensors::open(&model_dir.join("model.safetensors"))?;
    let dense_sf_path = model_dir.join("1_Dense").join("model.safetensors");
    let dense_sf = if dense_sf_path.exists() {
        Some(MappedSafetensors::open(&dense_sf_path)?)
    } else {
        None
    };

    export_model_from_views(
        &config_bytes,
        tok_cfg_bytes.as_deref(),
        st_cfg_bytes.as_deref(),
        &main_sf.view()?,
        dense_sf.as_ref().map(|d| d.view()).transpose()?.as_ref(),
        out_path,
        weight_dtype,
    )
}

/// Export a `.racine` weight file directly from in-memory JSON configs and `SafetensorsView`s.
pub fn export_model_from_views(
    config_json: &[u8],
    tok_cfg_json: Option<&[u8]>,
    st_cfg_json: Option<&[u8]>,
    main_sf: &SafetensorsView<'_>,
    dense_proj_sf: Option<&SafetensorsView<'_>>,
    out_path: &Path,
    weight_dtype: ExportDtype,
) -> Result<ExportModelReport> {
    let config: Value = serde_json::from_slice(config_json).context("parse config.json")?;
    let tok_cfg: Value = match tok_cfg_json {
        Some(b) => serde_json::from_slice(b).context("parse tokenizer_config.json")?,
        None => Value::Object(serde_json::Map::new()),
    };
    let st_cfg: Value = match st_cfg_json {
        Some(b) => serde_json::from_slice(b).context("parse config_sentence_transformers.json")?,
        None => Value::Object(serde_json::Map::new()),
    };

    let kind = detect_kind(&config, dense_proj_sf.is_some());
    let mut tensors_raw: BTreeMap<String, ParsedTensor> = BTreeMap::new();

    for name in main_sf.names() {
        let canon = name.strip_prefix("model.").unwrap_or(name).to_string();
        let tensor = main_sf.read_tensor(name)?;
        tensors_raw.insert(canon, tensor);
    }

    let mut late_dim = 0usize;
    if kind == "late"
        && let Some(dense_sf) = dense_proj_sf
    {
        let w = dense_sf.read_tensor("linear.weight")?;
        ensure!(
            !w.shape().is_empty(),
            "1_Dense linear.weight must have non-empty shape"
        );
        late_dim = w.shape()[0];
        tensors_raw.insert("late_proj.weight".to_string(), w);
        if dense_sf.contains("linear.bias") {
            let b = dense_sf.read_tensor("linear.bias")?;
            tensors_raw.insert("late_proj.bias".to_string(), b);
        }
    }

    let layer_types: Vec<String> = config
        .get("layer_types")
        .and_then(Value::as_array)
        .context("missing layer_types in config.json")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(ToOwned::to_owned)
                .context("layer_types entry must be a string")
        })
        .collect::<Result<Vec<_>>>()?;

    let rope_params = config.get("rope_parameters");
    let global_rope_theta = rope_params
        .and_then(|r| r.get("full_attention"))
        .and_then(|f| f.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| json_f64(&config, "global_rope_theta", 160_000.0));
    let local_rope_theta = rope_params
        .and_then(|r| r.get("sliding_attention"))
        .and_then(|s| s.get("rope_theta"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| json_f64(&config, "local_rope_theta", 10_000.0));

    let prompts = st_cfg.get("prompts");
    let query_prefix = config
        .get("query_prefix")
        .and_then(Value::as_str)
        .or_else(|| prompts.and_then(|p| p.get("query")).and_then(Value::as_str))
        .unwrap_or("[Q] ")
        .to_string();
    let document_prefix = config
        .get("document_prefix")
        .and_then(Value::as_str)
        .or_else(|| {
            prompts
                .and_then(|p| p.get("document"))
                .and_then(Value::as_str)
        })
        .unwrap_or("[D] ")
        .to_string();

    let mut tensor_meta: Vec<TensorMeta> = Vec::with_capacity(tensors_raw.len());
    let mut blobs: Vec<Vec<u8>> = Vec::with_capacity(tensors_raw.len() * 2);
    let mut offset = 0usize;

    for (name, tensor) in &tensors_raw {
        let (dtype_str, raw_bytes) = match tensor {
            ParsedTensor::I32 { data, .. } => {
                let mut buf = Vec::with_capacity(data.len() * 4);
                for &v in data {
                    buf.extend_from_slice(&v.to_le_bytes());
                }
                ("i32", buf)
            }
            ParsedTensor::F32 { shape, data } => {
                if shape.len() == 2 && weight_dtype == ExportDtype::Bf16 {
                    let mut buf = Vec::with_capacity(data.len() * 2);
                    for &v in data {
                        buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                    }
                    ("bf16", buf)
                } else {
                    let mut buf = Vec::with_capacity(data.len() * 4);
                    for &v in data {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                    ("f32", buf)
                }
            }
        };

        let pad = (ALIGN - (offset % ALIGN)) % ALIGN;
        if pad > 0 {
            blobs.push(vec![0u8; pad]);
            offset += pad;
        }

        let nbytes = raw_bytes.len();
        tensor_meta.push(TensorMeta {
            name: name.clone(),
            dtype: dtype_str.to_string(),
            shape: tensor.shape().to_vec(),
            offset,
            nbytes,
        });
        blobs.push(raw_bytes);
        offset += nbytes;
    }

    let position_top_k = config
        .get("position_top_k")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let normalize_level = tok_cfg
        .get("normalize_level")
        .and_then(Value::as_u64)
        .unwrap_or(5) as u8;
    let add_prefix_space = config
        .get("add_prefix_space")
        .and_then(Value::as_bool)
        .or_else(|| tok_cfg.get("add_prefix_space").and_then(Value::as_bool))
        .unwrap_or(true);

    let header = RacineHeader {
        kind: kind.to_string(),
        vocab_size: json_usize(&config, "vocab_size", None)?,
        hidden_size: json_usize(&config, "hidden_size", None)?,
        intermediate_size: json_usize(&config, "intermediate_size", None)?,
        num_hidden_layers: json_usize(&config, "num_hidden_layers", None)?,
        num_attention_heads: json_usize(&config, "num_attention_heads", None)?,
        local_attention: json_usize(&config, "local_attention", Some(128))?,
        norm_eps: json_f64(&config, "norm_eps", 1e-5) as f32,
        global_rope_theta,
        local_rope_theta,
        layer_types,
        hidden_activation: config
            .get("hidden_activation")
            .and_then(Value::as_str)
            .unwrap_or("gelu")
            .to_string(),
        classifier_activation: config
            .get("classifier_activation")
            .and_then(Value::as_str)
            .unwrap_or("silu")
            .to_string(),
        logit_shift: json_f64(&config, "logit_shift", 6.0) as f32,
        logit_sigma: json_f64(&config, "logit_sigma", 1.0) as f32,
        position_top_k,
        has_vocab_fold: tensors_raw.contains_key("vocab_fold_index"),
        late_dim,
        normalize_level,
        add_prefix_space,
        query_prefix,
        document_prefix,
        max_position_embeddings: json_usize(&config, "max_position_embeddings", Some(8192))?,
        tensors: tensor_meta,
    };

    let n_tensors = header.tensors.len();
    let header_bytes = serde_json::to_vec(&header).context("serialize .racine header")?;
    let preamble_len = 12 + header_bytes.len();
    let header_pad = (ALIGN - (preamble_len % ALIGN)) % ALIGN;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tmp_path = tmp_sibling(out_path);
    {
        let file = File::create(&tmp_path)
            .with_context(|| format!("create temporary file {}", tmp_path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(RACINE_MAGIC)?;
        w.write_all(&(header_bytes.len() as u32).to_le_bytes())?;
        w.write_all(&header_bytes)?;
        if header_pad > 0 {
            w.write_all(&vec![0u8; header_pad])?;
        }
        for blob in &blobs {
            w.write_all(blob)?;
        }
        w.flush()?;
    }
    fs::rename(&tmp_path, out_path)
        .with_context(|| format!("rename {} -> {}", tmp_path.display(), out_path.display()))?;

    let bytes_written = fs::metadata(out_path)?.len();
    Ok(ExportModelReport {
        kind: kind.to_string(),
        out_path: out_path.to_path_buf(),
        n_tensors,
        bytes_written,
    })
}

// ---------------------------------------------------------------------------
// Tokenizer export: HuggingFace `tokenizer.json` -> `.ractok`
// ---------------------------------------------------------------------------

#[inline(always)]
fn hash_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x
}

/// Standard GPT-2 / HuggingFace ByteLevel byte -> Unicode scalar mapping.
fn bytes_to_unicode() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut is_direct = [false; 256];
    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0..256usize {
        if is_direct[b] {
            table[b] = char::from_u32(b as u32).unwrap_or('\0');
        } else {
            table[b] = char::from_u32(256 + extra).unwrap_or('\0');
            extra += 1;
        }
    }
    table
}

/// Export a HuggingFace BPE `tokenizer.json` file into a compact mmap `.ractok` file.
pub fn export_tokenizer(tokenizer_json: &Path, out_path: &Path) -> Result<ExportTokenizerReport> {
    let bytes =
        fs::read(tokenizer_json).with_context(|| format!("read {}", tokenizer_json.display()))?;
    export_tokenizer_from_bytes(&bytes, out_path)
}

/// Export a compact mmap `.ractok` file from raw `tokenizer.json` bytes.
pub fn export_tokenizer_from_bytes(
    tokenizer_json: &[u8],
    out_path: &Path,
) -> Result<ExportTokenizerReport> {
    let doc: Value = serde_json::from_slice(tokenizer_json).context("parse tokenizer.json")?;
    let model = doc
        .get("model")
        .context("missing model in tokenizer.json")?;
    let model_type = model
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("<missing>");
    ensure!(
        model_type == "BPE",
        "expected BPE tokenizer, got {model_type}"
    );

    let vocab_obj = model
        .get("vocab")
        .and_then(Value::as_object)
        .context("missing model.vocab in tokenizer.json")?;
    let mut vocab: HashMap<String, u32> = HashMap::with_capacity(vocab_obj.len() + 64);
    for (k, v) in vocab_obj {
        let id = v
            .as_u64()
            .with_context(|| format!("invalid vocab id for {k:?}"))? as u32;
        vocab.insert(k.clone(), id);
    }

    let mut specials: Vec<(String, u32)> = Vec::new();
    if let Some(added) = doc.get("added_tokens").and_then(Value::as_array) {
        for tok in added {
            let content = tok
                .get("content")
                .and_then(Value::as_str)
                .context("added_tokens entry missing content")?
                .to_string();
            let id = tok
                .get("id")
                .and_then(Value::as_u64)
                .context("added_tokens entry missing id")? as u32;
            vocab.insert(content.clone(), id);
            specials.push((content, id));
        }
    }
    // Sort longest first (by char count), then lexicographically, matching `export_racine.py`
    specials.sort_by(|a, b| {
        b.0.chars()
            .count()
            .cmp(&a.0.chars().count())
            .then_with(|| a.0.cmp(&b.0))
    });

    let b2u = bytes_to_unicode();
    let mut byte_tok_ids = [0u32; 256];
    let mut char_buf = [0u8; 4];
    for b in 0..256 {
        let s = b2u[b].encode_utf8(&mut char_buf);
        byte_tok_ids[b] = *vocab
            .get(s)
            .with_context(|| format!("missing byte token for byte {b} ({s:?})"))?;
    }

    let merges = model
        .get("merges")
        .and_then(Value::as_array)
        .context("missing model.merges in tokenizer.json")?;
    let mut merge_cap = 1usize;
    while merge_cap < merges.len() * 2 {
        merge_cap <<= 1;
    }
    let mask = merge_cap - 1;

    let mut keys = vec![EMPTY_U64; merge_cap];
    let mut ranks = vec![0u32; merge_cap];
    let mut merged_ids = vec![0u32; merge_cap];

    for (rank, entry) in merges.iter().enumerate() {
        let (a_s, b_s): (&str, &str) = if let Some(arr) = entry.as_array() {
            ensure!(arr.len() == 2, "merge array entry must have 2 elements");
            (
                arr[0].as_str().context("merge[0] must be string")?,
                arr[1].as_str().context("merge[1] must be string")?,
            )
        } else if let Some(s) = entry.as_str() {
            s.split_once(' ')
                .with_context(|| format!("invalid merge string {s:?}"))?
        } else {
            bail!("unsupported merge entry in tokenizer.json");
        };

        let a_id = *vocab
            .get(a_s)
            .with_context(|| format!("merge left token {a_s:?} not in vocab"))?;
        let b_id = *vocab
            .get(b_s)
            .with_context(|| format!("merge right token {b_s:?} not in vocab"))?;
        let merged_str = format!("{a_s}{b_s}");
        let m_id = *vocab
            .get(&merged_str)
            .with_context(|| format!("merged token {merged_str:?} not in vocab"))?;

        let key = ((a_id as u64) << 32) | (b_id as u64);
        let mut slot = (hash_u64(key) as usize) & mask;
        while keys[slot] != EMPTY_U64 && keys[slot] != key {
            slot = (slot + 1) & mask;
        }
        if keys[slot] == EMPTY_U64 {
            keys[slot] = key;
            ranks[slot] = rank as u32;
            merged_ids[slot] = m_id;
        }
    }

    let req_tok = |tok: &str| -> Result<u32> {
        vocab
            .get(tok)
            .copied()
            .with_context(|| format!("missing required token {tok:?} in tokenizer.json"))
    };
    let cls_id = req_tok("[CLS]")?;
    let sep_id = req_tok("[SEP]")?;
    let pad_id = req_tok("[PAD]")?;
    let unk_id = req_tok("[UNK]")?;
    let q_id = req_tok("[Q]")?;
    let d_id = req_tok("[D]")?;
    let underscore_space_id = req_tok("\u{0120}_")?;

    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let tmp_path = tmp_sibling(out_path);
    {
        let file = File::create(&tmp_path)
            .with_context(|| format!("create temporary file {}", tmp_path.display()))?;
        let mut w = BufWriter::new(file);
        let mut pos = 0usize;

        w.write_all(RACTOK_MAGIC)?;
        pos += 8;
        for v in [
            cls_id,
            sep_id,
            pad_id,
            unk_id,
            q_id,
            d_id,
            underscore_space_id,
            merge_cap as u32,
        ] {
            w.write_all(&v.to_le_bytes())?;
            pos += 4;
        }
        for &id in &byte_tok_ids {
            w.write_all(&id.to_le_bytes())?;
            pos += 4;
        }
        w.write_all(&(specials.len() as u32).to_le_bytes())?;
        pos += 4;
        for (s, tid) in &specials {
            let sb = s.as_bytes();
            ensure!(sb.len() <= u16::MAX as usize, "special token too long");
            w.write_all(&(sb.len() as u16).to_le_bytes())?;
            w.write_all(&tid.to_le_bytes())?;
            w.write_all(sb)?;
            pos += 6 + sb.len();
        }
        let pad = (8 - (pos % 8)) % 8;
        if pad > 0 {
            w.write_all(&vec![0u8; pad])?;
        }
        for i in 0..merge_cap {
            w.write_all(&keys[i].to_le_bytes())?;
            w.write_all(&ranks[i].to_le_bytes())?;
            w.write_all(&merged_ids[i].to_le_bytes())?;
        }
        w.flush()?;
    }
    fs::rename(&tmp_path, out_path)
        .with_context(|| format!("rename {} -> {}", tmp_path.display(), out_path.display()))?;

    let bytes_written = fs::metadata(out_path)?.len();
    Ok(ExportTokenizerReport {
        out_path: out_path.to_path_buf(),
        n_merges: merges.len(),
        merge_cap,
        bytes_written,
    })
}

fn tmp_sibling(out_path: &Path) -> PathBuf {
    let mut name = out_path
        .file_name()
        .map(|s| s.to_os_string())
        .unwrap_or_else(|| "export".into());
    name.push(format!(".tmp.{}", std::process::id()));
    out_path.with_file_name(name)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fast_tok::RacineTokenizer;
    use crate::format::RacineFile;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_tmp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "racine_export_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn build_safetensors_bytes(entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, dtype, shape, raw) in entries {
            let start = payload.len();
            payload.extend_from_slice(raw);
            let end = payload.len();
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("header json");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn f16_to_f32_handles_normal_zero_subnormal_and_inf() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x4000), 2.0);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
        // Smallest positive subnormal: 2^-24
        assert!((f16_to_f32(0x0001) - 2f32.powi(-24)).abs() < 1e-12);
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn safetensors_to_racine_roundtrip_quantizes_2d_to_bf16_and_1d_to_f32() {
        let dir = unique_tmp_dir("roundtrip");

        // Build synthetic main safetensors with F32 2D weight, F16 1D bias, BF16 2D weight, and I64 index
        let w2d: Vec<f32> = vec![1.0, -0.5, 0.25, 0.125, -2.0, 3.5];
        let mut w2d_bytes = Vec::new();
        for &v in &w2d {
            w2d_bytes.extend_from_slice(&v.to_le_bytes());
        }
        // F16 1D bias: [1.0, -1.0]
        let mut bias_f16_bytes = Vec::new();
        bias_f16_bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
        bias_f16_bytes.extend_from_slice(&0xBC00u16.to_le_bytes());

        // I64 index: [42, 7]
        let mut idx_i64_bytes = Vec::new();
        idx_i64_bytes.extend_from_slice(&42i64.to_le_bytes());
        idx_i64_bytes.extend_from_slice(&7i64.to_le_bytes());

        let main_bytes = build_safetensors_bytes(&[
            ("model.embeddings.weight", "F32", vec![2, 3], w2d_bytes),
            ("model.norm.weight", "F16", vec![2], bias_f16_bytes),
            ("vocab_fold_index", "I64", vec![2], idx_i64_bytes),
        ]);

        // 1_Dense projection for late model
        let proj: Vec<f32> = vec![0.5, -0.25, 0.75, 1.0];
        let mut proj_bytes = Vec::new();
        for &v in &proj {
            proj_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let dense_bytes =
            build_safetensors_bytes(&[("linear.weight", "F32", vec![2, 2], proj_bytes)]);

        let config_json = br#"{
            "vocab_size": 16,
            "hidden_size": 2,
            "intermediate_size": 4,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "layer_types": ["full_attention"],
            "rope_parameters": {
                "full_attention": {"rope_theta": 160000.0},
                "sliding_attention": {"rope_theta": 10000.0}
            }
        }"#;
        let tok_cfg_json = br#"{"normalize_level": 5, "add_prefix_space": true}"#;

        let main_view = SafetensorsView::parse(&main_bytes).expect("parse main safetensors");
        let dense_view = SafetensorsView::parse(&dense_bytes).expect("parse dense safetensors");
        let out_path = dir.join("late-xs.racine");

        let report = export_model_from_views(
            config_json,
            Some(tok_cfg_json),
            None,
            &main_view,
            Some(&dense_view),
            &out_path,
            ExportDtype::Bf16,
        )
        .expect("export .racine");

        assert_eq!(report.kind, "late");
        assert_eq!(report.n_tensors, 4);

        let rf = RacineFile::open(&out_path).expect("open exported .racine");
        assert_eq!(rf.header.kind, "late");
        assert_eq!(rf.header.late_dim, 2);
        assert!(rf.header.has_vocab_fold);
        assert_eq!(rf.meta("embeddings.weight").expect("emb").dtype, "bf16");
        assert_eq!(rf.meta("late_proj.weight").expect("proj").dtype, "bf16");
        assert_eq!(rf.meta("norm.weight").expect("norm").dtype, "f32");
        assert_eq!(rf.meta("vocab_fold_index").expect("fold").dtype, "i32");

        let got_emb = rf.tensor_f32("embeddings.weight").expect("emb f32");
        for (a, b) in got_emb.iter().zip(w2d.iter()) {
            assert!((a - b).abs() < 1e-4, "bf16 mismatch: {a} vs {b}");
        }
        assert_eq!(rf.tensor_f32("norm.weight").expect("norm"), vec![1.0, -1.0]);
        assert_eq!(
            rf.tensor_i32("vocab_fold_index").expect("fold"),
            vec![42, 7]
        );
        assert_eq!(rf.tensor_f32("late_proj.weight").expect("proj"), proj);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tokenizer_json_to_ractok_roundtrip() {
        let dir = unique_tmp_dir("tok");
        let b2u = bytes_to_unicode();
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u64;
        for ch in b2u {
            vocab.insert(ch.to_string(), Value::from(next_id));
            next_id += 1;
        }
        // Merged token "ab" and "Ġ_"
        let merged_ab_id = next_id;
        vocab.insert("ab".to_string(), Value::from(merged_ab_id));
        next_id += 1;
        let underscore_space_id = next_id;
        vocab.insert("\u{0120}_".to_string(), Value::from(underscore_space_id));
        next_id += 1;

        let added_tokens = serde_json::json!([
            {"id": next_id, "content": "[CLS]"},
            {"id": next_id + 1, "content": "[SEP]"},
            {"id": next_id + 2, "content": "[PAD]"},
            {"id": next_id + 3, "content": "[UNK]"},
            {"id": next_id + 4, "content": "[Q]"},
            {"id": next_id + 5, "content": "[D]"}
        ]);

        let tok_json = serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": Value::Object(vocab),
                "merges": [["a", "b"], "\u{0120} _"]
            },
            "added_tokens": added_tokens
        });

        let out_path = dir.join("tokenizer.ractok");
        let report = export_tokenizer_from_bytes(
            &serde_json::to_vec(&tok_json).expect("tok json"),
            &out_path,
        )
        .expect("export .ractok");
        assert_eq!(report.n_merges, 2);
        assert!(report.merge_cap >= 4);

        let tok = RacineTokenizer::load(&out_path).expect("load .ractok");
        assert_eq!(tok.cls_id, next_id as u32);
        assert_eq!(tok.sep_id, (next_id + 1) as u32);
        assert_eq!(tok.underscore_space_id, underscore_space_id as u32);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "Requires local HuggingFace checkpoints (HF_HUB_CACHE) and reference .racine files (RACINE_PARITY_REF_DIR)"]
    fn parity_with_reference_racine_exports() {
        use crate::model::{EncodeMode, RacineModel, Workspace};
        use std::sync::Arc;

        let hf_hub = PathBuf::from(
            std::env::var("HF_HUB_CACHE").expect("set HF_HUB_CACHE to huggingface hub dir"),
        );
        let ref_dir = PathBuf::from(
            std::env::var("RACINE_PARITY_REF_DIR")
                .expect("set RACINE_PARITY_REF_DIR to reference exported dir"),
        );
        let out_dir = unique_tmp_dir("parity");

        let resolve_snap = |folder: &str| -> PathBuf {
            let mut snaps: Vec<PathBuf> = fs::read_dir(hf_hub.join(folder).join("snapshots"))
                .expect("read snapshots")
                .filter_map(|e| e.ok().map(|e| e.path()))
                .collect();
            snaps.sort();
            snaps.pop().expect("at least one snapshot")
        };

        let models = [
            (
                "sparse-xs",
                "models--Linkup-Platform--linkup-racine-sparse-xs",
            ),
            (
                "dense-xs",
                "models--Linkup-Platform--linkup-racine-dense-xs",
            ),
            ("late-xs", "models--Linkup-Platform--linkup-racine-late-xs"),
        ];

        // Export tokenizer and compare byte-for-byte
        let first_snap = resolve_snap(models[0].1);
        let tok_out = out_dir.join("tokenizer.ractok");
        export_tokenizer(&first_snap.join("tokenizer.json"), &tok_out).expect("export tok");
        let ref_tok = ref_dir.join("tokenizer.ractok");
        assert_eq!(
            fs::read(&tok_out).expect("read rs tok"),
            fs::read(&ref_tok).expect("read py tok"),
            "tokenizer.ractok must be byte-for-byte identical"
        );

        let tok = Arc::new(RacineTokenizer::load(&tok_out).expect("load tok"));
        let sample_q = "how does community detection cluster graph nodes";
        let sample_d = "fn cluster_communities(graph: &Graph) -> Vec<Community> { /* louvain */ }";

        for (name, folder) in models {
            let snap = resolve_snap(folder);
            let rs_path = out_dir.join(format!("{name}.racine"));
            let py_path = ref_dir.join(format!("{name}.racine"));
            export_model_dir(&snap, &rs_path, ExportDtype::Bf16).expect("export model");

            // Compare every tensor's exact bytes
            let rs_rf = RacineFile::open(&rs_path).expect("open rs");
            let py_rf = RacineFile::open(&py_path).expect("open py");
            assert_eq!(rs_rf.header.kind, py_rf.header.kind);
            assert_eq!(rs_rf.header.tensors.len(), py_rf.header.tensors.len());
            for tm in &py_rf.header.tensors {
                let (rm, rb) = rs_rf.bytes(&tm.name).expect("rs tensor");
                let (pm, pb) = py_rf.bytes(&tm.name).expect("py tensor");
                assert_eq!(rm.dtype, pm.dtype, "dtype mismatch on {name}/{}", tm.name);
                assert_eq!(rm.shape, pm.shape, "shape mismatch on {name}/{}", tm.name);
                assert_eq!(rb, pb, "byte mismatch on {name}/{}", tm.name);
            }

            // Compare actual model inference scores (< 1e-4)
            let rs_model = RacineModel::load(&rs_path, Arc::clone(&tok)).expect("load rs");
            let py_model = RacineModel::load(&py_path, Arc::clone(&tok)).expect("load py");

            match name {
                "sparse-xs" => {
                    let s_rs = rs_model
                        .encode_sparse_one(sample_q, EncodeMode::Query, 256)
                        .expect("rs sparse");
                    let s_py = py_model
                        .encode_sparse_one(sample_q, EncodeMode::Query, 256)
                        .expect("py sparse");
                    assert_eq!(s_rs.indices, s_py.indices);
                    let max_diff = s_rs
                        .weights
                        .iter()
                        .zip(s_py.weights.iter())
                        .map(|(v1, v2)| (v1 - v2).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!("[parity] sparse-xs max_abs_diff = {max_diff:.6e}");
                    assert!(max_diff < 1e-4, "sparse max_diff={max_diff}");
                }
                "dense-xs" => {
                    let d_rs = rs_model
                        .encode_dense_one(sample_q, EncodeMode::Query, 256)
                        .expect("rs dense");
                    let d_py = py_model
                        .encode_dense_one(sample_q, EncodeMode::Query, 256)
                        .expect("py dense");
                    let max_diff = d_rs
                        .iter()
                        .zip(d_py.iter())
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0f32, f32::max);
                    eprintln!("[parity] dense-xs max_abs_diff = {max_diff:.6e}");
                    assert!(max_diff < 1e-4, "dense max_diff={max_diff}");
                }
                "late-xs" => {
                    let mut ws_rs = Workspace::new(0);
                    let mut ws_py = Workspace::new(0);
                    let q_ids = rs_model.tokenize(sample_q, EncodeMode::Query, 256);
                    let d_ids = rs_model.tokenize(sample_d, EncodeMode::Document, 256);
                    let q_rs = rs_model
                        .encode_late_ids(&q_ids, EncodeMode::Query, &mut ws_rs)
                        .expect("rs late q");
                    let d_rs = rs_model
                        .encode_late_ids(&d_ids, EncodeMode::Document, &mut ws_rs)
                        .expect("rs late d");
                    let q_py = py_model
                        .encode_late_ids(&q_ids, EncodeMode::Query, &mut ws_py)
                        .expect("py late q");
                    let d_py = py_model
                        .encode_late_ids(&d_ids, EncodeMode::Document, &mut ws_py)
                        .expect("py late d");
                    let maxsim = |q: &crate::model::MultiVec, d: &crate::model::MultiVec| -> f32 {
                        let dim = q.dim;
                        let mut total = 0.0f32;
                        for q_row in q.data.chunks_exact(dim) {
                            let mut best = f32::NEG_INFINITY;
                            for d_row in d.data.chunks_exact(dim) {
                                let dot: f32 =
                                    q_row.iter().zip(d_row.iter()).map(|(a, b)| a * b).sum();
                                if dot > best {
                                    best = dot;
                                }
                            }
                            total += best;
                        }
                        total
                    };
                    let score_rs = maxsim(&q_rs, &d_rs);
                    let score_py = maxsim(&q_py, &d_py);
                    let diff = (score_rs - score_py).abs();
                    eprintln!(
                        "[parity] late-xs MaxSim rs={score_rs:.6} py={score_py:.6} diff={diff:.6e}"
                    );
                    assert!(
                        diff < 1e-4,
                        "late MaxSim mismatch: rs={score_rs} vs py={score_py} (diff={diff})"
                    );
                }
                _ => {}
            }
        }

        let _ = fs::remove_dir_all(&out_dir);
    }
}
