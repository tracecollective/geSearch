//! Core indexing and gestalt query execution engine wiring `racine-cpu` into `gesearch-index`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use gesearch_index::{
    Bm25Index, Bm25Scratch, ChunkMeta, DenseEncoder, DenseScratch, DenseSegmentReader,
    DenseSegmentWriter, FileStructure, Lane, LaneMask, LateEncoder, LateScratch, LateSegmentReader,
    LateSegmentWriter, LegInput, MultiVec, ScoredDoc, SparseEncoder, SparseScratch,
    SparseSegmentReader, SparseSegmentWriter, SparseVec, StructuralGraph, active_backend,
    apply_prior_multiplier, cap_per_file, chunk_text, extract_file_structure, fsearch_bridge,
    path_prior_multiplier, rrf_fuse, walk_eligible_files, walk_memory_files,
};
use racine_cpu::{RacineModel, RacineTokenizer};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::cards::{
    DEFAULT_CARD_LINES, SourceCard, build_source_card_for_query, extract_query_terms,
    pack_hits_to_token_budget,
};

fn default_profile_str() -> String {
    RacineProfile::Fast.as_str().to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexManifest {
    pub root: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub memory_dir: Option<String>,
    #[serde(default = "default_profile_str")]
    pub profile: String,
    pub files: usize,
    pub chunks: usize,
    pub has_sparse: bool,
    pub has_dense: bool,
    pub has_late: bool,
    #[serde(default)]
    pub has_graph: bool,
    pub sparse_vocab: usize,
    pub dense_dim: usize,
    pub late_dim: usize,
    pub lane_counts: BTreeMap<String, usize>,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexReport {
    pub index_dir: String,
    pub manifest: IndexManifest,
    pub timing_ms: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryHitJson {
    pub doc_id: u32,
    pub relpath: String,
    pub lane: String,
    pub language: String,
    pub line_start: u32,
    pub line_end: u32,
    pub symbol: String,
    pub heading: String,
    pub score: f32,
    pub why: BTreeMap<String, usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub card: Option<SourceCard>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryResponse {
    pub query: String,
    pub backend: String,
    pub files: Vec<String>,
    pub hits: Vec<QueryHitJson>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed_tokens: Option<usize>,
    pub timing_ms: BTreeMap<String, f64>,
}

fn default_card_lines() -> usize {
    DEFAULT_CARD_LINES
}

fn default_true() -> bool {
    true
}

/// Two-tier Racine late-interaction reranker preset.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum RacineProfile {
    /// Fast 7-layer / 64-d `late-xs.racine` (~14.9 ms p50, 0.432 MRR, 459x faster than ModernBERT ONNX).
    #[default]
    Fast,
    /// Full 149M `linkup-racine-late` (`late.racine` / `linkup-racine-late.racine`, ~78.9 ms p50, 0.455 MRR / 0.305 nDCG@5).
    Accurate,
}

impl RacineProfile {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Accurate => "accurate",
        }
    }

    /// Candidate filenames searched inside `models_dir` for this profile's late-interaction model.
    #[inline]
    pub fn late_model_candidates(self) -> &'static [&'static str] {
        match self {
            Self::Fast => &["late-xs.racine"],
            Self::Accurate => &[
                "late.racine",
                "linkup-racine-late.racine",
                "racine-late-full.racine",
            ],
        }
    }
}

/// Resolve the Racine models directory from `--models-dir`, `$GESEARCH_MODELS_DIR`,
/// `$RACINE_MODELS_DIR`, standard XDG cache (`$XDG_CACHE_HOME/gesearch/models`
/// or `~/.cache/gesearch/models`), or local checkouts.
pub fn resolve_models_dir(explicit: Option<PathBuf>) -> PathBuf {
    if let Some(p) = explicit {
        return p;
    }
    for var in ["GESEARCH_MODELS_DIR", "RACINE_MODELS_DIR"] {
        if let Ok(env_p) = std::env::var(var)
            && !env_p.is_empty()
        {
            return PathBuf::from(env_p);
        }
    }
    let xdg_gesearch = std::env::var("XDG_CACHE_HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|c| PathBuf::from(c).join("gesearch/models"));
    if let Some(ref p) = xdg_gesearch
        && p.join("tokenizer.ractok").exists()
    {
        return p.clone();
    }
    let home_gesearch = std::env::var("HOME")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|h| PathBuf::from(h).join(".cache/gesearch/models"));
    if let Some(ref p) = home_gesearch
        && p.join("tokenizer.ractok").exists()
    {
        return p.clone();
    }
    // Local checkout fallbacks
    for rel in [
        "models",
        "crates/racine-cpu/exported",
        "racine-cpu/exported",
    ] {
        let p = PathBuf::from(rel);
        if p.join("tokenizer.ractok").exists() {
            return p;
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            for sub in [
                "models",
                "crates/racine-cpu/exported",
                "racine-cpu/exported",
            ] {
                let candidate = ancestor.join(sub);
                if candidate.join("tokenizer.ractok").exists() {
                    return candidate;
                }
            }
        }
    }
    xdg_gesearch
        .or(home_gesearch)
        .unwrap_or_else(|| PathBuf::from("models"))
}

/// Resolve the late-interaction `.racine` model file for `profile` inside `models_dir`.
pub fn resolve_late_model_path(models_dir: &Path, profile: RacineProfile) -> Option<PathBuf> {
    for name in profile.late_model_candidates() {
        let p = models_dir.join(name);
        if p.exists() {
            return Some(p);
        }
    }
    None
}

/// Format a clear, actionable error when `accurate` weights are requested but not yet present.
pub fn missing_accurate_model_error(models_dir: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "Racine `accurate` profile weights not found in {} (looked for: {}).\n\
         Export the full 149M `Linkup-Platform/linkup-racine-late` model to `{}` \
         (e.g. via `crates/racine-cpu/tools/export_racine.py`) or set `--models-dir` / `$GESEARCH_MODELS_DIR`.\n\
         To use the fast 33 MiB tier instead, omit `--profile` or pass `--profile fast` (`late-xs.racine`).",
        models_dir.display(),
        RacineProfile::Accurate.late_model_candidates().join(", "),
        models_dir.join("late.racine").display(),
    )
}

/// How Stage-2 MaxSim late-interaction reranking combines with Stage-1 RRF ranks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum RerankMode {
    /// Replace Stage-1 RRF scores with Stage-2 MaxSim scores.
    Replace,
    /// Fuse Stage-2 MaxSim rank with Stage-1 RRF rank via RRF (k=60) so exact lexical hits are never demoted.
    #[default]
    RrfBlend,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueryParams {
    pub query: String,
    pub lane: String,
    pub legs: Vec<String>,
    pub rerank: bool,
    #[serde(default)]
    pub rerank_mode: RerankMode,
    #[serde(default)]
    pub profile: RacineProfile,
    pub top_k: usize,
    pub per_file: usize,
    #[serde(default)]
    pub cards: bool,
    #[serde(default = "default_card_lines")]
    pub card_lines: usize,
    #[serde(default)]
    pub token_budget: Option<usize>,
    #[serde(default)]
    pub no_omit_hints: bool,
    #[serde(default = "default_true")]
    pub expand_1hop: bool,
}

pub struct LoadedModels {
    pub profile: RacineProfile,
    pub sparse: Option<RacineModel>,
    pub dense: Option<RacineModel>,
    pub late: Option<RacineModel>,
}

impl std::fmt::Debug for LoadedModels {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedModels")
            .field("profile", &self.profile)
            .field("has_sparse", &self.sparse.is_some())
            .field("has_dense", &self.dense.is_some())
            .field("has_late", &self.late.is_some())
            .finish()
    }
}

impl LoadedModels {
    pub fn load(
        models_dir: &Path,
        profile: RacineProfile,
        need_sparse: bool,
        need_dense: bool,
        need_late: bool,
    ) -> Result<Self> {
        if !need_sparse && !need_dense && !need_late {
            return Ok(Self {
                profile,
                sparse: None,
                dense: None,
                late: None,
            });
        }
        let tok_path = models_dir.join("tokenizer.ractok");
        let tokenizer = Arc::new(
            RacineTokenizer::load(&tok_path)
                .with_context(|| format!("failed to load tokenizer at {}", tok_path.display()))?,
        );
        let sparse = if need_sparse {
            let p = models_dir.join("sparse-xs.racine");
            if p.exists() {
                Some(RacineModel::load(&p, Arc::clone(&tokenizer))?)
            } else {
                None
            }
        } else {
            None
        };
        let dense = if need_dense {
            let p = models_dir.join("dense-xs.racine");
            if p.exists() {
                Some(RacineModel::load(&p, Arc::clone(&tokenizer))?)
            } else {
                None
            }
        } else {
            None
        };
        let late = if need_late {
            match resolve_late_model_path(models_dir, profile) {
                Some(p) => Some(RacineModel::load(&p, Arc::clone(&tokenizer))?),
                None if profile == RacineProfile::Accurate => {
                    return Err(missing_accurate_model_error(models_dir));
                }
                None => None,
            }
        } else {
            None
        };
        Ok(Self {
            profile,
            sparse,
            dense,
            late,
        })
    }
}

#[derive(Debug)]
pub struct LoadedIndex {
    pub manifest: IndexManifest,
    pub chunks: Vec<ChunkMeta>,
    pub by_relpath: HashMap<String, Vec<u32>>,
    /// Inverted lowercase symbol -> deduped `doc_id`s for O(1) IDF-gated exact symbol lookup.
    pub symbol_index: HashMap<String, Vec<u32>>,
    pub bm25: Bm25Index,
    pub sparse: Option<SparseSegmentReader>,
    pub dense: Option<DenseSegmentReader>,
    pub late: Option<LateSegmentReader>,
    pub graph: Option<StructuralGraph>,
}

/// Build an inverted lowercase symbol map from chunk metadata (handles comma-separated coalesced symbols).
pub fn build_symbol_index(chunks: &[ChunkMeta]) -> HashMap<String, Vec<u32>> {
    let mut symbol_index: HashMap<String, Vec<u32>> = HashMap::new();
    for c in chunks {
        if c.symbol.is_empty() {
            continue;
        }
        for sym in c.symbol.split(", ") {
            let trimmed = sym.trim();
            if trimmed.len() < 3 {
                continue;
            }
            let key = trimmed.to_ascii_lowercase();
            let entry = symbol_index.entry(key).or_default();
            if entry.last() != Some(&c.doc_id) {
                entry.push(c.doc_id);
            }
        }
    }
    symbol_index
}

impl LoadedIndex {
    pub fn open(index_dir: &Path) -> Result<Self> {
        let manifest: IndexManifest = serde_json::from_reader(BufReader::new(
            File::open(index_dir.join("manifest.json"))
                .with_context(|| format!("missing manifest.json in {}", index_dir.display()))?,
        ))?;
        let chunks: Vec<ChunkMeta> =
            serde_json::from_reader(BufReader::new(File::open(index_dir.join("chunks.json"))?))?;
        let mut by_relpath: HashMap<String, Vec<u32>> = HashMap::new();
        for c in &chunks {
            by_relpath
                .entry(c.relpath.clone())
                .or_default()
                .push(c.doc_id);
        }
        let symbol_index = build_symbol_index(&chunks);
        let bm25 = Bm25Index::load_json(&index_dir.join("bm25.json"))?;
        let sparse_path = index_dir.join("sparse.hseg");
        let sparse = if sparse_path.exists() {
            Some(SparseSegmentReader::open(&sparse_path)?)
        } else {
            None
        };
        let dense_path = index_dir.join("dense.hseg");
        let dense = if dense_path.exists() {
            Some(DenseSegmentReader::open(&dense_path)?)
        } else {
            None
        };
        let late_path = index_dir.join("late.hseg");
        let late = if late_path.exists() {
            Some(LateSegmentReader::open(&late_path)?)
        } else {
            None
        };
        let graph_path = index_dir.join("graph.json");
        let graph = if graph_path.exists() {
            Some(StructuralGraph::load_json(&graph_path)?)
        } else {
            None
        };
        Ok(Self {
            manifest,
            chunks,
            by_relpath,
            symbol_index,
            bm25,
            sparse,
            dense,
            late,
            graph,
        })
    }
}

/// Build a complete hybrid `.hseg` + BM25 index for `root` using `racine-cpu`.
#[allow(clippy::too_many_arguments)]
pub fn build_index(
    root: &Path,
    index_dir: &Path,
    models_dir: &Path,
    memory_dir: Option<&Path>,
    profile: RacineProfile,
    lane_mask: LaneMask,
    include_sparse: bool,
    include_dense: bool,
    include_late: bool,
) -> Result<IndexReport> {
    let t_total = Instant::now();
    std::fs::create_dir_all(index_dir)?;
    let mut timing_ms = BTreeMap::new();

    // 1. Walk + parallel structural chunking
    let t0 = Instant::now();
    let files = walk_eligible_files(root);
    let mut filtered_files: Vec<_> = files
        .into_iter()
        .filter(|(_, _, lane, _)| lane_mask.allows_u8(*lane as u8))
        .collect();

    let mut canonical_memory_dir: Option<String> = None;
    if let Some(mdir) = memory_dir {
        let mdir_canon = mdir.canonicalize().unwrap_or_else(|_| mdir.to_path_buf());
        canonical_memory_dir = Some(mdir_canon.to_string_lossy().into_owned());
        if lane_mask.allows_u8(Lane::Trace as u8) {
            let mut seen: HashSet<PathBuf> = filtered_files
                .iter()
                .map(|(p, _, _, _)| p.canonicalize().unwrap_or_else(|_| p.clone()))
                .collect();
            for (abs, rel, lane, lang) in walk_memory_files(&mdir_canon, "memory") {
                let canon = abs.canonicalize().unwrap_or_else(|_| abs.clone());
                if seen.insert(canon) {
                    filtered_files.push((abs, rel, lane, lang));
                }
            }
            filtered_files.sort_unstable_by(|a, b| a.1.cmp(&b.1));
        }
    }
    let n_files = filtered_files.len();

    let per_file_out: Vec<(Vec<gesearch_index::ChunkUnit>, FileStructure)> = filtered_files
        .par_iter()
        .filter_map(|(abs_path, relpath, lane, lang)| {
            let content = std::fs::read_to_string(abs_path).ok()?;
            let units = chunk_text(relpath, *lane, lang, &content);
            let fstruct = extract_file_structure(relpath, *lane, lang, &content);
            Some((units, fstruct))
        })
        .collect();

    let mut chunks = Vec::new();
    let mut file_structures = Vec::with_capacity(per_file_out.len());
    let mut bm25_texts = Vec::new();
    let mut embed_texts = Vec::new();
    let mut doc_lanes = Vec::new();
    let mut lane_counts: BTreeMap<String, usize> = BTreeMap::new();
    for (file_chunks, fstruct) in per_file_out {
        file_structures.push(fstruct);
        for mut unit in file_chunks {
            let doc_id = chunks.len() as u32;
            unit.meta.doc_id = doc_id;
            *lane_counts
                .entry(unit.meta.lane.as_str().to_string())
                .or_insert(0) += 1;
            doc_lanes.push(unit.meta.lane as u8);
            bm25_texts.push(unit.text);
            embed_texts.push(unit.embed_text);
            chunks.push(unit.meta);
        }
    }
    timing_ms.insert(
        "walk_and_chunk".to_string(),
        t0.elapsed().as_secs_f64() * 1000.0,
    );

    // 1b. Build static 1-hop import + rare-symbol call graph (cg_1hop + impl_to_tests)
    let t_gr = Instant::now();
    let graph = StructuralGraph::build(&file_structures);
    graph.save_json(&index_dir.join("graph.json"))?;
    let has_graph = true;
    timing_ms.insert(
        "graph_build".to_string(),
        t_gr.elapsed().as_secs_f64() * 1000.0,
    );

    let bm25_refs: Vec<&str> = bm25_texts.iter().map(String::as_str).collect();
    let text_refs: Vec<&str> = embed_texts.iter().map(String::as_str).collect();

    // 2. Build BM25+ index over full chunk text (100% lexical recall)
    let t_bm = Instant::now();
    let bm25 = Bm25Index::build(&bm25_refs, &doc_lanes);
    bm25.save_json(&index_dir.join("bm25.json"))?;
    timing_ms.insert(
        "bm25_build".to_string(),
        t_bm.elapsed().as_secs_f64() * 1000.0,
    );

    // 3. Load racine-cpu models
    let t_load = Instant::now();
    let models = LoadedModels::load(
        models_dir,
        profile,
        include_sparse,
        include_dense,
        include_late,
    )?;
    timing_ms.insert(
        "model_load".to_string(),
        t_load.elapsed().as_secs_f64() * 1000.0,
    );

    // 4. Encode Sparse + write sparse.hseg
    let mut sparse_vocab = 0usize;
    let mut has_sparse = false;
    if let Some(ref sp_model) = models.sparse {
        let t_sp = Instant::now();
        let sp_vecs = SparseEncoder::encode_docs(sp_model, &text_refs)
            .map_err(|e| anyhow::anyhow!("sparse encode failed: {e}"))?;
        timing_ms.insert(
            "sparse_encode".to_string(),
            t_sp.elapsed().as_secs_f64() * 1000.0,
        );
        let t_w = Instant::now();
        sparse_vocab = SparseEncoder::vocab_size(sp_model);
        SparseSegmentWriter::write(
            &index_dir.join("sparse.hseg"),
            sparse_vocab,
            &sp_vecs,
            &doc_lanes,
        )?;
        timing_ms.insert(
            "sparse_write_hseg".to_string(),
            t_w.elapsed().as_secs_f64() * 1000.0,
        );
        has_sparse = true;
    }

    // 5. Encode Dense + write dense.hseg
    let mut dense_dim = 0usize;
    let mut has_dense = false;
    if let Some(ref dn_model) = models.dense {
        let t_dn = Instant::now();
        let dn_vecs = DenseEncoder::encode_docs(dn_model, &text_refs)
            .map_err(|e| anyhow::anyhow!("dense encode failed: {e}"))?;
        timing_ms.insert(
            "dense_encode".to_string(),
            t_dn.elapsed().as_secs_f64() * 1000.0,
        );
        let t_w = Instant::now();
        dense_dim = DenseEncoder::dim(dn_model);
        let mut flat = Vec::with_capacity(dn_vecs.len() * dense_dim);
        for v in dn_vecs {
            flat.extend_from_slice(&v);
        }
        DenseSegmentWriter::write(&index_dir.join("dense.hseg"), dense_dim, &flat, &doc_lanes)?;
        timing_ms.insert(
            "dense_write_hseg".to_string(),
            t_w.elapsed().as_secs_f64() * 1000.0,
        );
        has_dense = true;
    }

    // 6. Encode Late + write late.hseg (optional)
    let mut late_dim = 0usize;
    let mut has_late = false;
    if let Some(ref lt_model) = models.late {
        let t_lt = Instant::now();
        let lt_vecs = LateEncoder::encode_docs(lt_model, &text_refs)
            .map_err(|e| anyhow::anyhow!("late encode failed: {e}"))?;
        timing_ms.insert(
            "late_encode".to_string(),
            t_lt.elapsed().as_secs_f64() * 1000.0,
        );
        let t_w = Instant::now();
        late_dim = LateEncoder::dim(lt_model);
        LateSegmentWriter::write(&index_dir.join("late.hseg"), late_dim, &lt_vecs)?;
        timing_ms.insert(
            "late_write_hseg".to_string(),
            t_w.elapsed().as_secs_f64() * 1000.0,
        );
        has_late = true;
    }

    // 7. Write chunks.json + manifest.json
    let chunks_file = File::create(index_dir.join("chunks.json"))?;
    serde_json::to_writer(BufWriter::with_capacity(256 * 1024, chunks_file), &chunks)?;

    let manifest = IndexManifest {
        root: root.to_string_lossy().into_owned(),
        memory_dir: canonical_memory_dir,
        profile: profile.as_str().to_string(),
        files: n_files,
        chunks: chunks.len(),
        has_sparse,
        has_dense,
        has_late,
        has_graph,
        sparse_vocab,
        dense_dim,
        late_dim,
        lane_counts,
        backend: active_backend().as_str().to_string(),
    };
    let man_file = File::create(index_dir.join("manifest.json"))?;
    serde_json::to_writer_pretty(BufWriter::new(man_file), &manifest)?;

    timing_ms.insert(
        "total".to_string(),
        t_total.elapsed().as_secs_f64() * 1000.0,
    );

    Ok(IndexReport {
        index_dir: index_dir.to_string_lossy().into_owned(),
        manifest,
        timing_ms,
    })
}

/// Run a full gestalt hybrid search query with parallel query encoding,
/// multi-leg retrieval, transparent RRF provenance, and AVX-512 VNNI MaxSim reranking.
pub fn run_gestalt_query(
    index: &LoadedIndex,
    models: &LoadedModels,
    params: &QueryParams,
) -> Result<QueryResponse> {
    let t_total = Instant::now();
    let mut timing_ms = BTreeMap::new();
    let lane_mask = LaneMask::parse(&params.lane);
    let stage1_k = (params.top_k * 6).max(60);

    let want_bm25 = params.legs.iter().any(|l| l == "bm25" || l == "lex");
    let want_sparse = params.legs.iter().any(|l| l == "sparse")
        && index.sparse.is_some()
        && models.sparse.is_some();
    let want_dense =
        params.legs.iter().any(|l| l == "dense") && index.dense.is_some() && models.dense.is_some();
    let want_exact = params.legs.iter().any(|l| l == "exact" || l == "fsearch");
    let want_rerank = params.rerank && index.late.is_some() && models.late.is_some();

    // 1. Parallel query encoding across active neural encoders + BM25 + exact fsearch!
    let t_enc = Instant::now();
    let (q_sparse, q_dense, q_late, bm25_hits, (exact_hits, exact_weight)) =
        std::thread::scope(|s| {
            let h_sp = s.spawn(|| -> Option<SparseVec> {
                if !want_sparse {
                    return None;
                }
                models
                    .sparse
                    .as_ref()
                    .and_then(|m| SparseEncoder::encode_query(m, &params.query).ok())
            });
            let h_dn = s.spawn(|| -> Option<Vec<f32>> {
                if !want_dense {
                    return None;
                }
                models
                    .dense
                    .as_ref()
                    .and_then(|m| DenseEncoder::encode_query(m, &params.query).ok())
            });
            let h_lt = s.spawn(|| -> Option<MultiVec> {
                if !want_rerank {
                    return None;
                }
                models
                    .late
                    .as_ref()
                    .and_then(|m| LateEncoder::encode_query(m, &params.query).ok())
            });
            let h_bm = s.spawn(|| -> Vec<ScoredDoc> {
                if !want_bm25 {
                    return Vec::new();
                }
                let mut sc = Bm25Scratch::default();
                index
                    .bm25
                    .search(&params.query, stage1_k, lane_mask, &mut sc)
            });
            let h_ex = s.spawn(|| -> (Vec<ScoredDoc>, f32) {
                if !want_exact {
                    return (Vec::new(), 0.0);
                }
                run_exact_leg(index, &params.query, lane_mask, 40)
            });
            (
                h_sp.join().ok().flatten(),
                h_dn.join().ok().flatten(),
                h_lt.join().ok().flatten(),
                h_bm.join().unwrap_or_default(),
                h_ex.join().unwrap_or_else(|_| (Vec::new(), 0.0)),
            )
        });
    timing_ms.insert(
        "parallel_encode_bm25_exact".to_string(),
        t_enc.elapsed().as_secs_f64() * 1000.0,
    );

    // 2. Sub-millisecond mmap retrieval legs
    let t_sp = Instant::now();
    let sparse_hits = match (index.sparse.as_ref(), q_sparse.as_ref()) {
        (Some(reader), Some(qv)) => {
            let mut sc = SparseScratch::default();
            reader.search_taat(qv, stage1_k, lane_mask, &mut sc)
        }
        _ => Vec::new(),
    };
    timing_ms.insert(
        "sparse_taat".to_string(),
        t_sp.elapsed().as_secs_f64() * 1000.0,
    );

    let t_dn = Instant::now();
    let dense_hits = match (index.dense.as_ref(), q_dense.as_ref()) {
        (Some(reader), Some(qv)) => {
            let mut sc = DenseScratch::default();
            reader.search_top_k(qv, stage1_k, lane_mask, &mut sc)
        }
        _ => Vec::new(),
    };
    timing_ms.insert(
        "dense_vnni".to_string(),
        t_dn.elapsed().as_secs_f64() * 1000.0,
    );

    // 3. Weighted RRF Fusion with transparent provenance
    let t_fuse = Instant::now();
    let mut leg_inputs = Vec::new();
    if !bm25_hits.is_empty() {
        leg_inputs.push(LegInput {
            name: "bm25",
            weight: 1.0,
            hits: &bm25_hits,
        });
    }
    if !sparse_hits.is_empty() {
        leg_inputs.push(LegInput {
            name: "sparse",
            weight: 1.2,
            hits: &sparse_hits,
        });
    }
    if !dense_hits.is_empty() {
        leg_inputs.push(LegInput {
            name: "dense",
            weight: 1.0,
            hits: &dense_hits,
        });
    }
    if !exact_hits.is_empty() && exact_weight > 0.0 {
        leg_inputs.push(LegInput {
            name: "exact",
            weight: exact_weight,
            hits: &exact_hits,
        });
    }
    let rerank_pool = (params.top_k * 4).max(40);
    let mut fused = rrf_fuse(&leg_inputs, 60.0, rerank_pool);
    apply_impl_prior_fused(&mut fused, &index.chunks, lane_mask);

    // 3b. Query-verified 1-hop static import/call/test graph expansion leg (cg_1hop)
    if params.expand_1hop
        && let Some(ref graph) = index.graph
        && !fused.is_empty()
    {
        let t_cg = Instant::now();
        let cg_hits = run_cg_1hop_leg(index, graph, &fused, &params.query, lane_mask, 12);
        if !cg_hits.is_empty() {
            leg_inputs.push(LegInput {
                name: "cg_1hop",
                weight: 0.30,
                hits: &cg_hits,
            });
            fused = rrf_fuse(&leg_inputs, 60.0, rerank_pool);
            apply_impl_prior_fused(&mut fused, &index.chunks, lane_mask);
        }
        timing_ms.insert(
            "cg_1hop_expand".to_string(),
            t_cg.elapsed().as_secs_f64() * 1000.0,
        );
    }
    timing_ms.insert(
        "rrf_fuse".to_string(),
        t_fuse.elapsed().as_secs_f64() * 1000.0,
    );

    // 4. Stage-2 AVX-512 VNNI MaxSim reranking over top-40
    if let (Some(late_reader), Some(qmv)) = (index.late.as_ref(), q_late.as_ref())
        && !fused.is_empty()
    {
        if qmv.dim != late_reader.dim() {
            bail!(
                "late-interaction dimension mismatch: index late.hseg has dim={} (profile={}) \
                 but active `--profile {}` model produced dim={}. \
                 Re-run with `--profile {}` or re-index with `--profile {}`.",
                late_reader.dim(),
                index.manifest.profile,
                models.profile.as_str(),
                qmv.dim,
                index.manifest.profile,
                models.profile.as_str(),
            );
        }
        let t_rr = Instant::now();
        let cand_ids: Vec<u32> = fused.iter().map(|h| h.doc_id).collect();
        let mut lsc = LateScratch::default();
        let reranked = late_reader.rerank_maxsim(qmv, &cand_ids, &mut lsc);
        fused = apply_late_rerank_mode(fused, reranked, params.rerank_mode);
        apply_impl_prior_fused(&mut fused, &index.chunks, lane_mask);
        timing_ms.insert(
            "late_maxsim_rerank".to_string(),
            t_rr.elapsed().as_secs_f64() * 1000.0,
        );
    }

    // 5. Per-file diversity cap + materialize JSON hits (with optional query-centered cards & budget packing)
    let compact_cards = params.token_budget.is_some();
    let candidate_cap = if params.token_budget.is_some() {
        params.top_k.max(20)
    } else {
        params.top_k
    };
    let capped = cap_per_file(fused, params.per_file, candidate_cap, |doc_id| {
        index
            .chunks
            .get(doc_id as usize)
            .map(|c| c.relpath.as_str())
            .unwrap_or("")
    });

    let root_path = Path::new(&index.manifest.root);
    let mem_path = index.manifest.memory_dir.as_deref().map(Path::new);
    let mut hits = Vec::with_capacity(capped.len());
    for h in capped {
        if let Some(c) = index.chunks.get(h.doc_id as usize) {
            let card = if params.cards {
                build_source_card_for_query(
                    root_path,
                    mem_path,
                    c,
                    params.card_lines,
                    &params.query,
                    compact_cards,
                    params.no_omit_hints,
                )
            } else {
                None
            };
            hits.push(QueryHitJson {
                doc_id: h.doc_id,
                relpath: c.relpath.clone(),
                lane: c.lane.as_str().to_string(),
                language: c.language.clone(),
                line_start: c.line_start,
                line_end: c.line_end,
                symbol: c.symbol.clone(),
                heading: c.heading.clone(),
                score: h.score,
                why: h.why,
                card,
            });
        }
    }

    let packed_tokens = if let Some(budget) = params.token_budget {
        let (packed, used) = pack_hits_to_token_budget(hits, budget);
        hits = packed;
        Some(used)
    } else {
        None
    };

    let mut files = Vec::new();
    for h in &hits {
        if !files.contains(&h.relpath) {
            files.push(h.relpath.clone());
        }
    }

    timing_ms.insert(
        "total".to_string(),
        t_total.elapsed().as_secs_f64() * 1000.0,
    );

    Ok(QueryResponse {
        query: params.query.clone(),
        backend: active_backend().as_str().to_string(),
        files,
        hits,
        packed_tokens,
        timing_ms,
    })
}

/// Exact identifier leg: O(1) inverted symbol lookup with DF cap + IDF weighting.
///
/// Returns `(hits, calibrated_rrf_weight)` where `calibrated_rrf_weight` is `1.1` only
/// when at least one rare symbol (`df <= 5`) matched, and `0.6` for moderate-DF symbols.
pub fn run_exact_leg(
    index: &LoadedIndex,
    query: &str,
    lane_mask: LaneMask,
    k: usize,
) -> (Vec<ScoredDoc>, f32) {
    let idents = fsearch_bridge::extract_identifiers(query);
    if idents.is_empty() {
        return (Vec::new(), 0.0);
    }
    let n_chunks = index.chunks.len().max(1);
    let df_cap = ((n_chunks as f32) * 0.005).ceil().clamp(20.0, 80.0) as usize;

    let mut scores: HashMap<u32, f32> = HashMap::new();
    let mut matched_rare = false;

    // O(1) inverted symbol table match with DF cap + IDF weighting (zero linear scan, zero substring fallback)
    for ident in &idents {
        let leaf = ident.rsplit('.').next().unwrap_or(ident.as_str());
        if fsearch_bridge::is_generic_identifier(leaf) {
            continue;
        }
        let key = leaf.to_ascii_lowercase();
        if let Some(doc_ids) = index.symbol_index.get(&key) {
            let df = doc_ids.len();
            if df == 0 || df > df_cap {
                continue;
            }
            if df <= 5 {
                matched_rare = true;
            }
            let idf = ((n_chunks as f32 + 1.0) / (df as f32 + 1.0)).ln().max(0.5);
            let boost = 3.0 * idf;
            for &doc_id in doc_ids {
                if let Some(c) = index.chunks.get(doc_id as usize)
                    && lane_mask.allows_u8(c.lane as u8)
                {
                    *scores.entry(doc_id).or_insert(0.0) += boost;
                }
            }
        }
    }

    if scores.is_empty() {
        return (Vec::new(), 0.0);
    }

    let mut out: Vec<ScoredDoc> = scores
        .into_iter()
        .map(|(doc_id, score)| ScoredDoc { doc_id, score })
        .collect();
    out.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    out.truncate(k);
    let rrf_weight = if matched_rare { 1.1 } else { 0.6 };
    (out, rrf_weight)
}

/// Query-verified 1-hop static import/call/test graph expansion leg (`cg_1hop`).
///
/// Expands the top-4 Stage-1 seed files along `cg_1hop` + `impl_to_tests`, verifies each
/// neighbor's chunks against the query via fast in-memory BM25 subset scoring (requiring
/// `>= 2` matched query terms when the query has >= 2 terms), and returns the best verified
/// chunk per neighbor file.
pub fn run_cg_1hop_leg(
    index: &LoadedIndex,
    graph: &StructuralGraph,
    stage1_fused: &[gesearch_index::FusedHit],
    query: &str,
    lane_mask: LaneMask,
    k: usize,
) -> Vec<ScoredDoc> {
    let mut seed_files: Vec<String> = Vec::with_capacity(4);
    for h in stage1_fused {
        if let Some(c) = index.chunks.get(h.doc_id as usize)
            && !seed_files.contains(&c.relpath)
        {
            seed_files.push(c.relpath.clone());
            if seed_files.len() >= 4 {
                break;
            }
        }
    }
    if seed_files.is_empty() {
        return Vec::new();
    }

    let mut neighbor_weights: HashMap<String, f32> = HashMap::new();
    for (nb, w) in graph.expand_cg_1hop(&seed_files, 16, true) {
        *neighbor_weights.entry(nb).or_insert(0.0) += w;
    }
    if lane_mask.allows_u8(Lane::Test as u8) {
        for (tf, w) in graph.expand_impl_to_tests(&seed_files, 6, true) {
            *neighbor_weights.entry(tf).or_insert(0.0) += w * 0.8;
        }
    }
    if neighbor_weights.is_empty() {
        return Vec::new();
    }

    let q_terms = extract_query_terms(query);
    let min_matched = if q_terms.len() >= 2 { 2 } else { 1 };

    let mut scored: Vec<ScoredDoc> = Vec::new();
    for (nb_rel, g_weight) in neighbor_weights {
        let Some(doc_ids) = index.by_relpath.get(&nb_rel) else {
            continue;
        };
        let chunk_scores = index.bm25.score_subset(query, doc_ids, lane_mask);
        let best = chunk_scores
            .into_iter()
            .filter(|&(_, _, matched)| matched >= min_matched)
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
        if let Some((doc_id, bm25_sc, _matched)) = best {
            let combined = bm25_sc * (1.0 + g_weight.ln_1p());
            scored.push(ScoredDoc {
                doc_id,
                score: combined,
            });
        }
    }
    scored.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    scored.truncate(k);
    scored
}

/// Parallel batch query execution across multiple sub-queries.
pub fn run_batch_queries(
    index: &LoadedIndex,
    models: &LoadedModels,
    queries: &[QueryParams],
) -> Vec<Result<QueryResponse>> {
    queries
        .par_iter()
        .map(|p| run_gestalt_query(index, models, p))
        .collect()
}

/// Combine Stage-1 RRF hits with Stage-2 MaxSim reranked hits according to `mode`.
pub fn apply_late_rerank_mode(
    stage1: Vec<gesearch_index::FusedHit>,
    reranked: Vec<ScoredDoc>,
    mode: RerankMode,
) -> Vec<gesearch_index::FusedHit> {
    match mode {
        RerankMode::Replace => {
            let mut why_map: HashMap<u32, BTreeMap<String, usize>> =
                stage1.into_iter().map(|h| (h.doc_id, h.why)).collect();
            reranked
                .into_iter()
                .enumerate()
                .map(|(rank_idx, sd)| {
                    let mut why = why_map.remove(&sd.doc_id).unwrap_or_default();
                    why.insert("late_rerank".to_string(), rank_idx + 1);
                    gesearch_index::FusedHit {
                        doc_id: sd.doc_id,
                        score: sd.score,
                        why,
                    }
                })
                .collect()
        }
        RerankMode::RrfBlend => {
            const RRF_K: f32 = 60.0;
            let mut late_ranks: HashMap<u32, usize> = HashMap::with_capacity(reranked.len());
            for (idx, sd) in reranked.iter().enumerate() {
                late_ranks.insert(sd.doc_id, idx + 1);
            }
            let fallback_rank = reranked.len() + 1;
            let mut blended: Vec<gesearch_index::FusedHit> = stage1
                .into_iter()
                .enumerate()
                .map(|(s1_idx, mut h)| {
                    let s1_rank = s1_idx + 1;
                    let l_rank = late_ranks.get(&h.doc_id).copied().unwrap_or(fallback_rank);
                    let score = 1.0 / (RRF_K + s1_rank as f32) + 1.0 / (RRF_K + l_rank as f32);
                    h.why.insert("stage1_rrf".to_string(), s1_rank);
                    h.why.insert("late_rerank".to_string(), l_rank);
                    h.score = score;
                    h
                })
                .collect();
            blended.sort_unstable_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| a.doc_id.cmp(&b.doc_id))
            });
            blended
        }
    }
}

fn apply_impl_prior_fused(
    hits: &mut [gesearch_index::FusedHit],
    chunks: &[ChunkMeta],
    lane_mask: LaneMask,
) {
    for h in hits.iter_mut() {
        if let Some(c) = chunks.get(h.doc_id as usize) {
            let mult = path_prior_multiplier(&c.relpath, c.lane, lane_mask);
            h.score = apply_prior_multiplier(h.score, mult);
        }
    }
    hits.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
}

/// Run a standalone BM25+ query with implementation-over-test/mock ranking boost
/// and optional inline source cards.
#[allow(clippy::too_many_arguments)]
pub fn run_bm25_query(
    index: &LoadedIndex,
    query: &str,
    lane: &str,
    top_k: usize,
    cards: bool,
    card_lines: usize,
    token_budget: Option<usize>,
    no_omit_hints: bool,
) -> QueryResponse {
    let t0 = Instant::now();
    let lane_mask = LaneMask::parse(lane);
    let candidate_cap = if token_budget.is_some() {
        top_k.max(20)
    } else {
        top_k
    };
    let fetch_k = (candidate_cap * 3).max(30);
    let mut sc = Bm25Scratch::default();
    let mut hits = index.bm25.search(query, fetch_k, lane_mask, &mut sc);
    for h in &mut hits {
        if let Some(c) = index.chunks.get(h.doc_id as usize) {
            let mult = path_prior_multiplier(&c.relpath, c.lane, lane_mask);
            h.score = apply_prior_multiplier(h.score, mult);
        }
    }
    hits.sort_unstable_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
    });
    hits.truncate(candidate_cap);
    format_single_leg_hits_with_cards(
        index,
        "bm25",
        &hits,
        query,
        t0.elapsed().as_secs_f64() * 1000.0,
        cards,
        card_lines,
        token_budget,
        no_omit_hints,
    )
}

pub fn format_single_leg_hits(
    index: &LoadedIndex,
    leg_name: &str,
    hits: &[ScoredDoc],
    query: &str,
    elapsed_ms: f64,
) -> QueryResponse {
    format_single_leg_hits_with_cards(
        index,
        leg_name,
        hits,
        query,
        elapsed_ms,
        false,
        DEFAULT_CARD_LINES,
        None,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn format_single_leg_hits_with_cards(
    index: &LoadedIndex,
    leg_name: &str,
    hits: &[ScoredDoc],
    query: &str,
    elapsed_ms: f64,
    cards: bool,
    card_lines: usize,
    token_budget: Option<usize>,
    no_omit_hints: bool,
) -> QueryResponse {
    let root_path = Path::new(&index.manifest.root);
    let mem_path = index.manifest.memory_dir.as_deref().map(Path::new);
    let compact = token_budget.is_some();
    let mut out = Vec::with_capacity(hits.len());
    for (idx, h) in hits.iter().enumerate() {
        if let Some(c) = index.chunks.get(h.doc_id as usize) {
            let mut why = BTreeMap::new();
            why.insert(leg_name.to_string(), idx + 1);
            let card = if cards {
                build_source_card_for_query(
                    root_path,
                    mem_path,
                    c,
                    card_lines,
                    query,
                    compact,
                    no_omit_hints,
                )
            } else {
                None
            };
            out.push(QueryHitJson {
                doc_id: h.doc_id,
                relpath: c.relpath.clone(),
                lane: c.lane.as_str().to_string(),
                language: c.language.clone(),
                line_start: c.line_start,
                line_end: c.line_end,
                symbol: c.symbol.clone(),
                heading: c.heading.clone(),
                score: h.score,
                why,
                card,
            });
        }
    }
    let packed_tokens = if let Some(budget) = token_budget {
        let (packed, used) = pack_hits_to_token_budget(out, budget);
        out = packed;
        Some(used)
    } else {
        None
    };
    let mut files = Vec::new();
    for h in &out {
        if !files.contains(&h.relpath) {
            files.push(h.relpath.clone());
        }
    }
    let mut timing_ms = BTreeMap::new();
    timing_ms.insert(leg_name.to_string(), elapsed_ms);
    timing_ms.insert("total".to_string(), elapsed_ms);
    QueryResponse {
        query: query.to_string(),
        backend: active_backend().as_str().to_string(),
        files,
        hits: out,
        packed_tokens,
        timing_ms,
    }
}
