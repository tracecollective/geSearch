//! CLI utility for `racine-cpu`:
//!   - `dump-parity`: emit tokenizer IDs and Sparse/Dense/Late encodings as JSON for PyTorch parity tests
//!   - `bench-corpus`: end-to-end indexing benchmark on a directory (e.g. `graphify` corpus)

use anyhow::{Context, Result};
use racine_cpu::{
    EncodeMode, RacineModel, RacineTokenizer, WeightMode, default_weight_mode, int8_backend,
    trim_heap,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Deserialize)]
struct ParityInput {
    queries: Vec<String>,
    documents: Vec<String>,
    max_length: Option<usize>,
}

#[derive(Serialize)]
struct SparseOut {
    ids: Vec<u32>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

#[derive(Serialize)]
struct DenseOut {
    ids: Vec<u32>,
    vec: Vec<f32>,
}

#[derive(Serialize)]
struct LateOut {
    ids: Vec<u32>,
    n_tokens: usize,
    dim: usize,
    data: Vec<f32>,
}

#[derive(Serialize)]
struct ParityOutput {
    backend: String,
    weight_mode: String,
    sparse_queries: Vec<SparseOut>,
    sparse_docs: Vec<SparseOut>,
    dense_queries: Vec<DenseOut>,
    dense_docs: Vec<DenseOut>,
    late_queries: Vec<LateOut>,
    late_docs: Vec<LateOut>,
}

fn collect_code_files(root: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(root) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).collect();
    entries.sort();
    for p in entries {
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name.starts_with('.')
            || name == "__pycache__"
            || name == "node_modules"
            || name == "target"
        {
            continue;
        }
        if p.is_dir() {
            collect_code_files(&p, out);
        } else if p.is_file() {
            out.push(p);
        }
    }
}

/// Simple deterministic line-window code chunker (~40 lines / ~1200 chars with header)
/// used for standalone `bench-corpus` when no external chunk list JSON is provided.
fn chunk_file(root: &Path, path: &Path, max_chars: usize) -> Vec<String> {
    let Ok(raw) = fs::read(path) else {
        return Vec::new();
    };
    // Skip binary files
    if raw.iter().take(1024).any(|&b| b == 0) {
        return Vec::new();
    }
    let Ok(text) = String::from_utf8(raw) else {
        return Vec::new();
    };
    let rel = path
        .strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .to_string();
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }
    let mut chunks = Vec::new();
    let mut cur = format!("# {rel}\n");
    for line in lines {
        if cur.len() + line.len() + 1 > max_chars && cur.len() > rel.len() + 4 {
            chunks.push(cur);
            cur = format!("# {rel}\n");
        }
        cur.push_str(line);
        cur.push('\n');
    }
    if cur.len() > rel.len() + 3 {
        chunks.push(cur);
    }
    chunks
}

fn read_rss_mib() -> f64 {
    if let Ok(s) = fs::read_to_string("/proc/self/status") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("VmRSS:")
                && let Some(kb) = rest
                    .split_whitespace()
                    .next()
                    .and_then(|v| v.parse::<f64>().ok())
            {
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage:");
        eprintln!("  racine_cli dump-parity <exported_dir> <input.json> <output.json>");
        eprintln!(
            "  racine_cli bench-corpus <exported_dir> <corpus_dir_or_chunks.json> [max_length]"
        );
        std::process::exit(1);
    }

    match args[1].as_str() {
        "dump-parity" => {
            let dir = PathBuf::from(&args[2]);
            let inp_path = PathBuf::from(&args[3]);
            let out_path = PathBuf::from(&args[4]);

            let inp: ParityInput = serde_json::from_str(&fs::read_to_string(&inp_path)?)?;
            let max_len = inp.max_length.unwrap_or(512);
            let mode = default_weight_mode();

            let tok = Arc::new(RacineTokenizer::load(&dir.join("tokenizer.ractok"))?);
            let sparse =
                RacineModel::load_with_mode(&dir.join("sparse-xs.racine"), tok.clone(), mode)?;
            let dense =
                RacineModel::load_with_mode(&dir.join("dense-xs.racine"), tok.clone(), mode)?;
            let late = RacineModel::load_with_mode(&dir.join("late-xs.racine"), tok.clone(), mode)?;

            let q_refs: Vec<&str> = inp.queries.iter().map(|s| s.as_str()).collect();
            let d_refs: Vec<&str> = inp.documents.iter().map(|s| s.as_str()).collect();

            let sq = sparse.encode_sparse_batch(&q_refs, EncodeMode::Query, max_len)?;
            let sd = sparse.encode_sparse_batch(&d_refs, EncodeMode::Document, max_len)?;
            let dq = dense.encode_dense_batch(&q_refs, EncodeMode::Query, max_len)?;
            let dd = dense.encode_dense_batch(&d_refs, EncodeMode::Document, max_len)?;
            let lq = late.encode_late_batch(&q_refs, EncodeMode::Query, max_len)?;
            let ld = late.encode_late_batch(&d_refs, EncodeMode::Document, max_len)?;

            let out = ParityOutput {
                backend: format!("{:?}", int8_backend()),
                weight_mode: format!("{:?}", mode),
                sparse_queries: q_refs
                    .iter()
                    .zip(sq)
                    .map(|(t, sv)| SparseOut {
                        ids: sparse.tokenize(t, EncodeMode::Query, max_len),
                        indices: sv.indices,
                        weights: sv.weights,
                    })
                    .collect(),
                sparse_docs: d_refs
                    .iter()
                    .zip(sd)
                    .map(|(t, sv)| SparseOut {
                        ids: sparse.tokenize(t, EncodeMode::Document, max_len),
                        indices: sv.indices,
                        weights: sv.weights,
                    })
                    .collect(),
                dense_queries: q_refs
                    .iter()
                    .zip(dq)
                    .map(|(t, vec)| DenseOut {
                        ids: dense.tokenize(t, EncodeMode::Query, max_len),
                        vec,
                    })
                    .collect(),
                dense_docs: d_refs
                    .iter()
                    .zip(dd)
                    .map(|(t, vec)| DenseOut {
                        ids: dense.tokenize(t, EncodeMode::Document, max_len),
                        vec,
                    })
                    .collect(),
                late_queries: q_refs
                    .iter()
                    .zip(lq)
                    .map(|(t, mv)| LateOut {
                        ids: late.tokenize(t, EncodeMode::Query, max_len),
                        n_tokens: mv.n_tokens(),
                        dim: mv.dim,
                        data: mv.data,
                    })
                    .collect(),
                late_docs: d_refs
                    .iter()
                    .zip(ld)
                    .map(|(t, mv)| LateOut {
                        ids: late.tokenize(t, EncodeMode::Document, max_len),
                        n_tokens: mv.n_tokens(),
                        dim: mv.dim,
                        data: mv.data,
                    })
                    .collect(),
            };
            fs::write(&out_path, serde_json::to_vec(&out)?)?;
            println!(
                "Wrote parity dump ({:?}, {:?}) -> {}",
                int8_backend(),
                mode,
                out_path.display()
            );
        }
        "bench-corpus" => {
            let dir = PathBuf::from(&args[2]);
            let corpus_arg = PathBuf::from(&args[3]);
            let max_len: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(512);
            let mode = default_weight_mode();

            let t_load = Instant::now();
            let tok = Arc::new(RacineTokenizer::load(&dir.join("tokenizer.ractok"))?);
            let sparse =
                RacineModel::load_with_mode(&dir.join("sparse-xs.racine"), tok.clone(), mode)?;
            let dense =
                RacineModel::load_with_mode(&dir.join("dense-xs.racine"), tok.clone(), mode)?;
            let late = RacineModel::load_with_mode(&dir.join("late-xs.racine"), tok.clone(), mode)?;
            let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;

            let chunks: Vec<String> = if corpus_arg.is_file() {
                serde_json::from_str(&fs::read_to_string(&corpus_arg)?)
                    .with_context(|| format!("parse chunks json {}", corpus_arg.display()))?
            } else {
                let mut files = Vec::new();
                collect_code_files(&corpus_arg, &mut files);
                let mut c = Vec::new();
                for f in &files {
                    c.extend(chunk_file(&corpus_arg, f, 1500));
                }
                println!("Walked {} files -> {} chunks", files.len(), c.len());
                c
            };
            let refs: Vec<&str> = chunks.iter().map(|s| s.as_str()).collect();

            // Count tokens
            let t_tok = Instant::now();
            let total_tokens: usize = refs
                .iter()
                .map(|t| sparse.tokenize(t, EncodeMode::Document, max_len).len())
                .sum();
            let tok_ms = t_tok.elapsed().as_secs_f64() * 1000.0;

            println!(
                "=== racine-cpu benchmark ({:?} / {:?}, threads={}) ===",
                int8_backend(),
                mode,
                rayon::current_num_threads()
            );
            println!(
                "Models loaded in {:.1} ms | {} chunks, {} total tokens (avg {:.1} tok/chunk) | serial tokenize: {:.1} ms",
                load_ms,
                refs.len(),
                total_tokens,
                total_tokens as f64 / refs.len().max(1) as f64,
                tok_ms
            );

            // Dense-XS
            let t0 = Instant::now();
            let d_out = dense.encode_dense_batch(&refs, EncodeMode::Document, max_len)?;
            let dt_dense = t0.elapsed().as_secs_f64();
            println!(
                "  racine-dense-xs : {:6.3} s | {:7.1} ch/s | {:9.0} tok/s | out={}",
                dt_dense,
                refs.len() as f64 / dt_dense,
                total_tokens as f64 / dt_dense,
                d_out.len()
            );

            // Sparse-XS (fused tiled MLM + top-k + amax)
            let t1 = Instant::now();
            let s_out = sparse.encode_sparse_batch(&refs, EncodeMode::Document, max_len)?;
            let dt_sparse = t1.elapsed().as_secs_f64();
            let avg_nnz = s_out.iter().map(|s| s.indices.len()).sum::<usize>() as f64
                / s_out.len().max(1) as f64;
            println!(
                "  racine-sparse-xs: {:6.3} s | {:7.1} ch/s | {:9.0} tok/s | avg_nnz={:.1}",
                dt_sparse,
                refs.len() as f64 / dt_sparse,
                total_tokens as f64 / dt_sparse,
                avg_nnz
            );

            // Late-XS
            let t2 = Instant::now();
            let l_out = late.encode_late_batch(&refs, EncodeMode::Document, max_len)?;
            let dt_late = t2.elapsed().as_secs_f64();
            let kept_toks: usize = l_out.iter().map(|m| m.n_tokens()).sum();
            println!(
                "  racine-late-xs  : {:6.3} s | {:7.1} ch/s | {:9.0} tok/s | kept_toks={}",
                dt_late,
                refs.len() as f64 / dt_late,
                total_tokens as f64 / dt_late,
                kept_toks
            );

            println!(
                "  TOTAL (Dense+Sparse): {:.3} s | TOTAL (All 3): {:.3} s | RSS={:.1} MiB",
                dt_dense + dt_sparse,
                dt_dense + dt_sparse + dt_late,
                read_rss_mib()
            );

            // Single-query latency (warm)
            let q = "how does incremental rebuild handle manifest consistency";
            let tq = Instant::now();
            let _ = sparse.encode_sparse_one(q, EncodeMode::Query, 128)?;
            let q_sparse_ms = tq.elapsed().as_secs_f64() * 1000.0;
            let tq2 = Instant::now();
            let _ = dense.encode_dense_one(q, EncodeMode::Query, 128)?;
            let q_dense_ms = tq2.elapsed().as_secs_f64() * 1000.0;
            let tq3 = Instant::now();
            let _ = late.encode_late_one(q, EncodeMode::Query, 128)?;
            let q_late_ms = tq3.elapsed().as_secs_f64() * 1000.0;
            println!(
                "  Query latency (1T): sparse={:.2} ms | dense={:.2} ms | late={:.2} ms",
                q_sparse_ms, q_dense_ms, q_late_ms
            );

            drop(d_out);
            drop(s_out);
            drop(l_out);
            trim_heap();
            println!("  RSS after trim_heap(): {:.1} MiB", read_rss_mib());
            let _ = WeightMode::Int8G64;
        }
        other => anyhow::bail!("unknown subcommand {other}"),
    }
    Ok(())
}
