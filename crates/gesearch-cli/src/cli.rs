//! `gesearch` (`geSearch` / `gestalt-search`): Pure-Rust gestalt hybrid code &
//! episodic memory search CLI and warm `gesearchd` daemon.
//!
//! Subcommands: `index`, `search`, `batch`, `bm25`, `sparse`, `dense`, `rerank`,
//! `fsearch`, `models`, `doctor`, `status`, and `serve` (`gesearchd`).

use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::cards::{DEFAULT_CARD_LINES, DEFAULT_CARDS_TOP_K, format_cards_response};
use crate::daemon::{self, DaemonRequest, DaemonResponse};
use crate::engine::{
    LoadedIndex, LoadedModels, QueryParams, QueryResponse, RacineProfile, RerankMode, build_index,
    format_single_leg_hits, missing_accurate_model_error, resolve_late_model_path,
    resolve_models_dir, run_batch_queries, run_bm25_query, run_gestalt_query,
};
use crate::models::{FetchProfile, default_fetch_out_dir, fetch_models};
use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use gesearch_index::{
    DenseEncoder, DenseScratch, LaneMask, LateEncoder, LateScratch, SparseEncoder, SparseScratch,
    active_backend, fsearch_bridge,
};

#[derive(Debug, Parser)]
#[command(
    name = "gesearch",
    version,
    about = "geSearch (gestalt-search): Pure-Rust zero-LLM hybrid code & memory search CLI (gesearch / gesearchd)",
    long_about = "geSearch (`gesearch` / `gestalt-search`) combines BM25+, learned sparse (TAAT), INT8 VNNI dense, \
                  exact symbol/fsearch, native 1-hop structural graph expansion (cg_1hop), and \
                  two-tier Racine MaxSim late-interaction reranking (`--profile fast|accurate`).\n\n\
                  Tips:\n\
                  - Multi-word queries do not need quotes (`gesearch search community detection --cards`).\n\
                  - Episodic memory traces live in `--lane memory` (alias for `trace`, lane_u8=4)."
)]
struct Cli {
    #[command(subcommand)]
    cmd: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Build a hybrid .hseg + BM25+ index for a repository (and optional episodic memory dir)
    Index {
        /// Repository root directory to index
        root: PathBuf,
        /// Output index directory (default: <root>/.gesearch)
        #[arg(long)]
        index_dir: Option<PathBuf>,
        /// Directory containing exported racine-cpu models (or set GESEARCH_MODELS_DIR / RACINE_MODELS_DIR)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Optional directory of .jsonl / .md Episode Cards to index into `--lane memory` (Lane::Trace)
        #[arg(long)]
        memory_dir: Option<PathBuf>,
        /// Racine late-interaction preset (`fast` = late-xs.racine, `accurate` = full 149M late.racine)
        #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
        profile: RacineProfile,
        /// Comma-separated lanes to index: all, code, test, docs, lab, trace, memory
        #[arg(long, default_value = "all")]
        lane: String,
        /// Skip learned sparse (Racine-Sparse) encoding
        #[arg(long)]
        no_sparse: bool,
        /// Skip dense INT8 (Racine-Dense) encoding
        #[arg(long)]
        no_dense: bool,
        /// Skip late-interaction (Racine-Late MaxSim) encoding
        #[arg(long)]
        no_late: bool,
        /// Emit machine-readable JSON report
        #[arg(long)]
        json: bool,
    },
    /// Full gestalt hybrid search (BM25+, Sparse TAAT, Dense VNNI, Exact, cg_1hop, MaxSim rerank)
    Search {
        /// Search query (unquoted multi-word queries are auto-joined with spaces)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Index directory (default: ./.gesearch)
        #[arg(long)]
        index_dir: Option<PathBuf>,
        /// Directory containing exported racine-cpu models (or set GESEARCH_MODELS_DIR / RACINE_MODELS_DIR)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Racine late-interaction preset (`fast` = late-xs.racine, `accurate` = full 149M late.racine)
        #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
        profile: RacineProfile,
        /// Lane filter: all, code, test, docs, lab, trace, memory (alias for trace)
        #[arg(long, default_value = "all")]
        lane: String,
        /// Comma-separated retrieval legs: bm25,sparse,dense,exact
        #[arg(long, default_value = "bm25,sparse,dense,exact")]
        legs: String,
        /// Disable Stage-2 MaxSim late-interaction reranking
        #[arg(long)]
        no_rerank: bool,
        /// How Stage-2 MaxSim reranking combines with Stage-1 RRF (`rrf-blend` or `replace`)
        #[arg(long, value_enum, default_value_t = RerankMode::RrfBlend)]
        rerank_mode: RerankMode,
        /// Number of results to return (default: 4 with --cards, 10 otherwise)
        #[arg(short = 'n', long)]
        top_k: Option<usize>,
        /// Maximum hits returned per file for diversity (0 = unlimited)
        #[arg(long, default_value_t = 2)]
        per_file: usize,
        /// Return compact inline source cards with signatures, exports, and omitted-line hints
        #[arg(long)]
        cards: bool,
        /// Maximum source lines per inline card (default: 80)
        #[arg(long)]
        card_lines: Option<usize>,
        /// Pack compact query-centered cards cleanly inside this token budget (e.g. 3000, or 300 for --lane memory)
        #[arg(long, alias = "budget-tokens")]
        token_budget: Option<usize>,
        /// Suppress `omitted: ...` and `lines omitted; read ...` hints in inline cards
        #[arg(long)]
        no_omit_hints: bool,
        /// Disable 1-hop static import/call/test graph expansion leg (default: enabled when graph.json exists)
        #[arg(long)]
        no_expand_1hop: bool,
        /// Unix socket path for warm gesearchd daemon (or set GESEARCH_SOCK)
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Bypass running gesearchd daemon and execute in-process
        #[arg(long)]
        no_daemon: bool,
        /// Emit machine-readable JSON response
        #[arg(long)]
        json: bool,
    },
    /// Parallel batch search from a JSON array of queries (or '-' for stdin)
    Batch {
        /// Path to JSON array file (e.g. ["q1", "q2"]) or '-' for stdin
        queries_file: String,
        /// Index directory (default: ./.gesearch)
        #[arg(long)]
        index_dir: Option<PathBuf>,
        /// Directory containing exported racine-cpu models (or set GESEARCH_MODELS_DIR / RACINE_MODELS_DIR)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Racine late-interaction preset (`fast` = late-xs.racine, `accurate` = full 149M late.racine)
        #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
        profile: RacineProfile,
        /// Lane filter: all, code, test, docs, lab, trace, memory (alias for trace)
        #[arg(long, default_value = "all")]
        lane: String,
        /// Comma-separated retrieval legs: bm25,sparse,dense,exact
        #[arg(long, default_value = "bm25,sparse,dense,exact")]
        legs: String,
        /// Disable Stage-2 MaxSim late-interaction reranking
        #[arg(long)]
        no_rerank: bool,
        /// How Stage-2 MaxSim reranking combines with Stage-1 RRF (`rrf-blend` or `replace`)
        #[arg(long, value_enum, default_value_t = RerankMode::RrfBlend)]
        rerank_mode: RerankMode,
        /// Number of results per query (default: 4 with --cards, 10 otherwise)
        #[arg(short = 'n', long)]
        top_k: Option<usize>,
        /// Maximum hits per file per query
        #[arg(long, default_value_t = 2)]
        per_file: usize,
        /// Return compact inline source cards for each query
        #[arg(long)]
        cards: bool,
        /// Maximum source lines per inline card (default: 80)
        #[arg(long)]
        card_lines: Option<usize>,
        /// Pack compact query-centered cards cleanly inside this token budget (e.g. 3000, or 300 for --lane memory)
        #[arg(long, alias = "budget-tokens")]
        token_budget: Option<usize>,
        /// Suppress `omitted: ...` and `lines omitted; read ...` hints in inline cards
        #[arg(long)]
        no_omit_hints: bool,
        /// Disable 1-hop static import/call/test graph expansion leg
        #[arg(long)]
        no_expand_1hop: bool,
        /// Unix socket path for warm gesearchd daemon
        #[arg(long)]
        socket: Option<PathBuf>,
        /// Bypass running gesearchd daemon
        #[arg(long)]
        no_daemon: bool,
        /// Emit machine-readable JSON array of responses
        #[arg(long)]
        json: bool,
    },
    /// Standalone lexical BM25+ search primitive (zero model load)
    Bm25 {
        /// Search query (unquoted multi-word queries are auto-joined with spaces)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Index directory
        #[arg(long)]
        index_dir: PathBuf,
        /// Lane filter: all, code, test, docs, lab, trace, memory (alias for trace)
        #[arg(long, default_value = "all")]
        lane: String,
        /// Number of results to return (default: 4 with --cards, 15 otherwise)
        #[arg(short = 'n', long)]
        top_k: Option<usize>,
        /// Return compact inline source cards with signatures, exports, and omitted-line hints
        #[arg(long)]
        cards: bool,
        /// Maximum source lines per inline card (default: 80)
        #[arg(long)]
        card_lines: Option<usize>,
        /// Pack compact query-centered cards cleanly inside this token budget (e.g. 3000, or 300 for --lane memory)
        #[arg(long, alias = "budget-tokens")]
        token_budget: Option<usize>,
        /// Suppress `omitted: ...` and `lines omitted; read ...` hints in inline cards
        #[arg(long)]
        no_omit_hints: bool,
        /// Emit machine-readable JSON response
        #[arg(long)]
        json: bool,
    },
    /// Standalone learned sparse (Racine-Sparse + TAAT) primitive
    Sparse {
        /// Search query (unquoted multi-word queries are auto-joined with spaces)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Index directory
        #[arg(long)]
        index_dir: PathBuf,
        /// Directory containing exported racine-cpu models
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Lane filter: all, code, test, docs, lab, trace, memory
        #[arg(long, default_value = "all")]
        lane: String,
        /// Number of results to return
        #[arg(short = 'n', long, default_value_t = 15)]
        top_k: usize,
        /// Emit machine-readable JSON response
        #[arg(long)]
        json: bool,
    },
    /// Standalone dense INT8 VNNI primitive
    Dense {
        /// Search query (unquoted multi-word queries are auto-joined with spaces)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Index directory
        #[arg(long)]
        index_dir: PathBuf,
        /// Directory containing exported racine-cpu models
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Lane filter: all, code, test, docs, lab, trace, memory
        #[arg(long, default_value = "all")]
        lane: String,
        /// Number of results to return
        #[arg(short = 'n', long, default_value_t = 15)]
        top_k: usize,
        /// Emit machine-readable JSON response
        #[arg(long)]
        json: bool,
    },
    /// Standalone late-interaction MaxSim reranker over comma-separated doc IDs
    Rerank {
        /// Search query (unquoted multi-word queries are auto-joined with spaces)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Comma-separated doc IDs to rerank
        #[arg(long)]
        candidates: String,
        /// Index directory
        #[arg(long)]
        index_dir: PathBuf,
        /// Directory containing exported racine-cpu models
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Racine late-interaction preset (`fast` = late-xs.racine, `accurate` = full 149M late.racine)
        #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
        profile: RacineProfile,
        /// Emit machine-readable JSON response
        #[arg(long)]
        json: bool,
    },
    /// Direct live fsearch.sock trigram grep primitive
    Fsearch {
        /// Pattern to grep (unquoted multi-word queries are auto-joined with spaces)
        #[arg(required = true, num_args = 1..)]
        query: Vec<String>,
        /// Root directory to scope grep hits
        #[arg(long)]
        root: PathBuf,
        /// Maximum hits to return
        #[arg(short = 'n', long, default_value_t = 20)]
        limit: usize,
        /// Emit machine-readable JSON response
        #[arg(long)]
        json: bool,
    },
    /// Manage and fetch Linkup Racine neural weights (`gesearch models fetch`)
    Models {
        #[command(subcommand)]
        cmd: ModelsCommand,
    },
    /// Check SIMD backend, Racine model presets (`fast` / `accurate`), and optional index health
    Doctor {
        /// Directory containing exported racine-cpu models (or set GESEARCH_MODELS_DIR / RACINE_MODELS_DIR)
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Racine late-interaction preset to validate (`fast` or `accurate`)
        #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
        profile: RacineProfile,
        /// Optional index directory to inspect for compatibility
        #[arg(long)]
        index_dir: Option<PathBuf>,
        /// Emit machine-readable JSON diagnostic report
        #[arg(long)]
        json: bool,
    },
    /// Inspect index manifest, profile, backend, and per-lane chunk counts
    Status {
        /// Index directory
        #[arg(long)]
        index_dir: PathBuf,
        /// Emit machine-readable JSON manifest
        #[arg(long)]
        json: bool,
    },
    /// Launch warm gesearchd Unix-socket daemon for <15 ms queries
    Serve {
        /// Index directory to serve
        #[arg(long)]
        index_dir: PathBuf,
        /// Directory containing exported racine-cpu models
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Racine late-interaction preset (`fast` = late-xs.racine, `accurate` = full 149M late.racine)
        #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
        profile: RacineProfile,
        /// Unix socket path (default: ~/.cache/gesearch/gesearchd.sock)
        #[arg(long)]
        socket: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
enum ModelsCommand {
    /// Download Linkup Racine HuggingFace checkpoints and convert them in Pure Rust to `.racine` / `.ractok`
    Fetch {
        /// Which Racine tier(s) to fetch (`fast`, `accurate`, or `all`)
        #[arg(long, value_enum, default_value_t = FetchProfile::Fast)]
        profile: FetchProfile,
        /// Output directory for `.racine` and `tokenizer.ractok` (default: ~/.cache/gesearch/models)
        #[arg(long)]
        out_dir: Option<PathBuf>,
        /// Re-download and re-convert even if `.racine` / `.ractok` files already exist
        #[arg(long)]
        force: bool,
        /// Emit machine-readable JSON report
        #[arg(long)]
        json: bool,
    },
}

fn try_daemon_request(
    explicit_sock: Option<PathBuf>,
    req: &DaemonRequest,
) -> Option<DaemonResponse> {
    let sock = explicit_sock.unwrap_or_else(daemon::default_socket_path);
    daemon::try_request(&sock, req)
}

fn parse_legs(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect()
}

fn join_query(parts: Vec<String>) -> String {
    parts.join(" ")
}

fn print_query_response(resp: &QueryResponse, as_json: bool, cards_mode: bool) -> Result<()> {
    if as_json {
        println!("{}", serde_json::to_string_pretty(resp)?);
    } else if cards_mode {
        print!("{}", format_cards_response(resp));
    } else {
        let total = resp.timing_ms.get("total").copied().unwrap_or(0.0);
        println!(
            "query={:?} backend={} hits={} total={:.2}ms",
            resp.query,
            resp.backend,
            resp.hits.len(),
            total
        );
        for (i, h) in resp.hits.iter().enumerate() {
            let sym = if !h.symbol.is_empty() {
                format!(" ({})", h.symbol)
            } else if !h.heading.is_empty() {
                format!(" [{}]", h.heading)
            } else {
                String::new()
            };
            println!(
                "{:2}. {}:{}-{}{} [{}] score={:.4} why={:?}",
                i + 1,
                h.relpath,
                h.line_start,
                h.line_end,
                sym,
                h.lane,
                h.score,
                h.why
            );
        }
    }
    Ok(())
}

fn read_queries_json(src: &str) -> Result<Vec<String>> {
    let raw = if src == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        s
    } else {
        std::fs::read_to_string(src)?
    };
    let qs: Vec<String> = serde_json::from_str(&raw)
        .context("expected JSON array of query strings (e.g. [\"q1\", \"q2\"])")?;
    Ok(qs)
}

pub fn run() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Command::Index {
            root,
            index_dir,
            models_dir,
            memory_dir,
            profile,
            lane,
            no_sparse,
            no_dense,
            no_late,
            json,
        } => {
            let root = root.canonicalize().unwrap_or(root);
            let idx_dir = index_dir.unwrap_or_else(|| root.join(".gesearch"));
            let m_dir = resolve_models_dir(models_dir);
            let report = build_index(
                &root,
                &idx_dir,
                &m_dir,
                memory_dir.as_deref(),
                profile,
                LaneMask::parse(&lane),
                !no_sparse,
                !no_dense,
                !no_late,
            )?;
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Indexed {} files ({} chunks, profile={}) into {} in {:.1} ms",
                    report.manifest.files,
                    report.manifest.chunks,
                    report.manifest.profile,
                    report.index_dir,
                    report.timing_ms.get("total").copied().unwrap_or(0.0)
                );
                for (k, v) in &report.timing_ms {
                    println!("  {k:20}: {v:7.2} ms");
                }
            }
        }
        Command::Search {
            query,
            index_dir,
            models_dir,
            profile,
            lane,
            legs,
            no_rerank,
            rerank_mode,
            top_k,
            per_file,
            cards,
            card_lines,
            token_budget,
            no_omit_hints,
            no_expand_1hop,
            socket,
            no_daemon,
            json,
        } => {
            let effective_cards = cards || token_budget.is_some();
            let effective_card_lines = card_lines.unwrap_or(DEFAULT_CARD_LINES);
            let effective_top_k = top_k.unwrap_or(if token_budget.is_some() {
                20
            } else if effective_cards {
                DEFAULT_CARDS_TOP_K
            } else {
                10
            });
            let params = QueryParams {
                query: join_query(query),
                lane,
                legs: parse_legs(&legs),
                rerank: !no_rerank,
                rerank_mode,
                profile,
                top_k: effective_top_k,
                per_file,
                cards: effective_cards,
                card_lines: effective_card_lines,
                token_budget,
                no_omit_hints,
                expand_1hop: !no_expand_1hop,
            };
            if !no_daemon
                && let Some(DaemonResponse::Search { result }) = try_daemon_request(
                    socket,
                    &DaemonRequest::Search {
                        params: params.clone(),
                    },
                )
            {
                print_query_response(&result, json, effective_cards)?;
                return Ok(());
            }
            let idx_dir = index_dir.unwrap_or_else(|| PathBuf::from(".gesearch"));
            let index = LoadedIndex::open(&idx_dir)?;
            let m_dir = resolve_models_dir(models_dir);
            let models = LoadedModels::load(
                &m_dir,
                profile,
                params.legs.iter().any(|l| l == "sparse") && index.manifest.has_sparse,
                params.legs.iter().any(|l| l == "dense") && index.manifest.has_dense,
                params.rerank && index.manifest.has_late,
            )?;
            let resp = run_gestalt_query(&index, &models, &params)?;
            print_query_response(&resp, json, effective_cards)?;
        }
        Command::Batch {
            queries_file,
            index_dir,
            models_dir,
            profile,
            lane,
            legs,
            no_rerank,
            rerank_mode,
            top_k,
            per_file,
            cards,
            card_lines,
            token_budget,
            no_omit_hints,
            no_expand_1hop,
            socket,
            no_daemon,
            json,
        } => {
            let raw_qs = read_queries_json(&queries_file)?;
            let leg_vec = parse_legs(&legs);
            let effective_cards = cards || token_budget.is_some();
            let effective_card_lines = card_lines.unwrap_or(DEFAULT_CARD_LINES);
            let effective_top_k = top_k.unwrap_or(if token_budget.is_some() {
                20
            } else if effective_cards {
                DEFAULT_CARDS_TOP_K
            } else {
                10
            });
            let params_list: Vec<QueryParams> = raw_qs
                .into_iter()
                .map(|q| QueryParams {
                    query: q,
                    lane: lane.clone(),
                    legs: leg_vec.clone(),
                    rerank: !no_rerank,
                    rerank_mode,
                    profile,
                    top_k: effective_top_k,
                    per_file,
                    cards: effective_cards,
                    card_lines: effective_card_lines,
                    token_budget,
                    no_omit_hints,
                    expand_1hop: !no_expand_1hop,
                })
                .collect();
            if !no_daemon
                && let Some(DaemonResponse::BatchSearch { results }) = try_daemon_request(
                    socket,
                    &DaemonRequest::BatchSearch {
                        queries: params_list.clone(),
                    },
                )
            {
                if json {
                    println!("{}", serde_json::to_string_pretty(&results)?);
                } else {
                    for r in &results {
                        print_query_response(r, false, effective_cards)?;
                    }
                }
                return Ok(());
            }
            let idx_dir = index_dir.unwrap_or_else(|| PathBuf::from(".gesearch"));
            let index = LoadedIndex::open(&idx_dir)?;
            let m_dir = resolve_models_dir(models_dir);
            let models = LoadedModels::load(
                &m_dir,
                profile,
                leg_vec.iter().any(|l| l == "sparse") && index.manifest.has_sparse,
                leg_vec.iter().any(|l| l == "dense") && index.manifest.has_dense,
                !no_rerank && index.manifest.has_late,
            )?;
            let res: Result<Vec<QueryResponse>> = run_batch_queries(&index, &models, &params_list)
                .into_iter()
                .collect();
            let results = res?;
            if json {
                println!("{}", serde_json::to_string_pretty(&results)?);
            } else {
                for r in &results {
                    print_query_response(r, false, effective_cards)?;
                }
            }
        }
        Command::Bm25 {
            query,
            index_dir,
            lane,
            top_k,
            cards,
            card_lines,
            token_budget,
            no_omit_hints,
            json,
        } => {
            let index = LoadedIndex::open(&index_dir)?;
            let effective_cards = cards || token_budget.is_some();
            let effective_card_lines = card_lines.unwrap_or(DEFAULT_CARD_LINES);
            let effective_top_k = top_k.unwrap_or(if token_budget.is_some() {
                20
            } else if effective_cards {
                DEFAULT_CARDS_TOP_K
            } else {
                15
            });
            let q = join_query(query);
            let resp = run_bm25_query(
                &index,
                &q,
                &lane,
                effective_top_k,
                effective_cards,
                effective_card_lines,
                token_budget,
                no_omit_hints,
            );
            print_query_response(&resp, json, effective_cards)?;
        }
        Command::Sparse {
            query,
            index_dir,
            models_dir,
            lane,
            top_k,
            json,
        } => {
            let q = join_query(query);
            let index = LoadedIndex::open(&index_dir)?;
            let reader = index.sparse.as_ref().context("no sparse.hseg in index")?;
            let models = LoadedModels::load(
                &resolve_models_dir(models_dir),
                RacineProfile::Fast,
                true,
                false,
                false,
            )?;
            let m = models
                .sparse
                .as_ref()
                .context("sparse-xs.racine not found")?;
            let t0 = Instant::now();
            let qv = SparseEncoder::encode_query(m, &q)
                .map_err(|e| anyhow::anyhow!("sparse query encode: {e}"))?;
            let mut sc = SparseScratch::default();
            let hits = reader.search_taat(&qv, top_k, LaneMask::parse(&lane), &mut sc);
            let resp = format_single_leg_hits(
                &index,
                "sparse",
                &hits,
                &q,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            print_query_response(&resp, json, false)?;
        }
        Command::Dense {
            query,
            index_dir,
            models_dir,
            lane,
            top_k,
            json,
        } => {
            let q = join_query(query);
            let index = LoadedIndex::open(&index_dir)?;
            let reader = index.dense.as_ref().context("no dense.hseg in index")?;
            let models = LoadedModels::load(
                &resolve_models_dir(models_dir),
                RacineProfile::Fast,
                false,
                true,
                false,
            )?;
            let m = models.dense.as_ref().context("dense-xs.racine not found")?;
            let t0 = Instant::now();
            let qv = DenseEncoder::encode_query(m, &q)
                .map_err(|e| anyhow::anyhow!("dense query encode: {e}"))?;
            let mut sc = DenseScratch::default();
            let hits = reader.search_top_k(&qv, top_k, LaneMask::parse(&lane), &mut sc);
            let resp = format_single_leg_hits(
                &index,
                "dense",
                &hits,
                &q,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            print_query_response(&resp, json, false)?;
        }
        Command::Rerank {
            query,
            candidates,
            index_dir,
            models_dir,
            profile,
            json,
        } => {
            let q = join_query(query);
            let index = LoadedIndex::open(&index_dir)?;
            let reader = index.late.as_ref().context("no late.hseg in index")?;
            let m_dir = resolve_models_dir(models_dir);
            let models = LoadedModels::load(&m_dir, profile, false, false, true)?;
            let m = match models.late.as_ref() {
                Some(m) => m,
                None if profile == RacineProfile::Accurate => {
                    return Err(missing_accurate_model_error(&m_dir));
                }
                None => bail!("late-xs.racine not found in {}", m_dir.display()),
            };
            let cands: Vec<u32> = candidates
                .split(',')
                .filter_map(|s| s.trim().parse::<u32>().ok())
                .collect();
            let t0 = Instant::now();
            let qmv = LateEncoder::encode_query(m, &q)
                .map_err(|e| anyhow::anyhow!("late query encode: {e}"))?;
            let mut sc = LateScratch::default();
            let hits = reader.rerank_maxsim(&qmv, &cands, &mut sc);
            let resp = format_single_leg_hits(
                &index,
                "late_rerank",
                &hits,
                &q,
                t0.elapsed().as_secs_f64() * 1000.0,
            );
            print_query_response(&resp, json, false)?;
        }
        Command::Fsearch {
            query,
            root,
            limit,
            json,
        } => {
            let q = join_query(query);
            let Some(sock) = fsearch_bridge::default_socket_path() else {
                bail!("fsearch.sock not found");
            };
            let hits = fsearch_bridge::grep_exact(&sock, &q, Path::new(&root), limit);
            if json {
                let out: Vec<_> = hits
                    .iter()
                    .map(|h| serde_json::json!({ "path": h.path, "line": h.line }))
                    .collect();
                println!("{}", serde_json::to_string_pretty(&out)?);
            } else {
                for h in hits {
                    println!("{}:{}", h.path, h.line);
                }
            }
        }
        Command::Models { cmd } => match cmd {
            ModelsCommand::Fetch {
                profile,
                out_dir,
                force,
                json,
            } => {
                let target_dir = out_dir.unwrap_or_else(default_fetch_out_dir);
                if !json {
                    eprintln!(
                        "Fetching Linkup Racine models (profile={}) into {} ...",
                        profile.as_str(),
                        target_dir.display()
                    );
                }
                let report = fetch_models(profile, &target_dir, force, json)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&report)?);
                } else {
                    println!(
                        "Ready: {} artifact(s) in {} (profile={})",
                        report.artifacts.len(),
                        report.out_dir,
                        report.profile
                    );
                }
            }
        },
        Command::Doctor {
            models_dir,
            profile,
            index_dir,
            json,
        } => {
            let m_dir = resolve_models_dir(models_dir);
            let tok_ok = m_dir.join("tokenizer.ractok").exists();
            let sparse_ok = m_dir.join("sparse-xs.racine").exists();
            let dense_ok = m_dir.join("dense-xs.racine").exists();
            let fast_late = resolve_late_model_path(&m_dir, RacineProfile::Fast);
            let accurate_late = resolve_late_model_path(&m_dir, RacineProfile::Accurate);
            let selected_late = resolve_late_model_path(&m_dir, profile);
            let index_manifest = match index_dir {
                Some(ref dir) => Some(LoadedIndex::open(dir)?.manifest),
                None => None,
            };
            let report = serde_json::json!({
                "brand": "geSearch",
                "package": "gestalt-search",
                "binary": "gesearch",
                "backend": active_backend().as_str(),
                "profile": profile.as_str(),
                "models_dir": m_dir.to_string_lossy(),
                "tokenizer": tok_ok,
                "sparse_xs": sparse_ok,
                "dense_xs": dense_ok,
                "late_fast": fast_late.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "late_accurate": accurate_late.as_ref().map(|p| p.to_string_lossy().into_owned()),
                "profile_ready": tok_ok && selected_late.is_some(),
                "index": index_manifest,
            });
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("geSearch (gesearch / gestalt-search) doctor");
                println!("  backend       : {}", active_backend().as_str());
                println!("  profile       : {}", profile.as_str());
                println!("  models_dir    : {}", m_dir.display());
                println!(
                    "  tokenizer     : {}",
                    if tok_ok { "ok" } else { "MISSING" }
                );
                println!(
                    "  sparse-xs     : {}",
                    if sparse_ok { "ok" } else { "missing" }
                );
                println!(
                    "  dense-xs      : {}",
                    if dense_ok { "ok" } else { "missing" }
                );
                println!(
                    "  late (fast)   : {}",
                    fast_late
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| "missing (late-xs.racine)".to_string())
                );
                println!(
                    "  late (accurate): {}",
                    accurate_late
                        .as_ref()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|| {
                            "not installed (late.racine / linkup-racine-late.racine)".to_string()
                        })
                );
                if let Some(ref m) = index_manifest {
                    println!(
                        "  index         : root={} profile={} chunks={} late_dim={} lanes={:?}",
                        m.root, m.profile, m.chunks, m.late_dim, m.lane_counts
                    );
                }
                if profile == RacineProfile::Accurate && accurate_late.is_none() {
                    return Err(missing_accurate_model_error(&m_dir));
                }
            }
        }
        Command::Status { index_dir, json } => {
            let index = LoadedIndex::open(&index_dir)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&index.manifest)?);
            } else {
                println!(
                    "root={} profile={} files={} chunks={} sparse={} dense={} late={} (dim={}) backend={}",
                    index.manifest.root,
                    index.manifest.profile,
                    index.manifest.files,
                    index.manifest.chunks,
                    index.manifest.has_sparse,
                    index.manifest.has_dense,
                    index.manifest.has_late,
                    index.manifest.late_dim,
                    index.manifest.backend
                );
                println!("lanes={:?}", index.manifest.lane_counts);
            }
        }
        Command::Serve {
            index_dir,
            models_dir,
            profile,
            socket,
        } => {
            let m_dir = resolve_models_dir(models_dir);
            let sock = socket.unwrap_or_else(daemon::default_socket_path);
            daemon::serve(&index_dir, &m_dir, profile, &sock)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{
        SourceCard, build_source_card_from_content, build_source_card_from_content_for_query,
        pack_hits_to_token_budget,
    };
    use crate::engine::{
        IndexManifest, LoadedIndex, QueryHitJson, apply_late_rerank_mode, build_symbol_index,
        run_cg_1hop_leg, run_exact_leg,
    };
    use gesearch_index::{ChunkMeta, Lane, classify_relpath};

    #[test]
    fn cli_parses_models_fetch_subcommand() {
        let cli = Cli::try_parse_from(["gesearch", "models", "fetch"])
            .expect("parse default models fetch");
        match cli.cmd {
            Command::Models {
                cmd:
                    ModelsCommand::Fetch {
                        profile,
                        out_dir,
                        force,
                        json,
                    },
            } => {
                assert_eq!(profile, FetchProfile::Fast);
                assert_eq!(out_dir, None);
                assert!(!force);
                assert!(!json);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_all = Cli::try_parse_from([
            "gesearch",
            "models",
            "fetch",
            "--profile",
            "all",
            "--out-dir",
            "/tmp/racine-models",
            "--force",
            "--json",
        ])
        .expect("parse models fetch all");
        match cli_all.cmd {
            Command::Models {
                cmd:
                    ModelsCommand::Fetch {
                        profile,
                        out_dir,
                        force,
                        json,
                    },
            } => {
                assert_eq!(profile, FetchProfile::All);
                assert_eq!(out_dir, Some(PathBuf::from("/tmp/racine-models")));
                assert!(force);
                assert!(json);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }
    }

    #[test]
    fn cli_auto_joins_unquoted_multi_word_queries() {
        let cli = Cli::try_parse_from([
            "gesearch",
            "search",
            "community",
            "detection",
            "cluster",
            "--cards",
        ])
        .expect("parse unquoted search");
        match cli.cmd {
            Command::Search {
                query,
                cards,
                top_k,
                ..
            } => {
                assert_eq!(join_query(query), "community detection cluster");
                assert!(cards);
                assert_eq!(top_k, None);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_flags_first = Cli::try_parse_from([
            "gesearch",
            "bm25",
            "--index-dir",
            "/tmp/idx",
            "--cards",
            "god_nodes",
            "hub",
            "score",
        ])
        .expect("parse flags-first bm25");
        match cli_flags_first.cmd {
            Command::Bm25 { query, cards, .. } => {
                assert_eq!(join_query(query), "god_nodes hub score");
                assert!(cards);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }
    }

    #[test]
    fn source_card_includes_enclosing_exports_and_omitted_hint() {
        let mut src = String::from("class GraphBuilder:\n");
        for i in 1..=60 {
            if i == 1 {
                src.push_str("    def build(self, root):\n");
            } else {
                src.push_str(&format!("        step_{i} = {i}\n"));
            }
        }
        src.push_str("def public_helper():\n    return 1\n");
        src.push_str("def _private():\n    return 2\n");

        let meta = ChunkMeta {
            doc_id: 0,
            relpath: "graphify/build.py".to_string(),
            lane: Lane::Code,
            language: "python".to_string(),
            line_start: 2,
            line_end: 61,
            symbol: "build".to_string(),
            parent_symbol: "GraphBuilder".to_string(),
            heading: String::new(),
            content_hash: [0u8; 32],
        };
        let card = build_source_card_from_content(&meta, &src, 20);
        assert_eq!(
            card.enclosing_signature.as_deref(),
            Some("class GraphBuilder:")
        );
        assert_eq!(
            card.symbol_signature.as_deref(),
            Some("def build(self, root):")
        );
        assert_eq!(
            card.exported_symbols,
            vec!["GraphBuilder".to_string(), "public_helper".to_string()]
        );
        assert_eq!(card.omitted_ranges.len(), 1);
        assert!(
            card.snippet
                .contains("lines omitted; read graphify/build.py:L")
        );
        assert!(card.read_hint.as_deref().unwrap_or("").contains("interior"));
    }

    #[test]
    fn query_centered_card_windows_around_match() {
        let mut src = String::from("class Optimizer:\n");
        for i in 1..=70 {
            if i == 1 {
                src.push_str("    def compile(self, student):\n");
            } else if i == 48 {
                src.push_str("        score = gepa_feedback_metric(gold, pred)\n");
            } else if i == 49 {
                src.push_str("        return reflection_trace(score)\n");
            } else {
                src.push_str(&format!("        filler_var_{i} = {i}\n"));
            }
        }
        let meta = ChunkMeta {
            doc_id: 0,
            relpath: "pipeline/optimizer.py".to_string(),
            lane: Lane::Code,
            language: "python".to_string(),
            line_start: 2,
            line_end: 71,
            symbol: "compile".to_string(),
            parent_symbol: "Optimizer".to_string(),
            heading: String::new(),
            content_hash: [0u8; 32],
        };
        let card = build_source_card_from_content_for_query(
            &meta,
            &src,
            24,
            "How does gepa_feedback_metric compute reflection_trace?",
            true,
            false,
        );
        assert!(
            card.snippet.contains("gepa_feedback_metric"),
            "expected query-centered window to include line 48: {}",
            card.snippet
        );
        assert!(
            card.snippet.contains("reflection_trace"),
            "expected query-centered window to include line 49: {}",
            card.snippet
        );
        assert!(
            card.read_hint.is_none(),
            "compact card should omit read_hint"
        );
        assert!(
            card.exported_symbols.is_empty(),
            "compact card should omit exports"
        );
    }

    #[test]
    fn token_budget_packer_dedups_exports_and_caps_budget() {
        use std::collections::BTreeMap;

        let make_hit = |doc_id: u32, relpath: &str, body_lines: usize| {
            let mut snippet = String::new();
            for i in 1..=body_lines {
                snippet.push_str(&format!(
                    "{i:4} | let value_{i} = compute_something_interesting({i});\n"
                ));
            }
            QueryHitJson {
                doc_id,
                relpath: relpath.to_string(),
                lane: "code".to_string(),
                language: "rust".to_string(),
                line_start: 1,
                line_end: body_lines as u32,
                symbol: format!("fn_{doc_id}"),
                heading: String::new(),
                score: 1.0 - (doc_id as f32) * 0.05,
                why: BTreeMap::new(),
                card: Some(SourceCard {
                    enclosing_signature: None,
                    symbol_signature: Some(format!("fn fn_{doc_id}()")),
                    exported_symbols: vec!["Alpha".to_string(), "Beta".to_string()],
                    snippet,
                    omitted_ranges: Vec::new(),
                    total_file_lines: body_lines as u32,
                    read_hint: None,
                }),
            }
        };

        let hits = vec![
            make_hit(0, "src/a.rs", 16),
            make_hit(1, "src/a.rs", 16),
            make_hit(2, "src/b.rs", 16),
            make_hit(3, "src/c.rs", 16),
            make_hit(4, "src/d.rs", 16),
        ];
        let (packed, used) = pack_hits_to_token_budget(hits, 700);
        assert!(used <= 700, "packed tokens {used} exceeded budget 700");
        assert!(packed.len() >= 2 && packed.len() < 5);
        // Second hit from same file "src/a.rs" must have deduplicated exports
        assert!(
            !packed[0]
                .card
                .as_ref()
                .expect("card 0")
                .exported_symbols
                .is_empty()
        );
        assert!(
            packed[1]
                .card
                .as_ref()
                .expect("card 1")
                .exported_symbols
                .is_empty()
        );
    }

    #[test]
    fn inverted_exact_leg_and_native_cg1hop_leg() {
        use gesearch_index::{Bm25Index, FusedHit, StructuralGraph, extract_file_structure};
        use std::collections::{BTreeMap, HashMap};

        let mut chunks = Vec::new();
        let mut docs = Vec::new();
        let mut lanes = Vec::new();

        // 1 rare symbol + 1 neighbor file + 25 chunks with a common symbol (over df_cap=20)
        chunks.push(ChunkMeta {
            doc_id: 0,
            relpath: "pkg/seed.py".to_string(),
            lane: Lane::Code,
            language: "python".to_string(),
            line_start: 1,
            line_end: 10,
            symbol: "FeedbackMetric".to_string(),
            parent_symbol: String::new(),
            heading: String::new(),
            content_hash: [0u8; 32],
        });
        docs.push("from pkg.callee import verify_reflection\ndef FeedbackMetric(): return verify_reflection()");
        lanes.push(Lane::Code as u8);

        chunks.push(ChunkMeta {
            doc_id: 1,
            relpath: "pkg/callee.py".to_string(),
            lane: Lane::Code,
            language: "python".to_string(),
            line_start: 1,
            line_end: 10,
            symbol: "verify_reflection".to_string(),
            parent_symbol: String::new(),
            heading: String::new(),
            content_hash: [0u8; 32],
        });
        docs.push(
            "def verify_reflection(trace, metric): return reflection_budget_check(trace, metric)",
        );
        lanes.push(Lane::Code as u8);

        for i in 2..27u32 {
            chunks.push(ChunkMeta {
                doc_id: i,
                relpath: format!("pkg/mod_{i}.py"),
                lane: Lane::Code,
                language: "python".to_string(),
                line_start: 1,
                line_end: 5,
                symbol: "common_helper_fn".to_string(),
                parent_symbol: String::new(),
                heading: String::new(),
                content_hash: [0u8; 32],
            });
            docs.push("def common_helper_fn(): return 0");
            lanes.push(Lane::Code as u8);
        }

        let mut by_relpath: HashMap<String, Vec<u32>> = HashMap::new();
        for c in &chunks {
            by_relpath
                .entry(c.relpath.clone())
                .or_default()
                .push(c.doc_id);
        }
        let symbol_index = build_symbol_index(&chunks);
        let bm25 = Bm25Index::build(&docs, &lanes);

        let f0 = extract_file_structure("pkg/seed.py", Lane::Code, "python", docs[0]);
        let f1 = extract_file_structure("pkg/callee.py", Lane::Code, "python", docs[1]);
        let graph = StructuralGraph::build(&[f0, f1]);

        let index = LoadedIndex {
            manifest: IndexManifest {
                root: "/nonexistent".to_string(),
                memory_dir: None,
                profile: "fast".to_string(),
                files: 27,
                chunks: chunks.len(),
                has_sparse: false,
                has_dense: false,
                has_late: false,
                has_graph: true,
                sparse_vocab: 0,
                dense_dim: 0,
                late_dim: 0,
                lane_counts: BTreeMap::new(),
                backend: "scalar".to_string(),
            },
            chunks,
            by_relpath,
            symbol_index,
            bm25,
            sparse: None,
            dense: None,
            late: None,
            graph: Some(graph.clone()),
        };

        // Rare exact symbol matches with high weight 1.1
        let (hits, w) = run_exact_leg(&index, "Where is FeedbackMetric?", LaneMask::ALL, 10);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].doc_id, 0);
        assert!((w - 1.1).abs() < 1e-6);

        // Over-DF-cap symbol (25 > 20) is gated out
        let (over_hits, over_w) = run_exact_leg(&index, "Find common_helper_fn", LaneMask::ALL, 10);
        assert!(over_hits.is_empty());
        assert_eq!(over_w, 0.0);

        // Generic filename extension produces zero exact hits
        let (ext_hits, _) = run_exact_leg(&index, "Check session.json defaults", LaneMask::ALL, 10);
        assert!(ext_hits.is_empty());

        // Native cg_1hop expands pkg/seed.py -> pkg/callee.py when query verifies >= 2 terms
        let stage1 = vec![FusedHit {
            doc_id: 0,
            score: 0.05,
            why: BTreeMap::new(),
        }];
        let cg = run_cg_1hop_leg(
            &index,
            &graph,
            &stage1,
            "verify_reflection trace metric",
            LaneMask::ALL,
            10,
        );
        assert_eq!(cg.len(), 1);
        assert_eq!(cg[0].doc_id, 1);

        // Unrelated query fails the >=2 term verification gate
        let cg_unverified = run_cg_1hop_leg(
            &index,
            &graph,
            &stage1,
            "completely unrelated zebra",
            LaneMask::ALL,
            10,
        );
        assert!(cg_unverified.is_empty());
    }

    #[test]
    fn token_budget_keeps_generous_card_lines_and_suppresses_omit_hints() {
        // CLI check: --token-budget does not clamp card_lines down to 24
        let cli = Cli::try_parse_from([
            "gesearch",
            "search",
            "compile",
            "--token-budget",
            "3000",
            "--no-omit-hints",
            "--rerank-mode",
            "rrf-blend",
        ])
        .expect("parse search with token-budget, no-omit-hints, and rerank-mode");
        match cli.cmd {
            Command::Search {
                card_lines,
                token_budget,
                no_omit_hints,
                rerank_mode,
                ..
            } => {
                assert_eq!(token_budget, Some(3000));
                assert_eq!(card_lines.unwrap_or(DEFAULT_CARD_LINES), 80);
                assert!(no_omit_hints);
                assert_eq!(rerank_mode, RerankMode::RrfBlend);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        // Explicit --card-lines still overrides default 80
        let cli_override = Cli::try_parse_from([
            "gesearch",
            "search",
            "compile",
            "--token-budget",
            "3000",
            "--card-lines",
            "32",
        ])
        .expect("parse explicit card-lines override");
        match cli_override.cmd {
            Command::Search { card_lines, .. } => {
                assert_eq!(card_lines.unwrap_or(DEFAULT_CARD_LINES), 32);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        // Head+tail fallback branch (no matching query terms) must suppress omit hints
        // both when compact=true (--token-budget) and when suppress_omit_hints=true (--no-omit-hints).
        let mut src = String::from("def big_fn():\n");
        for i in 1..=90 {
            src.push_str(&format!("    x_{i} = {i}\n"));
        }
        let meta = ChunkMeta {
            doc_id: 0,
            relpath: "pkg/big.py".to_string(),
            lane: Lane::Code,
            language: "python".to_string(),
            line_start: 1,
            line_end: 91,
            symbol: "big_fn".to_string(),
            parent_symbol: String::new(),
            heading: String::new(),
            content_hash: [0u8; 32],
        };
        let card_compact =
            build_source_card_from_content_for_query(&meta, &src, 40, "nomatch_zebra", true, false);
        assert!(card_compact.read_hint.is_none());
        assert!(!card_compact.snippet.contains("lines omitted"));
        assert!(!card_compact.snippet.contains("read pkg/big.py"));

        let card_no_omit =
            build_source_card_from_content_for_query(&meta, &src, 40, "nomatch_zebra", false, true);
        assert!(card_no_omit.read_hint.is_none());
        assert!(!card_no_omit.snippet.contains("lines omitted"));
        assert!(!card_no_omit.snippet.contains("read pkg/big.py"));
    }

    #[test]
    fn rerank_mode_rrf_blend_preserves_stage1_exact_hits() {
        use gesearch_index::{FusedHit, ScoredDoc};
        use std::collections::BTreeMap;

        let stage1: Vec<FusedHit> = (0..10u32)
            .map(|id| FusedHit {
                doc_id: id,
                score: 1.0 - (id as f32) * 0.05,
                why: BTreeMap::from([("bm25".to_string(), id as usize + 1)]),
            })
            .collect();
        // Suppose MaxSim demotes Stage-1 #1 (doc 0) all the way to #10, and promotes doc 9 to #1.
        let reranked: Vec<ScoredDoc> = (0..10u32)
            .rev()
            .map(|id| ScoredDoc {
                doc_id: id,
                score: 10.0 - (9 - id) as f32,
            })
            .collect();

        let replaced =
            apply_late_rerank_mode(stage1.clone(), reranked.clone(), RerankMode::Replace);
        assert_eq!(replaced[0].doc_id, 9);
        assert_eq!(replaced.last().expect("last").doc_id, 0);

        let blended = apply_late_rerank_mode(stage1, reranked, RerankMode::RrfBlend);
        // Under symmetric RRF blend (k=60), doc 0 (1/61 + 1/70) and doc 9 (1/70 + 1/61) tie at the top
        // (and tie-break by doc_id -> doc 0 stays #1, doc 9 is #2) instead of doc 0 dropping to #10.
        assert_eq!(blended[0].doc_id, 0);
        assert_eq!(blended[1].doc_id, 9);
        assert_eq!(blended[0].why.get("stage1_rrf"), Some(&1));
        assert_eq!(blended[0].why.get("late_rerank"), Some(&10));
    }

    #[test]
    fn rerank_mode_defaults_to_rrf_blend_and_allows_replace_override() {
        assert_eq!(RerankMode::default(), RerankMode::RrfBlend);

        let cli_search = Cli::try_parse_from(["gesearch", "search", "compile"])
            .expect("parse search default rerank_mode");
        match cli_search.cmd {
            Command::Search { rerank_mode, .. } => {
                assert_eq!(rerank_mode, RerankMode::RrfBlend);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_batch = Cli::try_parse_from(["gesearch", "batch", "-"])
            .expect("parse batch default rerank_mode");
        match cli_batch.cmd {
            Command::Batch { rerank_mode, .. } => {
                assert_eq!(rerank_mode, RerankMode::RrfBlend);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_replace =
            Cli::try_parse_from(["gesearch", "search", "compile", "--rerank-mode", "replace"])
                .expect("parse explicit --rerank-mode replace");
        match cli_replace.cmd {
            Command::Search { rerank_mode, .. } => {
                assert_eq!(rerank_mode, RerankMode::Replace);
            }
            other => panic!("unexpected cmd: {other:?}"),
        }
    }

    #[test]
    fn profile_presets_parse_and_resolve_models() {
        assert_eq!(RacineProfile::default(), RacineProfile::Fast);

        // Default profile across index, search, batch, serve, doctor
        let cli_idx = Cli::try_parse_from(["gesearch", "index", "."]).expect("parse index");
        match cli_idx.cmd {
            Command::Index { profile, .. } => assert_eq!(profile, RacineProfile::Fast),
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_search = Cli::try_parse_from([
            "gesearch",
            "search",
            "--profile",
            "accurate",
            "how",
            "does",
            "rerank",
            "work",
        ])
        .expect("parse accurate search");
        match cli_search.cmd {
            Command::Search { profile, query, .. } => {
                assert_eq!(profile, RacineProfile::Accurate);
                assert_eq!(join_query(query), "how does rerank work");
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_batch = Cli::try_parse_from(["gesearch", "batch", "-", "--profile", "accurate"])
            .expect("parse accurate batch");
        match cli_batch.cmd {
            Command::Batch { profile, .. } => assert_eq!(profile, RacineProfile::Accurate),
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_serve = Cli::try_parse_from([
            "gesearch",
            "serve",
            "--index-dir",
            "/tmp/idx",
            "--profile",
            "accurate",
        ])
        .expect("parse accurate serve");
        match cli_serve.cmd {
            Command::Serve { profile, .. } => assert_eq!(profile, RacineProfile::Accurate),
            other => panic!("unexpected cmd: {other:?}"),
        }

        let cli_doc = Cli::try_parse_from(["gesearch", "doctor", "--profile", "accurate"])
            .expect("parse doctor");
        match cli_doc.cmd {
            Command::Doctor { profile, .. } => assert_eq!(profile, RacineProfile::Accurate),
            other => panic!("unexpected cmd: {other:?}"),
        }

        // Model file resolution in a temporary models directory
        let tmp =
            std::env::temp_dir().join(format!("gesearch_profile_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).expect("mkdir tmp");
        std::fs::write(tmp.join("late-xs.racine"), b"stub").expect("write late-xs");

        assert_eq!(
            resolve_late_model_path(&tmp, RacineProfile::Fast),
            Some(tmp.join("late-xs.racine"))
        );
        assert_eq!(resolve_late_model_path(&tmp, RacineProfile::Accurate), None);
        let err_msg = missing_accurate_model_error(&tmp).to_string();
        assert!(err_msg.contains("late.racine"));
        assert!(err_msg.contains("--profile fast"));

        std::fs::write(tmp.join("linkup-racine-late.racine"), b"stub").expect("write linkup");
        assert_eq!(
            resolve_late_model_path(&tmp, RacineProfile::Accurate),
            Some(tmp.join("linkup-racine-late.racine"))
        );

        std::fs::write(tmp.join("late.racine"), b"stub").expect("write late");
        assert_eq!(
            resolve_late_model_path(&tmp, RacineProfile::Accurate),
            Some(tmp.join("late.racine"))
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lane_memory_aliases_trace_and_indexes_episode_cards() {
        // Lane::parse & LaneMask::parse alias memory -> Trace (lane_u8 = 4)
        assert_eq!(Lane::parse("memory"), Some(Lane::Trace));
        assert_eq!(Lane::Trace as u8, 4);
        let mask = LaneMask::parse("memory");
        assert!(mask.allows_u8(4));
        assert!(!mask.allows_u8(Lane::Code as u8));
        assert!(!mask.allows_u8(Lane::Docs as u8));

        // classify_relpath puts memory/*.md and *.jsonl into Lane::Trace, while README.md stays Docs
        assert_eq!(
            classify_relpath("memory/ep_001.md"),
            Some((Lane::Trace, "markdown"))
        );
        assert_eq!(
            classify_relpath("notes/episodes.jsonl"),
            Some((Lane::Trace, "jsonl"))
        );
        assert_eq!(
            classify_relpath("README.md"),
            Some((Lane::Docs, "markdown"))
        );

        // CLI accepts --lane memory and --memory-dir
        let cli_idx = Cli::try_parse_from([
            "gesearch",
            "index",
            ".",
            "--lane",
            "memory",
            "--memory-dir",
            "/tmp/episodes",
        ])
        .expect("parse index memory");
        match cli_idx.cmd {
            Command::Index {
                lane, memory_dir, ..
            } => {
                assert_eq!(lane, "memory");
                assert_eq!(memory_dir, Some(PathBuf::from("/tmp/episodes")));
            }
            other => panic!("unexpected cmd: {other:?}"),
        }

        // End-to-end BM25+ indexing & retrieval of Episode Cards with --lane memory --token-budget 300
        let root =
            std::env::temp_dir().join(format!("gesearch_memory_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let mem_dir = root.join("external_episodes");
        let idx_dir = root.join("idx");
        std::fs::create_dir_all(root.join("src")).expect("mkdir src");
        std::fs::create_dir_all(root.join("memory")).expect("mkdir memory");
        std::fs::create_dir_all(&mem_dir).expect("mkdir ext mem");

        std::fs::write(
            root.join("src/lib.rs"),
            "pub fn unrelated_code() -> i32 { 42 }\n",
        )
        .expect("write code");
        std::fs::write(
            root.join("memory/ep_retry.md"),
            "# Episode: Backoff Jitter Fix\nFixed thundering herd retry storm in gateway worker using decorrelated jitter.\n",
        )
        .expect("write md episode");
        std::fs::write(
            mem_dir.join("traces.jsonl"),
            "{\"id\":\"ep_cache_01\",\"title\":\"KV cache eviction\",\"summary\":\"Increased LRU ring capacity to stop thrashing under burst load.\"}\n",
        )
        .expect("write jsonl episode");

        let report = build_index(
            &root,
            &idx_dir,
            &root.join("no_models"),
            Some(&mem_dir),
            RacineProfile::Fast,
            LaneMask::parse("all"),
            false,
            false,
            false,
        )
        .expect("build lexical index with memory_dir");
        assert_eq!(report.manifest.lane_counts.get("trace"), Some(&2));
        assert_eq!(report.manifest.lane_counts.get("code"), Some(&1));

        let loaded = LoadedIndex::open(&idx_dir).expect("open index");
        let resp = run_bm25_query(
            &loaded,
            "decorrelated jitter gateway retry",
            "memory",
            10,
            true,
            80,
            Some(300),
            true,
        );
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].lane, "trace");
        assert!(resp.hits[0].relpath.contains("ep_retry.md"));
        assert!(resp.packed_tokens.unwrap_or(999) <= 300);

        let resp_ext = run_bm25_query(
            &loaded,
            "KV cache eviction LRU ring",
            "memory",
            10,
            true,
            80,
            Some(300),
            true,
        );
        assert_eq!(resp_ext.hits.len(), 1);
        assert_eq!(resp_ext.hits[0].lane, "trace");
        assert!(resp_ext.hits[0].card.is_some());
        assert!(resp_ext.packed_tokens.unwrap_or(999) <= 300);

        let _ = std::fs::remove_dir_all(&root);
    }
}
