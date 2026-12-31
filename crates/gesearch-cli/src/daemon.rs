//! Warm `gesearchd` Unix-socket daemon keeping `racine-cpu` INT8
//! models and mmap'd `.hseg` segments resident in memory for `<15 ms` E2E gestalt queries.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use clap::Parser;
use gesearch_index::{LateEncoder, LateScratch};
use serde::{Deserialize, Serialize};

use crate::engine::{
    IndexManifest, LoadedIndex, LoadedModels, QueryParams, QueryResponse, RacineProfile,
    format_single_leg_hits, resolve_models_dir, run_batch_queries, run_gestalt_query,
};

#[derive(Debug, Parser)]
#[command(
    name = "gesearchd",
    version,
    about = "Warm Unix-socket daemon for geSearch (gesearch / gestalt-search)",
    long_about = "Keeps racine-cpu INT8 models and mmap'd .hseg segments resident in memory \
                  for sub-15 ms (fast) or ~79 ms (accurate) gestalt hybrid queries."
)]
struct DaemonCli {
    /// Index directory to serve (default: ./.gesearch)
    #[arg(long, default_value = ".gesearch")]
    index_dir: PathBuf,
    /// Directory containing exported racine-cpu models (or set GESEARCH_MODELS_DIR / RACINE_MODELS_DIR)
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// Racine late-interaction preset (`fast` = late-xs.racine, `accurate` = full 149M late.racine)
    #[arg(long, value_enum, default_value_t = RacineProfile::Fast)]
    profile: RacineProfile,
    /// Unix socket path (default: ~/.cache/gesearch/gesearchd.sock or $GESEARCH_SOCK)
    #[arg(long)]
    socket: Option<PathBuf>,
}

/// Entrypoint for the standalone `gesearchd` daemon binary.
pub fn run_daemon_cli() -> Result<()> {
    let cli = DaemonCli::parse();
    let m_dir = resolve_models_dir(cli.models_dir);
    let sock = cli.socket.unwrap_or_else(default_socket_path);
    serve(&cli.index_dir, &m_dir, cli.profile, &sock)
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Ping,
    Status,
    Search { params: QueryParams },
    BatchSearch { queries: Vec<QueryParams> },
    Rerank { query: String, candidates: Vec<u32> },
    Shutdown,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DaemonResponse {
    Pong { backend: String },
    Status { manifest: IndexManifest },
    Search { result: QueryResponse },
    BatchSearch { results: Vec<QueryResponse> },
    Error { message: String },
    Bye,
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(p) = std::env::var("GESEARCH_SOCK")
        && !p.is_empty()
    {
        return PathBuf::from(p);
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("gesearch/gesearchd.sock");
    }
    let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(home).join(".cache/gesearch/gesearchd.sock")
}

/// Try sending one JSON-line request to a running `gesearchd` daemon.
pub fn try_request(sock_path: &Path, req: &DaemonRequest) -> Option<DaemonResponse> {
    let mut stream = UnixStream::connect(sock_path).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut line = serde_json::to_string(req).ok()?;
    line.push('\n');
    stream.write_all(line.as_bytes()).ok()?;
    let mut reader = BufReader::new(stream);
    let mut resp = String::new();
    reader.read_line(&mut resp).ok()?;
    serde_json::from_str::<DaemonResponse>(&resp).ok()
}

/// Start the warm `gesearchd` daemon on `sock_path`.
pub fn serve(
    index_dir: &Path,
    models_dir: &Path,
    profile: RacineProfile,
    sock_path: &Path,
) -> Result<()> {
    if let Some(parent) = sock_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    if sock_path.exists() {
        let _ = std::fs::remove_file(sock_path);
    }

    let index = Arc::new(LoadedIndex::open(index_dir)?);
    let models = Arc::new(LoadedModels::load(
        models_dir,
        profile,
        index.manifest.has_sparse,
        index.manifest.has_dense,
        index.manifest.has_late,
    )?);

    let listener = UnixListener::bind(sock_path)
        .with_context(|| format!("failed to bind socket {}", sock_path.display()))?;
    let _ = std::fs::set_permissions(sock_path, std::fs::Permissions::from_mode(0o600));

    eprintln!(
        "gesearchd listening on {} (profile={}, chunks={}, sparse={}, dense={}, late={}, backend={})",
        sock_path.display(),
        profile.as_str(),
        index.manifest.chunks,
        index.manifest.has_sparse,
        index.manifest.has_dense,
        index.manifest.has_late,
        index.manifest.backend,
    );

    for incoming in listener.incoming() {
        let Ok(stream) = incoming else {
            continue;
        };
        let mut shutdown = false;
        let mut reader = BufReader::new(stream.try_clone()?);
        let mut writer = stream;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 0 {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                line.clear();
                continue;
            }
            let resp = match serde_json::from_str::<DaemonRequest>(trimmed) {
                Ok(DaemonRequest::Ping) => DaemonResponse::Pong {
                    backend: index.manifest.backend.clone(),
                },
                Ok(DaemonRequest::Status) => DaemonResponse::Status {
                    manifest: index.manifest.clone(),
                },
                Ok(DaemonRequest::Search { params }) => {
                    match run_gestalt_query(&index, &models, &params) {
                        Ok(result) => DaemonResponse::Search { result },
                        Err(e) => DaemonResponse::Error {
                            message: e.to_string(),
                        },
                    }
                }
                Ok(DaemonRequest::BatchSearch { queries }) => {
                    let res = run_batch_queries(&index, &models, &queries);
                    let mut out = Vec::with_capacity(res.len());
                    let mut err_msg = None;
                    for r in res {
                        match r {
                            Ok(q) => out.push(q),
                            Err(e) => {
                                err_msg = Some(e.to_string());
                                break;
                            }
                        }
                    }
                    if let Some(message) = err_msg {
                        DaemonResponse::Error { message }
                    } else {
                        DaemonResponse::BatchSearch { results: out }
                    }
                }
                Ok(DaemonRequest::Rerank { query, candidates }) => {
                    match (index.late.as_ref(), models.late.as_ref()) {
                        (Some(reader), Some(m)) => {
                            let t0 = Instant::now();
                            match LateEncoder::encode_query(m, &query) {
                                Ok(qmv) => {
                                    let mut sc = LateScratch::default();
                                    let hits = reader.rerank_maxsim(&qmv, &candidates, &mut sc);
                                    let result = format_single_leg_hits(
                                        &index,
                                        "late_rerank",
                                        &hits,
                                        &query,
                                        t0.elapsed().as_secs_f64() * 1000.0,
                                    );
                                    DaemonResponse::Search { result }
                                }
                                Err(e) => DaemonResponse::Error {
                                    message: format!("late query encode: {e}"),
                                },
                            }
                        }
                        _ => DaemonResponse::Error {
                            message: "late model or late.hseg not loaded".to_string(),
                        },
                    }
                }
                Ok(DaemonRequest::Shutdown) => {
                    shutdown = true;
                    DaemonResponse::Bye
                }
                Err(e) => DaemonResponse::Error {
                    message: format!("invalid request: {e}"),
                },
            };
            let mut out = serde_json::to_string(&resp)?;
            out.push('\n');
            writer.write_all(out.as_bytes())?;
            line.clear();
            if shutdown {
                break;
            }
        }
        if shutdown {
            break;
        }
    }
    let _ = std::fs::remove_file(sock_path);
    Ok(())
}
