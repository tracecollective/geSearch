//! Pure-Rust HuggingFace model fetcher & `.racine` / `.ractok` converter for `gesearch models fetch`.

use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use racine_cpu::export::{ExportDtype, export_model_dir, export_tokenizer};
use serde::{Deserialize, Serialize};

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";

/// Which Racine model tier(s) to fetch and convert.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "kebab-case")]
pub enum FetchProfile {
    /// Fast tier (`sparse-xs`, `dense-xs`, `late-xs`, and `tokenizer.ractok`).
    #[default]
    Fast,
    /// Accurate tier (`sparse-xs`, `dense-xs`, full 149M `late`, and `tokenizer.ractok`).
    Accurate,
    /// Both `fast` and `accurate` tiers (`sparse-xs`, `dense-xs`, `late-xs`, `late`, and `tokenizer.ractok`).
    All,
}

impl FetchProfile {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fast => "fast",
            Self::Accurate => "accurate",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ModelSpec {
    name: &'static str,
    repo_id: &'static str,
    out_filename: &'static str,
    has_dense_proj: bool,
}

const SPARSE_XS: ModelSpec = ModelSpec {
    name: "sparse-xs",
    repo_id: "Linkup-Platform/linkup-racine-sparse-xs",
    out_filename: "sparse-xs.racine",
    has_dense_proj: false,
};

const DENSE_XS: ModelSpec = ModelSpec {
    name: "dense-xs",
    repo_id: "Linkup-Platform/linkup-racine-dense-xs",
    out_filename: "dense-xs.racine",
    has_dense_proj: false,
};

const LATE_XS: ModelSpec = ModelSpec {
    name: "late-xs",
    repo_id: "Linkup-Platform/linkup-racine-late-xs",
    out_filename: "late-xs.racine",
    has_dense_proj: true,
};

const LATE_ACCURATE: ModelSpec = ModelSpec {
    name: "late",
    repo_id: "Linkup-Platform/linkup-racine-late",
    out_filename: "late.racine",
    has_dense_proj: true,
};

fn specs_for_profile(profile: FetchProfile) -> &'static [ModelSpec] {
    match profile {
        FetchProfile::Fast => &[SPARSE_XS, DENSE_XS, LATE_XS],
        FetchProfile::Accurate => &[SPARSE_XS, DENSE_XS, LATE_ACCURATE],
        FetchProfile::All => &[SPARSE_XS, DENSE_XS, LATE_XS, LATE_ACCURATE],
    }
}

/// Default output directory for `gesearch models fetch`.
pub fn default_fetch_out_dir() -> PathBuf {
    for var in ["GESEARCH_MODELS_DIR", "RACINE_MODELS_DIR"] {
        if let Ok(env_p) = std::env::var(var)
            && !env_p.is_empty()
        {
            return PathBuf::from(env_p);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME")
        && !xdg.is_empty()
    {
        return PathBuf::from(xdg).join("gesearch/models");
    }
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
    {
        return PathBuf::from(home).join(".cache/gesearch/models");
    }
    PathBuf::from("models")
}

/// Resolve the HuggingFace endpoint URL, honoring `HF_ENDPOINT`.
pub fn resolve_hf_endpoint() -> String {
    std::env::var("HF_ENDPOINT")
        .ok()
        .map(|s| s.trim().trim_end_matches('/').to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| DEFAULT_HF_ENDPOINT.to_string())
}

/// Resolve an optional HuggingFace bearer token from `HF_TOKEN` or `HUGGING_FACE_HUB_TOKEN`.
pub fn resolve_hf_token() -> Option<String> {
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(tok) = std::env::var(var) {
            let trimmed = tok.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

/// Status of a single fetched artifact.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchedArtifact {
    pub name: String,
    pub repo_id: String,
    pub path: String,
    pub status: String,
    pub bytes: u64,
}

/// Summary report returned by `fetch_models`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchReport {
    pub profile: String,
    pub endpoint: String,
    pub out_dir: String,
    pub artifacts: Vec<FetchedArtifact>,
}

fn build_http_agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_response(Some(Duration::from_secs(120)))
        .user_agent(format!("gesearch/{}", env!("CARGO_PKG_VERSION")))
        .build();
    config.into()
}

fn download_file(
    agent: &ureq::Agent,
    endpoint: &str,
    token: Option<&str>,
    repo_id: &str,
    rel_path: &str,
    dest: &Path,
    required: bool,
) -> Result<bool> {
    let url = format!("{endpoint}/{repo_id}/resolve/main/{rel_path}");
    let mut req = agent.get(&url);
    if let Some(tok) = token {
        req = req.header("Authorization", &format!("Bearer {tok}"));
    }

    let resp = match req.call() {
        Ok(r) => r,
        Err(ureq::Error::StatusCode(404)) if !required => return Ok(false),
        Err(e) => bail!("failed to download {url}: {e}"),
    };

    if let Some(parent) = dest.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    let mut reader = resp.into_body().into_reader();
    let file = File::create(dest).with_context(|| format!("create {}", dest.display()))?;
    let mut writer = BufWriter::new(file);
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("read stream from {url}"))?;
        if n == 0 {
            break;
        }
        writer.write_all(&buf[..n])?;
    }
    writer.flush()?;
    Ok(true)
}

fn make_staging_dir(out_dir: &Path, tag: &str) -> Result<PathBuf> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = out_dir
        .join(".staging")
        .join(format!("{tag}_{}_{nanos}", std::process::id()));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Download HuggingFace `safetensors` + JSON configs for `profile` and convert them directly
/// into compact `.racine` + `tokenizer.ractok` files in `out_dir`.
pub fn fetch_models(
    profile: FetchProfile,
    out_dir: &Path,
    force: bool,
    quiet: bool,
) -> Result<FetchReport> {
    let endpoint = resolve_hf_endpoint();
    let token = resolve_hf_token();
    fetch_models_with_endpoint(profile, out_dir, force, quiet, &endpoint, token.as_deref())
}

/// Download and convert Racine models from an explicit HuggingFace-compatible endpoint URL.
pub fn fetch_models_with_endpoint(
    profile: FetchProfile,
    out_dir: &Path,
    force: bool,
    quiet: bool,
    endpoint: &str,
    token: Option<&str>,
) -> Result<FetchReport> {
    fs::create_dir_all(out_dir)
        .with_context(|| format!("create output dir {}", out_dir.display()))?;

    let endpoint = endpoint.trim().trim_end_matches('/').to_string();
    let agent = build_http_agent();
    let specs = specs_for_profile(profile);

    let mut artifacts = Vec::with_capacity(specs.len() + 1);
    let tok_out = out_dir.join("tokenizer.ractok");
    let mut need_tokenizer = force || !tok_out.exists();

    for spec in specs {
        let model_out = out_dir.join(spec.out_filename);
        if !force && model_out.exists() {
            let bytes = fs::metadata(&model_out)?.len();
            if !quiet {
                eprintln!(
                    "  [skip] {:10} -> {} ({:.2} MiB, already exists)",
                    spec.name,
                    model_out.display(),
                    bytes as f64 / (1024.0 * 1024.0)
                );
            }
            artifacts.push(FetchedArtifact {
                name: spec.name.to_string(),
                repo_id: spec.repo_id.to_string(),
                path: model_out.display().to_string(),
                status: "cached".to_string(),
                bytes,
            });
            continue;
        }

        let staging = make_staging_dir(out_dir, spec.name)?;
        let result = (|| -> Result<u64> {
            if !quiet {
                eprintln!("  [fetch] {:9} <- {}/{}", spec.name, endpoint, spec.repo_id);
            }
            download_file(
                &agent,
                &endpoint,
                token,
                spec.repo_id,
                "config.json",
                &staging.join("config.json"),
                true,
            )?;
            download_file(
                &agent,
                &endpoint,
                token,
                spec.repo_id,
                "tokenizer_config.json",
                &staging.join("tokenizer_config.json"),
                false,
            )?;
            download_file(
                &agent,
                &endpoint,
                token,
                spec.repo_id,
                "config_sentence_transformers.json",
                &staging.join("config_sentence_transformers.json"),
                false,
            )?;
            download_file(
                &agent,
                &endpoint,
                token,
                spec.repo_id,
                "model.safetensors",
                &staging.join("model.safetensors"),
                true,
            )?;
            if spec.has_dense_proj {
                download_file(
                    &agent,
                    &endpoint,
                    token,
                    spec.repo_id,
                    "1_Dense/model.safetensors",
                    &staging.join("1_Dense").join("model.safetensors"),
                    true,
                )?;
            }
            if need_tokenizer {
                let tok_json = staging.join("tokenizer.json");
                download_file(
                    &agent,
                    &endpoint,
                    token,
                    spec.repo_id,
                    "tokenizer.json",
                    &tok_json,
                    true,
                )?;
                let tok_rep = export_tokenizer(&tok_json, &tok_out)?;
                if !quiet {
                    eprintln!(
                        "  [ok]    tokenizer  -> {} ({:.2} MiB, {} merges)",
                        tok_out.display(),
                        tok_rep.bytes_written as f64 / (1024.0 * 1024.0),
                        tok_rep.n_merges
                    );
                }
                artifacts.push(FetchedArtifact {
                    name: "tokenizer".to_string(),
                    repo_id: spec.repo_id.to_string(),
                    path: tok_out.display().to_string(),
                    status: "fetched".to_string(),
                    bytes: tok_rep.bytes_written,
                });
                need_tokenizer = false;
            }

            let rep = export_model_dir(&staging, &model_out, ExportDtype::Bf16)?;
            if !quiet {
                eprintln!(
                    "  [ok]    {:10} -> {} ({:.2} MiB, {} tensors)",
                    spec.name,
                    model_out.display(),
                    rep.bytes_written as f64 / (1024.0 * 1024.0),
                    rep.n_tensors
                );
            }
            Ok(rep.bytes_written)
        })();

        let _ = fs::remove_dir_all(&staging);
        let bytes = result?;
        artifacts.push(FetchedArtifact {
            name: spec.name.to_string(),
            repo_id: spec.repo_id.to_string(),
            path: model_out.display().to_string(),
            status: "fetched".to_string(),
            bytes,
        });
    }

    // If all model .racine files were cached, still ensure tokenizer.ractok is fetched if missing.
    if need_tokenizer {
        let tok_repo = specs[0].repo_id;
        let staging = make_staging_dir(out_dir, "tokenizer")?;
        let result = (|| -> Result<u64> {
            if !quiet {
                eprintln!("  [fetch] tokenizer  <- {endpoint}/{tok_repo}");
            }
            let tok_json = staging.join("tokenizer.json");
            download_file(
                &agent,
                &endpoint,
                token,
                tok_repo,
                "tokenizer.json",
                &tok_json,
                true,
            )?;
            let rep = export_tokenizer(&tok_json, &tok_out)?;
            if !quiet {
                eprintln!(
                    "  [ok]    tokenizer  -> {} ({:.2} MiB, {} merges)",
                    tok_out.display(),
                    rep.bytes_written as f64 / (1024.0 * 1024.0),
                    rep.n_merges
                );
            }
            Ok(rep.bytes_written)
        })();
        let _ = fs::remove_dir_all(&staging);
        let bytes = result?;
        artifacts.push(FetchedArtifact {
            name: "tokenizer".to_string(),
            repo_id: tok_repo.to_string(),
            path: tok_out.display().to_string(),
            status: "fetched".to_string(),
            bytes,
        });
    } else if !artifacts.iter().any(|a| a.name == "tokenizer") {
        let bytes = fs::metadata(&tok_out)?.len();
        if !quiet {
            eprintln!(
                "  [skip] tokenizer  -> {} ({:.2} MiB, already exists)",
                tok_out.display(),
                bytes as f64 / (1024.0 * 1024.0)
            );
        }
        artifacts.push(FetchedArtifact {
            name: "tokenizer".to_string(),
            repo_id: specs[0].repo_id.to_string(),
            path: tok_out.display().to_string(),
            status: "cached".to_string(),
            bytes,
        });
    }

    // Remove empty .staging directory if nothing else is inside
    let staging_root = out_dir.join(".staging");
    let _ = fs::remove_dir(&staging_root);

    Ok(FetchReport {
        profile: profile.as_str().to_string(),
        endpoint,
        out_dir: out_dir.display().to_string(),
        artifacts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use racine_cpu::RacineTokenizer;
    use racine_cpu::format::RacineFile;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use std::thread;

    fn build_st(entries: &[(&str, &str, Vec<usize>, Vec<u8>)]) -> Vec<u8> {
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
        let header_bytes =
            serde_json::to_vec(&serde_json::Value::Object(header)).expect("header json");
        let mut out = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&payload);
        out
    }

    fn synthetic_tokenizer_json() -> Vec<u8> {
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
        let mut vocab = serde_json::Map::new();
        let mut next_id = 0u64;
        let mut extra = 0u32;
        for (b, &direct) in is_direct.iter().enumerate() {
            let ch = if direct {
                char::from_u32(b as u32).unwrap_or('\0')
            } else {
                let c = char::from_u32(256 + extra).unwrap_or('\0');
                extra += 1;
                c
            };
            vocab.insert(ch.to_string(), serde_json::Value::from(next_id));
            next_id += 1;
        }
        vocab.insert("\u{0120}_".to_string(), serde_json::Value::from(next_id));
        next_id += 1;
        let added = serde_json::json!([
            {"id": next_id, "content": "[CLS]"},
            {"id": next_id + 1, "content": "[SEP]"},
            {"id": next_id + 2, "content": "[PAD]"},
            {"id": next_id + 3, "content": "[UNK]"},
            {"id": next_id + 4, "content": "[Q]"},
            {"id": next_id + 5, "content": "[D]"}
        ]);
        serde_json::to_vec(&serde_json::json!({
            "model": {
                "type": "BPE",
                "vocab": serde_json::Value::Object(vocab),
                "merges": ["\u{0120} _"]
            },
            "added_tokens": added
        }))
        .expect("tok json")
    }

    #[test]
    fn fetch_models_downloads_converts_and_caches_pure_rust() {
        let mut files: HashMap<String, Vec<u8>> = HashMap::new();
        let w_bytes: Vec<u8> = [1.0f32, -0.5, 0.25, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let main_st = build_st(&[(
            "model.embeddings.weight",
            "F32",
            vec![2, 2],
            w_bytes.clone(),
        )]);
        let dense_st = build_st(&[("linear.weight", "F32", vec![2, 2], w_bytes)]);
        let cfg_sparse = br#"{"architectures":["SpladeModel"],"vocab_size":8,"hidden_size":2,"intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"layer_types":["full_attention"]}"#.to_vec();
        let cfg_std = br#"{"vocab_size":8,"hidden_size":2,"intermediate_size":4,"num_hidden_layers":1,"num_attention_heads":1,"layer_types":["full_attention"]}"#.to_vec();
        let tok_bytes = synthetic_tokenizer_json();

        for (repo, cfg, is_late) in [
            (
                "Linkup-Platform/linkup-racine-sparse-xs",
                &cfg_sparse,
                false,
            ),
            ("Linkup-Platform/linkup-racine-dense-xs", &cfg_std, false),
            ("Linkup-Platform/linkup-racine-late-xs", &cfg_std, true),
        ] {
            files.insert(format!("/{repo}/resolve/main/config.json"), cfg.clone());
            files.insert(
                format!("/{repo}/resolve/main/model.safetensors"),
                main_st.clone(),
            );
            files.insert(
                format!("/{repo}/resolve/main/tokenizer.json"),
                tok_bytes.clone(),
            );
            if is_late {
                files.insert(
                    format!("/{repo}/resolve/main/1_Dense/model.safetensors"),
                    dense_st.clone(),
                );
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock hf");
        let addr = listener.local_addr().expect("local addr");
        listener
            .set_nonblocking(true)
            .expect("nonblocking listener");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let files = Arc::new(files);
        let files_srv = Arc::clone(&files);

        let srv = thread::spawn(move || {
            while !stop_srv.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let mut reader = BufReader::new(&stream);
                        let mut req_line = String::new();
                        if reader.read_line(&mut req_line).is_ok() {
                            // Drain headers
                            loop {
                                let mut h = String::new();
                                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" {
                                    break;
                                }
                            }
                            let path = req_line.split_whitespace().nth(1).unwrap_or("");
                            if let Some(body) = files_srv.get(path) {
                                let hdr = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(hdr.as_bytes());
                                let _ = stream.write_all(body);
                            } else {
                                let _ = stream.write_all(
                                    b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                                );
                            }
                        }
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let out_dir = std::env::temp_dir().join(format!(
            "gesearch_fetch_test_{}_{nanos}",
            std::process::id()
        ));
        let endpoint = format!("http://{addr}");

        let rep1 = fetch_models_with_endpoint(
            FetchProfile::Fast,
            &out_dir,
            false,
            true,
            &endpoint,
            Some("test-token"),
        )
        .expect("first fetch");
        assert_eq!(rep1.artifacts.len(), 4);
        assert!(rep1.artifacts.iter().all(|a| a.status == "fetched"));

        // Verify all outputs are valid .racine / .ractok files
        let sp = RacineFile::open(&out_dir.join("sparse-xs.racine")).expect("open sparse");
        assert_eq!(sp.header.kind, "sparse");
        let dn = RacineFile::open(&out_dir.join("dense-xs.racine")).expect("open dense");
        assert_eq!(dn.header.kind, "dense");
        let lt = RacineFile::open(&out_dir.join("late-xs.racine")).expect("open late");
        assert_eq!(lt.header.kind, "late");
        assert_eq!(lt.header.late_dim, 2);
        let _tok = RacineTokenizer::load(&out_dir.join("tokenizer.ractok")).expect("open tok");

        // Second fetch without --force should skip everything as cached
        let rep2 =
            fetch_models_with_endpoint(FetchProfile::Fast, &out_dir, false, true, &endpoint, None)
                .expect("second fetch");
        assert_eq!(rep2.artifacts.len(), 4);
        assert!(rep2.artifacts.iter().all(|a| a.status == "cached"));

        stop.store(true, Ordering::Relaxed);
        let _ = srv.join();
        let _ = fs::remove_dir_all(&out_dir);
    }
}
