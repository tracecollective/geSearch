//! Fast pure-Rust structural code & docs chunker + 5-lane classifier
//! (`Code`, `Test`, `Docs`, `Lab`, `Trace`).
//!
//! Splits Python (`def`/`class`/`async def`), Rust (`fn`/`struct`/`impl`/`enum`/`trait`),
//! TS/JS (`function`/`class`/`export`), Go (`func`/`type`), and Markdown (`#` headings)
//! on structural boundaries with line-range tracking and symbol extraction.

use std::path::Path;

use crate::cas::chunk_content_hash;
use crate::traits::{ChunkMeta, Lane};

/// One chunked unit ready for indexing and neural encoding.
#[derive(Debug, Clone)]
pub struct ChunkUnit {
    pub meta: ChunkMeta,
    pub text: String,
    pub embed_text: String,
}

const EXCLUDE_DIRS: &[&str] = &[
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "target",
    "__pycache__",
    ".venv",
    "venv",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "vendor",
    ".gesearch",
    ".hsearch",
    ".hsearch-rs",
    ".bench_idx",
];

const MAX_FILE_BYTES: u64 = 512 * 1024;
const MAX_CHUNK_LINES: usize = 120;
const MIN_CHUNK_LINES: usize = 8;
/// Adjacent structural chunks smaller than this threshold are coalesced into
/// ~60-90 line AST blocks to cut cold-indexing latency without hurting recall.
const SMALL_CHUNK_LINES: usize = 30;
const COALESCE_TARGET_LINES: usize = 90;
/// Character budget for the neural `embed_text` view (~180-220 BPE tokens).
/// BM25+ still indexes the full `text` so lexical recall is 100% preserved.
const MAX_EMBED_CHARS: usize = 768;

/// Returns true if a directory name should be skipped during walking.
#[inline]
pub fn is_excluded_dir(name: &str) -> bool {
    EXCLUDE_DIRS.contains(&name)
}

/// Classify a repo-relative path into `(Lane, language)`.
pub fn classify_relpath(relpath: &str) -> Option<(Lane, &'static str)> {
    let lower = relpath.to_ascii_lowercase();
    let file_name = lower.rsplit('/').next().unwrap_or(&lower);
    if file_name.starts_with(".env")
        || file_name.ends_with(".lock")
        || file_name == "package-lock.json"
        || file_name == "uv.lock"
        || file_name == "cargo.lock"
    {
        return None;
    }

    let ext = file_name.rsplit('.').next()?;
    let lang = match ext {
        "py" | "pyi" => "python",
        "rs" => "rust",
        "ts" | "tsx" => "typescript",
        "js" | "jsx" | "mjs" => "javascript",
        "go" => "go",
        "blood" => "blood",
        "md" | "mdx" | "rst" | "txt" => "markdown",
        "jsonl" => "jsonl",
        "toml" | "yaml" | "yml" => "config",
        _ => return None,
    };

    let is_memory_path = lower.starts_with("memory/")
        || lower.contains("/memory/")
        || lower.starts_with("memories/")
        || lower.contains("/memories/")
        || lower.starts_with("traces/")
        || lower.contains("/traces/")
        || lower.starts_with("episodes/")
        || lower.contains("/episodes/");

    let lane = if lang == "jsonl" || (lang == "markdown" && is_memory_path) {
        Lane::Trace
    } else if lang == "markdown" {
        Lane::Docs
    } else if lower.starts_with("tests/")
        || lower.contains("/tests/")
        || lower.starts_with("test/")
        || lower.contains("/test/")
        || lower.contains("/__tests__/")
        || lower.contains("/__mocks__/")
        || lower.contains("/__fixtures__/")
        || file_name == "conftest.py"
        || file_name.starts_with("test_")
        || file_name.ends_with("_test.py")
        || file_name.ends_with("_test.rs")
        || file_name.ends_with("_test.go")
        || file_name.ends_with(".test.ts")
        || file_name.ends_with(".test.tsx")
        || file_name.ends_with(".test.js")
        || file_name.ends_with(".test.jsx")
        || file_name.ends_with(".spec.ts")
        || file_name.ends_with(".spec.tsx")
        || file_name.ends_with(".spec.js")
        || file_name.ends_with(".spec.jsx")
    {
        Lane::Test
    } else if lower.starts_with("bench/")
        || lower.contains("/bench/")
        || lower.starts_with("evals/")
        || lower.contains("/evals/")
        || lower.starts_with("lab/")
        || lower.contains("/lab/")
        || lower.starts_with("examples/")
        || lower.contains("/examples/")
        || lower.starts_with("scripts/")
    {
        Lane::Lab
    } else {
        Lane::Code
    };

    Some((lane, lang))
}

/// Recursively collect eligible `(abs_path, relpath, lane, language)` files under `root`.
pub fn walk_eligible_files(root: &Path) -> Vec<(std::path::PathBuf, String, Lane, &'static str)> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && !is_excluded_dir(name)
                {
                    stack.push(path);
                }
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
                continue;
            }
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            let rel_str = rel.to_string_lossy().replace('\\', "/");
            if let Some((lane, lang)) = classify_relpath(&rel_str) {
                out.push((path, rel_str, lane, lang));
            }
        }
    }
    out.sort_unstable_by(|a, b| a.1.cmp(&b.1));
    out
}

/// Detect whether `line` starts a top-level or class-level structural symbol.
fn detect_boundary(line: &str, lang: &str) -> Option<(String, bool)> {
    let trimmed = line.trim_start();
    let indent = line.len() - trimmed.len();
    match lang {
        "python" => {
            if indent <= 4 {
                for kw in ["def ", "async def ", "class "] {
                    if let Some(rest) = trimmed.strip_prefix(kw) {
                        let sym = rest
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .next()
                            .unwrap_or("");
                        if !sym.is_empty() {
                            return Some((sym.to_string(), kw == "class "));
                        }
                    }
                }
            }
            None
        }
        "rust" | "blood" => {
            if indent <= 4 {
                let s = trimmed
                    .strip_prefix("pub(crate) ")
                    .or_else(|| trimmed.strip_prefix("pub "))
                    .unwrap_or(trimmed);
                let s = s.strip_prefix("async ").unwrap_or(s);
                for kw in ["fn ", "struct ", "enum ", "trait ", "impl "] {
                    if let Some(rest) = s.strip_prefix(kw) {
                        let sym = rest
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == ':'))
                            .next()
                            .unwrap_or("");
                        if !sym.is_empty() {
                            return Some((sym.to_string(), kw == "impl " || kw == "struct "));
                        }
                    }
                }
            }
            None
        }
        "typescript" | "javascript" => {
            if indent <= 4 {
                let s = trimmed.strip_prefix("export ").unwrap_or(trimmed);
                let s = s.strip_prefix("default ").unwrap_or(s);
                let s = s.strip_prefix("async ").unwrap_or(s);
                for kw in ["function ", "class ", "interface ", "type "] {
                    if let Some(rest) = s.strip_prefix(kw) {
                        let sym = rest
                            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                            .next()
                            .unwrap_or("");
                        if !sym.is_empty() {
                            return Some((sym.to_string(), kw == "class "));
                        }
                    }
                }
            }
            None
        }
        "go" => {
            if indent <= 4 {
                if let Some(rest) = trimmed.strip_prefix("func ") {
                    let rest = if let Some(after_recv) = rest.strip_prefix('(') {
                        after_recv
                            .split_once(')')
                            .map(|(_, r)| r.trim_start())
                            .unwrap_or(rest)
                    } else {
                        rest
                    };
                    let sym = rest
                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .next()
                        .unwrap_or("");
                    if !sym.is_empty() {
                        return Some((sym.to_string(), false));
                    }
                } else if let Some(rest) = trimmed.strip_prefix("type ") {
                    let sym = rest
                        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                        .next()
                        .unwrap_or("");
                    if !sym.is_empty() {
                        return Some((sym.to_string(), true));
                    }
                }
            }
            None
        }
        "markdown" => {
            if trimmed.starts_with('#') {
                let h = trimmed.trim_start_matches('#').trim();
                if !h.is_empty() {
                    return Some((h.to_string(), false));
                }
            }
            None
        }
        _ => None,
    }
}

/// Recursively collect Episode Card files (`.jsonl`, `.md`, `.mdx`, `.txt`) under `memory_dir`,
/// assigning every file to `Lane::Trace` (`--lane memory`).
pub fn walk_memory_files(
    memory_dir: &Path,
    prefix: &str,
) -> Vec<(std::path::PathBuf, String, Lane, &'static str)> {
    let mut out = Vec::new();
    let mut stack = vec![memory_dir.to_path_buf()];
    let clean_prefix = prefix.trim_matches('/');
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in rd.flatten() {
            let path = entry.path();
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && !is_excluded_dir(name)
                {
                    stack.push(path);
                }
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            let Ok(meta) = entry.metadata() else {
                continue;
            };
            if meta.len() == 0 || meta.len() > MAX_FILE_BYTES {
                continue;
            }
            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.to_ascii_lowercase());
            let lang = match ext.as_deref() {
                Some("jsonl") => "jsonl",
                Some("md" | "mdx" | "rst" | "txt") => "markdown",
                _ => continue,
            };
            let Ok(rel) = path.strip_prefix(memory_dir) else {
                continue;
            };
            let rel_inner = rel.to_string_lossy().replace('\\', "/");
            let rel_str = if clean_prefix.is_empty() {
                rel_inner
            } else {
                format!("{clean_prefix}/{rel_inner}")
            };
            out.push((path, rel_str, Lane::Trace, lang));
        }
    }
    out.sort_unstable_by(|a, b| a.1.cmp(&b.1));
    out
}

/// Extract a short heading/title from a single JSONL Episode Card line if present.
fn extract_jsonl_heading(line: &str) -> String {
    let Ok(val) = serde_json::from_str::<serde_json::Value>(line) else {
        return String::new();
    };
    let Some(obj) = val.as_object() else {
        return String::new();
    };
    for key in ["title", "episode_id", "id", "topic", "summary"] {
        if let Some(s) = obj.get(key).and_then(|v| v.as_str()) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.chars().take(96).collect();
            }
        }
    }
    String::new()
}

/// Chunk a single file's UTF-8 contents into structural `ChunkUnit`s.
pub fn chunk_text(relpath: &str, lane: Lane, lang: &str, content: &str) -> Vec<ChunkUnit> {
    let lines: Vec<&str> = content.lines().collect();
    if lines.is_empty() {
        return Vec::new();
    }

    // JSONL Episode Cards: each non-empty line is an independent episodic record.
    if lang == "jsonl" {
        let mut out = Vec::new();
        for (idx, &line) in lines.iter().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let heading = extract_jsonl_heading(trimmed);
            let header = if !heading.is_empty() {
                format!("file: {relpath} | episode: {heading}")
            } else {
                format!("file: {relpath} | line: {}", idx + 1)
            };
            let embed_text = build_neural_embed_text(&header, trimmed, lang, MAX_EMBED_CHARS);
            let full_text = format!("{header}\n{trimmed}");
            let hash = chunk_content_hash(relpath, "", &heading, trimmed);
            out.push(ChunkUnit {
                meta: ChunkMeta {
                    doc_id: 0,
                    relpath: relpath.to_string(),
                    lane,
                    language: lang.to_string(),
                    line_start: (idx + 1) as u32,
                    line_end: (idx + 1) as u32,
                    symbol: String::new(),
                    parent_symbol: String::new(),
                    heading,
                    content_hash: hash,
                },
                text: full_text,
                embed_text,
            });
        }
        return out;
    }

    let mut boundaries: Vec<(usize, String, String)> = Vec::new();
    let mut current_parent = String::new();
    for (idx, &line) in lines.iter().enumerate() {
        if let Some((sym, is_parent)) = detect_boundary(line, lang) {
            if is_parent {
                current_parent = sym.clone();
                boundaries.push((idx, sym, String::new()));
            } else {
                let indent = line.len() - line.trim_start().len();
                let parent = if indent > 0 {
                    current_parent.clone()
                } else {
                    String::new()
                };
                boundaries.push((idx, sym, parent));
            }
        }
    }

    let mut spans: Vec<(usize, usize, String, String)> = Vec::new();
    if boundaries.is_empty() {
        let mut s = 0;
        while s < lines.len() {
            let e = (s + MAX_CHUNK_LINES).min(lines.len());
            spans.push((s, e, String::new(), String::new()));
            s = e;
        }
    } else {
        if boundaries[0].0 >= MIN_CHUNK_LINES {
            spans.push((0, boundaries[0].0, "<module>".to_string(), String::new()));
        }
        for i in 0..boundaries.len() {
            let start = if i == 0 && boundaries[0].0 < MIN_CHUNK_LINES {
                0
            } else {
                boundaries[i].0
            };
            let end = if i + 1 < boundaries.len() {
                boundaries[i + 1].0
            } else {
                lines.len()
            };
            let sym = &boundaries[i].1;
            let parent = &boundaries[i].2;
            let mut s = start;
            while s < end {
                let e = (s + MAX_CHUNK_LINES).min(end);
                spans.push((s, e, sym.clone(), parent.clone()));
                s = e;
            }
        }
    }

    let coalesced = coalesce_spans(spans);

    let mut out = Vec::with_capacity(coalesced.len());
    for (s, e, syms, parent) in coalesced {
        let body = lines[s..e].join("\n");
        if body.trim().is_empty() {
            continue;
        }
        let multi_sym = syms.len() > 1;
        let joined_syms = syms.join(", ");
        let (symbol, heading) = if lang == "markdown" {
            (String::new(), joined_syms)
        } else {
            (joined_syms, String::new())
        };
        let header = if !symbol.is_empty() {
            if multi_sym {
                format!("file: {relpath} | symbols: {symbol}")
            } else {
                format!("file: {relpath} | symbol: {symbol}")
            }
        } else if !heading.is_empty() {
            format!("file: {relpath} | section: {heading}")
        } else {
            format!("file: {relpath}")
        };
        let embed_text = build_neural_embed_text(&header, &body, lang, MAX_EMBED_CHARS);
        let full_text = format!("{header}\n{body}");
        let hash = chunk_content_hash(relpath, &symbol, &heading, &body);
        out.push(ChunkUnit {
            meta: ChunkMeta {
                doc_id: 0,
                relpath: relpath.to_string(),
                lane,
                language: lang.to_string(),
                line_start: (s + 1) as u32,
                line_end: e as u32,
                symbol,
                parent_symbol: parent,
                heading,
                content_hash: hash,
            },
            text: full_text,
            embed_text,
        });
    }
    out
}

/// Coalesce tiny adjacent AST spans (`< SMALL_CHUNK_LINES`) into ~60-90 line blocks
/// while preserving all symbol names and respecting distinct parent class/impl boundaries.
fn coalesce_spans(
    spans: Vec<(usize, usize, String, String)>,
) -> Vec<(usize, usize, Vec<String>, String)> {
    let mut out: Vec<(usize, usize, Vec<String>, String)> = Vec::with_capacity(spans.len());
    for (s, e, sym, parent) in spans {
        if let Some(last) = out.last_mut() {
            let cur_len = last.1.saturating_sub(last.0);
            let next_len = e.saturating_sub(s);
            let merged_len = e.saturating_sub(last.0);
            let adjacent = s == last.1;
            let same_parent_compat = last.3 == parent || last.3.is_empty() || parent.is_empty();
            if adjacent
                && same_parent_compat
                && merged_len <= COALESCE_TARGET_LINES
                && (cur_len < SMALL_CHUNK_LINES || next_len < SMALL_CHUNK_LINES)
            {
                last.1 = e;
                if !sym.is_empty() && sym != "<module>" {
                    if last.2.len() == 1 && last.2[0] == "<module>" {
                        last.2[0] = sym;
                    } else if !last.2.iter().any(|x| x == &sym) {
                        last.2.push(sym);
                    }
                }
                if last.3.is_empty() && !parent.is_empty() {
                    last.3 = parent;
                }
                continue;
            }
        }
        let syms = if sym.is_empty() {
            Vec::new()
        } else {
            vec![sym]
        };
        out.push((s, e, syms, parent));
    }
    out
}

/// Build a compact neural embedding view capped at `max_chars` (~180-220 BPE tokens).
/// Always preserves the header and all structural signature lines within coalesced AST
/// blocks, then fills the remaining budget with body lines in order.
fn build_neural_embed_text(header: &str, body: &str, lang: &str, max_chars: usize) -> String {
    if header.len() + 1 + body.len() <= max_chars {
        return format!("{header}\n{body}");
    }
    let mut out = String::with_capacity(max_chars.min(header.len() + body.len() + 1));
    out.push_str(header);

    let body_lines: Vec<&str> = body.lines().collect();
    let mut sig_indices = Vec::new();
    for (i, &line) in body_lines.iter().enumerate() {
        if detect_boundary(line, lang).is_some() {
            sig_indices.push(i);
        }
    }

    // Reserve a small slice of budget for all later coalesced signatures so none are dropped.
    let mut extra_sigs = String::new();
    for &idx in sig_indices.iter().skip(1) {
        let trimmed = body_lines[idx].trim();
        if !trimmed.is_empty() && extra_sigs.len() + trimmed.len() < max_chars / 3 {
            extra_sigs.push('\n');
            extra_sigs.push_str(trimmed);
        }
    }

    let body_budget = max_chars.saturating_sub(out.len() + extra_sigs.len());
    let mut used = 0usize;
    let mut covered_up_to = 0usize;
    for (i, &line) in body_lines.iter().enumerate() {
        let trimmed_end = line.trim_end();
        if trimmed_end.is_empty() {
            continue;
        }
        let add = trimmed_end.len() + 1;
        if used + add > body_budget {
            break;
        }
        out.push('\n');
        out.push_str(trimmed_end);
        used += add;
        covered_up_to = i + 1;
    }

    // Append any coalesced signatures that appeared past the body truncation point.
    for &idx in &sig_indices {
        if idx >= covered_up_to {
            let trimmed = body_lines[idx].trim();
            if !trimmed.is_empty() && out.len() + trimmed.len() < max_chars {
                out.push('\n');
                out.push_str(trimmed);
            }
        }
    }
    out
}
