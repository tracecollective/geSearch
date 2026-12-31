//! Compact inline source cards (`--cards`) for zero-LLM agent ergonomics.
//!
//! Renders top-K hits directly with `file:line` anchors, enclosing class/impl/function
//! signatures, exported symbol hints, numbered source lines, and exact omitted-line
//! read hints so coding agents can answer questions without redundant `read_file` calls.

use std::collections::HashSet;
use std::fmt::Write as _;
use std::path::Path;

use gesearch_index::{ChunkMeta, code_tokenize};
use serde::{Deserialize, Serialize};

use crate::engine::{QueryHitJson, QueryResponse};

/// Default maximum source lines shown inside a single inline card before eliding the middle.
/// Kept generous (80 lines) so full function bodies stay intact even under `--token-budget`.
pub const DEFAULT_CARD_LINES: usize = 80;
/// Default number of hits returned when `--cards` is enabled without an explicit `-n/--top-k`.
pub const DEFAULT_CARDS_TOP_K: usize = 4;

const MAX_SIG_CHARS: usize = 120;
const MAX_EXPORTS_JSON: usize = 12;
const MAX_EXPORTS_TEXT: usize = 8;

const CARD_QUERY_STOP: &[&str] = &[
    "the", "and", "for", "with", "that", "this", "from", "are", "not", "but", "have", "has", "had",
    "was", "were", "will", "would", "can", "could", "should", "what", "when", "where", "which",
    "how", "why", "does", "use", "using", "used", "into", "onto", "over", "under", "between",
    "each", "both", "all", "any", "only", "must", "still", "show", "code", "file", "files",
    "function", "method", "class", "return", "returns", "call", "calls", "value", "values", "set",
    "get", "make", "need", "needs", "want", "without", "within", "during", "after", "before",
    "while", "then", "than", "more", "most", "some", "such", "same", "also", "just", "being",
    "been", "they", "them", "their", "its", "your", "our", "you",
];

/// Extract deduplicated lowercase query terms (len >= 3, non-stop) for query-centered card windowing.
pub fn extract_query_terms(query: &str) -> Vec<String> {
    let mut raw = Vec::new();
    code_tokenize(query, &mut raw);
    let mut out = Vec::new();
    for t in raw {
        if t.len() >= 3 && !CARD_QUERY_STOP.contains(&t.as_str()) && !out.contains(&t) {
            out.push(t);
            if out.len() >= 64 {
                break;
            }
        }
    }
    out
}

/// Approximate token count (`ceil(chars / 4)`), matching standard agent token-budget accounting.
#[inline]
pub fn est_tokens(text: &str) -> usize {
    text.len().div_ceil(4).max(1)
}

/// An omitted 1-indexed inclusive line range inside a truncated card.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OmittedRange {
    pub line_start: u32,
    pub line_end: u32,
    pub lines: u32,
}

/// Compact inline source card attached to a search hit when `--cards` is enabled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceCard {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enclosing_signature: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub symbol_signature: Option<String>,
    pub exported_symbols: Vec<String>,
    pub snippet: String,
    pub omitted_ranges: Vec<OmittedRange>,
    pub total_file_lines: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub read_hint: Option<String>,
}

/// Resolve a chunk's backing file path, checking `root` first and then `memory_dir`
/// for external `--memory-dir` Episode Cards stored under the `memory/` virtual prefix.
pub fn resolve_chunk_file(
    root: &Path,
    memory_dir: Option<&Path>,
    relpath: &str,
) -> Option<std::path::PathBuf> {
    let direct = root.join(relpath);
    if direct.exists() {
        return Some(direct);
    }
    if let Some(mdir) = memory_dir {
        let stripped = relpath.strip_prefix("memory/").unwrap_or(relpath);
        let candidate = mdir.join(stripped);
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

/// Build a query-centered inline `SourceCard` for `chunk` by reading its backing file under `root`
/// (or `memory_dir` for external Episode Cards).
pub fn build_source_card_for_query(
    root: &Path,
    memory_dir: Option<&Path>,
    chunk: &ChunkMeta,
    max_lines: usize,
    query: &str,
    compact: bool,
    suppress_omit_hints: bool,
) -> Option<SourceCard> {
    let abs = resolve_chunk_file(root, memory_dir, &chunk.relpath)?;
    let content = std::fs::read_to_string(abs).ok()?;
    Some(build_source_card_from_content_for_query(
        chunk,
        &content,
        max_lines,
        query,
        compact,
        suppress_omit_hints,
    ))
}

/// Pure function to build a `SourceCard` from in-memory file contents.
pub fn build_source_card_from_content(
    chunk: &ChunkMeta,
    content: &str,
    max_lines: usize,
) -> SourceCard {
    build_source_card_from_content_for_query(chunk, content, max_lines, "", false, false)
}

/// Pure function to build a query-centered `SourceCard` from in-memory file contents.
///
/// When `chunk_len > max_lines` and `query` has matching terms inside the chunk, centers
/// the `max_lines` window on the highest query-term-density region instead of blind head+tail
/// elision. In `compact` mode (used by `--token-budget`) or when `suppress_omit_hints` is true,
/// suppresses `omitted:` / `read ...` hints so tight-budget agents are never baited into extra reads.
pub fn build_source_card_from_content_for_query(
    chunk: &ChunkMeta,
    content: &str,
    max_lines: usize,
    query: &str,
    compact: bool,
    suppress_omit_hints: bool,
) -> SourceCard {
    let hide_omit_hints = compact || suppress_omit_hints;
    let lines: Vec<&str> = content.lines().collect();
    let total_file_lines = lines.len() as u32;
    let start_idx = (chunk.line_start.saturating_sub(1) as usize).min(lines.len());
    let end_idx = (chunk.line_end as usize).min(lines.len()).max(start_idx);

    let enclosing_signature = if !chunk.parent_symbol.is_empty() {
        find_enclosing_signature(&lines, start_idx, &chunk.parent_symbol, &chunk.language)
    } else {
        None
    };
    let symbol_signature = find_symbol_signature(&lines[start_idx..end_idx], &chunk.language);
    let exported_symbols = if compact {
        Vec::new()
    } else {
        extract_exported_symbols(&lines, &chunk.language, MAX_EXPORTS_JSON)
    };

    let budget = max_lines.max(8);
    let chunk_len = end_idx.saturating_sub(start_idx);
    let width = end_idx.max(1).to_string().len().max(3);
    let mut snippet = String::new();
    let mut omitted_ranges = Vec::new();

    if chunk_len <= budget {
        for (i, line) in lines[start_idx..end_idx].iter().enumerate() {
            let ln = start_idx + i + 1;
            let _ = writeln!(snippet, "{ln:>width$} | {line}");
        }
    } else {
        let q_terms = extract_query_terms(query);
        let best_window = if !q_terms.is_empty() {
            find_best_query_window(&lines[start_idx..end_idx], budget, &q_terms)
        } else {
            None
        };

        if let Some(rel_start) = best_window {
            let win_start = start_idx + rel_start;
            let win_end = (win_start + budget).min(end_idx);

            if win_start > start_idx {
                let omit_start = (start_idx + 1) as u32;
                let omit_end = win_start as u32;
                let omit_count = omit_end.saturating_sub(omit_start) + 1;
                omitted_ranges.push(OmittedRange {
                    line_start: omit_start,
                    line_end: omit_end,
                    lines: omit_count,
                });
                if !hide_omit_hints {
                    let _ = writeln!(
                        snippet,
                        "... ({omit_count} lines omitted; read {}:L{omit_start}-L{omit_end})",
                        chunk.relpath
                    );
                }
            }
            for (i, line) in lines[win_start..win_end].iter().enumerate() {
                let ln = win_start + i + 1;
                let _ = writeln!(snippet, "{ln:>width$} | {line}");
            }
            if win_end < end_idx {
                let omit_start = (win_end + 1) as u32;
                let omit_end = end_idx as u32;
                let omit_count = omit_end.saturating_sub(omit_start) + 1;
                omitted_ranges.push(OmittedRange {
                    line_start: omit_start,
                    line_end: omit_end,
                    lines: omit_count,
                });
                if !hide_omit_hints {
                    let _ = writeln!(
                        snippet,
                        "... ({omit_count} lines omitted; read {}:L{omit_start}-L{omit_end})",
                        chunk.relpath
                    );
                }
            }
        } else {
            let tail_lines = (budget / 5).clamp(4, 8);
            let head_lines = budget.saturating_sub(tail_lines);
            let head_end = start_idx + head_lines;
            let tail_start = end_idx - tail_lines;

            for (i, line) in lines[start_idx..head_end].iter().enumerate() {
                let ln = start_idx + i + 1;
                let _ = writeln!(snippet, "{ln:>width$} | {line}");
            }
            let omit_start = (head_end + 1) as u32;
            let omit_end = tail_start as u32;
            let omit_count = omit_end.saturating_sub(omit_start) + 1;
            omitted_ranges.push(OmittedRange {
                line_start: omit_start,
                line_end: omit_end,
                lines: omit_count,
            });
            if !hide_omit_hints {
                let _ = writeln!(
                    snippet,
                    "... ({omit_count} lines omitted; read {}:L{omit_start}-L{omit_end})",
                    chunk.relpath
                );
            }
            for (i, line) in lines[tail_start..end_idx].iter().enumerate() {
                let ln = tail_start + i + 1;
                let _ = writeln!(snippet, "{ln:>width$} | {line}");
            }
        }
    }
    if snippet.ends_with('\n') {
        snippet.pop();
    }

    let read_hint = if hide_omit_hints {
        None
    } else {
        build_read_hint(
            &chunk.relpath,
            chunk.line_start,
            chunk.line_end.min(total_file_lines),
            total_file_lines,
            &omitted_ranges,
        )
    };

    SourceCard {
        enclosing_signature,
        symbol_signature,
        exported_symbols,
        snippet,
        omitted_ranges,
        total_file_lines,
        read_hint,
    }
}

/// Find the starting relative line offset inside `chunk_lines` whose `window_len`-line
/// slice maximizes query-term density (distinct terms + total occurrences).
/// Returns `None` if no query term matches any line in `chunk_lines`.
fn find_best_query_window(
    chunk_lines: &[&str],
    window_len: usize,
    q_terms: &[String],
) -> Option<usize> {
    let n = chunk_lines.len();
    if n <= window_len || q_terms.is_empty() {
        return None;
    }
    let n_terms = q_terms.len().min(64);
    let mut line_masks: Vec<u64> = Vec::with_capacity(n);
    let mut line_hits: Vec<u16> = Vec::with_capacity(n);
    for line in chunk_lines {
        let low = line.to_ascii_lowercase();
        let mut mask = 0u64;
        let mut hits = 0u16;
        for (ti, term) in q_terms.iter().take(n_terms).enumerate() {
            if low.contains(term.as_str()) {
                mask |= 1u64 << ti;
                hits = hits.saturating_add(1);
            }
        }
        line_masks.push(mask);
        line_hits.push(hits);
    }

    let mut best_score = 0.0f32;
    let mut best_start: Option<usize> = None;
    let max_start = n - window_len;
    for s in 0..=max_start {
        let mut union_mask = 0u64;
        let mut total_hits = 0u32;
        for i in s..(s + window_len) {
            union_mask |= line_masks[i];
            total_hits += line_hits[i] as u32;
        }
        if total_hits == 0 {
            continue;
        }
        let distinct = union_mask.count_ones() as f32;
        // Favor distinct matched query terms strongly, then total hits, with a tiny tie-breaker
        // toward earlier lines in the chunk.
        let score = distinct * 3.0 + (total_hits as f32) * 0.5 - (s as f32) * 0.001;
        if score > best_score {
            best_score = score;
            best_start = Some(s);
        }
    }
    best_start
}

/// Estimate rendered card token cost for a single hit.
pub fn render_hit_card_text(h: &QueryHitJson) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "--- {}:{}-{} [{}] ---",
        h.relpath, h.line_start, h.line_end, h.lane
    );
    if let Some(ref card) = h.card {
        if let Some(ref enc) = card.enclosing_signature {
            let _ = writeln!(out, "enclosing: {enc}");
        }
        if let Some(ref sig) = card.symbol_signature {
            let _ = writeln!(out, "sig: {sig}");
        }
        if !card.exported_symbols.is_empty() {
            let shown: Vec<&str> = card
                .exported_symbols
                .iter()
                .take(MAX_EXPORTS_TEXT)
                .map(String::as_str)
                .collect();
            let _ = writeln!(out, "exports: {}", shown.join(", "));
        }
        let _ = writeln!(out, "{}", card.snippet);
        if let Some(ref hint) = card.read_hint {
            let _ = writeln!(out, "hint: {hint}");
        }
    }
    out
}

/// Pack ranked card hits cleanly into `budget_tokens`, deduplicating per-file exports
/// and trimming the final partial card to whole lines if >= 120 tokens remain.
pub fn pack_hits_to_token_budget(
    hits: Vec<QueryHitJson>,
    budget_tokens: usize,
) -> (Vec<QueryHitJson>, usize) {
    if budget_tokens == 0 {
        return (hits, 0);
    }
    let mut seen_files: HashSet<String> = HashSet::new();
    let mut packed = Vec::with_capacity(hits.len());
    let mut used = 0usize;

    for mut hit in hits {
        let first_for_file = seen_files.insert(hit.relpath.clone());
        if !first_for_file && let Some(ref mut card) = hit.card {
            card.exported_symbols.clear();
        }
        let rendered = render_hit_card_text(&hit);
        let toks = est_tokens(&rendered);
        if used + toks <= budget_tokens {
            used += toks;
            packed.push(hit);
        } else {
            let rem_tokens = budget_tokens.saturating_sub(used);
            let min_rem = if packed.is_empty() { 40 } else { 120 };
            if rem_tokens >= min_rem
                && let Some(ref mut card) = hit.card
            {
                let header_overhead = rendered.len().saturating_sub(card.snippet.len());
                let rem_chars = (rem_tokens * 4).saturating_sub(header_overhead);
                let mut kept = String::new();
                let mut kept_lines = 0usize;
                for line in card.snippet.lines() {
                    if kept.len() + line.len() + 1 > rem_chars {
                        if packed.is_empty() && kept_lines == 0 && rem_chars >= 32 {
                            let trunc: String =
                                line.chars().take(rem_chars.saturating_sub(3)).collect();
                            kept.push_str(&trunc);
                            kept.push_str("...");
                            kept_lines = 1;
                        }
                        break;
                    }
                    if !kept.is_empty() {
                        kept.push('\n');
                    }
                    kept.push_str(line);
                    kept_lines += 1;
                }
                let min_lines = if packed.is_empty() { 1 } else { 4 };
                if kept_lines >= min_lines {
                    card.snippet = kept;
                    let trimmed_toks = est_tokens(&render_hit_card_text(&hit));
                    used += trimmed_toks;
                    packed.push(hit);
                }
            }
            break;
        }
    }
    (packed, used)
}

fn build_read_hint(
    relpath: &str,
    line_start: u32,
    line_end: u32,
    total_lines: u32,
    omitted_ranges: &[OmittedRange],
) -> Option<String> {
    let mut parts = Vec::new();
    for r in omitted_ranges {
        parts.push(format!(
            "interior {relpath}:L{}-L{} ({} lines)",
            r.line_start, r.line_end, r.lines
        ));
    }
    if line_start > 1 {
        parts.push(format!("before L1-L{}", line_start - 1));
    }
    if line_end < total_lines {
        parts.push(format!("after L{}-L{total_lines}", line_end + 1));
    }
    if parts.is_empty() {
        None
    } else {
        Some(format!(
            "omitted: {} (file total: {total_lines} lines)",
            parts.join(", ")
        ))
    }
}

fn truncate_sig(s: &str) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= MAX_SIG_CHARS {
        trimmed.to_string()
    } else {
        let mut out: String = trimmed.chars().take(MAX_SIG_CHARS - 3).collect();
        out.push_str("...");
        out
    }
}

fn find_enclosing_signature(
    lines: &[&str],
    start_idx: usize,
    parent_symbol: &str,
    lang: &str,
) -> Option<String> {
    let search_end = start_idx.min(lines.len());
    for i in (0..search_end).rev() {
        let t = lines[i].trim();
        let is_header = match lang {
            "python" => t.starts_with("class "),
            "rust" | "blood" => {
                t.starts_with("impl ")
                    || t.starts_with("struct ")
                    || t.starts_with("pub struct ")
                    || t.starts_with("pub(crate) struct ")
                    || t.starts_with("trait ")
                    || t.starts_with("pub trait ")
            }
            "typescript" | "javascript" => {
                t.starts_with("class ")
                    || t.starts_with("export class ")
                    || t.starts_with("export default class ")
            }
            "go" => t.starts_with("type "),
            _ => false,
        };
        if is_header && t.contains(parent_symbol) {
            return Some(truncate_sig(t));
        }
    }
    Some(parent_symbol.to_string())
}

fn find_symbol_signature(chunk_lines: &[&str], lang: &str) -> Option<String> {
    for &line in chunk_lines.iter().take(12) {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        let matched = match lang {
            "python" => {
                t.starts_with("def ") || t.starts_with("async def ") || t.starts_with("class ")
            }
            "rust" | "blood" => {
                let s = t
                    .strip_prefix("pub(crate) ")
                    .or_else(|| t.strip_prefix("pub "))
                    .unwrap_or(t);
                let s = s.strip_prefix("async ").unwrap_or(s);
                s.starts_with("fn ")
                    || s.starts_with("struct ")
                    || s.starts_with("enum ")
                    || s.starts_with("trait ")
                    || s.starts_with("impl ")
            }
            "typescript" | "javascript" => {
                let s = t.strip_prefix("export ").unwrap_or(t);
                let s = s.strip_prefix("default ").unwrap_or(s);
                let s = s.strip_prefix("async ").unwrap_or(s);
                s.starts_with("function ")
                    || s.starts_with("class ")
                    || s.starts_with("interface ")
                    || s.starts_with("type ")
            }
            "go" => t.starts_with("func ") || t.starts_with("type "),
            "markdown" => t.starts_with('#'),
            _ => false,
        };
        if matched {
            return Some(truncate_sig(t));
        }
    }
    None
}

/// Extract top-level exported symbols from a file for quick module-surface orientation.
pub fn extract_exported_symbols(lines: &[&str], lang: &str, max_items: usize) -> Vec<String> {
    let mut out = Vec::new();
    match lang {
        "python" => {
            if let Some(all_syms) = extract_python_dunder_all(lines, max_items)
                && !all_syms.is_empty()
            {
                return all_syms;
            }
            for &line in lines {
                if line.starts_with(' ') || line.starts_with('\t') {
                    continue;
                }
                for kw in ["def ", "async def ", "class "] {
                    if let Some(rest) = line.strip_prefix(kw) {
                        let name = ident_prefix(rest);
                        if !name.is_empty()
                            && !name.starts_with('_')
                            && !out.iter().any(|s| s == name)
                        {
                            out.push(name.to_string());
                        }
                    }
                }
                if out.len() >= max_items {
                    break;
                }
            }
        }
        "rust" | "blood" => {
            for &line in lines {
                let t = line.trim_start();
                if line.len() - t.len() > 0 {
                    continue;
                }
                let Some(rest) = t.strip_prefix("pub ") else {
                    continue;
                };
                let rest = rest.strip_prefix("async ").unwrap_or(rest);
                for kw in [
                    "fn ", "struct ", "enum ", "trait ", "type ", "const ", "mod ",
                ] {
                    if let Some(after) = rest.strip_prefix(kw) {
                        let name = ident_prefix(after);
                        if !name.is_empty() && !out.iter().any(|s| s == name) {
                            out.push(name.to_string());
                        }
                    }
                }
                if out.len() >= max_items {
                    break;
                }
            }
        }
        "typescript" | "javascript" => {
            for &line in lines {
                let t = line.trim_start();
                let Some(rest) = t.strip_prefix("export ") else {
                    continue;
                };
                let rest = rest.strip_prefix("default ").unwrap_or(rest);
                let rest = rest.strip_prefix("async ").unwrap_or(rest);
                for kw in [
                    "function ",
                    "class ",
                    "const ",
                    "let ",
                    "var ",
                    "interface ",
                    "type ",
                    "enum ",
                ] {
                    if let Some(after) = rest.strip_prefix(kw) {
                        let name = ident_prefix(after);
                        if !name.is_empty() && !out.iter().any(|s| s == name) {
                            out.push(name.to_string());
                        }
                    }
                }
                if out.len() >= max_items {
                    break;
                }
            }
        }
        "go" => {
            for &line in lines {
                if line.starts_with(' ') || line.starts_with('\t') {
                    continue;
                }
                let candidate = if let Some(rest) = line.strip_prefix("func ") {
                    if rest.starts_with('(') {
                        None
                    } else {
                        Some(ident_prefix(rest))
                    }
                } else {
                    line.strip_prefix("type ").map(ident_prefix)
                };
                if let Some(name) = candidate
                    && name.chars().next().is_some_and(|c| c.is_ascii_uppercase())
                    && !out.iter().any(|s| s == name)
                {
                    out.push(name.to_string());
                }
                if out.len() >= max_items {
                    break;
                }
            }
        }
        "markdown" => {
            for &line in lines {
                let t = line.trim();
                if t.starts_with("# ") || t.starts_with("## ") {
                    let h = t.trim_start_matches('#').trim();
                    if !h.is_empty() && !out.iter().any(|s| s == h) {
                        out.push(h.to_string());
                    }
                }
                if out.len() >= max_items {
                    break;
                }
            }
        }
        _ => {}
    }
    out
}

fn extract_python_dunder_all(lines: &[&str], max_items: usize) -> Option<Vec<String>> {
    let mut in_all = false;
    let mut buf = String::new();
    for &line in lines {
        let t = line.trim();
        if !in_all {
            if t.starts_with("__all__") && t.contains('=') {
                in_all = true;
                buf.push_str(t);
                if t.contains(']') || t.contains(')') {
                    break;
                }
            }
        } else {
            buf.push(' ');
            buf.push_str(t);
            if t.contains(']') || t.contains(')') {
                break;
            }
        }
    }
    if !in_all {
        return None;
    }
    let mut syms = Vec::new();
    let bytes = buf.as_bytes();
    let mut i = 0;
    while i < bytes.len() && syms.len() < max_items {
        let q = bytes[i];
        if q == b'"' || q == b'\'' {
            let start = i + 1;
            i += 1;
            while i < bytes.len() && bytes[i] != q {
                i += 1;
            }
            if i < bytes.len() && i > start {
                let sym = &buf[start..i];
                if !sym.is_empty() && !syms.iter().any(|s| s == sym) {
                    syms.push(sym.to_string());
                }
            }
        }
        i += 1;
    }
    Some(syms)
}

fn ident_prefix(s: &str) -> &str {
    s.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .next()
        .unwrap_or("")
}

/// Format a `QueryResponse` with inline source cards for human/agent terminal consumption.
pub fn format_cards_response(resp: &QueryResponse) -> String {
    let mut out = String::new();
    let total = resp.timing_ms.get("total").copied().unwrap_or(0.0);
    let _ = writeln!(
        out,
        "query={:?} backend={} hits={} total={:.2}ms [cards]",
        resp.query,
        resp.backend,
        resp.hits.len(),
        total
    );

    for (i, h) in resp.hits.iter().enumerate() {
        let why_parts: Vec<String> = h.why.iter().map(|(k, v)| format!("{k}=#{v}")).collect();
        let why_str = if why_parts.is_empty() {
            String::new()
        } else {
            format!(" ({})", why_parts.join(", "))
        };
        let _ = writeln!(
            out,
            "\n--- [{}] {}:{}-{} [{}] score={:.4}{} ---",
            i + 1,
            h.relpath,
            h.line_start,
            h.line_end,
            h.lane,
            h.score,
            why_str
        );
        if let Some(ref card) = h.card {
            if let Some(ref enc) = card.enclosing_signature {
                let _ = writeln!(out, "enclosing: {enc}");
            }
            if let Some(ref sig) = card.symbol_signature {
                let _ = writeln!(out, "sig: {sig}");
            }
            if !card.exported_symbols.is_empty() {
                let shown: Vec<&str> = card
                    .exported_symbols
                    .iter()
                    .take(MAX_EXPORTS_TEXT)
                    .map(String::as_str)
                    .collect();
                let extra = card.exported_symbols.len().saturating_sub(MAX_EXPORTS_TEXT);
                if extra > 0 {
                    let _ = writeln!(out, "exports: {} (+{extra} more)", shown.join(", "));
                } else {
                    let _ = writeln!(out, "exports: {}", shown.join(", "));
                }
            }
            let _ = writeln!(out, "{}", card.snippet);
            if let Some(ref hint) = card.read_hint {
                let _ = writeln!(out, "hint: {hint}");
            }
        } else {
            let sym = if !h.symbol.is_empty() {
                format!(" ({})", h.symbol)
            } else if !h.heading.is_empty() {
                format!(" [{}]", h.heading)
            } else {
                String::new()
            };
            let _ = writeln!(out, "(source unavailable){sym}");
        }
    }
    out
}
