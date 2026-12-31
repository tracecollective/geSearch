//! Native Unix-socket bridge to `fsearch` (`~/.local/share/fsearch/fsearch.sock`).
//!
//! Zero subprocess overhead: speaks JSON-lines directly to the running `fsearch` daemon
//! for sub-5ms whole-disk trigram grep and identifier lookup.

use std::io::{BufRead, BufReader, Write};
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

/// Resolve the default `fsearch.sock` path on Linux/macOS.
pub fn default_socket_path() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("FSEARCH_SOCK")
        && !p.is_empty()
    {
        return Some(PathBuf::from(p));
    }
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME")
        && !xdg.is_empty()
    {
        let p = PathBuf::from(xdg).join("fsearch/fsearch.sock");
        if p.exists() {
            return Some(p);
        }
    }
    let home = std::env::var("HOME").ok()?;
    let linux = PathBuf::from(&home).join(".local/share/fsearch/fsearch.sock");
    if linux.exists() {
        return Some(linux);
    }
    let macos = PathBuf::from(&home).join("Library/Application Support/fsearch/fsearch.sock");
    if macos.exists() {
        return Some(macos);
    }
    None
}

/// Common file extensions that must never be split off as leaf symbol identifiers
/// (e.g. `session.json` -> `json` caused an 11x latency regression and -51% SR@3k on large repos).
const GENERIC_EXTENSIONS: &[&str] = &[
    "json", "jsonl", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "py", "pyi", "ts", "tsx",
    "js", "jsx", "mjs", "cjs", "rs", "go", "md", "mdx", "txt", "sh", "bash", "zsh", "html", "htm",
    "css", "scss", "less", "sql", "xml", "csv", "tsv", "lock", "log", "bin", "hseg", "sock", "svg",
    "png", "jpg", "jpeg", "gif", "webp", "pdf", "wasm", "c", "h", "cc", "cpp", "hpp", "java", "kt",
    "rb", "php", "swift", "ex", "exs", "zig", "lua",
];

/// Common generic words / boilerplate symbol names that have high DF and low precision
/// in exact-symbol lookup.
const GENERIC_IDENTIFIERS: &[&str] = &[
    "init", "__init__", "main", "test", "tests", "setup", "teardown", "config", "configs",
    "default", "defaults", "index", "utils", "util", "common", "types", "type", "helpers",
    "helper", "error", "errors", "data", "info", "name", "names", "path", "paths", "file", "files",
    "line", "lines", "true", "false", "none", "null", "self", "this", "args", "kwargs", "options",
    "option", "params", "param", "result", "results", "value", "values", "item", "items", "key",
    "keys", "state", "props", "run", "new", "get", "set", "add", "update", "delete", "create",
    "build", "parse", "format", "load", "save", "read", "write", "send", "open", "close", "start",
    "stop", "check", "valid", "validate", "handle", "process", "render", "apply", "call", "exec",
    "eval", "next", "prev", "from", "into", "clone", "copy", "len", "size", "count", "list",
    "dict", "map", "vec", "str", "int", "bool", "float", "object", "string", "number", "array",
    "class", "function", "method", "module", "package", "import", "export", "return", "yield",
    "async", "await", "client", "server", "model", "query", "response", "request", "event",
    "handler", "context", "status", "mode", "version", "id", "ids",
];

/// Returns `true` if `s` (case-insensitive) is a common file extension.
#[inline]
pub fn is_file_extension(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    GENERIC_EXTENSIONS.contains(&low.as_str())
}

/// Returns `true` if `s` (case-insensitive) is a generic boilerplate identifier or file extension.
#[inline]
pub fn is_generic_identifier(s: &str) -> bool {
    if s.len() < 3 {
        return true;
    }
    let low = s.to_ascii_lowercase();
    GENERIC_IDENTIFIERS.contains(&low.as_str()) || GENERIC_EXTENSIONS.contains(&low.as_str())
}

fn is_code_like_token(tok: &str) -> bool {
    if tok.len() < 3 {
        return false;
    }
    let has_underscore = tok.contains('_');
    let has_internal_upper = tok
        .as_bytes()
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    let is_all_caps = tok.len() >= 4
        && tok
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
        && tok.bytes().any(|b| b.is_ascii_uppercase());
    has_underscore || has_internal_upper || is_all_caps
}

/// Extract identifier-like tokens (`snake_case`, `camelCase`, `CONST_NAME`, qualified symbols)
/// from a natural-language or code query, filtering out filenames (`session.json`), version
/// strings (`1.2.3`), and generic boilerplate words (`init`, `main`, `defaults`, `json`).
pub fn extract_identifiers(query: &str) -> Vec<String> {
    let mut out = Vec::new();
    for raw in query.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.')) {
        let tok = raw.trim_matches('.');
        if tok.len() < 3 {
            continue;
        }
        // Reject pure numbers / version strings like "1.2.3"
        if tok.bytes().all(|b| b.is_ascii_digit() || b == b'.') {
            continue;
        }

        if tok.contains('.') {
            let parts: Vec<&str> = tok.split('.').filter(|p| !p.is_empty()).collect();
            if parts.len() < 2 {
                continue;
            }
            let last = parts[parts.len() - 1];
            // Never split a filename with a generic extension (e.g. `session.json`, `foo_bar.py`).
            // If the stem itself is a strong code identifier (e.g. `my_module.py`), emit only the stem.
            if is_file_extension(last) {
                let stem = parts[parts.len() - 2];
                if is_code_like_token(stem)
                    && !is_generic_identifier(stem)
                    && !out.iter().any(|x| x == stem)
                {
                    out.push(stem.to_string());
                }
                continue;
            }
            // Qualified symbol (e.g. `app.FeedbackMetric`, `obj.run_exact_leg`):
            // require a non-generic leaf identifier.
            if is_generic_identifier(last) {
                continue;
            }
            // Emit the leaf if it's non-generic and either code-like or >= 4 chars with alphabetic start.
            if last
                .bytes()
                .next()
                .is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
                && (is_code_like_token(last) || last.len() >= 4)
                && !out.iter().any(|x| x == tok)
            {
                out.push(tok.to_string());
            }
            continue;
        }

        if is_code_like_token(tok) && !is_generic_identifier(tok) && !out.iter().any(|x| x == tok) {
            out.push(tok.to_string());
        }
    }
    out
}

#[derive(Debug, Clone, Deserialize)]
pub struct FsearchGrepHit {
    pub path: String,
    #[serde(default)]
    pub line: u32,
}

#[derive(Debug, Deserialize)]
struct FsearchResp {
    #[serde(default)]
    hits: Vec<FsearchGrepHit>,
}

/// Query the live `fsearch` daemon for exact grep matches inside `root`.
/// Returns an empty vec (fail-open) if the daemon is not running.
pub fn grep_exact(
    sock_path: &Path,
    pattern: &str,
    root: &Path,
    limit: usize,
) -> Vec<FsearchGrepHit> {
    let Ok(mut stream) = UnixStream::connect(sock_path) else {
        return Vec::new();
    };
    let _ = stream.set_read_timeout(Some(Duration::from_millis(250)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));

    let req = serde_json::json!({
        "op": "grep",
        "pattern": pattern,
        "in": root.to_string_lossy(),
        "limit": limit,
    });
    let Ok(mut line) = serde_json::to_string(&req) else {
        return Vec::new();
    };
    line.push('\n');
    if stream.write_all(line.as_bytes()).is_err() {
        return Vec::new();
    }
    let mut reader = BufReader::new(stream);
    let mut resp_line = String::new();
    if reader.read_line(&mut resp_line).is_err() {
        return Vec::new();
    }
    serde_json::from_str::<FsearchResp>(&resp_line)
        .map(|r| r.hits)
        .unwrap_or_default()
}
