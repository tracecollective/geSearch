//! Lightweight, language-agnostic static 1-hop import + rare-symbol call graph (`cg_1hop`)
//! and `impl_to_tests` adjacency index.
//!
//! Built directly in parallel during `gesearch index` with zero extra disk I/O and
//! serialized alongside the index in `graph.json`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::traits::Lane;

const CALL_STOP: &[&str] = &[
    "print",
    "range",
    "isinstance",
    "getattr",
    "setattr",
    "hasattr",
    "super",
    "dict",
    "list",
    "tuple",
    "format",
    "append",
    "extend",
    "update",
    "items",
    "keys",
    "values",
    "strip",
    "split",
    "join",
    "replace",
    "startswith",
    "endswith",
    "assert",
    "raise",
    "return",
    "yield",
    "await",
    "async",
    "import",
    "from",
    "expect",
    "describe",
    "beforeEach",
    "afterEach",
    "require",
    "console",
    "Promise",
    "Array",
    "Object",
    "String",
    "Number",
    "Boolean",
    "Error",
    "RegExp",
    "JSON",
    "parseInt",
    "parseFloat",
    "setTimeout",
    "clearTimeout",
    "filter",
    "reduce",
    "forEach",
    "includes",
    "indexOf",
    "slice",
    "splice",
    "concat",
    "stringify",
    "parse",
    "resolve",
    "reject",
    "catch",
    "finally",
    "define",
    "export",
    "while",
    "match",
    "switch",
    "typeof",
    "sizeof",
    "format_args",
    "println",
    "eprintln",
    "vec",
    "Some",
    "None",
    "Ok",
    "Err",
    "Default",
    "Clone",
    "push",
    "pop",
    "insert",
    "remove",
    "clear",
    "iter",
    "into_iter",
    "collect",
    "unwrap",
    "expect",
];

const GENERIC_STEMS: &[&str] = &[
    "init", "index", "main", "utils", "common", "types", "helpers", "mod", "lib", "config",
];

/// Extracted lightweight structural facts for a single source file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FileStructure {
    pub relpath: String,
    pub lane: Lane,
    pub language: String,
    pub imports: Vec<String>,
    pub defined_symbols: Vec<String>,
    pub called_symbols: Vec<String>,
}

/// Static 1-hop file adjacency graph (`cg_1hop`) and `impl_to_tests` reverse index.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StructuralGraph {
    /// `relpath -> top-25 weighted 1-hop neighbors (relpath, weight)`
    pub neighbors: HashMap<String, Vec<(String, f32)>>,
    /// `impl_relpath -> top-15 weighted witness test files (relpath, weight)`
    pub impl_to_tests: HashMap<String, Vec<(String, f32)>>,
}

/// Extract imports, top-level/class definitions, and called symbols from a file's text.
/// Runs in microseconds per file with zero regex overhead.
pub fn extract_file_structure(
    relpath: &str,
    lane: Lane,
    language: &str,
    content: &str,
) -> FileStructure {
    let mut imports: Vec<String> = Vec::new();
    let mut defs: Vec<String> = Vec::new();
    let mut def_set: HashSet<String> = HashSet::new();

    match language {
        "python" => extract_python(content, &mut imports, &mut defs, &mut def_set),
        "typescript" | "javascript" => {
            extract_ts_js(content, &mut imports, &mut defs, &mut def_set)
        }
        "rust" | "blood" => extract_rust(content, &mut imports, &mut defs, &mut def_set),
        "go" => extract_go(content, &mut imports, &mut defs, &mut def_set),
        _ => {}
    }

    let called_symbols = extract_calls(content, &def_set, 80);

    FileStructure {
        relpath: relpath.to_string(),
        lane,
        language: language.to_string(),
        imports,
        defined_symbols: defs,
        called_symbols,
    }
}

fn push_unique(vec: &mut Vec<String>, set: &mut HashSet<String>, sym: &str) {
    if sym.len() >= 2 && set.insert(sym.to_string()) {
        vec.push(sym.to_string());
    }
}

fn ident_prefix(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len()
        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_' || bytes[i] == b'$')
    {
        i += 1;
    }
    &s[..i]
}

fn extract_python(
    content: &str,
    imports: &mut Vec<String>,
    defs: &mut Vec<String>,
    def_set: &mut HashSet<String>,
) {
    for line in content.lines() {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if let Some(rest) = t.strip_prefix("from ") {
            if let Some(mod_part) = rest.split_whitespace().next()
                && !mod_part.is_empty()
            {
                imports.push(mod_part.to_string());
            }
        } else if let Some(rest) = t.strip_prefix("import ") {
            for part in rest.split(',') {
                if let Some(mod_part) = part.split_whitespace().next()
                    && !mod_part.is_empty()
                {
                    imports.push(mod_part.to_string());
                }
            }
        } else {
            let s = t.strip_prefix("async ").unwrap_or(t);
            if let Some(rest) = s.strip_prefix("def ").or_else(|| s.strip_prefix("class ")) {
                let name = ident_prefix(rest.trim_start());
                if !name.is_empty() {
                    push_unique(defs, def_set, name);
                }
            }
        }
    }
}

fn extract_quoted(s: &str) -> Option<&str> {
    let bytes = s.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'\'' || b == b'"' {
            let rest = &s[i + 1..];
            if let Some(end) = rest.find(b as char) {
                return Some(&rest[..end]);
            }
            return None;
        }
    }
    None
}

fn extract_ts_js(
    content: &str,
    imports: &mut Vec<String>,
    defs: &mut Vec<String>,
    def_set: &mut HashSet<String>,
) {
    for line in content.lines() {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with("//") || t.starts_with('*') {
            continue;
        }
        // Imports: `import ... from '...'`, `import '...'`, `export ... from '...'`, `require('...')`
        if t.starts_with("import ") || t.starts_with("export ") {
            if let Some(idx) = t.find(" from ") {
                if let Some(q) = extract_quoted(&t[idx + 6..])
                    && (q.starts_with('.') || q.starts_with("@/") || q.contains('/'))
                {
                    imports.push(q.to_string());
                }
            } else if t.starts_with("import ")
                && let Some(q) = extract_quoted(&t[7..])
                && (q.starts_with('.') || q.starts_with("@/") || q.contains('/'))
            {
                imports.push(q.to_string());
            }
        }
        if let Some(idx) = t.find("require(")
            && let Some(q) = extract_quoted(&t[idx + 8..])
            && (q.starts_with('.') || q.starts_with("@/") || q.contains('/'))
        {
            imports.push(q.to_string());
        }

        // Definitions
        let s = t.strip_prefix("export ").unwrap_or(t);
        let s = s.strip_prefix("default ").unwrap_or(s);
        let s = s.strip_prefix("declare ").unwrap_or(s);
        let s = s.strip_prefix("async ").unwrap_or(s);
        for kw in [
            "function ",
            "class ",
            "interface ",
            "type ",
            "const ",
            "let ",
            "enum ",
        ] {
            if let Some(rest) = s.strip_prefix(kw) {
                let name = ident_prefix(rest.trim_start());
                if !name.is_empty() {
                    push_unique(defs, def_set, name);
                }
                break;
            }
        }
    }
}

fn extract_rust(
    content: &str,
    imports: &mut Vec<String>,
    defs: &mut Vec<String>,
    def_set: &mut HashSet<String>,
) {
    for line in content.lines() {
        let t = line.trim_start();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if let Some(rest) = t.strip_prefix("use ") {
            let path = rest.trim_end_matches(';').trim();
            if !path.is_empty() {
                // Strip `{...}` group suffix to get module path
                let clean = path
                    .split('{')
                    .next()
                    .unwrap_or(path)
                    .trim_end_matches("::");
                if !clean.is_empty() {
                    imports.push(clean.to_string());
                }
            }
            continue;
        }
        let s = strip_rust_vis(t);
        if let Some(rest) = s.strip_prefix("mod ") {
            let name = ident_prefix(rest.trim_start());
            if !name.is_empty() {
                imports.push(name.to_string());
            }
            continue;
        }
        let s = s.strip_prefix("async ").unwrap_or(s);
        let s = s.strip_prefix("unsafe ").unwrap_or(s);
        for kw in ["fn ", "struct ", "enum ", "trait ", "type "] {
            if let Some(rest) = s.strip_prefix(kw) {
                let name = ident_prefix(rest.trim_start());
                if !name.is_empty() {
                    push_unique(defs, def_set, name);
                }
                break;
            }
        }
    }
}

fn strip_rust_vis(s: &str) -> &str {
    if let Some(rest) = s.strip_prefix("pub(")
        && let Some(close) = rest.find(')')
    {
        return rest[close + 1..].trim_start();
    }
    s.strip_prefix("pub ").map_or(s, str::trim_start)
}

fn extract_go(
    content: &str,
    imports: &mut Vec<String>,
    defs: &mut Vec<String>,
    def_set: &mut HashSet<String>,
) {
    let mut in_import_block = false;
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if in_import_block {
            if t.starts_with(')') {
                in_import_block = false;
                continue;
            }
            if let Some(q) = extract_quoted(t) {
                imports.push(q.to_string());
            }
            continue;
        }
        if t.starts_with("import (") {
            in_import_block = true;
            continue;
        }
        if let Some(rest) = t.strip_prefix("import ") {
            if let Some(q) = extract_quoted(rest) {
                imports.push(q.to_string());
            }
            continue;
        }
        if let Some(rest) = t.strip_prefix("func ") {
            let after_recv = if rest.starts_with('(') {
                rest.find(')').map_or(rest, |i| rest[i + 1..].trim_start())
            } else {
                rest
            };
            let name = ident_prefix(after_recv);
            if !name.is_empty() {
                push_unique(defs, def_set, name);
            }
        } else if let Some(rest) = t.strip_prefix("type ") {
            let name = ident_prefix(rest.trim_start());
            if !name.is_empty() {
                push_unique(defs, def_set, name);
            }
        }
    }
}

/// Scan for `ident(` call expressions (len >= 4), filtering stopwords and same-file definitions.
fn extract_calls(content: &str, def_set: &HashSet<String>, max_calls: usize) -> Vec<String> {
    let bytes = content.as_bytes();
    let n = bytes.len();
    let mut calls = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut i = 0;

    while i < n && calls.len() < max_calls {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let len = i - start;
            if len >= 4 {
                // Skip optional whitespace before '('
                let mut j = i;
                while j < n && (bytes[j] == b' ' || bytes[j] == b'\t') {
                    j += 1;
                }
                if j < n && bytes[j] == b'(' {
                    let sym = &content[start..i];
                    if !CALL_STOP.contains(&sym) && !def_set.contains(sym) && seen.insert(sym) {
                        calls.push(sym.to_string());
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    calls
}

fn norm_stem(relpath: &str) -> String {
    let stem = Path::new(relpath)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let mut s = stem.as_str();
    for prefix in ["test_", "spec_"] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    for suffix in ["_test", "_spec", ".test", ".spec", "test", "spec"] {
        if let Some(rest) = s.strip_suffix(suffix)
            && rest.len() > 1
        {
            s = rest;
            break;
        }
    }
    s.trim_matches(|c| c == '_' || c == '.' || c == '-')
        .to_string()
}

fn normalize_rel_join(base_dir: &str, rel_imp: &str) -> String {
    let mut parts: Vec<&str> = if base_dir.is_empty() || base_dir == "." {
        Vec::new()
    } else {
        base_dir.split('/').filter(|p| !p.is_empty()).collect()
    };
    for seg in rel_imp.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            other => parts.push(other),
        }
    }
    parts.join("/")
}

fn strip_ext(relpath: &str) -> String {
    match relpath.rfind('.') {
        Some(dot) => {
            let slash = relpath.rfind('/').map_or(0, |s| s + 1);
            if dot > slash {
                relpath[..dot].to_string()
            } else {
                relpath.to_string()
            }
        }
        None => relpath.to_string(),
    }
}

fn parent_dir(relpath: &str) -> &str {
    match relpath.rfind('/') {
        Some(idx) => &relpath[..idx],
        None => "",
    }
}

fn file_stem_lower(relpath: &str) -> String {
    Path::new(relpath)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
}

impl StructuralGraph {
    /// Build a static 1-hop import + rare-symbol call graph and `impl_to_tests` map
    /// from extracted per-file structures.
    pub fn build(structures: &[FileStructure]) -> Self {
        let mut all_paths: HashSet<&str> = HashSet::with_capacity(structures.len());
        let mut lane_of: HashMap<&str, Lane> = HashMap::with_capacity(structures.len());

        let mut by_no_ext: HashMap<String, Vec<&str>> = HashMap::new();
        let mut by_dotted: HashMap<String, Vec<&str>> = HashMap::new();
        let mut by_stem: HashMap<String, Vec<&str>> = HashMap::new();

        for s in structures {
            let rel = s.relpath.as_str();
            all_paths.insert(rel);
            lane_of.insert(rel, s.lane);

            let no_ext = strip_ext(rel);
            let stem = file_stem_lower(rel);
            by_no_ext.entry(no_ext.clone()).or_default().push(rel);
            if stem == "__init__" || stem == "index" || stem == "mod" {
                let p = parent_dir(rel);
                if !p.is_empty() {
                    by_no_ext.entry(p.to_string()).or_default().push(rel);
                }
            }
            let dotted = no_ext.replace('/', ".");
            if let Some(pkg) = dotted.strip_suffix(".__init__") {
                by_dotted.entry(pkg.to_string()).or_default().push(rel);
            }
            if let Some(sub) = dotted.strip_prefix("src.") {
                by_dotted.entry(sub.to_string()).or_default().push(rel);
            }
            by_dotted.entry(dotted).or_default().push(rel);
            by_stem.entry(stem).or_default().push(rel);
        }

        let mut sym_defs: HashMap<&str, Vec<&str>> = HashMap::new();
        for s in structures {
            for sym in &s.defined_symbols {
                sym_defs
                    .entry(sym.as_str())
                    .or_default()
                    .push(s.relpath.as_str());
            }
        }

        let mut edges: HashMap<&str, HashMap<&str, f32>> = HashMap::new();
        let mut impl_tests: HashMap<&str, HashMap<&str, f32>> = HashMap::new();

        let resolve_import = |src_rel: &str, imp: &str, lang: &str| -> Vec<&str> {
            let imp = imp.trim();
            if imp.is_empty() {
                return Vec::new();
            }
            // Relative JS/TS import: `./foo`, `../bar/baz.js`
            if imp.starts_with('.') && (lang == "typescript" || lang == "javascript") {
                let base = parent_dir(src_rel);
                let cand = normalize_rel_join(base, imp);
                for suffix in ["", ".ts", ".tsx", ".js", ".jsx", ".mjs"] {
                    let full = format!("{cand}{suffix}");
                    if let Some(&hit) = all_paths.get(full.as_str()) {
                        return vec![hit];
                    }
                }
                let cand_no_ext = strip_ext(&cand);
                if let Some(hits) = by_no_ext.get(&cand_no_ext) {
                    return hits.iter().copied().take(3).collect();
                }
                return Vec::new();
            }
            // Relative Python import: `.foo`, `..bar`
            if imp.starts_with('.') && lang == "python" {
                let dots = imp.bytes().take_while(|&b| b == b'.').count();
                let rest = &imp[dots..];
                let mut base_parts: Vec<&str> = parent_dir(src_rel)
                    .split('/')
                    .filter(|p| !p.is_empty())
                    .collect();
                for _ in 0..dots.saturating_sub(1) {
                    base_parts.pop();
                }
                if !rest.is_empty() {
                    for seg in rest.split('.') {
                        if !seg.is_empty() {
                            base_parts.push(seg);
                        }
                    }
                }
                let target = base_parts.join("/");
                if let Some(hits) = by_no_ext.get(&target) {
                    return hits.iter().copied().take(3).collect();
                }
                return Vec::new();
            }
            // Absolute Python / dotted module
            if let Some(hits) = by_dotted.get(imp) {
                return hits.iter().copied().take(3).collect();
            }
            if imp.contains('.') {
                let parts: Vec<&str> = imp.split('.').collect();
                for i in 1..parts.len() {
                    let sub = parts[i..].join(".");
                    if let Some(hits) = by_dotted.get(&sub)
                        && hits.len() <= 2
                    {
                        return hits.clone();
                    }
                }
            }
            // Rust `crate::foo::bar`
            if imp.contains("::") {
                let tail = imp
                    .replace("crate::", "")
                    .replace("super::", "")
                    .replace("::", "/");
                if let Some(hits) = by_no_ext.get(&tail) {
                    return hits.iter().copied().take(3).collect();
                }
                if let Some(leaf) = imp.rsplit("::").next() {
                    let leaf_low = leaf.to_ascii_lowercase();
                    if let Some(hits) = by_stem.get(&leaf_low)
                        && hits.len() <= 2
                    {
                        return hits.clone();
                    }
                }
            }
            // Path-like / `@/` alias
            let clean = imp.trim_start_matches("@/").replace('\\', "/");
            if let Some(hits) = by_no_ext.get(&clean) {
                return hits.iter().copied().take(3).collect();
            }
            let leaf = file_stem_lower(&clean);
            if let Some(hits) = by_stem.get(&leaf)
                && hits.len() <= 2
            {
                return hits.clone();
            }
            Vec::new()
        };

        // 1. Import edges
        for s in structures {
            let src = s.relpath.as_str();
            for imp in &s.imports {
                for dst in resolve_import(src, imp, &s.language) {
                    if dst == src {
                        continue;
                    }
                    *edges.entry(src).or_default().entry(dst).or_insert(0.0) += 2.0;
                    *edges.entry(dst).or_default().entry(src).or_insert(0.0) += 1.2;
                    let dst_lane = lane_of.get(dst).copied().unwrap_or(Lane::Code);
                    if s.lane == Lane::Test && dst_lane == Lane::Code {
                        *impl_tests.entry(dst).or_default().entry(src).or_insert(0.0) += 3.0;
                    } else if s.lane == Lane::Code && dst_lane == Lane::Test {
                        *impl_tests.entry(src).or_default().entry(dst).or_insert(0.0) += 3.0;
                    }
                }
            }
        }

        // 2. Rare symbol call edges (only symbols defined in <= 5 files)
        for s in structures {
            let src = s.relpath.as_str();
            for sym in &s.called_symbols {
                let Some(defs) = sym_defs.get(sym.as_str()) else {
                    continue;
                };
                if defs.is_empty() || defs.len() > 5 {
                    continue;
                }
                let w = 1.0 / (defs.len() as f32).sqrt();
                for &dst in defs {
                    if dst == src {
                        continue;
                    }
                    *edges.entry(src).or_default().entry(dst).or_insert(0.0) += w;
                    *edges.entry(dst).or_default().entry(src).or_insert(0.0) += 0.6 * w;
                    if s.lane == Lane::Test && lane_of.get(dst) == Some(&Lane::Code) {
                        *impl_tests.entry(dst).or_default().entry(src).or_insert(0.0) += 1.5 * w;
                    }
                }
            }
        }

        // 3. Normalized basename stem matching for impl <-> test
        let mut code_by_norm: HashMap<String, Vec<&str>> = HashMap::new();
        let mut test_by_norm: HashMap<String, Vec<&str>> = HashMap::new();
        for (&rel, &lane) in &lane_of {
            let ns = norm_stem(rel);
            if ns.len() < 3 || GENERIC_STEMS.contains(&ns.as_str()) {
                continue;
            }
            if lane == Lane::Code {
                code_by_norm.entry(ns).or_default().push(rel);
            } else if lane == Lane::Test {
                test_by_norm.entry(ns).or_default().push(rel);
            }
        }
        for (ns, code_files) in &code_by_norm {
            let Some(test_files) = test_by_norm.get(ns) else {
                continue;
            };
            if code_files.len() > 4 || test_files.len() > 6 {
                continue;
            }
            for &cf in code_files {
                for &tf in test_files {
                    *impl_tests.entry(cf).or_default().entry(tf).or_insert(0.0) += 2.5;
                    *edges.entry(cf).or_default().entry(tf).or_insert(0.0) += 1.0;
                    *edges.entry(tf).or_default().entry(cf).or_insert(0.0) += 1.0;
                }
            }
        }

        // Freeze top-K adjacency lists with deterministic ordering
        let neighbors = edges
            .into_iter()
            .map(|(src, dsts)| {
                let mut v: Vec<(String, f32)> =
                    dsts.into_iter().map(|(d, w)| (d.to_string(), w)).collect();
                v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                v.truncate(25);
                (src.to_string(), v)
            })
            .collect();

        let impl_to_tests = impl_tests
            .into_iter()
            .map(|(src, dsts)| {
                let mut v: Vec<(String, f32)> =
                    dsts.into_iter().map(|(d, w)| (d.to_string(), w)).collect();
                v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                v.truncate(15);
                (src.to_string(), v)
            })
            .collect();

        Self {
            neighbors,
            impl_to_tests,
        }
    }

    /// Expand `seed_files` by 1 hop along static import/call edges.
    pub fn expand_cg_1hop(
        &self,
        seed_files: &[String],
        max_neighbors: usize,
        exclude_seeds: bool,
    ) -> Vec<(String, f32)> {
        let seed_set: HashSet<&str> = seed_files.iter().map(String::as_str).collect();
        let mut scores: HashMap<&str, f32> = HashMap::new();
        for (rank, sf) in seed_files.iter().enumerate() {
            let decay = 1.0 / (1.0 + 0.35 * rank as f32);
            if let Some(nbs) = self.neighbors.get(sf.as_str()) {
                for (nb, w) in nbs {
                    if exclude_seeds && seed_set.contains(nb.as_str()) {
                        continue;
                    }
                    *scores.entry(nb.as_str()).or_insert(0.0) += decay * w;
                }
            }
        }
        let mut out: Vec<(String, f32)> = scores
            .into_iter()
            .map(|(nb, sc)| (nb.to_string(), sc))
            .collect();
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(max_neighbors);
        out
    }

    /// Expand `seed_files` to their witness test files.
    pub fn expand_impl_to_tests(
        &self,
        seed_files: &[String],
        max_tests: usize,
        exclude_seeds: bool,
    ) -> Vec<(String, f32)> {
        let seed_set: HashSet<&str> = seed_files.iter().map(String::as_str).collect();
        let mut scores: HashMap<&str, f32> = HashMap::new();
        for (rank, sf) in seed_files.iter().enumerate() {
            let decay = 1.0 / (1.0 + 0.35 * rank as f32);
            if let Some(tests) = self.impl_to_tests.get(sf.as_str()) {
                for (tf, w) in tests {
                    if exclude_seeds && seed_set.contains(tf.as_str()) {
                        continue;
                    }
                    *scores.entry(tf.as_str()).or_insert(0.0) += decay * w;
                }
            }
        }
        let mut out: Vec<(String, f32)> = scores
            .into_iter()
            .map(|(tf, sc)| (tf.to_string(), sc))
            .collect();
        out.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(max_tests);
        out
    }

    pub fn save_json(&self, path: &Path) -> std::io::Result<()> {
        let f = File::create(path)?;
        let w = BufWriter::with_capacity(256 * 1024, f);
        serde_json::to_writer(w, self).map_err(std::io::Error::other)
    }

    pub fn load_json(path: &Path) -> std::io::Result<Self> {
        let f = File::open(path)?;
        let r = BufReader::with_capacity(256 * 1024, f);
        serde_json::from_reader(r).map_err(std::io::Error::other)
    }
}
