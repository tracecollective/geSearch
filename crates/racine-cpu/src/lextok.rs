//! Exact Pure-Rust implementation of `normalize.py` + `tokenization_lextok.py`
//! (Linkup Racine BM25-level-5 normalization ladder + Snowball English stemmer).

use rust_stemmers::{Algorithm, Stemmer};
use std::cell::RefCell;
use unicode_normalization::UnicodeNormalization;
use unicode_normalization::char::canonical_combining_class;

/// Special tokens sorted longest-first (matching `tokenization_lextok.py`).
const SPECIALS: &[&str] = &["[MASK]", "[CLS]", "[SEP]", "[PAD]", "[UNK]", "[Q]", "[D]"];

const JOIN_PREFIXES: &[&str] = &[
    "co", "re", "pre", "non", "anti", "multi", "sub", "inter", "semi", "post", "mid", "un", "de",
    "bi", "tri",
];

/// British -> American prefix table, sorted longest-first for exact regex-alternation parity.
const BRIT_PREFIXES: &[(&str, &str)] = &[
    ("endeavour", "endeavor"),
    ("aluminium", "aluminum"),
    ("neighbour", "neighbor"),
    ("behaviour", "behavior"),
    ("programme", "program"),
    ("catalogue", "catalog"),
    ("oestrogen", "estrogen"),
    ("oesophag", "esophag"),
    ("orthopaed", "orthoped"),
    ("diarrhoea", "diarrhea"),
    ("paralyse", "paralyze"),
    ("catalyse", "catalyze"),
    ("paediatr", "pediatr"),
    ("manoeuvr", "maneuver"),
    ("pretence", "pretense"),
    ("counsell", "counsel"),
    ("leukaem", "leukem"),
    ("anaesth", "anesth"),
    ("analyse", "analyze"),
    ("travell", "travel"),
    ("cancell", "cancel"),
    ("signall", "signal"),
    ("defence", "defense"),
    ("licence", "license"),
    ("offence", "offense"),
    ("flavour", "flavor"),
    ("harbour", "harbor"),
    ("theatre", "theater"),
    ("modell", "model"),
    ("labell", "label"),
    ("colour", "color"),
    ("favour", "favor"),
    ("honour", "honor"),
    ("labour", "labor"),
    ("humour", "humor"),
    ("rumour", "rumor"),
    ("vapour", "vapor"),
    ("armour", "armor"),
    ("savour", "savor"),
    ("tumour", "tumor"),
    ("centre", "center"),
    ("foetus", "fetus"),
    ("anaem", "anem"),
    ("fuell", "fuel"),
    ("odour", "odor"),
    ("metre", "meter"),
    ("litre", "liter"),
    ("fibre", "fiber"),
    ("haem", "hem"),
    ("grey", "gray"),
    ("tyre", "tire"),
];

const ISE_ROOTS: &[&str] = &[
    "organ",
    "real",
    "recogn",
    "special",
    "util",
    "civil",
    "optim",
    "minim",
    "maxim",
    "priorit",
    "categor",
    "character",
    "author",
    "custom",
    "normal",
    "visual",
    "emphas",
    "apolog",
    "critic",
    "summar",
    "memor",
    "standard",
    "general",
    "capital",
    "final",
    "modern",
    "global",
    "local",
    "central",
    "neutral",
    "stabil",
    "steril",
    "synthes",
    "hospital",
    "immun",
    "ion",
    "polar",
    "random",
    "token",
    "vocal",
    "item",
    "symbol",
];

/// `bm25s.stopwords.STOPWORDS_EN` (33 words), sorted for binary search.
const STOPWORDS_EN: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in", "into", "is", "it",
    "no", "not", "of", "on", "or", "such", "that", "the", "their", "then", "there", "these",
    "they", "this", "to", "was", "will", "with",
];

#[inline(always)]
fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline(always)]
fn map_punct(c: char) -> char {
    match c {
        '\u{2018}' | '\u{2019}' | '\u{201a}' | '\u{201b}' | '\u{2032}' | '`' | '\u{00b4}' => '\'',
        '\u{201c}' | '\u{201d}' | '\u{201e}' | '\u{201f}' | '\u{2033}' | '\u{00ab}'
        | '\u{00bb}' => '"',
        '\u{2010}' | '\u{2011}' | '\u{2012}' | '\u{2013}' | '\u{2014}' | '\u{2015}'
        | '\u{2212}' => '-',
        _ => c,
    }
}

fn surface(text: &str) -> String {
    if text.is_ascii() {
        let mut out = String::with_capacity(text.len());
        let mut in_space = true;
        for b in text.bytes() {
            if b.is_ascii_whitespace() {
                if !in_space {
                    out.push(' ');
                    in_space = true;
                }
            } else {
                let c = if b == b'`' {
                    b'\''
                } else {
                    b.to_ascii_lowercase()
                };
                out.push(c as char);
                in_space = false;
            }
        }
        if out.ends_with(' ') {
            out.pop();
        }
        return out;
    }

    // Non-ASCII path: NFKC -> punct map -> casefold -> NFD strip combining -> collapse whitespace
    let mut folded = String::with_capacity(text.len());
    for c in text.nfkc() {
        let mc = map_punct(c);
        // Handle common casefold expansions (e.g. ß -> ss, İ -> i)
        match mc {
            'ß' => folded.push_str("ss"),
            'ẞ' => folded.push_str("ss"),
            _ => {
                for lc in mc.to_lowercase() {
                    folded.push(lc);
                }
            }
        }
    }

    let mut out = String::with_capacity(folded.len());
    let mut in_space = true;
    for c in folded.nfd() {
        if canonical_combining_class(c) != 0 {
            continue;
        }
        if c.is_whitespace() {
            if !in_space {
                out.push(' ');
                in_space = true;
            }
        } else {
            out.push(c);
            in_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Apply `_CONTRACTION` regex:
/// `\b(?:can|won|shan)'t\b|n't\b|'(?:re|ve|ll|m|d|s)\b|(?<=s)'(?!\w)`
/// with `_contraction` guard: if match starts with 'n' or '\'' and prev char is not alnum, keep.
fn apply_contractions(s: &str) -> String {
    if !s.contains('\'') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(s.len() + 16);
    let mut i = 0usize;

    while i < n {
        let prev_is_word = i > 0 && is_word_char(chars[i - 1]);
        let prev_is_alnum = i > 0 && chars[i - 1].is_alphanumeric();

        // 1. \b(?:can|won|shan)'t\b
        if !prev_is_word {
            let mut matched = false;
            for (pat, rep) in [
                (&['c', 'a', 'n', '\'', 't'][..], "can not"),
                (&['w', 'o', 'n', '\'', 't'][..], "will not"),
                (&['s', 'h', 'a', 'n', '\'', 't'][..], "shall not"),
            ] {
                let end = i + pat.len();
                if end <= n && &chars[i..end] == pat && (end == n || !is_word_char(chars[end])) {
                    out.push_str(rep);
                    i = end;
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
        }

        // 2. n't\b (guarded by prev_is_alnum)
        if chars[i] == 'n'
            && i + 3 <= n
            && chars[i + 1] == '\''
            && chars[i + 2] == 't'
            && (i + 3 == n || !is_word_char(chars[i + 3]))
            && prev_is_alnum
        {
            out.push_str(" not");
            i += 3;
            continue;
        }

        // 3. '(?:re|ve|ll|m|d|s)\b or (?<=s)'(?!\w)
        if chars[i] == '\'' {
            let mut matched = false;
            for (suf, rep) in [
                (&['r', 'e'][..], " are"),
                (&['v', 'e'][..], " have"),
                (&['l', 'l'][..], " will"),
                (&['m'][..], " am"),
                (&['d'][..], " would"),
                (&['s'][..], ""),
            ] {
                let end = i + 1 + suf.len();
                if end <= n && &chars[i + 1..end] == suf && (end == n || !is_word_char(chars[end]))
                {
                    if prev_is_alnum {
                        out.push_str(rep);
                    } else {
                        for &c in &chars[i..end] {
                            out.push(c);
                        }
                    }
                    i = end;
                    matched = true;
                    break;
                }
            }
            if matched {
                continue;
            }
            // (?<=s)'(?!\w)
            if i > 0 && chars[i - 1] == 's' && (i + 1 == n || !is_word_char(chars[i + 1])) {
                // prev is 's' which is alphanumeric -> drop "'"
                i += 1;
                continue;
            }
        }

        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Apply `_THOUSANDS`: `(?<=\d),(?=\d{3}\b)` -> `""`
fn apply_thousands(s: &str) -> String {
    if !s.contains(',') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(s.len());
    for i in 0..n {
        if chars[i] == ','
            && i > 0
            && chars[i - 1].is_numeric()
            && i + 3 < n
            && chars[i + 1].is_numeric()
            && chars[i + 2].is_numeric()
            && chars[i + 3].is_numeric()
            && (i + 4 == n || !is_word_char(chars[i + 4]))
        {
            continue;
        }
        out.push(chars[i]);
    }
    out
}

/// Apply `_ELONGATION`: `(\w)\1\1+` -> `cc` if alphabetic, else unchanged
fn apply_elongation(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        let mut count = 1usize;
        while chars.peek() == Some(&c) {
            chars.next();
            count += 1;
        }
        if count >= 3 && is_word_char(c) && c.is_alphabetic() {
            out.push(c);
            out.push(c);
        } else {
            for _ in 0..count {
                out.push(c);
            }
        }
    }
    out
}

/// Apply `_HYPHENATED`: `\b\w+-[\w-]*\w`
fn apply_dehyphenate(s: &str) -> String {
    if !s.contains('-') {
        return s.to_string();
    }
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;

    while i < n {
        let prev_is_word = i > 0 && is_word_char(chars[i - 1]);
        if !prev_is_word && is_word_char(chars[i]) {
            // Scan \w+
            let start = i;
            let mut j = i;
            while j < n && is_word_char(chars[j]) {
                j += 1;
            }
            if j < n && chars[j] == '-' {
                // Scan [\w-]*
                let mut k = j + 1;
                while k < n && (is_word_char(chars[k]) || chars[k] == '-') {
                    k += 1;
                }
                // Backtrack so match ends on \w
                let mut end = k;
                while end > j + 1 && !is_word_char(chars[end - 1]) {
                    end -= 1;
                }
                if end > j + 1 && is_word_char(chars[end - 1]) {
                    let seg: String = chars[start..end].iter().collect();
                    let parts: Vec<&str> = seg.split('-').filter(|p| !p.is_empty()).collect();
                    if parts.len() == 2
                        && (JOIN_PREFIXES.contains(&parts[0])
                            || parts[0].chars().count() == 1
                            || parts[1].chars().count() == 1)
                    {
                        out.push_str(parts[0]);
                        out.push_str(parts[1]);
                    } else {
                        for (idx, p) in parts.iter().enumerate() {
                            if idx > 0 {
                                out.push(' ');
                            }
                            out.push_str(p);
                        }
                    }
                    i = end;
                    continue;
                }
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn apply_spelling(word: &str) -> String {
    let mut w = word.to_string();
    for &(brit, us) in BRIT_PREFIXES {
        if let Some(rest) = w.strip_prefix(brit) {
            let mut nw = String::with_capacity(us.len() + rest.len());
            nw.push_str(us);
            nw.push_str(rest);
            w = nw;
            break;
        }
    }
    for &root in ISE_ROOTS {
        if let Some(rest) = w.strip_prefix(root)
            && let Some(after_is) = rest.strip_prefix("is")
            && (after_is.starts_with('e')
                || after_is.starts_with("ing")
                || after_is.starts_with("ation"))
        {
            let mut nw = String::with_capacity(w.len());
            nw.push_str(root);
            nw.push_str("iz");
            nw.push_str(after_is);
            return nw;
        }
    }
    w
}

thread_local! {
    static EN_STEMMER: RefCell<Stemmer> = RefCell::new(Stemmer::create(Algorithm::English));
}

/// Normalize a plain (non-special) text piece at `level` (0..=5).
pub fn normalize_piece(text: &str, level: u8) -> String {
    if level == 0 {
        return text.to_string();
    }
    let mut s = surface(text);
    if level >= 2 {
        s = apply_contractions(&s);
        s = apply_thousands(&s);
        s = apply_elongation(&s);
        s = apply_dehyphenate(&s);
    }

    // Extract words (`\w+` for level 5, `\w+|[^\w\s]` for levels 1..=4)
    let mut words: Vec<String> = Vec::new();
    let mut chars = s.chars().peekable();
    while let Some(&c) = chars.peek() {
        if is_word_char(c) {
            let mut w = String::new();
            while let Some(&wc) = chars.peek() {
                if is_word_char(wc) {
                    w.push(wc);
                    chars.next();
                } else {
                    break;
                }
            }
            words.push(w);
        } else if c.is_whitespace() {
            chars.next();
        } else {
            chars.next();
            if level != 5 {
                words.push(c.to_string());
            }
        }
    }

    if level >= 2 {
        for w in &mut words {
            *w = apply_spelling(w);
        }
    }

    if level == 4 {
        words.retain(|w| STOPWORDS_EN.binary_search(&w.as_str()).is_err());
    } else if level == 5 {
        words.retain(|w| {
            let ws = w.as_str();
            ws == "no" || ws == "not" || STOPWORDS_EN.binary_search(&ws).is_err()
        });
    }

    if level >= 3 {
        EN_STEMMER.with(|cell| {
            let stemmer = cell.borrow();
            for w in &mut words {
                let stemmed = stemmer.stem(w);
                if stemmed.as_ref() != w.as_str() {
                    *w = stemmed.into_owned();
                }
            }
        });
    }

    words.join(" ")
}

/// Full `LextokTokenizerFast._normalize(text)` preserving special tokens verbatim.
pub fn normalize_lextok(text: &str, level: u8) -> String {
    if level == 0 {
        return text.to_string();
    }
    let mut pieces: Vec<String> = Vec::new();
    let mut pos = 0usize;
    let bytes = text.as_bytes();
    let mut chunk_start = 0usize;

    while pos < bytes.len() {
        let rest = &text[pos..];
        let mut found_special: Option<&str> = None;
        if bytes[pos] == b'[' {
            for &sp in SPECIALS {
                if rest.starts_with(sp) {
                    found_special = Some(sp);
                    break;
                }
            }
        }
        if let Some(sp) = found_special {
            if pos > chunk_start {
                let norm = normalize_piece(&text[chunk_start..pos], level);
                if !norm.is_empty() {
                    pieces.push(norm);
                }
            }
            pieces.push(sp.to_string());
            pos += sp.len();
            chunk_start = pos;
        } else {
            // Advance by one UTF-8 char
            let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            pos += ch_len;
        }
    }
    if chunk_start < bytes.len() {
        let norm = normalize_piece(&text[chunk_start..], level);
        if !norm.is_empty() {
            pieces.push(norm);
        }
    }
    pieces.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_sentence_level_5() {
        let s = "The Colours of the Running dogs aren't 1,000 sooooo e-mail state-of-the-art \u{201c}Caf\u{00e9}\u{201d} \u{2014} organisations' Analysed it's.";
        assert_eq!(
            normalize_piece(s, 5),
            "color run dog not 1000 soo email state art cafe organiz analyz"
        );
    }

    #[test]
    fn preserves_specials() {
        assert_eq!(
            normalize_lextok("[D] def foo_bar(x): return x + 1", 5),
            "[D] def foo_bar x return x 1"
        );
    }
}
