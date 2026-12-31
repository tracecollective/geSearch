//! Compact 2 MiB mmap ByteLevel BPE tokenizer (`tokenizer.ractok`) with exact
//! `LextokTokenizerFast` parity (BM25-level-5 normalization + GPT-2 pre-tokenization + BPE).

use crate::lextok::normalize_lextok;
use anyhow::{Context, Result, bail, ensure};
use memmap2::{Advice, Mmap, MmapOptions};
use std::fs::File;
use std::path::Path;
use unicode_normalization::UnicodeNormalization;

const MAGIC: &[u8; 8] = b"RACTOK01";
const EMPTY_U64: u64 = u64::MAX;

#[inline(always)]
fn hash_u64(mut x: u64) -> usize {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    x as usize
}

pub struct RacineTokenizer {
    mmap: Mmap,
    pub cls_id: u32,
    pub sep_id: u32,
    pub pad_id: u32,
    pub unk_id: u32,
    pub q_id: u32,
    pub d_id: u32,
    pub underscore_space_id: u32,
    byte_tok_ids: [u32; 256],
    specials: Vec<(String, u32)>,
    merge_off: usize,
    merge_mask: usize,
}

impl RacineTokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let _ = mmap.advise(Advice::Random);
        ensure!(mmap.len() >= 8 + 32 + 1024 + 4, "truncated ractok file");
        ensure!(&mmap[0..8] == MAGIC, "invalid ractok magic");

        let read_u32 =
            |off: usize| -> u32 { u32::from_le_bytes(mmap[off..off + 4].try_into().unwrap()) };
        let cls_id = read_u32(8);
        let sep_id = read_u32(12);
        let pad_id = read_u32(16);
        let unk_id = read_u32(20);
        let q_id = read_u32(24);
        let d_id = read_u32(28);
        let underscore_space_id = read_u32(32);
        let merge_cap = read_u32(36) as usize;
        ensure!(
            merge_cap.is_power_of_two(),
            "merge_cap must be power of two"
        );

        let mut byte_tok_ids = [0u32; 256];
        let mut pos = 40;
        for slot in &mut byte_tok_ids {
            *slot = read_u32(pos);
            pos += 4;
        }

        let n_specials = read_u32(pos) as usize;
        pos += 4;
        let mut specials = Vec::with_capacity(n_specials);
        for _ in 0..n_specials {
            let slen = u16::from_le_bytes(mmap[pos..pos + 2].try_into().unwrap()) as usize;
            let tid = read_u32(pos + 2);
            pos += 6;
            let s = std::str::from_utf8(&mmap[pos..pos + slen])?.to_string();
            pos += slen;
            specials.push((s, tid));
        }

        let pad = (8 - (pos % 8)) % 8;
        pos += pad;
        let merge_off = pos;
        let expected_end = merge_off + merge_cap * 16;
        if mmap.len() < expected_end {
            bail!(
                "truncated ractok merge table: len={}, expected>={}",
                mmap.len(),
                expected_end
            );
        }

        Ok(Self {
            mmap,
            cls_id,
            sep_id,
            pad_id,
            unk_id,
            q_id,
            d_id,
            underscore_space_id,
            byte_tok_ids,
            specials,
            merge_off,
            merge_mask: merge_cap - 1,
        })
    }

    #[inline(always)]
    fn lookup_merge(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        let key = ((a as u64) << 32) | (b as u64);
        let mut slot = hash_u64(key) & self.merge_mask;
        let base = self.mmap.as_ptr();
        loop {
            let off = self.merge_off + slot * 16;
            let k = unsafe { (base.add(off) as *const u64).read_unaligned() };
            if k == EMPTY_U64 {
                return None;
            }
            if k == key {
                let rank = unsafe { (base.add(off + 8) as *const u32).read_unaligned() };
                let mid = unsafe { (base.add(off + 12) as *const u32).read_unaligned() };
                return Some((rank, mid));
            }
            slot = (slot + 1) & self.merge_mask;
        }
    }

    fn bpe_encode_piece(&self, piece_bytes: &[u8], out: &mut Vec<u32>, work: &mut Vec<u32>) {
        if piece_bytes.is_empty() {
            return;
        }
        work.clear();
        for &b in piece_bytes {
            work.push(self.byte_tok_ids[b as usize]);
        }
        if work.len() <= 1 {
            out.extend_from_slice(work);
            return;
        }

        loop {
            let mut best_rank = u32::MAX;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;
            for i in 0..work.len() - 1 {
                if let Some((rank, mid)) = self.lookup_merge(work[i], work[i + 1])
                    && rank < best_rank
                {
                    best_rank = rank;
                    best_idx = i;
                    best_merged = mid;
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let a = work[best_idx];
            let b = work[best_idx + 1];
            let mut write = 0usize;
            let mut read = 0usize;
            let n = work.len();
            while read < n {
                if read + 1 < n && work[read] == a && work[read + 1] == b {
                    work[write] = best_merged;
                    write += 1;
                    read += 2;
                } else {
                    work[write] = work[read];
                    write += 1;
                    read += 1;
                }
            }
            work.truncate(write);
            if work.len() <= 1 {
                break;
            }
        }
        out.extend_from_slice(work);
    }

    /// Split a non-special text segment using the GPT-2 ByteLevel regex rules:
    /// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
    /// and BPE-encode each piece.
    fn encode_plain_segment(
        &self,
        seg: &str,
        add_prefix_space: bool,
        out: &mut Vec<u32>,
        work: &mut Vec<u32>,
    ) {
        if seg.is_empty() {
            return;
        }
        // NFC normalize (tokenizer.json has normalizer = NFC)
        let owned: String;
        let text: &str = if seg.is_ascii() {
            if add_prefix_space && !seg.starts_with(' ') {
                owned = format!(" {seg}");
                &owned
            } else {
                seg
            }
        } else {
            let nfc: String = seg.nfc().collect();
            if add_prefix_space && !nfc.starts_with(' ') {
                owned = format!(" {nfc}");
            } else {
                owned = nfc;
            }
            &owned
        };

        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;

        while i < n {
            // 1. Contractions ('s|'t|'re|'ve|'m|'ll|'d)
            if bytes[i] == b'\'' {
                let rem = &text[i..];
                let clen =
                    if rem.starts_with("'re") || rem.starts_with("'ve") || rem.starts_with("'ll") {
                        3
                    } else if rem.starts_with("'s")
                        || rem.starts_with("'t")
                        || rem.starts_with("'m")
                        || rem.starts_with("'d")
                    {
                        2
                    } else {
                        0
                    };
                if clen > 0 {
                    self.bpe_encode_piece(&bytes[i..i + clen], out, work);
                    i += clen;
                    continue;
                }
            }

            let start = i;
            let has_leading_space = bytes[i] == b' ';
            let after_sp = if has_leading_space { i + 1 } else { i };

            if after_sp < n {
                let c = text[after_sp..].chars().next().unwrap();
                if c.is_alphabetic() {
                    let mut j = after_sp + c.len_utf8();
                    while j < n {
                        let nc = text[j..].chars().next().unwrap();
                        if nc.is_alphabetic() {
                            j += nc.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.bpe_encode_piece(&bytes[start..j], out, work);
                    i = j;
                    continue;
                } else if c.is_numeric() {
                    let mut j = after_sp + c.len_utf8();
                    while j < n {
                        let nc = text[j..].chars().next().unwrap();
                        if nc.is_numeric() {
                            j += nc.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.bpe_encode_piece(&bytes[start..j], out, work);
                    i = j;
                    continue;
                } else if !c.is_whitespace() {
                    let mut j = after_sp + c.len_utf8();
                    while j < n {
                        let nc = text[j..].chars().next().unwrap();
                        if !nc.is_whitespace() && !nc.is_alphabetic() && !nc.is_numeric() {
                            j += nc.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.bpe_encode_piece(&bytes[start..j], out, work);
                    i = j;
                    continue;
                }
            }

            // Whitespace run: \s+(?!\S)|\s+
            let mut j = i;
            let mut last_ws_start = i;
            while j < n {
                let nc = text[j..].chars().next().unwrap();
                if nc.is_whitespace() {
                    last_ws_start = j;
                    j += nc.len_utf8();
                } else {
                    break;
                }
            }
            if j < n && last_ws_start > i {
                // Leave the last whitespace char for the next token's optional leading space
                self.bpe_encode_piece(&bytes[i..last_ws_start], out, work);
                i = last_ws_start;
            } else {
                self.bpe_encode_piece(&bytes[i..j], out, work);
                i = j;
            }
        }
    }

    /// Encode raw text with prefix (e.g. `"[D]"` or `"[Q]"`), `normalize_level`,
    /// `add_prefix_space`, and `max_length`.
    /// Returns `(input_ids, prefix_token_count)` where `input_ids` includes `[CLS]` and `[SEP]`.
    pub fn encode(
        &self,
        text: &str,
        prefix: &str,
        normalize_level: u8,
        add_prefix_space: bool,
        max_length: usize,
    ) -> Vec<u32> {
        let mut raw = String::with_capacity(prefix.len() + text.len() + 2);
        raw.push_str(prefix);
        if add_prefix_space && !text.starts_with(' ') && !prefix.ends_with(' ') {
            raw.push(' ');
        }
        raw.push_str(text);

        let normalized = normalize_lextok(&raw, normalize_level);

        let mut ids = Vec::with_capacity((normalized.len() / 3).min(max_length) + 4);
        let mut work = Vec::with_capacity(64);
        ids.push(self.cls_id);

        // Split normalized text on special tokens (matching HuggingFace AddedToken splitting)
        let bytes = normalized.as_bytes();
        let mut pos = 0usize;
        let mut seg_start = 0usize;
        let mut is_first_segment = true;

        while pos < bytes.len() {
            let rest = &normalized[pos..];
            let mut matched_sp: Option<(&str, u32)> = None;
            if bytes[pos] == b'[' {
                for (sp, tid) in &self.specials {
                    if rest.starts_with(sp.as_str()) {
                        matched_sp = Some((sp.as_str(), *tid));
                        break;
                    }
                }
            }
            if let Some((sp, tid)) = matched_sp {
                if pos > seg_start {
                    self.encode_plain_segment(
                        &normalized[seg_start..pos],
                        is_first_segment && add_prefix_space,
                        &mut ids,
                        &mut work,
                    );
                }
                ids.push(tid);
                pos += sp.len();
                seg_start = pos;
                is_first_segment = false;
            } else {
                let ch_len = rest.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if seg_start < bytes.len() {
            self.encode_plain_segment(
                &normalized[seg_start..],
                is_first_segment && add_prefix_space,
                &mut ids,
                &mut work,
            );
        }

        // Truncate to max_length - 1 before appending [SEP]
        if max_length >= 2 && ids.len() > max_length - 1 {
            ids.truncate(max_length - 1);
        }
        ids.push(self.sep_id);
        ids
    }
}
