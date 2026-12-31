//! Immutable, 64-byte-aligned, zero-copy mmap'd segment formats (`.hseg`):
//!
//! 1. **`sparse.hseg` (`HSEG_SP1`)**: `abc`-style 64k-doc segmented inverted index.
//!    Doc IDs are partitioned into 65,536-doc segments so the `u32` TAAT accumulator
//!    is ALWAYS <= 256 KiB (L2-resident!) at any corpus size. Posting lists store
//!    contiguous `u16` local doc IDs and `u8` quantized weights (`weight_scale: f32`).
//! 2. **`dense.hseg` (`HSEG_DN1`)**: Contiguous 64-byte-aligned `[N, D]` `i8` matrix
//!    + `[N]` `f32` scales + `[N]` `i32` VNNI biases + `[N]` `u8` lane tags.
//! 3. **`late.hseg` (`HSEG_LT1`)**: Contiguous 64-byte-aligned `[total_tokens, D]` `i8`
//!    (`D = 64` or `128`) + `[total_tokens]` `f32` scales + `[total_tokens]` `i32` biases
//!    + `[N + 1]` `u64` token offset table.
//!
//! All writers stream through `BufWriter` to a temp sibling and atomically rename.
//! All readers validate magic, version, alignment, and byte lengths before creating
//! zero-copy typed slice views directly over the `Mmap`.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

use memmap2::Mmap;
use thiserror::Error;

use crate::traits::{LaneMask, MultiVec, ScoredDoc, SparseVec};

/// Segment size for `abc`-style L2-resident TAAT accumulation (`u16` local doc IDs).
pub const SPARSE_SEGMENT_DOCS: usize = 65_536;

const ALIGN: usize = 64;
const MAGIC_SPARSE: &[u8; 8] = b"HSEG_SP1";
const MAGIC_DENSE: &[u8; 8] = b"HSEG_DN1";
const MAGIC_LATE: &[u8; 8] = b"HSEG_LT1";

#[derive(Debug, Error)]
pub enum HsegError {
    #[error("I/O error: {0}")]
    Io(#[from] io::Error),
    #[error("invalid hseg magic or truncated header")]
    InvalidHeader,
    #[error("corrupt hseg layout: {0}")]
    CorruptLayout(&'static str),
    #[error("invalid dimension or empty input: {0}")]
    InvalidInput(&'static str),
}

#[inline]
fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

fn write_padding<W: Write>(w: &mut W, pos: &mut usize) -> io::Result<()> {
    let target = align_up(*pos, ALIGN);
    let pad = target - *pos;
    if pad > 0 {
        const ZEROS: [u8; ALIGN] = [0u8; ALIGN];
        w.write_all(&ZEROS[..pad])?;
        *pos = target;
    }
    Ok(())
}

fn write_u32_le<W: Write>(w: &mut W, v: u32, pos: &mut usize) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())?;
    *pos += 4;
    Ok(())
}

fn write_u64_le<W: Write>(w: &mut W, v: u64, pos: &mut usize) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())?;
    *pos += 8;
    Ok(())
}

fn write_f32_le<W: Write>(w: &mut W, v: f32, pos: &mut usize) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())?;
    *pos += 4;
    Ok(())
}

fn read_u32_le(buf: &[u8], off: usize) -> Result<u32, HsegError> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or(HsegError::InvalidHeader)?
        .try_into()
        .map_err(|_| HsegError::InvalidHeader)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le(buf: &[u8], off: usize) -> Result<u64, HsegError> {
    let b: [u8; 8] = buf
        .get(off..off + 8)
        .ok_or(HsegError::InvalidHeader)?
        .try_into()
        .map_err(|_| HsegError::InvalidHeader)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32_le(buf: &[u8], off: usize) -> Result<f32, HsegError> {
    let b: [u8; 4] = buf
        .get(off..off + 4)
        .ok_or(HsegError::InvalidHeader)?
        .try_into()
        .map_err(|_| HsegError::InvalidHeader)?;
    Ok(f32::from_le_bytes(b))
}

/// Safely view an aligned byte region inside an `Mmap` as `&[T]` on little-endian hosts.
/// Checks offset bounds, length overflow, and pointer alignment before casting.
fn mmap_slice<T>(buf: &[u8], byte_offset: usize, count: usize) -> Result<&[T], HsegError> {
    let size = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or(HsegError::CorruptLayout("slice byte length overflow"))?;
    let end = byte_offset
        .checked_add(size)
        .ok_or(HsegError::CorruptLayout("slice end overflow"))?;
    let sub = buf
        .get(byte_offset..end)
        .ok_or(HsegError::CorruptLayout("slice out of file bounds"))?;
    if count == 0 {
        return Ok(&[]);
    }
    let ptr = sub.as_ptr();
    if !(ptr as usize).is_multiple_of(std::mem::align_of::<T>()) {
        return Err(HsegError::CorruptLayout("misaligned mmap slice"));
    }
    // SAFETY: Bounds and alignment checked above; `T` is a plain little-endian primitive
    // (`u8`, `i8`, `u16`, `u32`, `i32`, `u64`, `f32`) written in native LE order.
    Ok(unsafe { std::slice::from_raw_parts(ptr as *const T, count) })
}

fn atomic_write_file<F>(path: &Path, write_fn: F) -> Result<(), HsegError>
where
    F: FnOnce(&mut BufWriter<File>) -> Result<(), HsegError>,
{
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    let file = File::create(&tmp)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    write_fn(&mut writer)?;
    writer.flush()?;
    drop(writer);
    fs::rename(&tmp, path)?;
    Ok(())
}

// ============================================================================
// 1. Sparse Segment (`HSEG_SP1`) — abc-style 64k-doc Segmented Inverted Index
// ============================================================================

/// Reusable L2-resident scratch buffers for zero-alloc exact sparse TAAT queries.
#[derive(Debug, Default)]
pub struct SparseScratch {
    acc: Vec<u32>,
    touched: Vec<u16>,
    /// Quantized query `(term_id, q_weight_u16)` pairs.
    q_terms: Vec<(u32, u16)>,
}

/// Immutable, mmap'd `abc`-style segmented exact sparse inverted index.
#[derive(Debug)]
pub struct SparseSegmentReader {
    mmap: Mmap,
    n_docs: usize,
    vocab_size: usize,
    n_segments: usize,
    weight_scale: f32,
    lanes_off: usize,
    /// Per-segment metadata offsets into `mmap`:
    /// Each segment `s` has:
    /// - `offsets[s]`: `[vocab_size + 1]` `u32` offsets into that segment's postings
    /// - `doc_ids[s]`: `[n_postings]` `u16` local doc IDs
    /// - `weights[s]`: `[n_postings]` `u8` quantized weights
    seg_meta: Vec<SparseSegLayout>,
}

#[derive(Debug, Clone, Copy)]
struct SparseSegLayout {
    n_docs: usize,
    n_postings: usize,
    offsets_off: usize,
    doc_ids_off: usize,
    weights_off: usize,
}

#[derive(Debug)]
pub struct SparseSegmentWriter;

impl SparseSegmentWriter {
    /// Write `docs` (`&[SparseVec]`) and `doc_lanes` (`&[u8]`) to a 64-byte-aligned `HSEG_SP1` file.
    pub fn write(
        path: &Path,
        vocab_size: usize,
        docs: &[SparseVec],
        doc_lanes: &[u8],
    ) -> Result<(), HsegError> {
        if docs.len() != doc_lanes.len() {
            return Err(HsegError::InvalidInput(
                "docs and doc_lanes length mismatch",
            ));
        }
        if vocab_size == 0 {
            return Err(HsegError::InvalidInput("vocab_size must be > 0"));
        }
        let n_docs = docs.len();
        let n_segments = n_docs.div_ceil(SPARSE_SEGMENT_DOCS).max(1);

        // Find global max positive weight for u8 quantization (1..=255).
        let mut max_w = 0.0f32;
        for d in docs {
            for &w in &d.weights {
                if w > max_w {
                    max_w = w;
                }
            }
        }
        let weight_scale = if max_w > 1e-12 { max_w / 255.0 } else { 1.0 };
        let inv_scale = if max_w > 1e-12 { 255.0 / max_w } else { 0.0 };

        // Build per-segment inverted lists in memory (bounded by segment size).
        struct BuiltSeg {
            n_docs: usize,
            term_offsets: Vec<u32>,
            doc_ids: Vec<u16>,
            weights: Vec<u8>,
        }
        let mut built: Vec<BuiltSeg> = Vec::with_capacity(n_segments);
        for seg_idx in 0..n_segments {
            let doc_start = seg_idx * SPARSE_SEGMENT_DOCS;
            let doc_end = ((seg_idx + 1) * SPARSE_SEGMENT_DOCS).min(n_docs);
            let seg_docs = doc_end.saturating_sub(doc_start);

            let mut counts = vec![0u32; vocab_size];
            for d in &docs[doc_start..doc_end] {
                for (&tid, &w) in d.indices.iter().zip(d.weights.iter()) {
                    let t = tid as usize;
                    if t < vocab_size && w > 0.0 {
                        counts[t] += 1;
                    }
                }
            }
            let mut term_offsets = vec![0u32; vocab_size + 1];
            let mut total = 0u32;
            for t in 0..vocab_size {
                term_offsets[t] = total;
                total += counts[t];
            }
            term_offsets[vocab_size] = total;

            let mut cursor = term_offsets[..vocab_size].to_vec();
            let mut seg_doc_ids = vec![0u16; total as usize];
            let mut seg_weights = vec![0u8; total as usize];
            for (local_id, d) in docs[doc_start..doc_end].iter().enumerate() {
                let lid = local_id as u16;
                for (&tid, &w) in d.indices.iter().zip(d.weights.iter()) {
                    let t = tid as usize;
                    if t < vocab_size && w > 0.0 {
                        let q = (w * inv_scale).round().clamp(1.0, 255.0) as u8;
                        let p = cursor[t] as usize;
                        seg_doc_ids[p] = lid;
                        seg_weights[p] = q;
                        cursor[t] += 1;
                    }
                }
            }
            built.push(BuiltSeg {
                n_docs: seg_docs,
                term_offsets,
                doc_ids: seg_doc_ids,
                weights: seg_weights,
            });
        }

        // Precompute aligned offsets for header + segment directory.
        // Header: 64 bytes:
        //   0..8: MAGIC_SPARSE
        //   8..16: n_docs (u64)
        //  16..24: vocab_size (u64)
        //  24..28: n_segments (u32)
        //  28..32: weight_scale (f32)
        //  32..40: lanes_off (u64)
        //  40..48: dir_off (u64)
        //  48..64: reserved zeros
        let dir_off = 64usize;
        let dir_bytes = n_segments * 40; // 5 x u64 per segment
        let lanes_off = align_up(dir_off + dir_bytes, ALIGN);
        let mut cursor_off = align_up(lanes_off + n_docs, ALIGN);

        let mut layouts = Vec::with_capacity(n_segments);
        for seg in &built {
            let offsets_off = align_up(cursor_off, ALIGN);
            let doc_ids_off = align_up(offsets_off + (vocab_size + 1) * 4, ALIGN);
            let weights_off = align_up(doc_ids_off + seg.doc_ids.len() * 2, ALIGN);
            cursor_off = align_up(weights_off + seg.weights.len(), ALIGN);
            layouts.push(SparseSegLayout {
                n_docs: seg.n_docs,
                n_postings: seg.doc_ids.len(),
                offsets_off,
                doc_ids_off,
                weights_off,
            });
        }

        atomic_write_file(path, |w| {
            let mut pos = 0usize;
            w.write_all(MAGIC_SPARSE)?;
            pos += 8;
            write_u64_le(w, n_docs as u64, &mut pos)?;
            write_u64_le(w, vocab_size as u64, &mut pos)?;
            write_u32_le(w, n_segments as u32, &mut pos)?;
            write_f32_le(w, weight_scale, &mut pos)?;
            write_u64_le(w, lanes_off as u64, &mut pos)?;
            write_u64_le(w, dir_off as u64, &mut pos)?;
            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, dir_off);

            for lay in &layouts {
                write_u64_le(w, lay.n_docs as u64, &mut pos)?;
                write_u64_le(w, lay.n_postings as u64, &mut pos)?;
                write_u64_le(w, lay.offsets_off as u64, &mut pos)?;
                write_u64_le(w, lay.doc_ids_off as u64, &mut pos)?;
                write_u64_le(w, lay.weights_off as u64, &mut pos)?;
            }
            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, lanes_off);

            w.write_all(doc_lanes)?;
            pos += doc_lanes.len();
            write_padding(w, &mut pos)?;

            for (seg, lay) in built.iter().zip(layouts.iter()) {
                write_padding(w, &mut pos)?;
                debug_assert_eq!(pos, lay.offsets_off);
                for &v in &seg.term_offsets {
                    w.write_all(&v.to_le_bytes())?;
                }
                pos += seg.term_offsets.len() * 4;

                write_padding(w, &mut pos)?;
                debug_assert_eq!(pos, lay.doc_ids_off);
                for &d in &seg.doc_ids {
                    w.write_all(&d.to_le_bytes())?;
                }
                pos += seg.doc_ids.len() * 2;

                write_padding(w, &mut pos)?;
                debug_assert_eq!(pos, lay.weights_off);
                w.write_all(&seg.weights)?;
                pos += seg.weights.len();
            }
            Ok(())
        })
    }
}

impl SparseSegmentReader {
    pub fn open(path: &Path) -> Result<Self, HsegError> {
        let file = File::open(path)?;
        // SAFETY: Immutable segment file written atomically via temp+rename.
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 64 || &mmap[0..8] != MAGIC_SPARSE {
            return Err(HsegError::InvalidHeader);
        }
        let n_docs = read_u64_le(&mmap, 8)? as usize;
        let vocab_size = read_u64_le(&mmap, 16)? as usize;
        let n_segments = read_u32_le(&mmap, 24)? as usize;
        let weight_scale = read_f32_le(&mmap, 28)?;
        let lanes_off = read_u64_le(&mmap, 32)? as usize;
        let dir_off = read_u64_le(&mmap, 40)? as usize;

        let _ = mmap_slice::<u8>(&mmap, lanes_off, n_docs)?;
        let mut seg_meta = Vec::with_capacity(n_segments);
        for s in 0..n_segments {
            let base = dir_off + s * 40;
            let lay = SparseSegLayout {
                n_docs: read_u64_le(&mmap, base)? as usize,
                n_postings: read_u64_le(&mmap, base + 8)? as usize,
                offsets_off: read_u64_le(&mmap, base + 16)? as usize,
                doc_ids_off: read_u64_le(&mmap, base + 24)? as usize,
                weights_off: read_u64_le(&mmap, base + 32)? as usize,
            };
            let _ = mmap_slice::<u32>(&mmap, lay.offsets_off, vocab_size + 1)?;
            let _ = mmap_slice::<u16>(&mmap, lay.doc_ids_off, lay.n_postings)?;
            let _ = mmap_slice::<u8>(&mmap, lay.weights_off, lay.n_postings)?;
            seg_meta.push(lay);
        }

        Ok(Self {
            mmap,
            n_docs,
            vocab_size,
            n_segments,
            weight_scale,
            lanes_off,
            seg_meta,
        })
    }

    #[inline]
    pub fn n_docs(&self) -> usize {
        self.n_docs
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn n_segments(&self) -> usize {
        self.n_segments
    }

    /// Exact `abc`-style L2-resident segmented TAAT top-`k` search directly over the mmap.
    pub fn search_taat(
        &self,
        query: &SparseVec,
        k: usize,
        lane_mask: LaneMask,
        scratch: &mut SparseScratch,
    ) -> Vec<ScoredDoc> {
        if self.n_docs == 0 || k == 0 || query.indices.is_empty() {
            return Vec::new();
        }
        let mut q_max = 0.0f32;
        for &w in &query.weights {
            if w > q_max {
                q_max = w;
            }
        }
        if q_max <= 1e-12 {
            return Vec::new();
        }
        let q_scale = q_max / 65535.0;
        let q_inv = 65535.0 / q_max;
        scratch.q_terms.clear();
        for (&tid, &w) in query.indices.iter().zip(query.weights.iter()) {
            if (tid as usize) < self.vocab_size && w > 0.0 {
                let qw = (w * q_inv).round().clamp(1.0, 65535.0) as u16;
                scratch.q_terms.push((tid, qw));
            }
        }
        if scratch.q_terms.is_empty() {
            return Vec::new();
        }

        let total_scale = q_scale * self.weight_scale;
        let all_lanes = match mmap_slice::<u8>(&self.mmap, self.lanes_off, self.n_docs) {
            Ok(s) => s,
            Err(_) => return Vec::new(),
        };
        let filter_lanes = !lane_mask.is_all();

        let mut heap: Vec<ScoredDoc> = Vec::with_capacity(k * 2);
        let mut min_thresh = 0u32;

        for (seg_idx, lay) in self.seg_meta.iter().enumerate() {
            if lay.n_docs == 0 {
                continue;
            }
            if scratch.acc.len() < lay.n_docs {
                scratch.acc.resize(lay.n_docs, 0);
            }
            scratch.touched.clear();

            let Ok(offsets) = mmap_slice::<u32>(&self.mmap, lay.offsets_off, self.vocab_size + 1)
            else {
                continue;
            };
            let Ok(doc_ids) = mmap_slice::<u16>(&self.mmap, lay.doc_ids_off, lay.n_postings) else {
                continue;
            };
            let Ok(weights) = mmap_slice::<u8>(&self.mmap, lay.weights_off, lay.n_postings) else {
                continue;
            };

            let base_doc = seg_idx * SPARSE_SEGMENT_DOCS;
            let seg_lanes = &all_lanes[base_doc..base_doc + lay.n_docs];

            for &(tid, qw) in &scratch.q_terms {
                let t = tid as usize;
                let start = offsets[t] as usize;
                let end = offsets[t + 1] as usize;
                let qw32 = qw as u32;
                for p in start..end {
                    let lid = doc_ids[p];
                    let lu = lid as usize;
                    let slot = &mut scratch.acc[lu];
                    if *slot == 0 {
                        scratch.touched.push(lid);
                    }
                    *slot = slot.saturating_add(qw32 * (weights[p] as u32));
                }
            }

            for &lid in &scratch.touched {
                let lu = lid as usize;
                let raw = scratch.acc[lu];
                scratch.acc[lu] = 0;
                if filter_lanes && !lane_mask.allows_u8(seg_lanes[lu]) {
                    continue;
                }
                if raw > min_thresh || heap.len() < k {
                    heap.push(ScoredDoc {
                        doc_id: (base_doc + lu) as u32,
                        score: (raw as f32) * total_scale,
                    });
                }
            }
            if heap.len() > k * 2 {
                heap.select_nth_unstable_by(k, |a, b| b.score.total_cmp(&a.score));
                heap.truncate(k);
                if let Some(last) = heap.iter().min_by(|a, b| a.score.total_cmp(&b.score)) {
                    min_thresh = (last.score / total_scale) as u32;
                }
            }
        }

        if heap.len() > k {
            heap.select_nth_unstable_by(k, |a, b| b.score.total_cmp(&a.score));
            heap.truncate(k);
        }
        heap.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        heap
    }
}

// ============================================================================
// 2. Dense INT8 Segment (`HSEG_DN1`) — Zero-Copy AVX-512 VNNI Cosine Scan
// ============================================================================

#[derive(Debug, Default)]
pub struct DenseScratch {
    q_u8: Vec<u8>,
    scores: Vec<f32>,
}

#[derive(Debug)]
pub struct DenseSegmentReader {
    mmap: Mmap,
    n_docs: usize,
    dim: usize,
    codes_off: usize,
    scales_off: usize,
    bias_off: usize,
    lanes_off: usize,
}

#[derive(Debug)]
pub struct DenseSegmentWriter;

impl DenseSegmentWriter {
    /// Quantize L2-normalized `rows` (`n_docs * dim` f32) into a 64-byte-aligned `HSEG_DN1` file.
    pub fn write(path: &Path, dim: usize, rows: &[f32], doc_lanes: &[u8]) -> Result<(), HsegError> {
        if dim == 0 || !rows.len().is_multiple_of(dim) {
            return Err(HsegError::InvalidInput("rows length not divisible by dim"));
        }
        let n_docs = rows.len() / dim;
        if n_docs != doc_lanes.len() {
            return Err(HsegError::InvalidInput(
                "rows and doc_lanes length mismatch",
            ));
        }

        let mut codes = vec![0i8; rows.len()];
        let mut scales = vec![0.0f32; n_docs];
        let mut bias = vec![0i32; n_docs];
        for i in 0..n_docs {
            let (s, b) = gesearch_simd::quantize_doc_i8(
                &rows[i * dim..(i + 1) * dim],
                &mut codes[i * dim..(i + 1) * dim],
            );
            scales[i] = s;
            bias[i] = b;
        }

        let codes_off = 64usize;
        let scales_off = align_up(codes_off + codes.len(), ALIGN);
        let bias_off = align_up(scales_off + n_docs * 4, ALIGN);
        let lanes_off = align_up(bias_off + n_docs * 4, ALIGN);

        atomic_write_file(path, |w| {
            let mut pos = 0usize;
            w.write_all(MAGIC_DENSE)?;
            pos += 8;
            write_u64_le(w, n_docs as u64, &mut pos)?;
            write_u32_le(w, dim as u32, &mut pos)?;
            write_u32_le(w, 0, &mut pos)?;
            write_u64_le(w, codes_off as u64, &mut pos)?;
            write_u64_le(w, scales_off as u64, &mut pos)?;
            write_u64_le(w, bias_off as u64, &mut pos)?;
            write_u64_le(w, lanes_off as u64, &mut pos)?;
            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, codes_off);

            // SAFETY: `i8` and `u8` have identical size and alignment 1.
            let codes_u8: &[u8] =
                unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
            w.write_all(codes_u8)?;
            pos += codes_u8.len();

            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, scales_off);
            for &s in &scales {
                w.write_all(&s.to_le_bytes())?;
            }
            pos += scales.len() * 4;

            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, bias_off);
            for &b in &bias {
                w.write_all(&b.to_le_bytes())?;
            }
            pos += bias.len() * 4;

            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, lanes_off);
            w.write_all(doc_lanes)?;
            Ok(())
        })
    }
}

impl DenseSegmentReader {
    pub fn open(path: &Path) -> Result<Self, HsegError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 64 || &mmap[0..8] != MAGIC_DENSE {
            return Err(HsegError::InvalidHeader);
        }
        let n_docs = read_u64_le(&mmap, 8)? as usize;
        let dim = read_u32_le(&mmap, 16)? as usize;
        let codes_off = read_u64_le(&mmap, 24)? as usize;
        let scales_off = read_u64_le(&mmap, 32)? as usize;
        let bias_off = read_u64_le(&mmap, 40)? as usize;
        let lanes_off = read_u64_le(&mmap, 48)? as usize;

        let _ = mmap_slice::<i8>(&mmap, codes_off, n_docs * dim)?;
        let _ = mmap_slice::<f32>(&mmap, scales_off, n_docs)?;
        let _ = mmap_slice::<i32>(&mmap, bias_off, n_docs)?;
        let _ = mmap_slice::<u8>(&mmap, lanes_off, n_docs)?;

        Ok(Self {
            mmap,
            n_docs,
            dim,
            codes_off,
            scales_off,
            bias_off,
            lanes_off,
        })
    }

    #[inline]
    pub fn n_docs(&self) -> usize {
        self.n_docs
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Exact AVX-512 VNNI INT8 dense cosine top-`k` scan directly over the mmap.
    pub fn search_top_k(
        &self,
        query_f32: &[f32],
        k: usize,
        lane_mask: LaneMask,
        scratch: &mut DenseScratch,
    ) -> Vec<ScoredDoc> {
        if self.n_docs == 0 || k == 0 || query_f32.len() != self.dim {
            return Vec::new();
        }
        scratch.q_u8.resize(self.dim, 128);
        scratch.scores.resize(self.n_docs, 0.0);
        let q_scale = gesearch_simd::quantize_query_u8(query_f32, &mut scratch.q_u8);

        let Ok(codes) = mmap_slice::<i8>(&self.mmap, self.codes_off, self.n_docs * self.dim) else {
            return Vec::new();
        };
        let Ok(scales) = mmap_slice::<f32>(&self.mmap, self.scales_off, self.n_docs) else {
            return Vec::new();
        };
        let Ok(bias) = mmap_slice::<i32>(&self.mmap, self.bias_off, self.n_docs) else {
            return Vec::new();
        };
        let Ok(lanes) = mmap_slice::<u8>(&self.mmap, self.lanes_off, self.n_docs) else {
            return Vec::new();
        };

        let mask_opt = if lane_mask.is_all() {
            None
        } else {
            Some(lane_mask.0)
        };
        gesearch_simd::dense_scan_i8(
            &scratch.q_u8,
            q_scale,
            codes,
            scales,
            bias,
            self.dim,
            Some(lanes),
            mask_opt,
            &mut scratch.scores,
        );

        let mut out: Vec<ScoredDoc> = scratch
            .scores
            .iter()
            .enumerate()
            .filter_map(|(i, &sc)| {
                if sc.is_finite() {
                    Some(ScoredDoc {
                        doc_id: i as u32,
                        score: sc,
                    })
                } else {
                    None
                }
            })
            .collect();

        if out.len() > k {
            out.select_nth_unstable_by(k, |a, b| b.score.total_cmp(&a.score));
            out.truncate(k);
        }
        out.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        out
    }
}

// ============================================================================
// 3. Late-Interaction Multi-Vector Segment (`HSEG_LT1`) — 64-d / 128-d MaxSim
// ============================================================================

#[derive(Debug, Default)]
pub struct LateScratch {
    q_u8: Vec<u8>,
    q_scales: Vec<f32>,
}

#[derive(Debug)]
pub struct LateSegmentReader {
    mmap: Mmap,
    n_docs: usize,
    total_tokens: usize,
    dim: usize,
    offsets_off: usize,
    codes_off: usize,
    scales_off: usize,
    bias_off: usize,
}

#[derive(Debug)]
pub struct LateSegmentWriter;

impl LateSegmentWriter {
    /// Quantize multi-vector token matrices (`&[MultiVec]`, `dim = 64` or `128`)
    /// into a 64-byte-aligned `HSEG_LT1` file.
    pub fn write(path: &Path, dim: usize, docs: &[MultiVec]) -> Result<(), HsegError> {
        if dim == 0 {
            return Err(HsegError::InvalidInput("dim must be > 0"));
        }
        let n_docs = docs.len();
        let mut offsets = Vec::with_capacity(n_docs + 1);
        let mut total_tokens = 0usize;
        for d in docs {
            if d.dim != 0 && d.dim != dim {
                return Err(HsegError::InvalidInput("inconsistent MultiVec dim"));
            }
            offsets.push(total_tokens as u64);
            total_tokens += d.n_tokens();
        }
        offsets.push(total_tokens as u64);

        let mut codes = vec![0i8; total_tokens * dim];
        let mut scales = vec![0.0f32; total_tokens];
        let mut bias = vec![0i32; total_tokens];
        let mut tok_idx = 0usize;
        for d in docs {
            let nt = d.n_tokens();
            for t in 0..nt {
                let src = &d.data[t * dim..(t + 1) * dim];
                let dst = &mut codes[tok_idx * dim..(tok_idx + 1) * dim];
                let (s, b) = gesearch_simd::quantize_doc_i8(src, dst);
                scales[tok_idx] = s;
                bias[tok_idx] = b;
                tok_idx += 1;
            }
        }

        let offsets_off = 64usize;
        let codes_off = align_up(offsets_off + (n_docs + 1) * 8, ALIGN);
        let scales_off = align_up(codes_off + codes.len(), ALIGN);
        let bias_off = align_up(scales_off + total_tokens * 4, ALIGN);

        atomic_write_file(path, |w| {
            let mut pos = 0usize;
            w.write_all(MAGIC_LATE)?;
            pos += 8;
            write_u64_le(w, n_docs as u64, &mut pos)?;
            write_u64_le(w, total_tokens as u64, &mut pos)?;
            write_u32_le(w, dim as u32, &mut pos)?;
            write_u32_le(w, 0, &mut pos)?;
            write_u64_le(w, offsets_off as u64, &mut pos)?;
            write_u64_le(w, codes_off as u64, &mut pos)?;
            write_u64_le(w, scales_off as u64, &mut pos)?;
            write_u64_le(w, bias_off as u64, &mut pos)?;
            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, offsets_off);

            for &o in &offsets {
                w.write_all(&o.to_le_bytes())?;
            }
            pos += offsets.len() * 8;

            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, codes_off);
            let codes_u8: &[u8] =
                unsafe { std::slice::from_raw_parts(codes.as_ptr() as *const u8, codes.len()) };
            w.write_all(codes_u8)?;
            pos += codes_u8.len();

            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, scales_off);
            for &s in &scales {
                w.write_all(&s.to_le_bytes())?;
            }
            pos += scales.len() * 4;

            write_padding(w, &mut pos)?;
            debug_assert_eq!(pos, bias_off);
            for &b in &bias {
                w.write_all(&b.to_le_bytes())?;
            }
            Ok(())
        })
    }
}

impl LateSegmentReader {
    pub fn open(path: &Path) -> Result<Self, HsegError> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        if mmap.len() < 64 || &mmap[0..8] != MAGIC_LATE {
            return Err(HsegError::InvalidHeader);
        }
        let n_docs = read_u64_le(&mmap, 8)? as usize;
        let total_tokens = read_u64_le(&mmap, 16)? as usize;
        let dim = read_u32_le(&mmap, 24)? as usize;
        let offsets_off = read_u64_le(&mmap, 32)? as usize;
        let codes_off = read_u64_le(&mmap, 40)? as usize;
        let scales_off = read_u64_le(&mmap, 48)? as usize;
        let bias_off = read_u64_le(&mmap, 56)? as usize;

        let _ = mmap_slice::<u64>(&mmap, offsets_off, n_docs + 1)?;
        let _ = mmap_slice::<i8>(&mmap, codes_off, total_tokens * dim)?;
        let _ = mmap_slice::<f32>(&mmap, scales_off, total_tokens)?;
        let _ = mmap_slice::<i32>(&mmap, bias_off, total_tokens)?;

        Ok(Self {
            mmap,
            n_docs,
            total_tokens,
            dim,
            offsets_off,
            codes_off,
            scales_off,
            bias_off,
        })
    }

    #[inline]
    pub fn n_docs(&self) -> usize {
        self.n_docs
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Rerank `candidates` using AVX-512 VNNI INT8 MaxSim directly over mmap'd token vectors.
    pub fn rerank_maxsim(
        &self,
        query: &MultiVec,
        candidates: &[u32],
        scratch: &mut LateScratch,
    ) -> Vec<ScoredDoc> {
        let q_len = query.n_tokens();
        if q_len == 0 || query.dim != self.dim || candidates.is_empty() {
            return Vec::new();
        }
        scratch.q_u8.resize(q_len * self.dim, 128);
        scratch.q_scales.resize(q_len, 0.0);
        for qi in 0..q_len {
            scratch.q_scales[qi] = gesearch_simd::quantize_query_u8(
                &query.data[qi * self.dim..(qi + 1) * self.dim],
                &mut scratch.q_u8[qi * self.dim..(qi + 1) * self.dim],
            );
        }

        let Ok(offsets) = mmap_slice::<u64>(&self.mmap, self.offsets_off, self.n_docs + 1) else {
            return Vec::new();
        };
        let Ok(codes) = mmap_slice::<i8>(&self.mmap, self.codes_off, self.total_tokens * self.dim)
        else {
            return Vec::new();
        };
        let Ok(scales) = mmap_slice::<f32>(&self.mmap, self.scales_off, self.total_tokens) else {
            return Vec::new();
        };
        let Ok(bias) = mmap_slice::<i32>(&self.mmap, self.bias_off, self.total_tokens) else {
            return Vec::new();
        };

        let mut out = Vec::with_capacity(candidates.len());
        for &doc_id in candidates {
            let d = doc_id as usize;
            if d >= self.n_docs {
                continue;
            }
            let t0 = offsets[d] as usize;
            let t1 = offsets[d + 1] as usize;
            let sc = if t1 > t0 {
                gesearch_simd::maxsim_i8(
                    &scratch.q_u8,
                    &scratch.q_scales,
                    &codes[t0 * self.dim..t1 * self.dim],
                    &scales[t0..t1],
                    &bias[t0..t1],
                    self.dim,
                )
            } else {
                0.0
            };
            out.push(ScoredDoc { doc_id, score: sc });
        }
        out.sort_unstable_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.doc_id.cmp(&b.doc_id))
        });
        out
    }
}
