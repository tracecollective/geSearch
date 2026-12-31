//! High-performance SIMD kernels for gestalt hybrid search:
//! - Symmetric per-vector INT8 quantization (`i8` docs + `u8` shifted queries)
//! - Exact INT8 dense cosine scan (e.g. 256-d Racine-Dense-XS, 768-d, 1024-d)
//! - Exact INT8 multi-vector late-interaction MaxSim (64-d Racine-Late-XS, 128-d Racine-Late)
//! - Exact FP32 MaxSim reference for parity verification
//!
//! Dispatches dynamically at runtime: AVX-512 VNNI -> AVX2 -> NEON (aarch64) -> scalar.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Active SIMD backend detected at runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdBackend {
    Avx512Vnni,
    Avx2,
    Neon,
    Scalar,
}

impl SimdBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Vnni => "avx512-vnni",
            Self::Avx2 => "avx2",
            Self::Neon => "neon",
            Self::Scalar => "scalar",
        }
    }
}

/// Detect the fastest supported SIMD backend on the current CPU.
#[inline]
pub fn active_backend() -> SimdBackend {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            return SimdBackend::Avx512Vnni;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return SimdBackend::Avx2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        SimdBackend::Neon
    }
    #[cfg(not(target_arch = "aarch64"))]
    SimdBackend::Scalar
}

/// Quantize one float32 vector (typically L2-normalized) into symmetric `i8` codes,
/// returning `(scale, bias)` where `bias = 128 * sum(codes)` for zero-overhead
/// unsigned-times-signed VNNI (`vpdpbusd`) dot products.
#[inline]
pub fn quantize_doc_i8(src: &[f32], dst: &mut [i8]) -> (f32, i32) {
    assert_eq!(src.len(), dst.len());
    let mut max_abs = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        dst.fill(0);
        return (0.0, 0);
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    let mut sum_i8 = 0i32;
    for (out, &v) in dst.iter_mut().zip(src.iter()) {
        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
        *out = q;
        sum_i8 += q as i32;
    }
    (scale, sum_i8 * 128)
}

/// Quantize one float32 query vector into shifted `u8` (`round(v / scale) + 128`),
/// returning `q_scale`. Paired with `quantize_doc_i8`'s `bias`, the dot product is:
/// `dot(q, d) ≈ (dot_u8_i8(q_u8, d_i8) - d_bias) * q_scale * d_scale`.
#[inline]
pub fn quantize_query_u8(src: &[f32], dst: &mut [u8]) -> f32 {
    assert_eq!(src.len(), dst.len());
    let mut max_abs = 0.0f32;
    for &v in src {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs < 1e-12 {
        dst.fill(128);
        return 0.0;
    }
    let scale = max_abs / 127.0;
    let inv_scale = 127.0 / max_abs;
    for (out, &v) in dst.iter_mut().zip(src.iter()) {
        let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i32;
        *out = (q + 128) as u8;
    }
    scale
}

/// L2-normalize a slice in place. Returns the original norm.
#[inline]
pub fn l2_normalize_in_place(v: &mut [f32]) -> f32 {
    let mut sq = 0.0f32;
    for &x in v.iter() {
        sq += x * x;
    }
    let norm = sq.sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
    norm
}

/// Exact INT8 dense cosine scan over `n_docs` rows of dimension `dim` (must be multiple of 64
/// for AVX-512 VNNI; arbitrary dim supported via scalar tail).
///
/// If `lane_mask` is `Some(mask)` and `doc_lanes` is `Some(lanes)`, documents whose bit
/// `(1u8 << lanes[i])` is not set in `mask` receive `f32::NEG_INFINITY` without touching
/// their vector bytes.
#[allow(clippy::too_many_arguments)]
pub fn dense_scan_i8(
    q_u8: &[u8],
    q_scale: f32,
    docs_i8: &[i8],
    doc_scales: &[f32],
    doc_bias: &[i32],
    dim: usize,
    doc_lanes: Option<&[u8]>,
    lane_mask: Option<u8>,
    out_scores: &mut [f32],
) {
    let n_docs = doc_scales.len();
    assert_eq!(q_u8.len(), dim);
    assert_eq!(docs_i8.len(), n_docs * dim);
    assert_eq!(doc_bias.len(), n_docs);
    assert_eq!(out_scores.len(), n_docs);
    if let Some(lanes) = doc_lanes {
        assert_eq!(lanes.len(), n_docs);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if dim.is_multiple_of(64)
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            // SAFETY: CPU features verified above; slice bounds checked above.
            unsafe {
                dense_scan_i8_avx512_vnni(
                    q_u8, q_scale, docs_i8, doc_scales, doc_bias, dim, doc_lanes, lane_mask,
                    out_scores,
                );
            }
            return;
        }
        if dim.is_multiple_of(32) && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature verified above; slice bounds checked above.
            unsafe {
                dense_scan_i8_avx2(
                    q_u8, q_scale, docs_i8, doc_scales, doc_bias, dim, doc_lanes, lane_mask,
                    out_scores,
                );
            }
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if dim.is_multiple_of(16) {
            // SAFETY: NEON is baseline on all aarch64 targets; slice bounds checked above.
            unsafe {
                dense_scan_i8_neon(
                    q_u8, q_scale, docs_i8, doc_scales, doc_bias, dim, doc_lanes, lane_mask,
                    out_scores,
                );
            }
            return;
        }
    }

    dense_scan_i8_scalar(
        q_u8, q_scale, docs_i8, doc_scales, doc_bias, dim, doc_lanes, lane_mask, out_scores,
    );
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_u8_i8_neon(q_ptr: *const u8, d_ptr: *const i8, chunks16: usize) -> i32 {
    unsafe {
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        for c in 0..chunks16 {
            let qv = vld1q_u8(q_ptr.add(c * 16));
            let dv = vld1q_s8(d_ptr.add(c * 16));
            let q_lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(qv)));
            let q_hi = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(qv)));
            let d_lo = vmovl_s8(vget_low_s8(dv));
            let d_hi = vmovl_s8(vget_high_s8(dv));
            acc0 = vmlal_s16(acc0, vget_low_s16(q_lo), vget_low_s16(d_lo));
            acc1 = vmlal_s16(acc1, vget_high_s16(q_lo), vget_high_s16(d_lo));
            acc2 = vmlal_s16(acc2, vget_low_s16(q_hi), vget_low_s16(d_hi));
            acc3 = vmlal_s16(acc3, vget_high_s16(q_hi), vget_high_s16(d_hi));
        }
        vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)))
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_scan_i8_neon(
    q_u8: &[u8],
    q_scale: f32,
    docs_i8: &[i8],
    doc_scales: &[f32],
    doc_bias: &[i32],
    dim: usize,
    doc_lanes: Option<&[u8]>,
    lane_mask: Option<u8>,
    out_scores: &mut [f32],
) {
    let chunks16 = dim / 16;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = docs_i8.as_ptr();
    let n_docs = doc_scales.len();
    for i in 0..n_docs {
        if let (Some(lanes), Some(mask)) = (doc_lanes, lane_mask)
            && (mask & (1u8 << unsafe { *lanes.get_unchecked(i) })) == 0
        {
            // SAFETY: `out_scores.len() == n_docs`.
            unsafe { *out_scores.get_unchecked_mut(i) = f32::NEG_INFINITY };
            continue;
        }
        unsafe {
            let dp = d_ptr.add(i * dim);
            let sum = dot_u8_i8_neon(q_ptr, dp, chunks16);
            let dot = (sum - *doc_bias.get_unchecked(i)) as f32;
            *out_scores.get_unchecked_mut(i) = dot * q_scale * *doc_scales.get_unchecked(i);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn dense_scan_i8_scalar(
    q_u8: &[u8],
    q_scale: f32,
    docs_i8: &[i8],
    doc_scales: &[f32],
    doc_bias: &[i32],
    dim: usize,
    doc_lanes: Option<&[u8]>,
    lane_mask: Option<u8>,
    out_scores: &mut [f32],
) {
    for i in 0..doc_scales.len() {
        if let (Some(lanes), Some(mask)) = (doc_lanes, lane_mask)
            && (mask & (1u8 << lanes[i])) == 0
        {
            out_scores[i] = f32::NEG_INFINITY;
            continue;
        }
        let row = &docs_i8[i * dim..(i + 1) * dim];
        let mut dot = 0i32;
        for k in 0..dim {
            dot += (q_u8[k] as i32) * (row[k] as i32);
        }
        out_scores[i] = ((dot - doc_bias[i]) as f32) * q_scale * doc_scales[i];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_scan_i8_avx512_vnni(
    q_u8: &[u8],
    q_scale: f32,
    docs_i8: &[i8],
    doc_scales: &[f32],
    doc_bias: &[i32],
    dim: usize,
    doc_lanes: Option<&[u8]>,
    lane_mask: Option<u8>,
    out_scores: &mut [f32],
) {
    let chunks = dim / 64;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = docs_i8.as_ptr();
    let n_docs = doc_scales.len();
    for i in 0..n_docs {
        if let (Some(lanes), Some(mask)) = (doc_lanes, lane_mask)
            && (mask & (1u8 << unsafe { *lanes.get_unchecked(i) })) == 0
        {
            // SAFETY: `out_scores.len() == n_docs`.
            unsafe { *out_scores.get_unchecked_mut(i) = f32::NEG_INFINITY };
            continue;
        }
        let mut acc = _mm512_setzero_si512();
        // SAFETY: `i * dim + c * 64 + 64 <= n_docs * dim`.
        let dp = unsafe { d_ptr.add(i * dim) };
        for c in 0..chunks {
            unsafe {
                let qv = _mm512_loadu_si512(q_ptr.add(c * 64) as *const __m512i);
                let dv = _mm512_loadu_si512(dp.add(c * 64) as *const __m512i);
                acc = _mm512_dpbusd_epi32(acc, qv, dv);
            }
        }
        unsafe {
            let dot = (_mm512_reduce_add_epi32(acc) - *doc_bias.get_unchecked(i)) as f32;
            *out_scores.get_unchecked_mut(i) = dot * q_scale * *doc_scales.get_unchecked(i);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn dense_scan_i8_avx2(
    q_u8: &[u8],
    q_scale: f32,
    docs_i8: &[i8],
    doc_scales: &[f32],
    doc_bias: &[i32],
    dim: usize,
    doc_lanes: Option<&[u8]>,
    lane_mask: Option<u8>,
    out_scores: &mut [f32],
) {
    let chunks = dim / 32;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = docs_i8.as_ptr();
    let n_docs = doc_scales.len();
    for i in 0..n_docs {
        if let (Some(lanes), Some(mask)) = (doc_lanes, lane_mask)
            && (mask & (1u8 << unsafe { *lanes.get_unchecked(i) })) == 0
        {
            unsafe { *out_scores.get_unchecked_mut(i) = f32::NEG_INFINITY };
            continue;
        }
        let mut acc = _mm256_setzero_si256();
        let dp = unsafe { d_ptr.add(i * dim) };
        for c in 0..chunks {
            unsafe {
                // Widen u8 -> i16 and i8 -> i16 before _mm256_madd_epi16 so
                // pairwise products accumulate directly in exact i32 without
                // _mm256_maddubs_epi16's signed i16 saturation at ±32767.
                let q_lo =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(q_ptr.add(c * 32) as *const __m128i));
                let d_lo = _mm256_cvtepi8_epi16(_mm_loadu_si128(dp.add(c * 32) as *const __m128i));
                let q_hi =
                    _mm256_cvtepu8_epi16(_mm_loadu_si128(q_ptr.add(c * 32 + 16) as *const __m128i));
                let d_hi =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(dp.add(c * 32 + 16) as *const __m128i));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q_lo, d_lo));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q_hi, d_hi));
            }
        }
        let sum = unsafe { hsum256_epi32(acc) };
        unsafe {
            let dot = (sum - *doc_bias.get_unchecked(i)) as f32;
            *out_scores.get_unchecked_mut(i) = dot * q_scale * *doc_scales.get_unchecked(i);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_epi32(v: __m256i) -> i32 {
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let hi64 = _mm_unpackhi_epi64(sum128, sum128);
    let sum64 = _mm_add_epi32(sum128, hi64);
    let hi32 = _mm_shuffle_epi32(sum64, 0x01);
    let sum32 = _mm_add_epi32(sum64, hi32);
    _mm_cvtsi128_si32(sum32)
}

/// Multi-vector late-interaction MaxSim between a quantized query (`q_len x dim`)
/// and a quantized document (`d_len x dim`).
///
/// Specialized fast paths for `dim == 64` (Racine-Late-XS) and `dim == 128`
/// (Racine-Late and other 128-d multi-vector encoders), plus general `dim % 64 == 0`
/// and scalar fallback.
#[allow(clippy::too_many_arguments)]
pub fn maxsim_i8(
    q_u8: &[u8],
    q_scales: &[f32],
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    dim: usize,
) -> f32 {
    let q_len = q_scales.len();
    let d_len = d_scales.len();
    if q_len == 0 || d_len == 0 {
        return 0.0;
    }
    assert_eq!(q_u8.len(), q_len * dim);
    assert_eq!(d_i8.len(), d_len * dim);
    assert_eq!(d_bias.len(), d_len);

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
        {
            if dim == 64 {
                // SAFETY: CPU features and slice lengths verified above.
                return unsafe {
                    maxsim_i8_avx512_vnni_64d(q_u8, q_scales, q_len, d_i8, d_scales, d_bias, d_len)
                };
            }
            if dim == 128 {
                // SAFETY: CPU features and slice lengths verified above.
                return unsafe {
                    maxsim_i8_avx512_vnni_128d(q_u8, q_scales, q_len, d_i8, d_scales, d_bias, d_len)
                };
            }
            if dim.is_multiple_of(64) {
                return unsafe {
                    maxsim_i8_avx512_vnni_generic(
                        q_u8, q_scales, q_len, d_i8, d_scales, d_bias, d_len, dim,
                    )
                };
            }
        }
        if dim.is_multiple_of(32) && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe {
                maxsim_i8_avx2(q_u8, q_scales, q_len, d_i8, d_scales, d_bias, d_len, dim)
            };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if dim.is_multiple_of(16) {
            // SAFETY: NEON is baseline on all aarch64 targets; slice bounds checked above.
            return unsafe {
                maxsim_i8_neon(q_u8, q_scales, q_len, d_i8, d_scales, d_bias, d_len, dim)
            };
        }
    }

    maxsim_i8_scalar(q_u8, q_scales, q_len, d_i8, d_scales, d_bias, d_len, dim)
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn maxsim_i8_neon(
    q_u8: &[u8],
    q_scales: &[f32],
    q_len: usize,
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    d_len: usize,
    dim: usize,
) -> f32 {
    let chunks16 = dim / 16;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = d_i8.as_ptr();
    let mut total = 0.0f32;
    for qi in 0..q_len {
        let qp = unsafe { q_ptr.add(qi * dim) };
        let q_scale = unsafe { *q_scales.get_unchecked(qi) };
        let mut best = f32::NEG_INFINITY;
        for di in 0..d_len {
            unsafe {
                let dp = d_ptr.add(di * dim);
                let dot = dot_u8_i8_neon(qp, dp, chunks16);
                let s = ((dot - *d_bias.get_unchecked(di)) as f32) * *d_scales.get_unchecked(di);
                if s > best {
                    best = s;
                }
            }
        }
        total += best * q_scale;
    }
    total
}

#[allow(clippy::too_many_arguments)]
fn maxsim_i8_scalar(
    q_u8: &[u8],
    q_scales: &[f32],
    q_len: usize,
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    d_len: usize,
    dim: usize,
) -> f32 {
    let mut total = 0.0f32;
    for qi in 0..q_len {
        let qv = &q_u8[qi * dim..(qi + 1) * dim];
        let mut best = f32::NEG_INFINITY;
        for di in 0..d_len {
            let dv = &d_i8[di * dim..(di + 1) * dim];
            let mut dot = 0i32;
            for k in 0..dim {
                dot += (qv[k] as i32) * (dv[k] as i32);
            }
            let s = ((dot - d_bias[di]) as f32) * d_scales[di];
            if s > best {
                best = s;
            }
        }
        total += best * q_scales[qi];
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn maxsim_i8_avx512_vnni_64d(
    q_u8: &[u8],
    q_scales: &[f32],
    q_len: usize,
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    d_len: usize,
) -> f32 {
    let mut total = 0.0f32;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = d_i8.as_ptr();
    let zero = _mm512_setzero_si512();
    for qi in 0..q_len {
        let qv = unsafe { _mm512_loadu_si512(q_ptr.add(qi * 64) as *const __m512i) };
        let q_scale = unsafe { *q_scales.get_unchecked(qi) };
        let mut best = f32::NEG_INFINITY;
        let mut di = 0usize;
        while di + 4 <= d_len {
            unsafe {
                let d0 = _mm512_loadu_si512(d_ptr.add(di * 64) as *const __m512i);
                let d1 = _mm512_loadu_si512(d_ptr.add((di + 1) * 64) as *const __m512i);
                let d2 = _mm512_loadu_si512(d_ptr.add((di + 2) * 64) as *const __m512i);
                let d3 = _mm512_loadu_si512(d_ptr.add((di + 3) * 64) as *const __m512i);

                let p0 = _mm512_dpbusd_epi32(zero, qv, d0);
                let p1 = _mm512_dpbusd_epi32(zero, qv, d1);
                let p2 = _mm512_dpbusd_epi32(zero, qv, d2);
                let p3 = _mm512_dpbusd_epi32(zero, qv, d3);

                let s0 = (_mm512_reduce_add_epi32(p0) - *d_bias.get_unchecked(di)) as f32
                    * *d_scales.get_unchecked(di);
                let s1 = (_mm512_reduce_add_epi32(p1) - *d_bias.get_unchecked(di + 1)) as f32
                    * *d_scales.get_unchecked(di + 1);
                let s2 = (_mm512_reduce_add_epi32(p2) - *d_bias.get_unchecked(di + 2)) as f32
                    * *d_scales.get_unchecked(di + 2);
                let s3 = (_mm512_reduce_add_epi32(p3) - *d_bias.get_unchecked(di + 3)) as f32
                    * *d_scales.get_unchecked(di + 3);

                let m = s0.max(s1).max(s2.max(s3));
                if m > best {
                    best = m;
                }
            }
            di += 4;
        }
        while di < d_len {
            unsafe {
                let d0 = _mm512_loadu_si512(d_ptr.add(di * 64) as *const __m512i);
                let p0 = _mm512_dpbusd_epi32(zero, qv, d0);
                let s0 = (_mm512_reduce_add_epi32(p0) - *d_bias.get_unchecked(di)) as f32
                    * *d_scales.get_unchecked(di);
                if s0 > best {
                    best = s0;
                }
            }
            di += 1;
        }
        total += best * q_scale;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn maxsim_i8_avx512_vnni_128d(
    q_u8: &[u8],
    q_scales: &[f32],
    q_len: usize,
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    d_len: usize,
) -> f32 {
    let mut total = 0.0f32;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = d_i8.as_ptr();
    let zero = _mm512_setzero_si512();
    for qi in 0..q_len {
        let (qv0, qv1) = unsafe {
            (
                _mm512_loadu_si512(q_ptr.add(qi * 128) as *const __m512i),
                _mm512_loadu_si512(q_ptr.add(qi * 128 + 64) as *const __m512i),
            )
        };
        let q_scale = unsafe { *q_scales.get_unchecked(qi) };
        let mut best = f32::NEG_INFINITY;
        let mut di = 0usize;
        while di + 2 <= d_len {
            unsafe {
                let d0a = _mm512_loadu_si512(d_ptr.add(di * 128) as *const __m512i);
                let d0b = _mm512_loadu_si512(d_ptr.add(di * 128 + 64) as *const __m512i);
                let d1a = _mm512_loadu_si512(d_ptr.add((di + 1) * 128) as *const __m512i);
                let d1b = _mm512_loadu_si512(d_ptr.add((di + 1) * 128 + 64) as *const __m512i);

                let p0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, qv0, d0a), qv1, d0b);
                let p1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, qv0, d1a), qv1, d1b);

                let s0 = (_mm512_reduce_add_epi32(p0) - *d_bias.get_unchecked(di)) as f32
                    * *d_scales.get_unchecked(di);
                let s1 = (_mm512_reduce_add_epi32(p1) - *d_bias.get_unchecked(di + 1)) as f32
                    * *d_scales.get_unchecked(di + 1);
                let m = s0.max(s1);
                if m > best {
                    best = m;
                }
            }
            di += 2;
        }
        while di < d_len {
            unsafe {
                let d0a = _mm512_loadu_si512(d_ptr.add(di * 128) as *const __m512i);
                let d0b = _mm512_loadu_si512(d_ptr.add(di * 128 + 64) as *const __m512i);
                let p0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, qv0, d0a), qv1, d0b);
                let s0 = (_mm512_reduce_add_epi32(p0) - *d_bias.get_unchecked(di)) as f32
                    * *d_scales.get_unchecked(di);
                if s0 > best {
                    best = s0;
                }
            }
            di += 1;
        }
        total += best * q_scale;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
#[allow(clippy::too_many_arguments)]
unsafe fn maxsim_i8_avx512_vnni_generic(
    q_u8: &[u8],
    q_scales: &[f32],
    q_len: usize,
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    d_len: usize,
    dim: usize,
) -> f32 {
    let chunks = dim / 64;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = d_i8.as_ptr();
    let mut total = 0.0f32;
    for qi in 0..q_len {
        let qp = unsafe { q_ptr.add(qi * dim) };
        let q_scale = unsafe { *q_scales.get_unchecked(qi) };
        let mut best = f32::NEG_INFINITY;
        for di in 0..d_len {
            let dp = unsafe { d_ptr.add(di * dim) };
            let mut acc = _mm512_setzero_si512();
            for c in 0..chunks {
                unsafe {
                    let qv = _mm512_loadu_si512(qp.add(c * 64) as *const __m512i);
                    let dv = _mm512_loadu_si512(dp.add(c * 64) as *const __m512i);
                    acc = _mm512_dpbusd_epi32(acc, qv, dv);
                }
            }
            let s = unsafe {
                (_mm512_reduce_add_epi32(acc) - *d_bias.get_unchecked(di)) as f32
                    * *d_scales.get_unchecked(di)
            };
            if s > best {
                best = s;
            }
        }
        total += best * q_scale;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn maxsim_i8_avx2(
    q_u8: &[u8],
    q_scales: &[f32],
    q_len: usize,
    d_i8: &[i8],
    d_scales: &[f32],
    d_bias: &[i32],
    d_len: usize,
    dim: usize,
) -> f32 {
    let chunks = dim / 32;
    let q_ptr = q_u8.as_ptr();
    let d_ptr = d_i8.as_ptr();
    let mut total = 0.0f32;
    for qi in 0..q_len {
        let qp = unsafe { q_ptr.add(qi * dim) };
        let q_scale = unsafe { *q_scales.get_unchecked(qi) };
        let mut best = f32::NEG_INFINITY;
        for di in 0..d_len {
            let dp = unsafe { d_ptr.add(di * dim) };
            let mut acc = _mm256_setzero_si256();
            for c in 0..chunks {
                unsafe {
                    let q_lo =
                        _mm256_cvtepu8_epi16(_mm_loadu_si128(qp.add(c * 32) as *const __m128i));
                    let d_lo =
                        _mm256_cvtepi8_epi16(_mm_loadu_si128(dp.add(c * 32) as *const __m128i));
                    let q_hi = _mm256_cvtepu8_epi16(_mm_loadu_si128(
                        qp.add(c * 32 + 16) as *const __m128i
                    ));
                    let d_hi = _mm256_cvtepi8_epi16(_mm_loadu_si128(
                        dp.add(c * 32 + 16) as *const __m128i
                    ));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q_lo, d_lo));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(q_hi, d_hi));
                }
            }
            let sum = unsafe { hsum256_epi32(acc) };
            let s =
                unsafe { ((sum - *d_bias.get_unchecked(di)) as f32) * *d_scales.get_unchecked(di) };
            if s > best {
                best = s;
            }
        }
        total += best * q_scale;
    }
    total
}

/// Exact FP32 MaxSim reference (for parity tests and optional unquantized scoring).
pub fn maxsim_f32(q: &[f32], q_len: usize, d: &[f32], d_len: usize, dim: usize) -> f32 {
    if q_len == 0 || d_len == 0 {
        return 0.0;
    }
    assert_eq!(q.len(), q_len * dim);
    assert_eq!(d.len(), d_len * dim);
    let mut total = 0.0f32;
    for qi in 0..q_len {
        let qv = &q[qi * dim..(qi + 1) * dim];
        let mut best = f32::NEG_INFINITY;
        for di in 0..d_len {
            let dv = &d[di * dim..(di + 1) * dim];
            let mut dot = 0.0f32;
            for k in 0..dim {
                dot += qv[k] * dv[k];
            }
            if dot > best {
                best = dot;
            }
        }
        total += best;
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_f32(&mut self) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            ((x >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0
        }
    }

    #[test]
    fn maxsim_parity_64d_and_128d() {
        for dim in [64usize, 128usize, 192usize] {
            let q_len = 16;
            let d_len = 48;
            let mut rng = Rng(0x1234_5678 + dim as u64);
            let mut q_f32 = vec![0.0f32; q_len * dim];
            let mut q_u8 = vec![0u8; q_len * dim];
            let mut q_scales = vec![0.0f32; q_len];
            for i in 0..q_len {
                let sl = &mut q_f32[i * dim..(i + 1) * dim];
                for v in sl.iter_mut() {
                    *v = rng.next_f32();
                }
                l2_normalize_in_place(sl);
                q_scales[i] = quantize_query_u8(sl, &mut q_u8[i * dim..(i + 1) * dim]);
            }

            let mut d_f32 = vec![0.0f32; d_len * dim];
            let mut d_i8 = vec![0i8; d_len * dim];
            let mut d_scales = vec![0.0f32; d_len];
            let mut d_bias = vec![0i32; d_len];
            for i in 0..d_len {
                let sl = &mut d_f32[i * dim..(i + 1) * dim];
                for v in sl.iter_mut() {
                    *v = rng.next_f32();
                }
                l2_normalize_in_place(sl);
                let (s, b) = quantize_doc_i8(sl, &mut d_i8[i * dim..(i + 1) * dim]);
                d_scales[i] = s;
                d_bias[i] = b;
            }

            let ref_f32 = maxsim_f32(&q_f32, q_len, &d_f32, d_len, dim);
            let ref_scalar = maxsim_i8_scalar(
                &q_u8, &q_scales, q_len, &d_i8, &d_scales, &d_bias, d_len, dim,
            );
            let simd = maxsim_i8(&q_u8, &q_scales, &d_i8, &d_scales, &d_bias, dim);
            assert!(
                (simd - ref_scalar).abs() < 1e-4,
                "dim={dim}: simd={simd} != scalar={ref_scalar}"
            );
            assert!(
                (simd - ref_f32).abs() < 0.05,
                "dim={dim}: simd={simd} drifted from f32={ref_f32}"
            );
            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") {
                let avx2 = unsafe {
                    maxsim_i8_avx2(
                        &q_u8, &q_scales, q_len, &d_i8, &d_scales, &d_bias, d_len, dim,
                    )
                };
                assert!(
                    (avx2 - ref_scalar).abs() < 1e-4,
                    "dim={dim}: avx2={avx2} != scalar={ref_scalar}"
                );
            }
        }
    }

    #[test]
    fn dense_scan_parity_and_lane_filter() {
        let dim = 256;
        let n_docs = 128;
        let mut rng = Rng(0xABCD_EF01);
        let mut q_f32 = vec![0.0f32; dim];
        for v in q_f32.iter_mut() {
            *v = rng.next_f32();
        }
        l2_normalize_in_place(&mut q_f32);
        let mut q_u8 = vec![0u8; dim];
        let q_scale = quantize_query_u8(&q_f32, &mut q_u8);

        let mut docs_i8 = vec![0i8; n_docs * dim];
        let mut scales = vec![0.0f32; n_docs];
        let mut bias = vec![0i32; n_docs];
        let mut lanes = vec![0u8; n_docs];
        for i in 0..n_docs {
            let mut row = vec![0.0f32; dim];
            for v in row.iter_mut() {
                *v = rng.next_f32();
            }
            l2_normalize_in_place(&mut row);
            let (s, b) = quantize_doc_i8(&row, &mut docs_i8[i * dim..(i + 1) * dim]);
            scales[i] = s;
            bias[i] = b;
            lanes[i] = (i % 4) as u8;
        }

        let mask = Some((1u8 << 0) | (1u8 << 2));
        let mut out_simd = vec![0.0f32; n_docs];
        let mut out_scalar = vec![0.0f32; n_docs];
        dense_scan_i8(
            &q_u8,
            q_scale,
            &docs_i8,
            &scales,
            &bias,
            dim,
            Some(&lanes),
            mask,
            &mut out_simd,
        );
        dense_scan_i8_scalar(
            &q_u8,
            q_scale,
            &docs_i8,
            &scales,
            &bias,
            dim,
            Some(&lanes),
            mask,
            &mut out_scalar,
        );
        for i in 0..n_docs {
            if lanes[i] == 1 || lanes[i] == 3 {
                assert!(out_simd[i].is_infinite() && out_simd[i].is_sign_negative());
            } else {
                assert!((out_simd[i] - out_scalar[i]).abs() < 1e-5);
            }
        }

        // Explicitly verify AVX2 parity (including identical max-magnitude self-dot
        // that previously triggered _mm256_maddubs_epi16 i16 saturation).
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            let mut out_avx2 = vec![0.0f32; n_docs];
            unsafe {
                dense_scan_i8_avx2(
                    &q_u8,
                    q_scale,
                    &docs_i8,
                    &scales,
                    &bias,
                    dim,
                    Some(&lanes),
                    mask,
                    &mut out_avx2,
                );
            }
            for i in 0..n_docs {
                if lanes[i] == 1 || lanes[i] == 3 {
                    assert!(out_avx2[i].is_infinite() && out_avx2[i].is_sign_negative());
                } else {
                    assert!((out_avx2[i] - out_scalar[i]).abs() < 1e-5);
                }
            }

            let mut self_i8 = vec![0i8; dim];
            let (self_s, self_b) = quantize_doc_i8(&q_f32, &mut self_i8);
            let mut self_avx2 = [0.0f32; 1];
            let mut self_scalar = [0.0f32; 1];
            unsafe {
                dense_scan_i8_avx2(
                    &q_u8,
                    q_scale,
                    &self_i8,
                    &[self_s],
                    &[self_b],
                    dim,
                    None,
                    None,
                    &mut self_avx2,
                );
            }
            dense_scan_i8_scalar(
                &q_u8,
                q_scale,
                &self_i8,
                &[self_s],
                &[self_b],
                dim,
                None,
                None,
                &mut self_scalar,
            );
            assert!((self_avx2[0] - self_scalar[0]).abs() < 1e-5);
            assert!((self_avx2[0] - 1.0).abs() < 0.02);
        }
    }
}
