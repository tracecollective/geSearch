//! INT8-G64 AVX-512 VNNI / AVX2 / Scalar GEMM kernels and the fused tiled
//! MLM-head + streaming top-k + amax kernel for Racine-Sparse-XS.
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop)]

use crate::format::{bf16_to_f32, f32_to_bf16};
use rayon::prelude::*;
use std::sync::OnceLock;

pub const G64: usize = 64;
const G64_K4: usize = G64 / 4;
#[cfg(target_arch = "x86_64")]
const MAX_PANEL: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightMode {
    Int8G64,
    F32,
}

pub fn default_weight_mode() -> WeightMode {
    static MODE: OnceLock<WeightMode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("RACINE_WEIGHTS").as_deref() {
        Ok("f32") | Ok("fp32") => WeightMode::F32,
        _ => WeightMode::Int8G64,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Int8Backend {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512Vnni,
}

pub fn int8_backend() -> Int8Backend {
    static BACKEND: OnceLock<Int8Backend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("avx512bw")
                && is_x86_feature_detected!("avx512vnni")
            {
                return Int8Backend::Avx512Vnni;
            }
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return Int8Backend::Avx2;
            }
        }
        Int8Backend::Scalar
    })
}

impl Int8Backend {
    #[inline(always)]
    pub const fn nrw(self) -> usize {
        match self {
            Int8Backend::Scalar => 4,
            #[cfg(target_arch = "x86_64")]
            Int8Backend::Avx2 => 16,
            #[cfg(target_arch = "x86_64")]
            Int8Backend::Avx512Vnni => 32,
        }
    }

    #[inline(always)]
    pub const fn needs_u8_shift(self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            matches!(self, Int8Backend::Avx512Vnni)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }
}

/// Group-64 symmetric INT8 packed matrix `[N, K]`.
/// Panel layout: `[panel][group (0..ng)][q (0..16)][col (0..nrw)][4]`.
pub struct Int8G64Packed {
    pub n: usize,
    pub k: usize,
    pub ng: usize,
    pub nrw: usize,
    pub panels: usize,
    pub backend: Int8Backend,
    pub data: Vec<i8>,
    pub scales_bf16: Vec<u16>,
    pub sums: Vec<i16>,
}

impl Int8G64Packed {
    pub fn pack(n: usize, k: usize, at: impl Fn(usize, usize) -> f32 + Sync) -> Self {
        let backend = int8_backend();
        let nrw = backend.nrw();
        let panels = n.div_ceil(nrw);
        let ng = k.div_ceil(G64);
        let plen = ng * G64 * nrw;
        let splen = ng * nrw;
        let mut data = vec![0i8; panels * plen];
        let mut scales_bf16 = vec![0u16; panels * splen];
        let mut sums = vec![0i16; panels * splen];

        data.par_chunks_mut(plen)
            .zip(scales_bf16.par_chunks_mut(splen))
            .zip(sums.par_chunks_mut(splen))
            .enumerate()
            .for_each(|(p, ((dst, sc_out), sum_out))| {
                let cols = nrw.min(n - p * nrw);
                for g in 0..ng {
                    let k0 = g * G64;
                    let k1 = (k0 + G64).min(k);
                    let g_dst = &mut dst[g * G64 * nrw..(g + 1) * G64 * nrw];
                    let g_sc = &mut sc_out[g * nrw..(g + 1) * nrw];
                    let g_sum = &mut sum_out[g * nrw..(g + 1) * nrw];
                    for col in 0..cols {
                        let c = p * nrw + col;
                        let mut amax = 0.0f32;
                        for kk in k0..k1 {
                            let v = at(c, kk).abs();
                            if v > amax {
                                amax = v;
                            }
                        }
                        let (scale, inv) = if amax > 0.0 {
                            (amax / 127.0, 127.0 / amax)
                        } else {
                            (1.0, 0.0)
                        };
                        g_sc[col] = f32_to_bf16(scale);
                        let mut sum: i16 = 0;
                        for kk in k0..k1 {
                            let q = (at(c, kk) * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
                            sum += q as i16;
                            let off = kk - k0;
                            g_dst[(off / 4) * nrw * 4 + col * 4 + (off % 4)] = q;
                        }
                        g_sum[col] = sum;
                    }
                }
            });

        Self {
            n,
            k,
            ng,
            nrw,
            panels,
            backend,
            data,
            scales_bf16,
            sums,
        }
    }

    pub fn from_raw(raw: &[u8], dtype: &str, n: usize, k: usize) -> Self {
        match dtype {
            "bf16" => {
                assert_eq!(raw.len(), 2 * n * k);
                Self::pack(n, k, |c, kk| {
                    let idx = (c * k + kk) * 2;
                    bf16_to_f32(u16::from_le_bytes([raw[idx], raw[idx + 1]]))
                })
            }
            "f32" => {
                assert_eq!(raw.len(), 4 * n * k);
                Self::pack(n, k, |c, kk| {
                    let idx = (c * k + kk) * 4;
                    f32::from_le_bytes([raw[idx], raw[idx + 1], raw[idx + 2], raw[idx + 3]])
                })
            }
            other => panic!("unsupported weight dtype {other}"),
        }
    }
}

pub enum LinearWeight {
    Int8G64(Int8G64Packed),
    F32 { n: usize, k: usize, data: Vec<f32> },
}

impl LinearWeight {
    pub fn from_raw(raw: &[u8], dtype: &str, n: usize, k: usize, mode: WeightMode) -> Self {
        match mode {
            WeightMode::Int8G64 => Self::Int8G64(Int8G64Packed::from_raw(raw, dtype, n, k)),
            WeightMode::F32 => {
                let mut data = vec![0.0f32; n * k];
                match dtype {
                    "bf16" => {
                        for i in 0..n * k {
                            data[i] = bf16_to_f32(u16::from_le_bytes([raw[i * 2], raw[i * 2 + 1]]));
                        }
                    }
                    "f32" => {
                        for i in 0..n * k {
                            data[i] = f32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
                        }
                    }
                    other => panic!("unsupported dtype {other}"),
                }
                Self::F32 { n, k, data }
            }
        }
    }

    #[inline(always)]
    pub fn n(&self) -> usize {
        match self {
            Self::Int8G64(w) => w.n,
            Self::F32 { n, .. } => *n,
        }
    }

    #[inline(always)]
    pub fn k(&self) -> usize {
        match self {
            Self::Int8G64(w) => w.k,
            Self::F32 { k, .. } => *k,
        }
    }
}

/// Reusable activation quantization scratch buffer (lives inside each worker Workspace).
#[derive(Default)]
pub struct QuantScratch {
    pub aq: Vec<u8>,
    pub a_scales: Vec<f32>,
}

impl QuantScratch {
    pub fn quantize_g64(&mut self, m: usize, k: usize, a: &[f32], lda: usize, shift_u8: bool) {
        let ng = k.div_ceil(G64);
        let kp = ng * G64;
        self.aq.resize(m * kp, 0);
        self.a_scales.resize(m * ng, 0.0);

        #[cfg(target_arch = "x86_64")]
        if shift_u8 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
            unsafe {
                quantize_rows_g64_avx512_u8(
                    m,
                    k,
                    ng,
                    a.as_ptr(),
                    lda,
                    self.aq.as_mut_ptr(),
                    self.a_scales.as_mut_ptr(),
                );
            }
            return;
        }
        quantize_rows_g64_scalar(m, k, ng, a, lda, &mut self.aq, &mut self.a_scales, shift_u8);
    }
}

#[allow(clippy::too_many_arguments)]
fn quantize_rows_g64_scalar(
    m: usize,
    k: usize,
    ng: usize,
    a: &[f32],
    lda: usize,
    dst: &mut [u8],
    scales: &mut [f32],
    shift_u8: bool,
) {
    let kp = ng * G64;
    let pad_val = if shift_u8 { 128u8 } else { 0u8 };
    for r in 0..m {
        let src = &a[r * lda..r * lda + k];
        let out = &mut dst[r * kp..(r + 1) * kp];
        let sc = &mut scales[r * ng..(r + 1) * ng];
        for g in 0..ng {
            let k0 = g * G64;
            let k1 = (k0 + G64).min(k);
            let mut amax = 0.0f32;
            for kk in k0..k1 {
                let av = src[kk].abs();
                if av > amax {
                    amax = av;
                }
            }
            let (scale, inv) = if amax > 0.0 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            sc[g] = scale;
            if shift_u8 {
                for kk in k0..k1 {
                    out[kk] =
                        ((src[kk] * inv).round_ties_even().clamp(-127.0, 127.0) as i32 + 128) as u8;
                }
            } else {
                for kk in k0..k1 {
                    out[kk] = ((src[kk] * inv).round_ties_even().clamp(-127.0, 127.0) as i8) as u8;
                }
            }
            for kk in k1..k0 + G64 {
                out[kk] = pad_val;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn quantize_rows_g64_avx512_u8(
    m: usize,
    k: usize,
    ng: usize,
    a: *const f32,
    lda: usize,
    dst: *mut u8,
    scales: *mut f32,
) {
    use std::arch::x86_64::*;
    let kp = ng * G64;
    let sign_mask = _mm512_set1_epi32(0x7fff_ffff);
    let vmin = _mm512_set1_ps(-127.0);
    let vmax = _mm512_set1_ps(127.0);
    let v128 = _mm512_set1_epi32(128);
    let full_g = k / G64;

    for r in 0..m {
        let src = a.add(r * lda);
        let out = dst.add(r * kp);
        let sc = scales.add(r * ng);
        for g in 0..full_g {
            let s = src.add(g * G64);
            let o = out.add(g * G64);
            let x0 = _mm512_loadu_ps(s);
            let x1 = _mm512_loadu_ps(s.add(16));
            let x2 = _mm512_loadu_ps(s.add(32));
            let x3 = _mm512_loadu_ps(s.add(48));
            let m0 = _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x0), sign_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x1), sign_mask)),
            );
            let m1 = _mm512_max_ps(
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x2), sign_mask)),
                _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(x3), sign_mask)),
            );
            let amax = _mm512_reduce_max_ps(_mm512_max_ps(m0, m1));
            let (scale, inv) = if amax > 0.0 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            *sc.add(g) = scale;
            let vinv = _mm512_set1_ps(inv);
            for (idx, x) in [(0, x0), (16, x1), (32, x2), (48, x3)] {
                let xr = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(
                    _mm512_mul_ps(x, vinv),
                );
                let xc = _mm512_min_ps(_mm512_max_ps(xr, vmin), vmax);
                let qi = _mm512_add_epi32(_mm512_cvtps_epi32(xc), v128);
                _mm_storeu_si128(o.add(idx) as *mut __m128i, _mm512_cvtusepi32_epi8(qi));
            }
        }
        for g in full_g..ng {
            let k0 = g * G64;
            let k1 = (k0 + G64).min(k);
            let mut amax = 0.0f32;
            for kk in k0..k1 {
                let av = (*src.add(kk)).abs();
                if av > amax {
                    amax = av;
                }
            }
            let (scale, inv) = if amax > 0.0 {
                (amax / 127.0, 127.0 / amax)
            } else {
                (1.0, 0.0)
            };
            *sc.add(g) = scale;
            for kk in k0..k1 {
                *out.add(kk) = ((*src.add(kk) * inv).round_ties_even().clamp(-127.0, 127.0) as i32
                    + 128) as u8;
            }
            for kk in k1..k0 + G64 {
                *out.add(kk) = 128u8;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni_g64 {
    use super::{G64, G64_K4, MAX_PANEL};
    use std::arch::x86_64::*;

    pub const NRW: usize = 32;

    #[inline(always)]
    pub unsafe fn load_bf16_16(p: *const u16) -> __m512 {
        let h = _mm256_loadu_si256(p as *const __m256i);
        _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(h)))
    }

    #[inline(always)]
    pub unsafe fn load_bias128_16(p: *const i16) -> __m512i {
        let h = _mm256_loadu_si256(p as *const __m256i);
        _mm512_slli_epi32::<7>(_mm512_cvtepi16_epi32(h))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn tile<const MR: usize>(
        ng: usize,
        a: *const u8,
        kp: usize,
        a_scales: *const f32,
        panel: *const i8,
        w_scales: *const u16,
        sums: *const i16,
        c: *mut f32,
        ldc: usize,
        ncols: usize,
    ) {
        let mut facc = [[_mm512_setzero_ps(); 2]; MR];
        for g in 0..ng {
            let mut iacc = [[_mm512_setzero_si512(); 2]; MR];
            let g_panel = panel.add(g * G64 * NRW);
            for q in 0..G64_K4 {
                let bp = g_panel.add(q * NRW * 4);
                let b0 = _mm512_loadu_si512(bp as *const __m512i);
                let b1 = _mm512_loadu_si512(bp.add(64) as *const __m512i);
                let a_off = g * G64 + q * 4;
                for i in 0..MR {
                    let av = _mm512_set1_epi32(*(a.add(i * kp + a_off) as *const i32));
                    iacc[i][0] = _mm512_dpbusd_epi32(iacc[i][0], av, b0);
                    iacc[i][1] = _mm512_dpbusd_epi32(iacc[i][1], av, b1);
                }
            }
            let bias0 = load_bias128_16(sums.add(g * NRW));
            let bias1 = load_bias128_16(sums.add(g * NRW + 16));
            let ws0 = load_bf16_16(w_scales.add(g * NRW));
            let ws1 = load_bf16_16(w_scales.add(g * NRW + 16));
            for i in 0..MR {
                let sa = _mm512_set1_ps(*a_scales.add(i * ng + g));
                let s0 = _mm512_mul_ps(sa, ws0);
                let s1 = _mm512_mul_ps(sa, ws1);
                let f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][0], bias0));
                let f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][1], bias1));
                facc[i][0] = _mm512_fmadd_ps(f0, s0, facc[i][0]);
                facc[i][1] = _mm512_fmadd_ps(f1, s1, facc[i][1]);
            }
        }
        if ncols == NRW {
            for i in 0..MR {
                _mm512_storeu_ps(c.add(i * ldc), facc[i][0]);
                _mm512_storeu_ps(c.add(i * ldc + 16), facc[i][1]);
            }
        } else {
            let mut tmp = [0.0f32; MAX_PANEL];
            for i in 0..MR {
                _mm512_storeu_ps(tmp.as_mut_ptr(), facc[i][0]);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), facc[i][1]);
                std::ptr::copy_nonoverlapping(tmp.as_ptr(), c.add(i * ldc), ncols);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_block(
        m: usize,
        ng: usize,
        a: *const u8,
        kp: usize,
        a_scales: *const f32,
        w: *const i8,
        w_scales: *const u16,
        sums: *const i16,
        np: usize,
        ncols: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        let pstride = ng * G64 * NRW;
        let sstride = ng * NRW;
        for pi in 0..np {
            let panel = w.add(pi * pstride);
            let ws = w_scales.add(pi * sstride);
            let bs = sums.add(pi * sstride);
            let nc = (ncols - pi * NRW).min(NRW);
            let cc = c.add(pi * NRW);
            let mut i = 0;
            while i + 8 <= m {
                tile::<8>(
                    ng,
                    a.add(i * kp),
                    kp,
                    a_scales.add(i * ng),
                    panel,
                    ws,
                    bs,
                    cc.add(i * ldc),
                    ldc,
                    nc,
                );
                i += 8;
            }
            while i + 4 <= m {
                tile::<4>(
                    ng,
                    a.add(i * kp),
                    kp,
                    a_scales.add(i * ng),
                    panel,
                    ws,
                    bs,
                    cc.add(i * ldc),
                    ldc,
                    nc,
                );
                i += 4;
            }
            while i + 2 <= m {
                tile::<2>(
                    ng,
                    a.add(i * kp),
                    kp,
                    a_scales.add(i * ng),
                    panel,
                    ws,
                    bs,
                    cc.add(i * ldc),
                    ldc,
                    nc,
                );
                i += 2;
            }
            while i < m {
                tile::<1>(
                    ng,
                    a.add(i * kp),
                    kp,
                    a_scales.add(i * ng),
                    panel,
                    ws,
                    bs,
                    cc.add(i * ldc),
                    ldc,
                    nc,
                );
                i += 1;
            }
        }
    }

    /// Fused panel-outer / token-inner L1-resident MLM-head + bias + per-position top-K (K <= 16).
    /// Each 8 KiB weight panel is loaded ONCE per sequence (instead of once per 8 tokens),
    /// cutting L3/DRAM weight traffic by ~15-20x while keeping per-token top-12 buffers in L1d!
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn mlm_panel_step<const MR: usize, const K_CAP: usize>(
        ng: usize,
        a: *const u8,
        kp: usize,
        a_scales: *const f32,
        panel: *const i8,
        ws: *const u16,
        bs: *const i16,
        db0: __m512,
        db1: __m512,
        v0: usize,
        valid_mask: u32,
        k_lim: usize,
        min_val: &mut [f32],
        min_idx: &mut [u8],
        filled: &mut [u8],
        out_top: &mut [[(f32, u32); K_CAP]],
    ) {
        let mut facc = [[_mm512_setzero_ps(); 2]; MR];
        for g in 0..ng {
            let mut iacc = [[_mm512_setzero_si512(); 2]; MR];
            let g_panel = panel.add(g * G64 * NRW);
            for q in 0..G64_K4 {
                let bp = g_panel.add(q * NRW * 4);
                let b0 = _mm512_loadu_si512(bp as *const __m512i);
                let b1 = _mm512_loadu_si512(bp.add(64) as *const __m512i);
                let a_off = g * G64 + q * 4;
                for i in 0..MR {
                    let av = _mm512_set1_epi32(*(a.add(i * kp + a_off) as *const i32));
                    iacc[i][0] = _mm512_dpbusd_epi32(iacc[i][0], av, b0);
                    iacc[i][1] = _mm512_dpbusd_epi32(iacc[i][1], av, b1);
                }
            }
            let bias0 = load_bias128_16(bs.add(g * NRW));
            let bias1 = load_bias128_16(bs.add(g * NRW + 16));
            let ws0 = load_bf16_16(ws.add(g * NRW));
            let ws1 = load_bf16_16(ws.add(g * NRW + 16));
            for i in 0..MR {
                let sa = _mm512_set1_ps(*a_scales.add(i * ng + g));
                let s0 = _mm512_mul_ps(sa, ws0);
                let s1 = _mm512_mul_ps(sa, ws1);
                let f0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][0], bias0));
                let f1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(iacc[i][1], bias1));
                facc[i][0] = _mm512_fmadd_ps(f0, s0, facc[i][0]);
                facc[i][1] = _mm512_fmadd_ps(f1, s1, facc[i][1]);
            }
        }

        for i in 0..MR {
            let l0 = _mm512_add_ps(facc[i][0], db0);
            let l1 = _mm512_add_ps(facc[i][1], db1);
            let thr = _mm512_set1_ps(*min_val.get_unchecked(i));
            let m0 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(l0, thr) as u32;
            let m1 = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(l1, thr) as u32;
            let mut mask = (m0 | (m1 << 16)) & valid_mask;
            if mask != 0 {
                let mut tmp = [0.0f32; 32];
                _mm512_storeu_ps(tmp.as_mut_ptr(), l0);
                _mm512_storeu_ps(tmp.as_mut_ptr().add(16), l1);
                let top = out_top.get_unchecked_mut(i);
                let mv_slot = min_val.get_unchecked_mut(i);
                let mi_slot = min_idx.get_unchecked_mut(i);
                let fl_slot = filled.get_unchecked_mut(i);
                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    mask &= mask - 1;
                    let val = tmp[bit];
                    if val > *mv_slot {
                        let vid = (v0 + bit) as u32;
                        let fl = *fl_slot as usize;
                        if fl < k_lim {
                            top[fl] = (val, vid);
                            *fl_slot = (fl + 1) as u8;
                            if fl + 1 == k_lim {
                                let mut mv = top[0].0;
                                let mut mi = 0u8;
                                for j in 1..k_lim {
                                    if top[j].0 < mv {
                                        mv = top[j].0;
                                        mi = j as u8;
                                    }
                                }
                                *mv_slot = mv;
                                *mi_slot = mi;
                            }
                        } else {
                            top[*mi_slot as usize] = (val, vid);
                            let mut mv = top[0].0;
                            let mut mi = 0u8;
                            for j in 1..k_lim {
                                if top[j].0 < mv {
                                    mv = top[j].0;
                                    mi = j as u8;
                                }
                            }
                            *mv_slot = mv;
                            *mi_slot = mi;
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn mlm_topk_amax(
        m: usize,
        ng: usize,
        a: *const u8,
        kp: usize,
        a_scales: *const f32,
        w: *const i8,
        w_scales: *const u16,
        sums: *const i16,
        dec_bias: *const f32,
        vocab: usize,
        panels: usize,
        top_k: usize,
        logit_shift: f32,
        logit_sigma: f32,
        vocab_fold: Option<&[i32]>,
        amax_out: &mut [f32],
        touched: &mut Vec<u32>,
    ) {
        const K_CAP: usize = 16;
        const TOK_BLOCK: usize = 64; // 64 tokens * 128B top16 = 8 KiB (L1d resident!)
        debug_assert!(top_k <= K_CAP);
        let k_lim = top_k.min(K_CAP);
        let inv_sigma = 1.0f32 / logit_sigma;
        let pstride = ng * G64 * NRW;
        let sstride = ng * NRW;

        let mut top_buf = [[(logit_shift, 0u32); K_CAP]; TOK_BLOCK];
        let mut min_val = [logit_shift; TOK_BLOCK];
        let mut min_idx = [0u8; TOK_BLOCK];
        let mut filled = [0u8; TOK_BLOCK];

        let mut blk_start = 0usize;
        while blk_start < m {
            let blk_len = (m - blk_start).min(TOK_BLOCK);
            for r in 0..blk_len {
                top_buf[r] = [(logit_shift, 0u32); K_CAP];
                min_val[r] = logit_shift;
                min_idx[r] = 0;
                filled[r] = 0;
            }

            let a_blk = a.add(blk_start * kp);
            let as_blk = a_scales.add(blk_start * ng);

            for pi in 0..panels {
                let v0 = pi * NRW;
                let nc = (vocab - v0).min(NRW);
                let valid_mask: u32 = if nc == NRW {
                    u32::MAX
                } else {
                    (1u32 << nc) - 1
                };
                let panel = w.add(pi * pstride);
                let ws = w_scales.add(pi * sstride);
                let bs = sums.add(pi * sstride);
                let db0 = _mm512_loadu_ps(dec_bias.add(v0));
                let db1 = _mm512_loadu_ps(dec_bias.add(v0 + 16));

                let mut i = 0;
                while i + 8 <= blk_len {
                    mlm_panel_step::<8, K_CAP>(
                        ng,
                        a_blk.add(i * kp),
                        kp,
                        as_blk.add(i * ng),
                        panel,
                        ws,
                        bs,
                        db0,
                        db1,
                        v0,
                        valid_mask,
                        k_lim,
                        &mut min_val[i..i + 8],
                        &mut min_idx[i..i + 8],
                        &mut filled[i..i + 8],
                        &mut top_buf[i..i + 8],
                    );
                    i += 8;
                }
                while i + 4 <= blk_len {
                    mlm_panel_step::<4, K_CAP>(
                        ng,
                        a_blk.add(i * kp),
                        kp,
                        as_blk.add(i * ng),
                        panel,
                        ws,
                        bs,
                        db0,
                        db1,
                        v0,
                        valid_mask,
                        k_lim,
                        &mut min_val[i..i + 4],
                        &mut min_idx[i..i + 4],
                        &mut filled[i..i + 4],
                        &mut top_buf[i..i + 4],
                    );
                    i += 4;
                }
                while i < blk_len {
                    mlm_panel_step::<1, K_CAP>(
                        ng,
                        a_blk.add(i * kp),
                        kp,
                        as_blk.add(i * ng),
                        panel,
                        ws,
                        bs,
                        db0,
                        db1,
                        v0,
                        valid_mask,
                        k_lim,
                        &mut min_val[i..i + 1],
                        &mut min_idx[i..i + 1],
                        &mut filled[i..i + 1],
                        &mut top_buf[i..i + 1],
                    );
                    i += 1;
                }
            }

            // Scatter this block's surviving top-k weights into amax_out
            for r in 0..blk_len {
                let fl = filled[r] as usize;
                for &(logit, vid) in top_buf[r].iter().take(fl) {
                    if logit > logit_shift {
                        let w = ((logit - logit_shift) * inv_sigma).ln_1p();
                        let canon = match vocab_fold {
                            Some(vf) => *vf.get_unchecked(vid as usize) as u32,
                            None => vid,
                        };
                        let slot = amax_out.get_unchecked_mut(canon as usize);
                        if *slot == 0.0 {
                            touched.push(canon);
                        }
                        if w > *slot {
                            *slot = w;
                        }
                    }
                }
            }
            blk_start += blk_len;
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn gemm_block_g64_scalar(
    m: usize,
    ng: usize,
    nrw: usize,
    a: *const i8,
    kp: usize,
    a_scales: *const f32,
    w: *const i8,
    w_scales: *const u16,
    np: usize,
    ncols: usize,
    c: *mut f32,
    ldc: usize,
) {
    let pstride = ng * G64 * nrw;
    let sstride = ng * nrw;
    for pi in 0..np {
        let panel = w.add(pi * pstride);
        let ws = w_scales.add(pi * sstride);
        let nc = (ncols - pi * nrw).min(nrw);
        let cc = c.add(pi * nrw);
        for i in 0..m {
            let arow = a.add(i * kp);
            for col in 0..nc {
                let mut facc = 0.0f32;
                for g in 0..ng {
                    let g_panel = panel.add(g * G64 * nrw);
                    let mut iacc: i32 = 0;
                    for q in 0..G64_K4 {
                        let wp = g_panel.add(q * nrw * 4 + col * 4);
                        let ap = arow.add(g * G64 + q * 4);
                        iacc += (*ap as i32) * (*wp as i32)
                            + (*ap.add(1) as i32) * (*wp.add(1) as i32)
                            + (*ap.add(2) as i32) * (*wp.add(2) as i32)
                            + (*ap.add(3) as i32) * (*wp.add(3) as i32);
                    }
                    let sc = (*a_scales.add(i * ng + g)) * bf16_to_f32(*ws.add(g * nrw + col));
                    facc = (iacc as f32).mul_add(sc, facc);
                }
                *cc.add(i * ldc + col) = facc;
            }
        }
    }
}

/// Serial (zero-barrier) GEMM: `C[m, n] = A[m, k] @ W[n, k]^T`.
pub fn gemm_serial(
    m: usize,
    a: &[f32],
    lda: usize,
    w: &LinearWeight,
    c: &mut [f32],
    ldc: usize,
    scratch: &mut QuantScratch,
) {
    match w {
        LinearWeight::Int8G64(wp) => {
            let shift_u8 = wp.backend.needs_u8_shift();
            scratch.quantize_g64(m, wp.k, a, lda, shift_u8);
            let kp = wp.ng * G64;
            unsafe {
                match wp.backend {
                    #[cfg(target_arch = "x86_64")]
                    Int8Backend::Avx512Vnni => avx512_vnni_g64::gemm_block(
                        m,
                        wp.ng,
                        scratch.aq.as_ptr(),
                        kp,
                        scratch.a_scales.as_ptr(),
                        wp.data.as_ptr(),
                        wp.scales_bf16.as_ptr(),
                        wp.sums.as_ptr(),
                        wp.panels,
                        wp.n,
                        c.as_mut_ptr(),
                        ldc,
                    ),
                    _ => gemm_block_g64_scalar(
                        m,
                        wp.ng,
                        wp.nrw,
                        scratch.aq.as_ptr() as *const i8,
                        kp,
                        scratch.a_scales.as_ptr(),
                        wp.data.as_ptr(),
                        wp.scales_bf16.as_ptr(),
                        wp.panels,
                        wp.n,
                        c.as_mut_ptr(),
                        ldc,
                    ),
                }
            }
        }
        LinearWeight::F32 { n, k, data } => {
            let n = *n;
            let k = *k;
            for i in 0..m {
                let arow = &a[i * lda..i * lda + k];
                let crow = &mut c[i * ldc..i * ldc + n];
                for j in 0..n {
                    let wrow = &data[j * k..(j + 1) * k];
                    let mut sum = 0.0f32;
                    for kk in 0..k {
                        sum = arow[kk].mul_add(wrow[kk], sum);
                    }
                    crow[j] = sum;
                }
            }
        }
    }
}

/// Fused tiled MLM-head + per-position top-K + log1p(relu(x - shift)/sigma) + vocab_fold + amax.
/// Returns sorted `(vocab_id, weight)` pairs with `weight > 0`.
#[allow(clippy::too_many_arguments)]
pub fn mlm_fused_topk_amax(
    m: usize,
    x: &[f32],
    ldx: usize,
    w_dec: &LinearWeight,
    dec_bias_padded: &[f32],
    top_k: usize,
    logit_shift: f32,
    logit_sigma: f32,
    vocab_fold: Option<&[i32]>,
    scratch: &mut QuantScratch,
    amax_buf: &mut [f32],
    touched: &mut Vec<u32>,
) -> Vec<(u32, f32)> {
    touched.clear();

    match w_dec {
        LinearWeight::Int8G64(wp) => {
            #[cfg(target_arch = "x86_64")]
            if wp.backend == Int8Backend::Avx512Vnni && top_k > 0 && top_k <= 16 {
                let vocab = w_dec.n();
                let k = w_dec.k();
                scratch.quantize_g64(m, k, x, ldx, true);
                let kp = wp.ng * G64;
                unsafe {
                    avx512_vnni_g64::mlm_topk_amax(
                        m,
                        wp.ng,
                        scratch.aq.as_ptr(),
                        kp,
                        scratch.a_scales.as_ptr(),
                        wp.data.as_ptr(),
                        wp.scales_bf16.as_ptr(),
                        wp.sums.as_ptr(),
                        dec_bias_padded.as_ptr(),
                        vocab,
                        wp.panels,
                        top_k,
                        logit_shift,
                        logit_sigma,
                        vocab_fold,
                        amax_buf,
                        touched,
                    );
                }
            } else {
                // Scalar fallback tiled per token (still zero [T, V] allocation)
                mlm_scalar_fallback(
                    m,
                    x,
                    ldx,
                    w_dec,
                    dec_bias_padded,
                    top_k,
                    logit_shift,
                    logit_sigma,
                    vocab_fold,
                    scratch,
                    amax_buf,
                    touched,
                );
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = wp;
                mlm_scalar_fallback(
                    m,
                    x,
                    ldx,
                    w_dec,
                    dec_bias_padded,
                    top_k,
                    logit_shift,
                    logit_sigma,
                    vocab_fold,
                    scratch,
                    amax_buf,
                    touched,
                );
            }
        }
        LinearWeight::F32 { .. } => {
            mlm_scalar_fallback(
                m,
                x,
                ldx,
                w_dec,
                dec_bias_padded,
                top_k,
                logit_shift,
                logit_sigma,
                vocab_fold,
                scratch,
                amax_buf,
                touched,
            );
        }
    }

    let mut out = Vec::with_capacity(touched.len());
    for &vid in touched.iter() {
        let w = amax_buf[vid as usize];
        amax_buf[vid as usize] = 0.0;
        if w > 0.0 {
            out.push((vid, w));
        }
    }
    out.sort_unstable_by_key(|a| a.0);
    out
}

#[allow(clippy::too_many_arguments)]
fn mlm_scalar_fallback(
    m: usize,
    x: &[f32],
    ldx: usize,
    w_dec: &LinearWeight,
    dec_bias: &[f32],
    top_k: usize,
    logit_shift: f32,
    logit_sigma: f32,
    vocab_fold: Option<&[i32]>,
    scratch: &mut QuantScratch,
    amax_buf: &mut [f32],
    touched: &mut Vec<u32>,
) {
    let vocab = w_dec.n();
    let inv_sigma = 1.0f32 / logit_sigma;
    let mut row_logits = vec![0.0f32; vocab];
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(top_k.max(16));

    for i in 0..m {
        gemm_serial(
            1,
            &x[i * ldx..],
            ldx,
            w_dec,
            &mut row_logits,
            vocab,
            scratch,
        );
        top.clear();
        let mut min_val = logit_shift;
        for v in 0..vocab {
            let logit = row_logits[v] + dec_bias[v];
            if logit > min_val {
                if top_k == 0 {
                    let w = ((logit - logit_shift) * inv_sigma).ln_1p();
                    let canon = vocab_fold.map_or(v as u32, |vf| vf[v] as u32);
                    if amax_buf[canon as usize] == 0.0 {
                        touched.push(canon);
                    }
                    if w > amax_buf[canon as usize] {
                        amax_buf[canon as usize] = w;
                    }
                } else if top.len() < top_k {
                    top.push((logit, v as u32));
                    if top.len() == top_k {
                        min_val = top.iter().map(|t| t.0).fold(f32::INFINITY, f32::min);
                    }
                } else {
                    let (mi, _) = top
                        .iter()
                        .enumerate()
                        .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
                        .unwrap();
                    top[mi] = (logit, v as u32);
                    min_val = top.iter().map(|t| t.0).fold(f32::INFINITY, f32::min);
                }
            }
        }
        if top_k > 0 {
            for &(logit, vid) in &top {
                let w = ((logit - logit_shift) * inv_sigma).ln_1p();
                let canon = vocab_fold.map_or(vid, |vf| vf[vid as usize] as u32);
                if amax_buf[canon as usize] == 0.0 {
                    touched.push(canon);
                }
                if w > amax_buf[canon as usize] {
                    amax_buf[canon as usize] = w;
                }
            }
        }
    }
}
