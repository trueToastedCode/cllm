//! Weight compression: per-group codebook quantisation (the winner from `number-compression`).
//!
//! A 2-D weight `W[rows, cols]` is cut into groups of `group` consecutive weights along `cols`.
//! Per group: one fp16 scale. Per weight: a `bits`-bit index into a per-tensor fp16 codebook:
//!
//! ```text
//!     w = scale[r, g] * codebook[code]
//! ```
//!
//! Codes are a fixed-width, LSB-first bitstream per group, packed into u32 words
//! (`group*bits/32` words per group, layout `[row][group][word]`), so a GPU thread reads one
//! group as one contiguous chunk and decodes it without branches.
//!
//! Bits per weight (honest): `bits + 16/group + codebook/(rows*cols)`.

use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

/// Smallest normal fp16, used to guard all-zero groups.
pub const F16_TINY: f32 = 6.103_515_6e-5;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Codebook {
    /// evenly spaced levels in [-1, 1]
    Uniform,
    /// normal-distribution quantiles (NF4-style)
    Nf,
    /// learned per tensor with Lloyd-Max / 1-D k-means
    Km,
}

impl std::str::FromStr for Codebook {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "uniform" | "u" => Ok(Self::Uniform),
            "nf" => Ok(Self::Nf),
            "km" => Ok(Self::Km),
            _ => Err(format!("unknown codebook '{s}' (uniform|nf|km)")),
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct QParams {
    pub bits: u32,
    pub group: u32,
    pub codebook: Codebook,
}

/// Sparse exceptions ("super weights"): a few extreme weights stored exactly, as a correction
/// added on top of the dense quantised value. Sorted by row; `runs` holds [row, start, end)
/// triples into `cols`/`vals` so a GPU thread can own one row (no atomics).
#[derive(Default, Clone)]
pub struct Outliers {
    pub runs: Vec<u32>,
    pub cols: Vec<u32>,
    pub vals: Vec<f32>,
}

impl Outliers {
    pub fn n_runs(&self) -> usize {
        self.runs.len() / 3
    }
    pub fn len(&self) -> usize {
        self.cols.len()
    }
    pub fn is_empty(&self) -> bool {
        self.cols.is_empty()
    }
    /// Add this row's corrections to a decoded row.
    pub fn apply_row(runs: &[u32], cols: &[u32], vals: &[f32], r: usize, out: &mut [f32]) {
        let n = runs.len() / 3;
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let m = (lo + hi) / 2;
            if (runs[3 * m] as usize) < r {
                lo = m + 1
            } else {
                hi = m
            }
        }
        let i = lo;
        if i < n && runs[3 * i] as usize == r {
            for e in runs[3 * i + 1] as usize..runs[3 * i + 2] as usize {
                out[cols[e] as usize] += vals[e];
            }
        }
    }
}

/// A quantised 2-D tensor held in memory (encoder output, test input).
pub struct QTensor {
    pub rows: usize,
    pub cols: usize,
    pub p: QParams,
    pub levels: Vec<f16>,
    pub scales: Vec<f16>,
    pub words: Vec<u32>,
    pub outliers: Outliers,
}

impl QTensor {
    pub fn n_groups(&self) -> usize {
        self.cols / self.p.group as usize
    }
    pub fn words_per_group(&self) -> usize {
        (self.p.group * self.p.bits / 32) as usize
    }
    pub fn stored_bits(&self) -> u64 {
        let o = &self.outliers;
        (self.levels.len() * 16 + self.scales.len() * 16 + self.words.len() * 32 + (o.runs.len() + o.cols.len() + o.vals.len()) * 32) as u64
    }
    pub fn bits_per_weight(&self) -> f64 {
        self.stored_bits() as f64 / (self.rows * self.cols) as f64
    }
    pub fn decode_row(&self, r: usize, out: &mut [f32]) {
        let (ng, wpg) = (self.n_groups(), self.words_per_group());
        decode_row(
            &to_f32(&self.levels),
            &self.scales[r * ng..(r + 1) * ng],
            &self.words[r * ng * wpg..(r + 1) * ng * wpg],
            self.p.bits,
            self.p.group as usize,
            out,
        );
        let o = &self.outliers;
        Outliers::apply_row(&o.runs, &o.cols, &o.vals, r, out);
    }
    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0f32; self.rows * self.cols];
        out.par_chunks_mut(self.cols).enumerate().for_each(|(r, o)| self.decode_row(r, o));
        out
    }
}

pub fn to_f32(v: &[f16]) -> Vec<f32> {
    v.iter().map(|x| x.to_f32()).collect()
}

// ------------------------------------------------------------------------------- bit packing
//
// Bit-planar layout: a `bits`-wide code is split into planes of 8/4/2/1 bits (the binary digits
// of `bits`, low code bits in the first plane): 3 = 2+1, 5 = 4+1, 6 = 4+2, 7 = 4+2+1.
// Within a plane of width k, a u32 word holds exactly 32/k codes, so no code ever straddles two
// words and the GPU decodes every width with constant shifts (like nibbles). A group's planes
// are stored one after another: still exactly group*bits/32 words per group.

/// Plane widths for a bit width, in storage order.
pub fn planes(bits: u32) -> impl Iterator<Item = u32> {
    [8u32, 4, 2, 1].into_iter().filter(move |k| bits & k != 0)
}

/// Pack a group of `codes` (each < 2^bits) into `out` (len = codes.len()*bits/32).
pub fn pack(codes: &[u8], bits: u32, out: &mut [u32]) {
    out.fill(0);
    let g = codes.len();
    let (mut base, mut shift) = (0usize, 0u32);
    for k in planes(bits) {
        let per = (32 / k) as usize;
        for (j, &c) in codes.iter().enumerate() {
            let v = ((c as u32) >> shift) & ((1 << k) - 1);
            out[base + j / per] |= v << ((j % per) as u32 * k);
        }
        base += g * k as usize / 32;
        shift += k;
    }
}

/// Code `j` of a packed group (the same plane arithmetic the GPU kernels use).
#[inline]
pub fn unpack(words: &[u32], bits: u32, j: usize) -> u32 {
    let g = words.len() * 32 / bits as usize;
    let (mut base, mut shift, mut code) = (0usize, 0u32, 0u32);
    for k in planes(bits) {
        let per = (32 / k) as usize;
        code |= ((words[base + j / per] >> ((j % per) as u32 * k)) & ((1 << k) - 1)) << shift;
        base += g * k as usize / 32;
        shift += k;
    }
    code
}

/// Decode one row from raw slices (works on mmap'd file data too).
pub fn decode_row(levels: &[f32], scales: &[f16], words: &[u32], bits: u32, group: usize, out: &mut [f32]) {
    let wpg = group * bits as usize / 32;
    for (g, chunk) in out.chunks_mut(group).enumerate() {
        let s = scales[g].to_f32();
        let w = &words[g * wpg..(g + 1) * wpg];
        for (j, o) in chunk.iter_mut().enumerate() {
            *o = s * levels[unpack(w, bits, j) as usize];
        }
    }
}

// --------------------------------------------------------------------------------- codebooks

fn erf(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (|err| < 1.5e-7) — only used to build tiny tables.
    let s = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    s * y
}

fn norm_ppf(p: f64) -> f64 {
    let (mut lo, mut hi) = (-10.0f64, 10.0f64);
    for _ in 0..200 {
        let m = 0.5 * (lo + hi);
        if 0.5 * (1.0 + erf(m / std::f64::consts::SQRT_2)) < p {
            lo = m
        } else {
            hi = m
        }
    }
    0.5 * (lo + hi)
}

pub fn levels_uniform(bits: u32) -> Vec<f64> {
    let n = 1usize << bits;
    (0..n).map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64).collect()
}

/// N(0,1) quantiles at the centres of 2^bits equal-probability bins, scaled to [-1, 1].
pub fn levels_nf(bits: u32) -> Vec<f64> {
    let n = 1usize << bits;
    let z: Vec<f64> = (0..n).map(|i| norm_ppf((i as f64 + 0.5) / n as f64)).collect();
    let m = z.iter().fold(0f64, |a, v| a.max(v.abs()));
    z.iter().map(|v| v / m).collect()
}

#[inline]
fn nearest(v: f32, mids: &[f32]) -> usize {
    mids.partition_point(|&m| m < v)
}

/// Lloyd-Max: 1-D k-means on group-normalised samples, initialised from NF levels.
pub fn levels_kmeans(samples: &[f32], bits: u32) -> Vec<f64> {
    let mut l = levels_nf(bits);
    let n = l.len();
    for _ in 0..30 {
        let mids: Vec<f32> = l.windows(2).map(|p| (0.5 * (p[0] + p[1])) as f32).collect();
        let (mut cnt, mut tot) = (vec![0f64; n], vec![0f64; n]);
        for &v in samples {
            let i = nearest(v, &mids);
            cnt[i] += 1.0;
            tot[i] += v as f64;
        }
        for i in 0..n {
            if cnt[i] > 0.0 {
                l[i] = tot[i] / cnt[i];
            }
        }
        l.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    l
}

/// ~2^18 values, each divided by its group's absmax (deterministic stride sample).
fn sample_normalized(w: &[f32], group: usize) -> Vec<f32> {
    let n_groups = w.len() / group;
    let stride = (n_groups / ((1 << 18) / group).max(1)).max(1);
    let mut out = Vec::with_capacity(1 << 18);
    for g in (0..n_groups).step_by(stride) {
        let x = &w[g * group..(g + 1) * group];
        let m = x.iter().fold(0f32, |a, v| a.max(v.abs())).max(F16_TINY);
        out.extend(x.iter().map(|v| v / m));
    }
    out
}

// ----------------------------------------------------------------------------------- encoder

#[inline]
fn round_f16(s: f32) -> f32 {
    f16::from_f32(s).to_f32().max(F16_TINY)
}

/// Squared error of a group, optionally weighted per element (activation-aware: wt = E[x_k^2]).
fn group_err(x: &[f32], wt: Option<&[f32]>, s: f32, lv: &[f32], mids: &[f32]) -> f32 {
    x.iter()
        .enumerate()
        .map(|(j, &v)| {
            let d = v - s * lv[nearest(v / s, mids)];
            d * d * wt.map_or(1.0, |w| w[j])
        })
        .sum()
}

/// Per-group fp16 scale: clipping search (absmax * 0.9^k) + 3 least-squares refinements,
/// minimising the (optionally activation-weighted) error. Costs no bits — it only picks a
/// better value for the scale that is stored anyway.
fn choose_scale(x: &[f32], wt: Option<&[f32]>, lv: &[f32], mids: &[f32], lmax: f32) -> f32 {
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    if amax == 0.0 {
        return F16_TINY;
    }
    let (mut best_s, mut best_e) = (0f32, f32::INFINITY);
    let mut f = 1.0f32;
    for _ in 0..14 {
        let s = round_f16(amax * f / lmax);
        let e = group_err(x, wt, s, lv, mids);
        if e < best_e {
            (best_s, best_e) = (s, e);
        }
        f *= 0.9;
    }
    for _ in 0..3 {
        let (mut xq, mut qq) = (0f32, 0f32);
        for (j, &v) in x.iter().enumerate() {
            let l = lv[nearest(v / best_s, mids)];
            let a = wt.map_or(1.0, |w| w[j]);
            xq += a * v * l;
            qq += a * l * l;
        }
        if qq <= 0.0 {
            break;
        }
        let s = round_f16(xq / qq);
        let e = group_err(x, wt, s, lv, mids);
        if e < best_e {
            (best_s, best_e) = (s, e);
        }
    }
    best_s
}

/// Encode a row-major f32 matrix. Parallel over rows.
pub fn quantize(w: &[f32], rows: usize, cols: usize, p: QParams) -> QTensor {
    quantize_weighted(w, rows, cols, p, None)
}

/// Encode with optional per-column error weights (len = cols), e.g. E[x_k^2] of the input.
pub fn quantize_weighted(w: &[f32], rows: usize, cols: usize, p: QParams, col_w: Option<&[f32]>) -> QTensor {
    let g = p.group as usize;
    assert!(cols % g == 0, "cols {cols} not divisible by group {g}");
    assert!((g * p.bits as usize) % 32 == 0 && (2..=8).contains(&p.bits));
    let lv64 = match p.codebook {
        Codebook::Uniform => levels_uniform(p.bits),
        Codebook::Nf => levels_nf(p.bits),
        Codebook::Km => levels_kmeans(&sample_normalized(w, g), p.bits),
    };
    let levels: Vec<f16> = lv64.iter().map(|&v| f16::from_f64(v)).collect();
    let lv = to_f32(&levels);
    let mids: Vec<f32> = lv.windows(2).map(|q| 0.5 * (q[0] + q[1])).collect();
    let lmax = lv.iter().fold(0f32, |a, v| a.max(v.abs()));
    let ng = cols / g;
    let wpg = g * p.bits as usize / 32;
    let mut scales = vec![f16::ZERO; rows * ng];
    let mut words = vec![0u32; rows * ng * wpg];
    scales
        .par_chunks_mut(ng)
        .zip(words.par_chunks_mut(ng * wpg))
        .enumerate()
        .for_each(|(r, (sc, wd))| {
            let mut codes = vec![0u8; g];
            for gi in 0..ng {
                let x = &w[r * cols + gi * g..r * cols + (gi + 1) * g];
                let s = choose_scale(x, col_w.map(|c| &c[gi * g..(gi + 1) * g]), &lv, &mids, lmax);
                for (c, &v) in codes.iter_mut().zip(x) {
                    *c = nearest(v / s, &mids) as u8;
                }
                sc[gi] = f16::from_f32(s);
                pack(&codes, p.bits, &mut wd[gi * wpg..(gi + 1) * wpg]);
            }
        });
    QTensor { rows, cols, p, levels, scales, words, outliers: Outliers::default() }
}

/// Like [`quantize`], but weights with |w| > `sigma` × RMS(tensor) are pulled out first
/// (so they no longer inflate their group's scale) and stored exactly as sparse corrections
/// (at most `max_frac` of all weights, largest first). `sigma <= 0` disables this.
pub fn quantize_with_outliers(w: &[f32], rows: usize, cols: usize, p: QParams, sigma: f32, max_frac: f64) -> QTensor {
    quantize_aware(w, rows, cols, p, &Aware { sigma, max_frac, ..Default::default() }).0
}

/// Settings for [`quantize_aware`].
#[derive(Clone, Default)]
pub struct Aware<'a> {
    /// |w| > sigma × RMS(tensor) -> exact exception (0 = off)
    pub sigma: f32,
    /// cap on sigma exceptions as a fraction of all weights
    pub max_frac: f64,
    /// RMS of the activations entering each input column (from calibration), len = cols
    pub act: Option<&'a [f32]>,
    /// columns whose activation RMS exceeds col_ratio × median are stored exactly ("massive activations")
    pub col_ratio: f32,
    /// at most this many protected columns per tensor
    pub max_cols: usize,
}

/// Activation-aware encoding. Returns the tensor and the number of protected columns.
/// 1. super weights (|w| > sigma·RMS) and whole columns that see massive activations are pulled
///    out and stored exactly as sparse corrections (they also stop inflating their groups' scales);
/// 2. the remaining weights are encoded with scales that minimise the activation-weighted error
///    Σ_k E[x_k²]·(w_k - ŵ_k)², i.e. the expected error of the layer's *output*, not of the weights.
pub fn quantize_aware(w: &[f32], rows: usize, cols: usize, p: QParams, a: &Aware) -> (QTensor, usize) {
    let mut picks: Vec<usize> = Vec::new();
    if a.sigma > 0.0 {
        let rms = (w.par_iter().map(|&v| v as f64 * v as f64).sum::<f64>() / w.len() as f64).sqrt() as f32;
        let thr = a.sigma * rms;
        picks = w.par_iter().enumerate().filter(|(_, v)| v.abs() > thr).map(|(i, _)| i).collect();
        let cap = ((w.len() as f64 * a.max_frac) as usize).max(16);
        if picks.len() > cap {
            picks.sort_by(|&x, &y| w[y].abs().partial_cmp(&w[x].abs()).unwrap());
            picks.truncate(cap);
        }
    }
    let mut col_w: Option<Vec<f32>> = None;
    let mut n_cols = 0;
    if let Some(act) = a.act {
        assert_eq!(act.len(), cols, "activation stats length != cols");
        let mut sorted = act.to_vec();
        sorted.sort_by(|x, y| x.partial_cmp(y).unwrap());
        let med = sorted[cols / 2].max(1e-12);
        let mut massive: Vec<usize> = (0..cols).filter(|&c| a.col_ratio > 0.0 && act[c] > a.col_ratio * med).collect();
        massive.sort_by(|&x, &y| act[y].partial_cmp(&act[x]).unwrap());
        massive.truncate(a.max_cols);
        n_cols = massive.len();
        for &c in &massive {
            picks.extend((0..rows).map(|r| r * cols + c));
        }
        // error weights E[x_k^2], normalised; protected columns are exact, so weight 0
        let mean_sq = act.iter().map(|v| v * v).sum::<f32>() / cols as f32;
        let mut cw: Vec<f32> = act.iter().map(|v| (v * v / mean_sq.max(1e-30)).max(1e-6)).collect();
        for &c in &massive {
            cw[c] = 0.0;
        }
        col_w = Some(cw);
    }
    picks.sort_unstable();
    picks.dedup();
    if picks.is_empty() && col_w.is_none() {
        return (quantize(w, rows, cols, p), 0);
    }
    let mut w2 = w.to_vec();
    for &i in &picks {
        w2[i] = 0.0;
    }
    let mut q = quantize_weighted(&w2, rows, cols, p, col_w.as_deref());
    // corrections relative to whatever the dense part decodes to at that position -> exact
    let lv = to_f32(&q.levels);
    let (g, ng, wpg) = (p.group as usize, q.n_groups(), q.words_per_group());
    let mut o = Outliers::default();
    for &i in &picks {
        let (r, c) = (i / cols, i % cols);
        let gi = r * ng + c / g;
        let dense = q.scales[gi].to_f32() * lv[unpack(&q.words[gi * wpg..(gi + 1) * wpg], p.bits, c % g) as usize];
        if o.runs.len() < 3 || o.runs[o.runs.len() - 3] != r as u32 {
            let start = o.cols.len() as u32;
            o.runs.extend_from_slice(&[r as u32, start, start]);
        }
        o.cols.push(c as u32);
        o.vals.push(w[i] - dense);
        let n = o.runs.len();
        o.runs[n - 1] = o.cols.len() as u32;
    }
    q.outliers = o;
    (q, n_cols)
}

/// Output-relevant SQNR in dB: error and signal weighted by E[x_k^2] of each input column,
/// i.e. ≈ SQNR of the layer's output on calibration-like inputs.
pub fn sqnr_act(w: &[f32], q: &QTensor, act: &[f32]) -> f64 {
    let a2: Vec<f64> = act.iter().map(|&v| v as f64 * v as f64).collect();
    let (sig, err) = (0..q.rows)
        .into_par_iter()
        .map(|r| {
            let mut row = vec![0f32; q.cols];
            q.decode_row(r, &mut row);
            let x = &w[r * q.cols..(r + 1) * q.cols];
            let s: f64 = x.iter().zip(&a2).map(|(&v, a)| a * (v as f64).powi(2)).sum();
            let e: f64 = x.iter().zip(&row).zip(&a2).map(|((&v, &d), a)| a * ((v - d) as f64).powi(2)).sum();
            (s, e)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    10.0 * (sig / err.max(1e-300)).log10()
}

/// (SQNR in dB, relative RMS error) of a quantised tensor against the original.
pub fn sqnr(w: &[f32], q: &QTensor) -> (f64, f64) {
    let (sig, err) = (0..q.rows)
        .into_par_iter()
        .map(|r| {
            let mut row = vec![0f32; q.cols];
            q.decode_row(r, &mut row);
            let x = &w[r * q.cols..(r + 1) * q.cols];
            let s: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let e: f64 = x.iter().zip(&row).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum();
            (s, e)
        })
        .reduce(|| (0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
    let rel = (err / sig.max(1e-300)).sqrt();
    (-20.0 * rel.max(1e-30).log10(), rel)
}
