//! GPU operations. Each function records one kernel dispatch into a [`Cmd`].
//! Model programs only talk to this layer (and never to Metal directly).

use crate::format::{pack_parts, q_parts, Entry, ModelFile};
use crate::gpu::{Arg, Buf, Cmd, Gpu, Uploader};
use crate::quant::QTensor;
use half::f16;

const TG: usize = 256;

/// Simdgroups per threadgroup of a kernel = rows per threadgroup of the one-row-per-simdgroup
/// kernels (8 on Apple GPUs; 4 on a 64-wide AMD GPU). Must match TG / SW in kernels.metal.
fn simdgroups_per_tg(g: &Gpu, kernel: &str) -> usize {
    TG / g.simd_width(kernel)
}
// qmm (prefill GEMM) tile: MM_ROWS x MM_TOK output per threadgroup, K in chunks of MM_KC
const MM_ROWS: usize = 64;
const MM_TOK: usize = 32;
const MM_KC: usize = 64;
/// threads per threadgroup of the portable qmm (no simdgroup_matrix): MMP_TG in kernels.metal
const MM_PORTABLE_TG: usize = 128;
pub const MAX_CTX: usize = 4096;

fn cdiv(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// A weight tensor resident on the GPU (usually a zero-copy view into the model file).
pub enum Weight {
    Q {
        buf: Buf,
        rows: usize,
        cols: usize,
        bits: u32,
        group: u32,
        cb: usize,
        sc: usize,
        w: usize,
        nbytes: usize,
        mv: String,
        mm: String,
        emb: String,
        /// sparse exact corrections: (n_runs, runs offset, cols offset, vals offset)
        outl: (usize, usize, usize, usize),
    },
    F16 { buf: Buf, rows: usize, cols: usize },
    F32 { buf: Buf, len: usize },
}

/// Where a weight lives. `Device`: zero-copy view of the file on unified memory, a VRAM copy on
/// a discrete GPU. `Host`: always a zero-copy view of the file in system RAM (on a discrete GPU
/// it is read over PCIe each use; for models that do not fit in VRAM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    Device,
    Host,
}

/// Loads weights from a model file, uploading to VRAM in large batches on discrete GPUs.
/// Call [`WeightLoader::finish`] before running anything that uses the weights.
pub struct WeightLoader<'a> {
    gpu: &'a Gpu,
    mf: &'a ModelFile,
    up: Option<Uploader<'a>>,
    /// bytes placed with `Place::Device` / `Place::Host`
    pub device_bytes: usize,
    pub host_bytes: usize,
}

impl<'a> WeightLoader<'a> {
    pub fn new(gpu: &'a Gpu, mf: &'a ModelFile) -> Self {
        let up = if gpu.caps.unified { None } else { Some(Uploader::new(gpu)) };
        WeightLoader { gpu, mf, up, device_bytes: 0, host_bytes: 0 }
    }

    pub fn load(&mut self, name: &str, place: Place) -> Weight {
        let e = self.mf.entry(name);
        let ptr = unsafe { self.mf.mmap.as_ptr().add(e.offset as usize) };
        let len = e.padded as usize;
        match place {
            Place::Device => self.device_bytes += len,
            Place::Host => self.host_bytes += len,
        }
        let buf = match (&mut self.up, place) {
            (Some(up), Place::Device) => up.upload(ptr, len),
            _ => self.gpu.wrap(ptr, len),
        };
        Weight::from_entry(buf, e)
    }

    /// Wait for all uploads. Returns (device bytes, host bytes).
    pub fn finish(self) -> (usize, usize) {
        if let Some(up) = self.up {
            up.finish();
        }
        (self.device_bytes, self.host_bytes)
    }
}

impl Weight {
    /// One weight from a file (VRAM on discrete GPUs). For many weights use [`WeightLoader`].
    pub fn from_file(gpu: &Gpu, mf: &ModelFile, name: &str) -> Weight {
        let mut l = WeightLoader::new(gpu, mf);
        let w = l.load(name, Place::Device);
        l.finish();
        w
    }

    fn from_entry(buf: Buf, e: &Entry) -> Weight {
        match e.dtype.as_str() {
            "q" => {
                let q = e.q.as_ref().expect("q meta");
                Weight::Q {
                    rows: e.shape[0],
                    cols: e.shape[1],
                    bits: q.bits,
                    group: q.group,
                    cb: q.cb_off as usize,
                    sc: q.scales_off as usize,
                    w: q.words_off as usize,
                    nbytes: e.nbytes as usize,
                    mv: format!("qmv_b{}_g{}", q.bits, q.group),
                    mm: format!("qmm_b{}_g{}", q.bits, q.group),
                    emb: format!("embed_q_b{}_g{}", q.bits, q.group),
                    outl: (q.n_runs as usize, q.runs_off as usize, q.ocols_off as usize, q.ovals_off as usize),
                    buf,
                }
            }
            "f16" => Weight::F16 { rows: e.shape[0], cols: e.shape[1], buf },
            "f32" => Weight::F32 { len: e.shape.iter().product(), buf },
            d => panic!("unknown dtype {d}"),
        }
    }

    /// Upload an in-memory quantised tensor (tests, benchmarks).
    pub fn from_qtensor(gpu: &Gpu, t: &QTensor) -> Weight {
        let (bytes, offs) = pack_parts(&q_parts(t));
        let buf = gpu.upload_dev(&bytes);
        let e = Entry {
            dtype: "q".into(),
            shape: vec![t.rows, t.cols],
            offset: 0,
            nbytes: bytes.len() as u64,
            padded: bytes.len() as u64,
            q: Some(crate::format::q_meta(t, &offs, 0.0)),
        };
        Self::from_entry(buf, &e)
    }

    pub fn from_f16(gpu: &Gpu, rows: usize, cols: usize, d: &[f16]) -> Weight {
        Weight::F16 { buf: gpu.upload_dev(d), rows, cols }
    }

    pub fn from_f32(gpu: &Gpu, d: &[f32]) -> Weight {
        Weight::F32 { buf: gpu.upload_dev(d), len: d.len() }
    }

    /// Bytes the GPU must read for one full mat×vec with this weight.
    pub fn bytes(&self) -> usize {
        match self {
            Weight::Q { nbytes, .. } => *nbytes,
            Weight::F16 { rows, cols, .. } => rows * cols * 2,
            Weight::F32 { len, .. } => len * 4,
        }
    }

    pub fn shape(&self) -> (usize, usize) {
        match self {
            Weight::Q { rows, cols, .. } | Weight::F16 { rows, cols, .. } => (*rows, *cols),
            Weight::F32 { len, .. } => (1, *len),
        }
    }

    pub fn kind(&self) -> String {
        match self {
            Weight::Q { bits, group, .. } => format!("q{bits}g{group}"),
            Weight::F16 { .. } => "f16".into(),
            Weight::F32 { .. } => "f32".into(),
        }
    }

    pub fn buf(&self) -> &Buf {
        match self {
            Weight::Q { buf, .. } | Weight::F16 { buf, .. } | Weight::F32 { buf, .. } => buf,
        }
    }
}

/// Rows each simdgroup of the `qmv` kernel computes (must match `qmv_r` in kernels.metal);
/// `rmax` = the device's [`crate::gpu::Tune::qmv_rmax`].
pub fn qmv_rows_per_simdgroup(bits: u32, group: u32, rmax: usize) -> usize {
    let wpg = (group * bits / 32) as usize;
    let r = if wpg <= 8 {
        4
    } else if wpg <= 16 {
        2
    } else {
        1
    };
    r.min(rmax)
}

/// y[t, :] = W · x[t, :] for `n_tok` tokens (row-major activations).
/// `x_off` / `y_off` are element offsets into the buffers. One token -> the mat×vec kernel
/// (decode); several -> the mat×mat kernel, which reads each weight once per 8 tokens (prefill).
#[allow(clippy::too_many_arguments)]
pub fn matmul(g: &Gpu, c: &mut Cmd, w: &Weight, x: &Buf, x_off: usize, y: &Buf, y_off: usize, n_tok: usize) {
    match w {
        Weight::Q { buf, rows, cols, bits, group, cb, sc, w: wo, mv, mm, outl, .. } => {
            let qtg = g.tune.qmv_tg;
            let rpt = qtg / g.simd_width(mv) * qmv_rows_per_simdgroup(*bits, *group, g.tune.qmv_rmax);
            let mut args = vec![Arg::Buf(buf, *wo), Arg::Buf(buf, *sc), Arg::Buf(buf, *cb), Arg::Buf(x, x_off * 4), Arg::Buf(y, y_off * 4), Arg::U32(*rows as u32), Arg::U32(*cols as u32)];
            if n_tok > 1 && cols % MM_KC == 0 {
                args.push(Arg::U32(n_tok as u32));
                let mm_tg = if g.caps.simdgroup_matrix { TG } else { MM_PORTABLE_TG };
                c.dispatch(g.pipe(mm), &args, [cdiv(*rows, MM_ROWS), cdiv(n_tok, MM_TOK), 1], [mm_tg, 1, 1]);
            } else {
                for t in 0..n_tok {
                    args[3] = Arg::Buf(x, (x_off + t * cols) * 4);
                    args[4] = Arg::Buf(y, (y_off + t * rows) * 4);
                    c.dispatch(g.pipe(mv), &args, [cdiv(*rows, rpt), 1, 1], [qtg, 1, 1]);
                }
            }
            let (n_runs, ro, co, vo) = *outl;
            if n_runs > 0 {
                // y[t, row] += sum over this row's exceptions of delta * x[t, col]
                c.dispatch(
                    g.pipe("outlier_add"),
                    &[
                        Arg::Buf(buf, ro), Arg::Buf(buf, co), Arg::Buf(buf, vo), Arg::Buf(x, x_off * 4), Arg::Buf(y, y_off * 4),
                        Arg::U32(*rows as u32), Arg::U32(*cols as u32), Arg::U32(n_runs as u32), Arg::U32(n_tok as u32),
                    ],
                    [cdiv(n_runs * n_tok, 64), 1, 1],
                    [64, 1, 1],
                );
            }
        }
        Weight::F16 { buf, rows, cols } => {
            for t in 0..n_tok {
                c.dispatch(
                    g.pipe("mv_f16"),
                    &[Arg::Buf(buf, 0), Arg::Buf(x, (x_off + t * cols) * 4), Arg::Buf(y, (y_off + t * rows) * 4), Arg::U32(*rows as u32), Arg::U32(*cols as u32)],
                    [cdiv(*rows, simdgroups_per_tg(g, "mv_f16")), 1, 1],
                    [TG, 1, 1],
                );
            }
        }
        Weight::F32 { .. } => panic!("matmul on a 1-D tensor"),
    }
}

/// Single-token convenience: y[y_off..] = W · x
pub fn matvec(g: &Gpu, c: &mut Cmd, w: &Weight, x: &Buf, y: &Buf, y_off: usize) {
    matmul(g, c, w, x, 0, y, y_off, 1)
}

/// out[t, :] = embedding row tokens[pos0 + t], t < n_tok
pub fn embed(g: &Gpu, c: &mut Cmd, w: &Weight, tokens: &Buf, pos0: usize, n_tok: usize, out: &Buf) {
    match w {
        Weight::Q { buf, cols, group, cb, sc, w: wo, emb, .. } => {
            let ng = cols / *group as usize;
            c.dispatch(
                g.pipe(emb),
                &[Arg::Buf(buf, *wo), Arg::Buf(buf, *sc), Arg::Buf(buf, *cb), Arg::Buf(tokens, 0), Arg::Buf(out, 0), Arg::U32(*cols as u32), Arg::U32(pos0 as u32)],
                [cdiv(ng, 64), n_tok, 1],
                [64, 1, 1],
            )
        }
        Weight::F16 { buf, cols, .. } => c.dispatch(
            g.pipe("embed_f16"),
            &[Arg::Buf(buf, 0), Arg::Buf(tokens, 0), Arg::Buf(out, 0), Arg::U32(*cols as u32), Arg::U32(pos0 as u32)],
            [cdiv(*cols, TG), n_tok, 1],
            [TG, 1, 1],
        ),
        Weight::F32 { .. } => panic!("embed from 1-D tensor"),
    }
}

/// RMSNorm of `n_tok` rows of length n (element offsets x_off / y_off).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(g: &Gpu, c: &mut Cmd, x: &Buf, x_off: usize, w: &Weight, y: &Buf, y_off: usize, n: usize, eps: f32, n_tok: usize) {
    c.dispatch(
        g.pipe("rmsnorm"),
        &[Arg::Buf(x, x_off * 4), Arg::Buf(w.buf(), 0), Arg::Buf(y, y_off * 4), Arg::U32(n as u32), Arg::F32(eps)],
        [n_tok, 1, 1],
        [TG, 1, 1],
    );
}

/// RoPE on q (in place) and k for tokens at positions pos0.., then write k, v into the KV cache.
/// q has `n_heads` heads; k, v and the cache have `n_kv` heads (grouped-query attention;
/// n_kv == n_heads for plain multi-head attention). Cache rows are n_kv * hd halves.
#[allow(clippy::too_many_arguments)]
pub fn rope_cache(g: &Gpu, c: &mut Cmd, q: &Buf, k: &Buf, v: &Buf, kc: &Buf, vc: &Buf, pos0: usize, n_tok: usize, n_heads: usize, n_kv: usize, hd: usize, theta: f32) {
    assert!(n_kv >= 1 && n_heads % n_kv == 0, "n_heads {n_heads} must be a multiple of n_kv {n_kv}");
    let n = n_tok * n_heads * hd / 2;
    c.dispatch(
        g.pipe("rope_cache"),
        &[
            Arg::Buf(q, 0), Arg::Buf(k, 0), Arg::Buf(v, 0), Arg::Buf(kc, 0), Arg::Buf(vc, 0),
            Arg::U32(pos0 as u32), Arg::U32(n_heads as u32), Arg::U32(hd as u32), Arg::F32(theta), Arg::U32(n_tok as u32),
            Arg::U32(n_kv as u32),
        ],
        [cdiv(n, TG), 1, 1],
        [TG, 1, 1],
    );
}

/// Scratch for split attention (see [`attention`]): partial outputs and (max, sum) per chunk.
pub struct AttnScratch {
    po: Buf,
    pml: Buf,
    max_tok: usize,
    n_heads: usize,
    hd: usize,
}

/// threads per threadgroup / max chunk of the split attention kernels (ATT_TG / ATT_CHUNK_MAX)
const ATT_TG: usize = 128;
const ATT_CHUNK_MAX: usize = 128;
/// most chunks one query token is cut into (bounds the scratch size)
const ATT_MAX_SPLIT: usize = MAX_CTX.div_ceil(ATT_CHUNK_MAX);

impl AttnScratch {
    /// For up to `max_tok` tokens per call. Device memory; tiny if the GPU uses single-pass attention.
    pub fn new(g: &Gpu, n_heads: usize, hd: usize, max_tok: usize) -> AttnScratch {
        Self::sized(g, n_heads, hd, max_tok, g.tune.attn_chunk > 0)
    }

    /// Always big enough for the split kernels (tests run both kinds on any GPU).
    pub fn full(g: &Gpu, n_heads: usize, hd: usize, max_tok: usize) -> AttnScratch {
        Self::sized(g, n_heads, hd, max_tok, true)
    }

    fn sized(g: &Gpu, n_heads: usize, hd: usize, max_tok: usize, split: bool) -> AttnScratch {
        let rows = if split { Self::max_rows(n_heads, max_tok) } else { 1 };
        AttnScratch { po: g.alloc_dev(rows * hd * 4), pml: g.alloc_dev(rows * 2 * 4), max_tok, n_heads, hd }
    }

    fn max_rows(n_heads: usize, max_tok: usize) -> usize {
        max_tok * n_heads * ATT_MAX_SPLIT
    }

    /// Upper bound of the scratch size (for memory plans).
    pub fn max_bytes(n_heads: usize, hd: usize, max_tok: usize) -> usize {
        Self::max_rows(n_heads, max_tok) * (hd + 2) * 4
    }

    pub fn bytes(&self) -> usize {
        self.po.len + self.pml.len
    }
}

/// Causal attention for tokens at positions pos0..pos0+n_tok over the KV cache (`n_kv` cache heads).
/// Uses the split kernels when the device's `Tune::attn_chunk` > 0, else the single-pass kernel.
#[allow(clippy::too_many_arguments)]
pub fn attention(g: &Gpu, c: &mut Cmd, q: &Buf, kc: &Buf, vc: &Buf, out: &Buf, pos0: usize, n_tok: usize, n_heads: usize, n_kv: usize, hd: usize, scratch: &AttnScratch) {
    attention_chunked(g, c, q, kc, vc, out, pos0, n_tok, n_heads, n_kv, hd, scratch, g.tune.attn_chunk)
}

/// [`attention`] with an explicit chunk size (0 = single-pass kernel); for tests and tuning.
#[allow(clippy::too_many_arguments)]
pub fn attention_chunked(g: &Gpu, c: &mut Cmd, q: &Buf, kc: &Buf, vc: &Buf, out: &Buf, pos0: usize, n_tok: usize, n_heads: usize, n_kv: usize, hd: usize, scratch: &AttnScratch, chunk: usize) {
    assert!(pos0 + n_tok <= MAX_CTX, "context {} > MAX_CTX {MAX_CTX}", pos0 + n_tok);
    assert!(n_kv >= 1 && n_heads % n_kv == 0, "n_heads {n_heads} must be a multiple of n_kv {n_kv}");
    if chunk == 0 {
        c.dispatch(
            g.pipe("attention"),
            &[
                Arg::Buf(q, 0), Arg::Buf(kc, 0), Arg::Buf(vc, 0), Arg::Buf(out, 0), Arg::U32(pos0 as u32), Arg::U32(n_heads as u32), Arg::U32(hd as u32),
                Arg::U32(n_kv as u32),
            ],
            [n_heads, n_tok, 1],
            [TG, 1, 1],
        );
        return;
    }
    assert!(n_tok <= scratch.max_tok && n_heads == scratch.n_heads && hd == scratch.hd, "attention scratch too small");
    assert!(scratch.pml.len >= AttnScratch::max_rows(n_heads, scratch.max_tok) * 8, "attention scratch was made for single-pass attention");
    let n_pos = pos0 + n_tok; // the last token attends to this many positions
    let chunk = chunk.max(n_pos.div_ceil(ATT_MAX_SPLIT)).min(ATT_CHUNK_MAX);
    let n_split = n_pos.div_ceil(chunk);
    c.dispatch(
        g.pipe("attn_split"),
        &[
            Arg::Buf(q, 0), Arg::Buf(kc, 0), Arg::Buf(vc, 0), Arg::Buf(&scratch.po, 0), Arg::Buf(&scratch.pml, 0),
            Arg::U32(pos0 as u32), Arg::U32(n_heads as u32), Arg::U32(hd as u32), Arg::U32(n_kv as u32), Arg::U32(chunk as u32), Arg::U32(n_split as u32),
        ],
        [n_heads, n_tok, n_split],
        [ATT_TG, 1, 1],
    );
    c.dispatch(
        g.pipe("attn_combine"),
        &[Arg::Buf(&scratch.po, 0), Arg::Buf(&scratch.pml, 0), Arg::Buf(out, 0), Arg::U32(n_heads as u32), Arg::U32(hd as u32), Arg::U32(n_split as u32)],
        [n_heads, n_tok, 1],
        [ATT_TG, 1, 1],
    );
}

/// y[t, :] += b for n_tok rows of length n (linear-layer bias; `b` is a 1-D f32 weight).
pub fn add_bias(g: &Gpu, c: &mut Cmd, y: &Buf, b: &Weight, n: usize, n_tok: usize) {
    assert_eq!(b.shape().1, n, "bias length");
    let total = n * n_tok;
    c.dispatch(g.pipe("add_bias"), &[Arg::Buf(y, 0), Arg::Buf(b.buf(), 0), Arg::U32(n as u32), Arg::U32(total as u32)], [cdiv(total, TG), 1, 1], [TG, 1, 1]);
}

pub fn silu_mul(g: &Gpu, c: &mut Cmd, gate: &Buf, up: &Buf, n: usize) {
    c.dispatch(g.pipe("silu_mul"), &[Arg::Buf(gate, 0), Arg::Buf(up, 0), Arg::U32(n as u32)], [cdiv(n, TG), 1, 1], [TG, 1, 1]);
}

pub fn add(g: &Gpu, c: &mut Cmd, x: &Buf, y: &Buf, n: usize) {
    c.dispatch(g.pipe("add_inplace"), &[Arg::Buf(x, 0), Arg::Buf(y, 0), Arg::U32(n as u32)], [cdiv(n, TG), 1, 1], [TG, 1, 1]);
}

/// Read `a` once (bandwidth probe).
pub fn bw_read(g: &Gpu, c: &mut Cmd, a: &Buf, out: &Buf) {
    let n4 = a.len / 16;
    c.dispatch(g.pipe("bw_read"), &[Arg::Buf(a, 0), Arg::Buf(out, 0), Arg::U32(n4 as u32)], [4096, 1, 1], [TG, 1, 1]);
}
