//! GPU operations. Each function records one kernel dispatch into a [`Cmd`].
//! Model programs only talk to this layer (and never to Metal directly).

use crate::format::{pack_parts, q_parts, Entry, ModelFile};
use crate::gpu::{Arg, Buf, Cmd, Gpu};
use crate::quant::QTensor;
use half::f16;

const TG: usize = 256;
const ROWS_PER_TG: usize = TG / 32;
pub const MAX_CTX: usize = 4096;

fn cdiv(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// A weight tensor resident on the GPU (usually a zero-copy view into the model file).
pub enum Weight {
    Q { buf: Buf, rows: usize, cols: usize, bits: u32, group: u32, cb: usize, sc: usize, w: usize, nbytes: usize, mv: String, emb: String },
    F16 { buf: Buf, rows: usize, cols: usize },
    F32 { buf: Buf, len: usize },
}

impl Weight {
    pub fn from_file(gpu: &Gpu, mf: &ModelFile, name: &str) -> Weight {
        let e = mf.entry(name);
        let buf = gpu.wrap(unsafe { mf.mmap.as_ptr().add(e.offset as usize) }, e.padded as usize);
        Self::from_entry(buf, e)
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
                    emb: format!("embed_q_b{}_g{}", q.bits, q.group),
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
        let buf = gpu.upload(&bytes);
        let e = Entry {
            dtype: "q".into(),
            shape: vec![t.rows, t.cols],
            offset: 0,
            nbytes: bytes.len() as u64,
            padded: bytes.len() as u64,
            q: Some(crate::format::QMeta {
                bits: t.p.bits,
                group: t.p.group,
                codebook: t.p.codebook,
                cb_off: offs[0],
                scales_off: offs[1],
                words_off: offs[2],
                sqnr_db: 0.0,
            }),
        };
        Self::from_entry(buf, &e)
    }

    pub fn from_f16(gpu: &Gpu, rows: usize, cols: usize, d: &[f16]) -> Weight {
        Weight::F16 { buf: gpu.upload(d), rows, cols }
    }

    pub fn from_f32(gpu: &Gpu, d: &[f32]) -> Weight {
        Weight::F32 { buf: gpu.upload(d), len: d.len() }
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

/// Rows each simdgroup of the `qmv` kernel computes (must match `qmv_r` in kernels.metal).
pub fn qmv_rows_per_simdgroup(bits: u32, group: u32) -> usize {
    let wpg = (group * bits / 32) as usize;
    if wpg <= 8 {
        4
    } else if wpg <= 16 {
        2
    } else {
        1
    }
}

/// y[y_off..y_off+rows] = W · x
pub fn matvec(g: &Gpu, c: &mut Cmd, w: &Weight, x: &Buf, y: &Buf, y_off: usize) {
    match w {
        Weight::Q { buf, rows, cols, bits, group, cb, sc, w: wo, mv, .. } => c.dispatch(
            g.pipe(mv),
            &[Arg::Buf(buf, *wo), Arg::Buf(buf, *sc), Arg::Buf(buf, *cb), Arg::Buf(x, 0), Arg::Buf(y, y_off * 4), Arg::U32(*rows as u32), Arg::U32(*cols as u32)],
            [cdiv(*rows, ROWS_PER_TG * qmv_rows_per_simdgroup(*bits, *group)), 1, 1],
            [TG, 1, 1],
        ),
        Weight::F16 { buf, rows, cols } => c.dispatch(
            g.pipe("mv_f16"),
            &[Arg::Buf(buf, 0), Arg::Buf(x, 0), Arg::Buf(y, y_off * 4), Arg::U32(*rows as u32), Arg::U32(*cols as u32)],
            [cdiv(*rows, ROWS_PER_TG), 1, 1],
            [TG, 1, 1],
        ),
        Weight::F32 { .. } => panic!("matvec on a 1-D tensor"),
    }
}

/// out = embedding row tokens[pos]
pub fn embed(g: &Gpu, c: &mut Cmd, w: &Weight, tokens: &Buf, pos: usize, out: &Buf) {
    match w {
        Weight::Q { buf, cols, group, cb, sc, w: wo, emb, .. } => {
            let ng = cols / *group as usize;
            c.dispatch(
                g.pipe(emb),
                &[Arg::Buf(buf, *wo), Arg::Buf(buf, *sc), Arg::Buf(buf, *cb), Arg::Buf(tokens, 0), Arg::Buf(out, 0), Arg::U32(*cols as u32), Arg::U32(pos as u32)],
                [cdiv(ng, 64), 1, 1],
                [64, 1, 1],
            )
        }
        Weight::F16 { buf, cols, .. } => c.dispatch(
            g.pipe("embed_f16"),
            &[Arg::Buf(buf, 0), Arg::Buf(tokens, 0), Arg::Buf(out, 0), Arg::U32(*cols as u32), Arg::U32(pos as u32)],
            [cdiv(*cols, TG), 1, 1],
            [TG, 1, 1],
        ),
        Weight::F32 { .. } => panic!("embed from 1-D tensor"),
    }
}

pub fn rmsnorm(g: &Gpu, c: &mut Cmd, x: &Buf, w: &Weight, y: &Buf, n: usize, eps: f32) {
    c.dispatch(g.pipe("rmsnorm"), &[Arg::Buf(x, 0), Arg::Buf(w.buf(), 0), Arg::Buf(y, 0), Arg::U32(n as u32), Arg::F32(eps)], [1, 1, 1], [TG, 1, 1]);
}

/// RoPE on q (in place) and k, then write k, v into the KV cache at `pos`.
#[allow(clippy::too_many_arguments)]
pub fn rope_cache(g: &Gpu, c: &mut Cmd, q: &Buf, k: &Buf, v: &Buf, kc: &Buf, vc: &Buf, pos: usize, n_heads: usize, hd: usize, theta: f32) {
    let n = n_heads * hd / 2;
    c.dispatch(
        g.pipe("rope_cache"),
        &[Arg::Buf(q, 0), Arg::Buf(k, 0), Arg::Buf(v, 0), Arg::Buf(kc, 0), Arg::Buf(vc, 0), Arg::U32(pos as u32), Arg::U32(n_heads as u32), Arg::U32(hd as u32), Arg::F32(theta)],
        [cdiv(n, TG), 1, 1],
        [TG, 1, 1],
    );
}

#[allow(clippy::too_many_arguments)]
pub fn attention(g: &Gpu, c: &mut Cmd, q: &Buf, kc: &Buf, vc: &Buf, out: &Buf, n_pos: usize, n_heads: usize, hd: usize) {
    assert!(n_pos <= MAX_CTX, "context {n_pos} > MAX_CTX {MAX_CTX}");
    c.dispatch(
        g.pipe("attention"),
        &[Arg::Buf(q, 0), Arg::Buf(kc, 0), Arg::Buf(vc, 0), Arg::Buf(out, 0), Arg::U32(n_pos as u32), Arg::U32(n_heads as u32), Arg::U32(hd as u32)],
        [n_heads, 1, 1],
        [TG, 1, 1],
    );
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
