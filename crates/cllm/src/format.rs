//! The `.cq` model file: everything a model program needs in one mmap-able file.
//!
//! ```text
//! [0..32)    magic "CLLMQ001" | u64 index offset | u64 index length | pad
//! [16 KiB..) tensor blobs, each starting on a 16 KiB boundary (Apple Silicon page size) and
//!            padded to a multiple of it, so every blob can be handed to Metal zero-copy
//! [end]      JSON index: model config, tokenizer, metadata, tensor table
//! ```
//!
//! A quantised tensor's blob holds `[codebook f16][scales f16][packed words u32]`,
//! each part 64-byte aligned; offsets are stored in the index.

use crate::quant::{Codebook, QTensor};
use half::f16;
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};

pub const MAGIC: &[u8; 8] = b"CLLMQ002"; // 002: bit-planar code packing
pub const ALIGN: u64 = 16384;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QMeta {
    pub bits: u32,
    pub group: u32,
    pub codebook: Codebook,
    pub cb_off: u64,
    pub scales_off: u64,
    pub words_off: u64,
    pub sqnr_db: f64,
    /// sparse exact corrections (super weights): [row,start,end) runs, cols, f32 deltas
    #[serde(default)]
    pub n_outliers: u64,
    #[serde(default)]
    pub n_runs: u64,
    #[serde(default)]
    pub runs_off: u64,
    #[serde(default)]
    pub ocols_off: u64,
    #[serde(default)]
    pub ovals_off: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    /// "f32" | "f16" | "q"
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    pub padded: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub q: Option<QMeta>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Index {
    pub config: serde_json::Value,
    pub tokenizer: serde_json::Value,
    pub meta: serde_json::Value,
    pub tensors: BTreeMap<String, Entry>,
}

pub fn as_bytes<T: Copy>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

pub fn cast<T: Copy>(b: &[u8]) -> &[T] {
    assert_eq!(b.as_ptr() as usize % std::mem::align_of::<T>(), 0);
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const T, b.len() / std::mem::size_of::<T>()) }
}

/// Lay parts out back to back, each 64-byte aligned. Returns (bytes, part offsets).
pub fn pack_parts(parts: &[&[u8]]) -> (Vec<u8>, Vec<u64>) {
    let mut out = Vec::with_capacity(parts.iter().map(|p| p.len() + 64).sum());
    let mut offs = Vec::new();
    for p in parts {
        out.resize(out.len().div_ceil(64) * 64, 0);
        offs.push(out.len() as u64);
        out.extend_from_slice(p);
    }
    (out, offs)
}

/// The parts of a quantised tensor, in blob order.
pub fn q_parts(t: &QTensor) -> [&[u8]; 6] {
    let o = &t.outliers;
    [as_bytes(&t.levels), as_bytes(&t.scales), as_bytes(&t.words), as_bytes(&o.runs), as_bytes(&o.cols), as_bytes(&o.vals)]
}

/// Index metadata for a quantised tensor whose parts were laid out at `offs`.
pub fn q_meta(t: &QTensor, offs: &[u64], sqnr_db: f64) -> QMeta {
    QMeta {
        bits: t.p.bits,
        group: t.p.group,
        codebook: t.p.codebook,
        cb_off: offs[0],
        scales_off: offs[1],
        words_off: offs[2],
        sqnr_db,
        n_outliers: t.outliers.len() as u64,
        n_runs: t.outliers.n_runs() as u64,
        runs_off: offs[3],
        ocols_off: offs[4],
        ovals_off: offs[5],
    }
}

pub struct Writer {
    f: BufWriter<File>,
    pos: u64,
    tensors: BTreeMap<String, Entry>,
}

impl Writer {
    pub fn create(path: &str) -> io::Result<Self> {
        let mut f = BufWriter::with_capacity(1 << 22, File::create(path)?);
        f.write_all(&vec![0u8; ALIGN as usize])?;
        Ok(Self { f, pos: ALIGN, tensors: BTreeMap::new() })
    }

    fn pad_to(&mut self, a: u64) -> io::Result<()> {
        let p = self.pos.div_ceil(a) * a;
        self.f.write_all(&vec![0u8; (p - self.pos) as usize])?;
        self.pos = p;
        Ok(())
    }

    fn blob(&mut self, name: &str, dtype: &str, shape: Vec<usize>, parts: &[&[u8]]) -> io::Result<Vec<u64>> {
        self.pad_to(ALIGN)?;
        let (bytes, offs) = pack_parts(parts);
        let offset = self.pos;
        self.f.write_all(&bytes)?;
        self.pos += bytes.len() as u64;
        self.pad_to(ALIGN)?;
        let e = Entry {
            dtype: dtype.into(),
            shape,
            offset,
            nbytes: bytes.len() as u64,
            padded: self.pos - offset,
            q: None,
        };
        self.tensors.insert(name.into(), e);
        Ok(offs)
    }

    pub fn add_f32(&mut self, name: &str, shape: Vec<usize>, d: &[f32]) -> io::Result<()> {
        self.blob(name, "f32", shape, &[as_bytes(d)]).map(|_| ())
    }

    pub fn add_f16(&mut self, name: &str, shape: Vec<usize>, d: &[f16]) -> io::Result<()> {
        self.blob(name, "f16", shape, &[as_bytes(d)]).map(|_| ())
    }

    pub fn add_q(&mut self, name: &str, t: &QTensor, sqnr_db: f64) -> io::Result<()> {
        let offs = self.blob(name, "q", vec![t.rows, t.cols], &q_parts(t))?;
        self.tensors.get_mut(name).unwrap().q = Some(q_meta(t, &offs, sqnr_db));
        Ok(())
    }

    /// Write the index and patch the header. Returns the file size.
    pub fn finish(mut self, config: serde_json::Value, tokenizer: serde_json::Value, meta: serde_json::Value) -> io::Result<u64> {
        self.pad_to(ALIGN)?;
        let tensors = std::mem::take(&mut self.tensors);
        let js = serde_json::to_vec(&Index { config, tokenizer, meta, tensors }).map_err(io::Error::other)?;
        let off = self.pos;
        self.f.write_all(&js)?;
        self.pos += js.len() as u64;
        self.pad_to(ALIGN)?;
        let size = self.pos;
        let mut f = self.f.into_inner().map_err(|e| e.into_error())?;
        f.seek(SeekFrom::Start(0))?;
        f.write_all(MAGIC)?;
        f.write_all(&off.to_le_bytes())?;
        f.write_all(&(js.len() as u64).to_le_bytes())?;
        f.sync_all()?;
        Ok(size)
    }
}

/// A `.cq` file opened with mmap. Tensor data is never copied.
pub struct ModelFile {
    pub mmap: Mmap,
    pub index: Index,
    pub path: String,
}

impl ModelFile {
    pub fn open(path: &str) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| format!("{path}: {e}"))?;
        let mmap = unsafe { Mmap::map(&f) }.map_err(|e| format!("mmap {path}: {e}"))?;
        if mmap.len() >= 8 && &mmap[0..7] == b"CLLMQ00" && &mmap[0..8] != MAGIC {
            return Err(format!("{path}: older .cq format version {} — re-convert it with tools/convert.sh", mmap[7] as char));
        }
        if mmap.len() < 32 || &mmap[0..8] != MAGIC {
            return Err(format!("{path}: not a .cq file"));
        }
        let off = u64::from_le_bytes(mmap[8..16].try_into().unwrap()) as usize;
        let len = u64::from_le_bytes(mmap[16..24].try_into().unwrap()) as usize;
        let index: Index = serde_json::from_slice(&mmap[off..off + len]).map_err(|e| format!("index: {e}"))?;
        Ok(Self { mmap, index, path: path.into() })
    }

    pub fn entry(&self, name: &str) -> &Entry {
        self.index.tensors.get(name).unwrap_or_else(|| panic!("tensor '{name}' not in {}", self.path))
    }

    pub fn blob(&self, e: &Entry) -> &[u8] {
        &self.mmap[e.offset as usize..(e.offset + e.nbytes) as usize]
    }

    pub fn file_bytes(&self) -> u64 {
        self.mmap.len() as u64
    }

    /// Decode rows [r0, r1) of a 2-D tensor to f32 on the CPU (reference path for checks).
    pub fn decode_rows(&self, name: &str, r0: usize, r1: usize) -> Vec<f32> {
        let e = self.entry(name);
        let b = self.blob(e);
        let cols = e.shape[1];
        match (e.dtype.as_str(), &e.q) {
            ("f16", _) => cast::<f16>(b)[r0 * cols..r1 * cols].iter().map(|v| v.to_f32()).collect(),
            ("f32", _) => cast::<f32>(b)[r0 * cols..r1 * cols].to_vec(),
            ("q", Some(q)) => {
                let (g, bits) = (q.group as usize, q.bits);
                let (ng, wpg) = (cols / g, g * bits as usize / 32);
                let levels: Vec<f32> = cast::<f16>(&b[q.cb_off as usize..q.cb_off as usize + (2usize << (bits - 1)) * 2]).iter().map(|v| v.to_f32()).collect();
                let scales = cast::<f16>(&b[q.scales_off as usize..]);
                let words = cast::<u32>(&b[q.words_off as usize..]);
                let runs = &cast::<u32>(&b[q.runs_off as usize..])[..q.n_runs as usize * 3];
                let ocols = &cast::<u32>(&b[q.ocols_off as usize..])[..q.n_outliers as usize];
                let ovals = &cast::<f32>(&b[q.ovals_off as usize..])[..q.n_outliers as usize];
                let mut out = vec![0f32; (r1 - r0) * cols];
                for (i, r) in (r0..r1).enumerate() {
                    let row = &mut out[i * cols..(i + 1) * cols];
                    crate::quant::decode_row(&levels, &scales[r * ng..(r + 1) * ng], &words[r * ng * wpg..(r + 1) * ng * wpg], bits, g, row);
                    crate::quant::Outliers::apply_row(runs, ocols, ovals, r, row);
                }
                out
            }
            (d, _) => panic!("cannot decode dtype {d}"),
        }
    }

    /// Sum of tensor bytes (excluding padding/index).
    pub fn tensor_bytes(&self) -> u64 {
        self.index.tensors.values().map(|e| e.nbytes).sum()
    }
}
