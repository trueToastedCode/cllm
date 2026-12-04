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

pub const MAGIC: &[u8; 8] = b"CLLMQ001";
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

/// The three parts of a quantised tensor, in blob order.
pub fn q_parts(t: &QTensor) -> [&[u8]; 3] {
    [as_bytes(&t.levels), as_bytes(&t.scales), as_bytes(&t.words)]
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
        self.tensors.get_mut(name).unwrap().q = Some(QMeta {
            bits: t.p.bits,
            group: t.p.group,
            codebook: t.p.codebook,
            cb_off: offs[0],
            scales_off: offs[1],
            words_off: offs[2],
            sqnr_db,
        });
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

    /// Sum of tensor bytes (excluding padding/index).
    pub fn tensor_bytes(&self) -> u64 {
        self.index.tensors.values().map(|e| e.nbytes).sum()
    }
}
