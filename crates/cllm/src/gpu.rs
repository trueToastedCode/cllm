//! Thin Metal layer: device + capabilities, buffers (zero-copy views of the mmap'd model file on
//! unified memory, VRAM copies on discrete GPUs), compute pipelines (all kernels compiled once from
//! `kernels.metal`, specialised by preprocessor macros for what the GPU supports), command recording.
#![allow(unused_unsafe)]

use objc2::rc::Retained;
use objc2::runtime::{NSObject, ProtocolObject};
use objc2_foundation::{NSDictionary, NSString};
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLGPUFamily, MTLLibrary,
    MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

// MTLCreateSystemDefaultDevice needs CoreGraphics linked on macOS.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

pub type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;
const SRC: &str = include_str!("kernels.metal");

/// What the GPU can do; decides how kernels are compiled and where buffers live.
/// Everything here is detected at runtime (never by compile-time target).
#[derive(Clone, Debug)]
pub struct Caps {
    pub name: String,
    /// Apple GPU family 7+ (M1 and later): simdgroup_matrix (8x8 MMA) for the prefill GEMM.
    pub simdgroup_matrix: bool,
    /// Apple-family GPU (always 32 threads per simdgroup).
    pub apple: bool,
    /// CPU and GPU share memory (Apple Silicon). false = discrete GPU with its own VRAM.
    pub unified: bool,
    /// Recommended GPU working-set budget in bytes.
    pub budget: u64,
    pub max_buffer: u64,
    pub max_tg_mem: usize,
}

/// Per-device kernel parameters. Passed to the kernels as preprocessor macros AND used by the
/// host for dispatch geometry, so both sides always agree. Apple GPUs keep the values the
/// kernels were developed with; override with CLLM_TUNE="qmv_rmax=2,qmv_tg=128,qmv_unroll=4,attn_chunk=64".
#[derive(Clone, Debug, PartialEq)]
pub struct Tune {
    /// max rows per simdgroup in the decode mat x vec (actual: min(this, 4/2/1 by format))
    pub qmv_rmax: usize,
    /// threads per threadgroup of the decode mat x vec
    pub qmv_tg: usize,
    /// unroll factor of the decode mat x vec inner loop (0 = full). Must stay <= 16 on AMD
    /// (the macOS 15 AMD compiler miscompiles the fully unrolled 4-row G=128 case).
    pub qmv_unroll: usize,
    /// attention: positions per chunk of the split ("flash-decoding") kernels, 0 = single-pass
    /// kernel (one threadgroup per head and token). Not a kernel macro: a dispatch argument.
    pub attn_chunk: usize,
}

impl Tune {
    fn for_device(caps: &Caps) -> Tune {
        // Apple: the values the kernels were tuned with on M1. Others: measured on an RX 5700 XT
        // (q3 13B decode 16.6 -> 28.5 tok/s; see README "Hackintosh / AMD GPUs").
        let mut t = if caps.apple {
            Tune { qmv_rmax: 4, qmv_tg: 256, qmv_unroll: 0, attn_chunk: 0 }
        } else {
            Tune { qmv_rmax: 2, qmv_tg: 64, qmv_unroll: 8, attn_chunk: 32 }
        };
        if let Ok(s) = std::env::var("CLLM_TUNE") {
            for kv in s.split(',').filter(|s| !s.is_empty()) {
                let (k, v) = kv.split_once('=').unwrap_or_else(|| panic!("CLLM_TUNE: expected name=value, got '{kv}'"));
                let v: usize = v.trim().parse().unwrap_or_else(|_| panic!("CLLM_TUNE: bad value in '{kv}'"));
                match k.trim() {
                    "qmv_rmax" => t.qmv_rmax = v,
                    "qmv_tg" => t.qmv_tg = v,
                    "qmv_unroll" => t.qmv_unroll = v,
                    "attn_chunk" => t.attn_chunk = v,
                    k => panic!("CLLM_TUNE: unknown parameter '{k}' (qmv_rmax, qmv_tg, qmv_unroll, attn_chunk)"),
                }
            }
        }
        assert!([1, 2, 4].contains(&t.qmv_rmax), "qmv_rmax must be 1, 2 or 4");
        assert!(t.qmv_tg.is_power_of_two() && (64..=1024).contains(&t.qmv_tg), "qmv_tg must be a power of two in 64..=1024");
        assert!(t.attn_chunk <= 128, "attn_chunk must be 0 (single pass) or 1..=128");
        t
    }
}

/// A Metal buffer. `cpu` = CPU-visible (Shared storage); device-only buffers (Private storage,
/// in VRAM on discrete GPUs) cannot be read or written by the CPU.
pub struct Buf {
    pub raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len: usize,
    pub cpu: bool,
}

impl Buf {
    pub fn ptr<T>(&self) -> *mut T {
        assert!(self.cpu, "CPU access to a device-only (VRAM) buffer");
        unsafe { self.raw.contents().as_ptr() as *mut T }
    }
    pub fn slice<T>(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr(), self.len / std::mem::size_of::<T>()) }
    }
    /// Caller must ensure the GPU is not using the buffer.
    #[allow(clippy::mut_from_ref)]
    pub fn slice_mut<T>(&self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.len / std::mem::size_of::<T>()) }
    }
}

pub struct Gpu {
    pub device: Retained<ProtocolObject<dyn MTLDevice>>,
    pub caps: Caps,
    pub tune: Tune,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    /// pipeline + its SIMD width (threads per simdgroup)
    pipes: HashMap<String, (Retained<Pipeline>, usize)>,
    /// fixed SIMD width the kernels were compiled for (0 = read at runtime per pipeline)
    simd_w: usize,
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

fn env_flag(k: &str) -> bool {
    std::env::var(k).map(|v| !v.is_empty() && v != "0").unwrap_or(false)
}

impl Gpu {
    pub fn new() -> Self {
        unsafe {
            let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
            let queue = device.newCommandQueue().expect("command queue");
            let apple = device.supportsFamily(MTLGPUFamily::Apple1);
            let portable = env_flag("CLLM_PORTABLE");
            let caps = Caps {
                name: device.name().to_string(),
                // CLLM_PORTABLE=1 forces the portable kernels (to test them on Apple GPUs)
                simdgroup_matrix: device.supportsFamily(MTLGPUFamily::Apple7) && !portable,
                apple,
                unified: device.hasUnifiedMemory(),
                budget: device.recommendedMaxWorkingSetSize(),
                max_buffer: device.maxBufferLength() as u64,
                max_tg_mem: device.maxThreadgroupMemoryLength(),
            };
            // Apple GPUs are 32 wide: compile it in as a constant (same code as always).
            // Others (AMD: 32 or 64, Intel: 8-32) read the width at runtime.
            let simd_w = if apple && !portable { 32 } else { 0 };
            let tune = Tune::for_device(&caps);
            let mut macros = vec![
                ("QMV_RMAX".to_string(), format!("{}u", tune.qmv_rmax)),
                ("QMV_TG".to_string(), format!("{}u", tune.qmv_tg)),
                ("QMV_UNROLL_N".to_string(), tune.qmv_unroll.to_string()),
                ("CLLM_SIMDGROUP_MATRIX".to_string(), if caps.simdgroup_matrix { "1" } else { "0" }.to_string()),
                ("SIMD_W".to_string(), format!("{simd_w}u")),
                ("CLLM_APPLE".to_string(), if apple { "1" } else { "0" }.to_string()),
            ];
            // experiments / tuning: CLLM_MSL_DEFINES="NAME=VALUE,NAME2=VALUE2"
            if let Ok(s) = std::env::var("CLLM_MSL_DEFINES") {
                for kv in s.split(',').filter(|s| !s.is_empty()) {
                    let (k, v) = kv.split_once('=').unwrap_or((kv, "1"));
                    macros.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            let keys: Vec<Retained<NSString>> = macros.iter().map(|(k, _)| NSString::from_str(k)).collect();
            let vals: Vec<Retained<NSString>> = macros.iter().map(|(_, v)| NSString::from_str(v)).collect();
            let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
            let val_refs: Vec<&NSObject> = vals.iter().map(|v| &***v).collect();
            let dict: Retained<NSDictionary<NSString, NSObject>> = NSDictionary::from_slices(&key_refs, &val_refs);
            let opts = MTLCompileOptions::new();
            opts.setPreprocessorMacros(Some(&dict));
            let lib = device
                .newLibraryWithSource_options_error(&NSString::from_str(SRC), Some(&opts))
                .unwrap_or_else(|e| panic!("Metal compile error:\n{}", e.localizedDescription()));
            let mut pipes = HashMap::new();
            for name in lib.functionNames().iter() {
                let f = lib.newFunctionWithName(&name).expect("function");
                let p = device
                    .newComputePipelineStateWithFunction_error(&f)
                    .unwrap_or_else(|e| panic!("pipeline {name} on {}: {}", caps.name, e.localizedDescription()));
                let w = p.threadExecutionWidth();
                if simd_w != 0 {
                    assert_eq!(w, simd_w, "pipeline {name}: SIMD width {w} != compiled-in {simd_w}");
                }
                pipes.insert(name.to_string(), (p, w));
            }
            Self { device, caps, tune, queue, pipes, simd_w }
        }
    }

    pub fn info(&self) -> String {
        let c = &self.caps;
        format!(
            "{} | {} | GPU working-set budget {:.1} GB | max buffer {:.1} GB | simd width {} | prefill GEMM: {}",
            c.name,
            if c.unified { "unified memory" } else { "discrete VRAM" },
            c.budget as f64 / 1e9,
            c.max_buffer as f64 / 1e9,
            self.simd_widths(),
            if c.simdgroup_matrix { "simdgroup-matrix" } else { "portable tiled" },
        )
    }

    /// Distinct SIMD widths of all pipelines (normally a single number).
    pub fn simd_widths(&self) -> String {
        let mut w: Vec<usize> = self.pipes.values().map(|p| p.1).collect();
        w.sort();
        w.dedup();
        w.iter().map(|x| x.to_string()).collect::<Vec<_>>().join("/")
    }

    pub fn pipe(&self, name: &str) -> &Pipeline {
        &self.pipes.get(name).unwrap_or_else(|| panic!("no Metal kernel '{name}'")).0
    }

    /// Threads per simdgroup for this kernel (host-side twin of [[threads_per_simdgroup]]).
    pub fn simd_width(&self, name: &str) -> usize {
        if self.simd_w != 0 {
            return self.simd_w;
        }
        self.pipes.get(name).unwrap_or_else(|| panic!("no Metal kernel '{name}'")).1
    }

    fn new_buf(&self, len: usize, opts: MTLResourceOptions) -> Retained<ProtocolObject<dyn MTLBuffer>> {
        self.device
            .newBufferWithLength_options(len.max(16), opts)
            .unwrap_or_else(|| panic!("Metal alloc of {:.2} GB failed", len as f64 / 1e9))
    }

    /// New CPU-visible (shared) buffer, zero-initialised. For data the CPU reads or writes
    /// (token ids, logits, test inputs/outputs).
    pub fn alloc(&self, len: usize) -> Buf {
        Buf { raw: self.new_buf(len, MTLResourceOptions::StorageModeShared), len, cpu: true }
    }

    /// New buffer only the GPU touches (activations, KV cache): VRAM (private) on discrete GPUs,
    /// a plain shared buffer on unified memory. Zero-initialised.
    pub fn alloc_dev(&self, len: usize) -> Buf {
        if self.caps.unified {
            return self.alloc(len);
        }
        let b = Buf { raw: self.new_buf(len, MTLResourceOptions::StorageModePrivate), len, cpu: false };
        let mut c = self.cmd();
        c.fill_zero(&b);
        c.finish();
        b
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Buf {
        let b = self.alloc(std::mem::size_of_val(data));
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.ptr::<u8>(), b.len) };
        b
    }

    /// Upload read-only data (weights) to where the GPU reads it fastest: VRAM on discrete GPUs.
    pub fn upload_dev<T: Copy>(&self, data: &[T]) -> Buf {
        let src = self.upload(data);
        if self.caps.unified {
            return src;
        }
        let dst = Buf { raw: self.new_buf(src.len, MTLResourceOptions::StorageModePrivate), len: src.len, cpu: false };
        let mut c = self.cmd();
        c.copy(&src, 0, &dst, 0, src.len);
        c.finish();
        dst
    }

    /// Wrap existing page-aligned memory (e.g. a slice of the mmap'd model file) without copying.
    /// `len` must be a multiple of the page size. The memory must outlive the buffer.
    pub fn wrap(&self, ptr: *const u8, len: usize) -> Buf {
        let raw = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                NonNull::new(ptr as *mut c_void).unwrap(),
                len,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .expect("newBufferWithBytesNoCopy failed (alignment?)");
        Buf { raw, len, cpu: true }
    }

    pub fn cmd(&self) -> Cmd {
        let cb = self.queue.commandBuffer().expect("command buffer");
        Cmd { cb, enc: Enc::None, dispatches: 0 }
    }
}

/// Copies page-aligned host memory (the mmap'd file) into VRAM buffers, in batches.
/// Each source range is wrapped zero-copy and blitted; one command buffer per ~1 GB.
pub struct Uploader<'a> {
    gpu: &'a Gpu,
    cmd: Option<Cmd>,
    pending: Vec<Buf>,
    pending_bytes: usize,
    pub total: usize,
}

impl<'a> Uploader<'a> {
    pub fn new(gpu: &'a Gpu) -> Self {
        Uploader { gpu, cmd: None, pending: Vec::new(), pending_bytes: 0, total: 0 }
    }

    /// Returns a VRAM buffer that will hold `len` bytes from `ptr` once [`Uploader::finish`] ran.
    pub fn upload(&mut self, ptr: *const u8, len: usize) -> Buf {
        let src = self.gpu.wrap(ptr, len);
        let dst = Buf { raw: self.gpu.new_buf(len, MTLResourceOptions::StorageModePrivate), len, cpu: false };
        self.cmd.get_or_insert_with(|| self.gpu.cmd()).copy(&src, 0, &dst, 0, len);
        self.pending.push(src);
        self.pending_bytes += len;
        self.total += len;
        if self.pending_bytes >= 1 << 30 {
            self.flush();
        }
        dst
    }

    fn flush(&mut self) {
        if let Some(c) = self.cmd.take() {
            c.finish();
        }
        self.pending.clear();
        self.pending_bytes = 0;
    }

    pub fn finish(mut self) -> usize {
        self.flush();
        self.total
    }
}

pub enum Arg<'a> {
    Buf(&'a Buf, usize),
    U32(u32),
    F32(f32),
}

enum Enc {
    None,
    Compute(Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>),
    Blit(Retained<ProtocolObject<dyn MTLBlitCommandEncoder>>),
}

/// Records kernel dispatches into one command buffer. Dispatches run in order
/// (serial compute encoder), so each op sees the previous op's output.
pub struct Cmd {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Enc,
    pub dispatches: usize,
}

impl Cmd {
    fn end(&mut self) {
        match std::mem::replace(&mut self.enc, Enc::None) {
            Enc::Compute(e) => e.endEncoding(),
            Enc::Blit(e) => e.endEncoding(),
            Enc::None => {}
        }
    }

    fn compute(&mut self) -> &ProtocolObject<dyn MTLComputeCommandEncoder> {
        if !matches!(self.enc, Enc::Compute(_)) {
            self.end();
            self.enc = Enc::Compute(self.cb.computeCommandEncoder().expect("encoder"));
        }
        match &self.enc {
            Enc::Compute(e) => e,
            _ => unreachable!(),
        }
    }

    fn blit(&mut self) -> &ProtocolObject<dyn MTLBlitCommandEncoder> {
        if !matches!(self.enc, Enc::Blit(_)) {
            self.end();
            self.enc = Enc::Blit(self.cb.blitCommandEncoder().expect("blit encoder"));
        }
        match &self.enc {
            Enc::Blit(e) => e,
            _ => unreachable!(),
        }
    }

    pub fn dispatch(&mut self, p: &Pipeline, args: &[Arg], groups: [usize; 3], threads: [usize; 3]) {
        let enc = self.compute();
        unsafe {
            enc.setComputePipelineState(p);
            for (i, a) in args.iter().enumerate() {
                match a {
                    Arg::Buf(b, off) => enc.setBuffer_offset_atIndex(Some(&b.raw), *off, i),
                    Arg::U32(v) => enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), 4, i),
                    Arg::F32(v) => enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), 4, i),
                }
            }
            let g = MTLSize { width: groups[0], height: groups[1], depth: groups[2] };
            let t = MTLSize { width: threads[0], height: threads[1], depth: threads[2] };
            enc.dispatchThreadgroups_threadsPerThreadgroup(g, t);
        }
        self.dispatches += 1;
    }

    /// GPU-side copy (works for any storage mode).
    pub fn copy(&mut self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, len: usize) {
        let enc = self.blit();
        unsafe { enc.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(&src.raw, src_off, &dst.raw, dst_off, len) };
    }

    pub fn fill_zero(&mut self, b: &Buf) {
        let len = b.raw.length();
        let enc = self.blit();
        enc.fillBuffer_range_value(&b.raw, objc2_foundation::NSRange::new(0, len), 0);
    }

    /// Submit and wait. Returns GPU execution time in seconds.
    pub fn finish(mut self) -> f64 {
        self.end();
        self.cb.commit();
        self.cb.waitUntilCompleted();
        if let Some(e) = self.cb.error() {
            panic!("GPU command failed: {}", e.localizedDescription());
        }
        unsafe { self.cb.GPUEndTime() - self.cb.GPUStartTime() }
    }
}
