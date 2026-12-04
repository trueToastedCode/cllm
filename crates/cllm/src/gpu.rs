//! Thin Metal layer: device, buffers (incl. zero-copy views of the mmap'd model file),
//! compute pipelines (all kernels compiled once from `kernels.metal`), command recording.
#![allow(unused_unsafe)]

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary, MTLResourceOptions, MTLSize,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr::NonNull;

// MTLCreateSystemDefaultDevice needs CoreGraphics linked on macOS.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

pub type Pipeline = ProtocolObject<dyn MTLComputePipelineState>;
const SRC: &str = include_str!("kernels.metal");

/// A GPU-visible buffer in unified memory (CPU can read/write it directly).
pub struct Buf {
    pub raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    pub len: usize,
}

impl Buf {
    pub fn ptr<T>(&self) -> *mut T {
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
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: HashMap<String, Retained<Pipeline>>,
}

impl Default for Gpu {
    fn default() -> Self {
        Self::new()
    }
}

impl Gpu {
    pub fn new() -> Self {
        unsafe {
            let device = MTLCreateSystemDefaultDevice().expect("no Metal device");
            let queue = device.newCommandQueue().expect("command queue");
            let lib = device
                .newLibraryWithSource_options_error(&NSString::from_str(SRC), None)
                .unwrap_or_else(|e| panic!("Metal compile error:\n{}", e.localizedDescription()));
            let mut pipes = HashMap::new();
            for name in lib.functionNames().iter() {
                let f = lib.newFunctionWithName(&name).expect("function");
                let p = device
                    .newComputePipelineStateWithFunction_error(&f)
                    .unwrap_or_else(|e| panic!("pipeline {name}: {}", e.localizedDescription()));
                pipes.insert(name.to_string(), p);
            }
            Self { device, queue, pipes }
        }
    }

    pub fn info(&self) -> String {
        unsafe {
            format!(
                "{} | GPU working-set budget {:.1} GB | max buffer {:.1} GB",
                self.device.name(),
                self.device.recommendedMaxWorkingSetSize() as f64 / 1e9,
                self.device.maxBufferLength() as f64 / 1e9
            )
        }
    }

    pub fn pipe(&self, name: &str) -> &Pipeline {
        self.pipes.get(name).unwrap_or_else(|| panic!("no Metal kernel '{name}'"))
    }

    /// New shared (CPU+GPU) buffer, zero-initialised.
    pub fn alloc(&self, len: usize) -> Buf {
        let raw = unsafe { self.device.newBufferWithLength_options(len.max(16), MTLResourceOptions::StorageModeShared) }
            .expect("Metal alloc failed");
        Buf { raw, len }
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Buf {
        let b = self.alloc(std::mem::size_of_val(data));
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, b.ptr::<u8>(), b.len) };
        b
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
        Buf { raw, len }
    }

    pub fn cmd(&self) -> Cmd {
        unsafe {
            let cb = self.queue.commandBuffer().expect("command buffer");
            let enc = cb.computeCommandEncoder().expect("encoder");
            Cmd { cb, enc, dispatches: 0 }
        }
    }
}

pub enum Arg<'a> {
    Buf(&'a Buf, usize),
    U32(u32),
    F32(f32),
}

/// Records kernel dispatches into one command buffer. Dispatches run in order
/// (serial compute encoder), so each op sees the previous op's output.
pub struct Cmd {
    cb: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    enc: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    pub dispatches: usize,
}

impl Cmd {
    pub fn dispatch(&mut self, p: &Pipeline, args: &[Arg], groups: [usize; 3], threads: [usize; 3]) {
        unsafe {
            self.enc.setComputePipelineState(p);
            for (i, a) in args.iter().enumerate() {
                match a {
                    Arg::Buf(b, off) => self.enc.setBuffer_offset_atIndex(Some(&b.raw), *off, i),
                    Arg::U32(v) => self.enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), 4, i),
                    Arg::F32(v) => self.enc.setBytes_length_atIndex(NonNull::from(v).cast::<c_void>(), 4, i),
                }
            }
            let g = MTLSize { width: groups[0], height: groups[1], depth: groups[2] };
            let t = MTLSize { width: threads[0], height: threads[1], depth: threads[2] };
            self.enc.dispatchThreadgroups_threadsPerThreadgroup(g, t);
        }
        self.dispatches += 1;
    }

    /// Submit and wait. Returns GPU execution time in seconds.
    pub fn finish(self) -> f64 {
        unsafe {
            self.enc.endEncoding();
            self.cb.commit();
            self.cb.waitUntilCompleted();
            if let Some(e) = self.cb.error() {
                panic!("GPU command failed: {}", e.localizedDescription());
            }
            self.cb.GPUEndTime() - self.cb.GPUStartTime()
        }
    }
}
