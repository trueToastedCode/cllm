//! cllm — a small, from-scratch toolkit for building *model-specific* LLM programs.
//!
//! The framework knows nothing about any particular architecture. It provides:
//! - [`quant`]: our compressed weight format (per-group scale + codebook indices) and its encoder
//! - [`format`]: the `.cq` model file (page-aligned blobs, mmap'd, wrapped zero-copy for the GPU)
//! - [`gpu`]: a thin Metal layer (device capabilities, buffers, pipelines, command recording)
//! - [`mem`]: memory planner (what goes into GPU memory vs the device budget)
//! - [`ops`]: GPU operations (compressed mat×vec, norms, RoPE, attention, …) built on Metal kernels
//! - [`tokenizer`] (SentencePiece, LLaMA 1/2), [`bpe`] (byte-level BPE, Qwen2 ...), [`sampler`]: text in / text out
//! - [`cpu`]: slow reference implementations used to test the GPU kernels
//! - [`bench`]: measurement helpers and the results log
//!
//! A model program (e.g. `models/llama`) wires these together in the order its architecture needs.

pub mod bench;
pub mod bpe;
pub mod cpu;
pub mod format;
pub mod gpu;
pub mod mem;
pub mod ops;
pub mod quant;
pub mod sampler;
pub mod tokenizer;
