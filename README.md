# claude-llm

A from-scratch toolkit for **model-specific LLM programs** on Apple Silicon, with our own
compressed weight format. Rust + Metal, no ML framework at runtime.

- `crates/cllm` — **the framework** (grows over time, reused by every model program)
  - `quant.rs` — our number format: per-group fp16 scale + 2–8-bit index into a learned codebook
  - `format.rs` — the `.cq` model file (16 KiB-aligned blobs → mmap → zero-copy Metal buffers)
  - `gpu.rs` — thin Metal layer (objc2-metal), `kernels.metal` — all GPU kernels
  - `ops.rs` — GPU ops: compressed mat×vec, embedding, RMSNorm, RoPE+KV cache, attention, SwiGLU…
  - `tokenizer.rs`, `sampler.rs`, `cpu.rs` (reference ops for tests), `bench.rs` (results log)
- `crates/cllm-convert` — compresses a checkpoint into a `.cq` file and prints a compression report
- `models/llama` — **the model program**: runs exactly one architecture (LLaMA 1/2, Vicuna, LLaVA's LM)
- `tools/` — Python side: exporter, Hugging Face reference, verification, independent `.cq` decoder, report

## Setup (once)

```sh
cargo build --release
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install torch numpy transformers sentencepiece protobuf safetensors
```

## Convert a model (Hugging Face checkpoint → .cq)

```sh
HF=~/.cache/huggingface/hub/models--liuhaotian--llava-v1.5-13b
tools/convert.sh $HF work/llava13b-q4.cq --bits 4 --head-bits 6          # 26 GB -> 7.0 GB, ~4 min
tools/convert.sh $HF work/llava13b-L4-f16.cq --layers 4 --dense           # small exact model for checks
```

Options: `--bits 2..8` (transformer layers), `--head-bits` (embedding + lm_head), `--group 32|64|128`,
`--codebook km|nf|uniform`, `--dense` (plain fp16), `--layers N` (truncate).

## Run

```sh
target/release/cllm-llama run -m work/llava13b-q4.cq -p "Why is the sky blue?" -n 200
target/release/cllm-llama run -m work/llava13b-q4.cq -p "Once upon a time" --raw --temp 0.7
target/release/cllm-llama info -m work/llava13b-q4.cq
```

`run` wraps the prompt in the Vicuna chat template (use `--raw` to disable) and prints speed stats.

## Measure

| what | command |
|---|---|
| kernel correctness (every GPU op vs CPU reference) | `cargo test --release -p cllm` |
| speed: bandwidth roofline, per-kernel GB/s, decode tok/s | `target/release/cllm-llama bench -m work/llava13b-q4.cq` |
| exactness vs Hugging Face (uncompressed, 4 layers) | `.venv/bin/python tools/verify.py --hf $HF --model work/llava13b-L4-f16.cq --layers 4` |
| quality vs Hugging Face (full model, compressed) | `.venv/bin/python tools/verify.py --hf $HF --model work/llava13b-q4.cq --split` |
| everything measured so far | `.venv/bin/python tools/report.py` |

Every convert / bench / run / verify appends a JSON line (with git revision) to `results/history.jsonl`.

**How verification works.** `tools/reference.py` runs Hugging Face transformers' own
`LlamaDecoderLayer`, `LlamaRMSNorm` and `LlamaRotaryEmbedding` in float32 on the CPU, streaming one
layer's weights at a time (so the 26 GB model works on 16 GB). With `--split`, it also runs those same
modules on our *decompressed* weights (decoded by `tools/cq.py`, an independent NumPy decoder), which
separates **engine error** (our Metal code vs transformers on identical weights) from
**compression error** (the cost of the number format).
