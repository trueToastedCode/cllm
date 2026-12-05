# claude-llm

A from-scratch toolkit for **model-specific LLM programs** on Apple Silicon, with our own
compressed weight format. Rust + Metal, no ML framework at runtime.

- `crates/cllm` — **the framework** (grows over time, reused by every model program)
  - `quant.rs` — our number format: per-group fp16 scale + 2–8-bit index into a learned codebook,
    bit-planar packing, sparse exact exceptions, activation-aware encoder
  - `format.rs` — the `.cq` model file (16 KiB-aligned blobs → mmap → zero-copy Metal buffers)
  - `gpu.rs` — thin Metal layer (objc2-metal); `kernels.metal` — all GPU kernels
  - `ops.rs` — GPU ops: compressed mat×vec (decode) and mat×mat (prefill), exceptions, embedding,
    RMSNorm, RoPE + KV cache, causal attention, SwiGLU, residual add
  - `tokenizer.rs`, `sampler.rs`, `cpu.rs` (reference ops for tests), `bench.rs` (results log)
- `crates/cllm-convert` — compresses a checkpoint into a `.cq` file and prints a compression report
- `models/llama` — **the model program**: runs exactly one architecture (LLaMA 1/2, Vicuna, LLaVA's LM)
- `tools/` — Python side: exporter, calibration, Hugging Face reference, verification,
  independent `.cq` decoder (`cq.py`), outlier inspection, report

## Setup (once)

```sh
cargo build --release
/opt/homebrew/bin/python3.12 -m venv .venv
.venv/bin/pip install torch numpy transformers sentencepiece protobuf safetensors
```

## Convert a model (Hugging Face checkpoint → .cq)

```sh
HF=~/.cache/huggingface/hub/models--liuhaotian--llava-v1.5-13b
# 1. activation statistics (once per model, ~40 s): which input channels carry massive activations
.venv/bin/python tools/calibrate.py $HF --out work/llava13b_act.npz
# 2. activation-aware compression (~4-5 min for 13B)
tools/convert.sh $HF work/llava13b-q4a.cq --act work/llava13b_act.npz --bits 4 --head-bits 6
# exact small model for engine checks
tools/convert.sh $HF work/llava13b-L4-f16.cq --layers 4 --dense
```

Converter options: `--bits 2..8` (transformer layers), `--head-bits` (embedding + lm_head),
`--group 32|64|128`, `--codebook km|nf|uniform`, `--outlier-sigma 12` (super weights stored exactly),
`--col-ratio 16 --max-cols 8` (massive-activation columns stored exactly; needs `--act`),
`--dense` (plain fp16), `--layers N` (truncate).

## Run

```sh
target/release/cllm-llama chat -m work/llava13b-q4a.cq          # interactive chat (/reset /stats /quit)
target/release/cllm-llama run -m work/llava13b-q4a.cq -p "Why is the sky blue?" -n 200
target/release/cllm-llama run -m work/llava13b-q4a.cq -p "Once upon a time" --raw --temp 0.7
target/release/cllm-llama info -m work/llava13b-q4a.cq
```

`chat` keeps the whole conversation in the GPU's KV cache, so each turn only processes your new
message. Options: `--temp 0.7` (0 = deterministic), `--n 512` (max answer length), `--ctx 2048`
(memory; up to 4096, ~0.8 GB KV cache per 1024 tokens), `--system "..."`, `--quiet` (no stats line).
`run` is a one-shot prompt with the Vicuna chat template (`--raw` disables it) and prints speed stats.

## Measure

| what | command |
|---|---|
| every GPU kernel vs CPU reference (synthetic data) | `cargo test --release -p cllm` |
| GPU kernels vs CPU decode on the real tensors of a file | `target/release/cllm-llama check -m FILE` |
| speed: bandwidth roofline, per-kernel GB/s, decode tok/s | `target/release/cllm-llama bench -m FILE` |
| engine exactness vs Hugging Face (fp16, 4 layers) | `.venv/bin/python tools/verify.py --hf $HF --model work/llava13b-L4-f16.cq --layers 4` |
| quality vs Hugging Face (full model) | `.venv/bin/python tools/verify.py --hf $HF --model FILE [--split]` |
| largest weights and how a file stores them | `.venv/bin/python tools/outliers.py $HF FILE...` |
| everything measured so far | `.venv/bin/python tools/report.py` |

Every convert / bench / run / verify appends a JSON line (with git revision) to `results/history.jsonl`.

**How verification works.** `tools/reference.py` runs Hugging Face transformers' own
`LlamaDecoderLayer`, `LlamaRMSNorm` and `LlamaRotaryEmbedding` in float32 on the CPU, streaming one
layer's weights at a time (so the 26 GB model works on 16 GB). Metrics on a fixed text
(`tools/eval_text.txt`): logits error, top-1 agreement, KL divergence, perplexity. With `--split` it
also runs those modules on our *decompressed* weights (decoded by `tools/cq.py`, an independent NumPy
decoder), which separates **engine error** (our Metal code vs transformers on identical weights) from
**compression error** (the cost of the number format). Calibration uses a different text
(`tools/calib_text.txt`) so the quality numbers are not tuned on the test text.

## The number format (what makes it work)

1. **Per-group codebook quantisation** — groups of 64 weights share an fp16 scale; each weight is a
   `bits`-wide index into a 2^bits-entry codebook learned per tensor (Lloyd-Max). Bit-planar packing
   (3 = 2+1, 5 = 4+1, 6 = 4+2 bit planes) so no code straddles a 32-bit word.
2. **Super weights** — LLaMA has a few weights >100 σ (e.g. layer 0 `down_proj[2100,10330]` = −2.41).
   Clipping them breaks the model; they are stored exactly as sparse corrections.
3. **Massive activations** — a few hidden channels carry activations ~100–2600× the median. Their
   whole weight columns are stored exactly, and the scale search minimises the activation-weighted
   error (≈ error of the layer *output*) instead of plain weight error.

All extra data is counted in bits/weight.
