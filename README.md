# claude-llm

A from-scratch toolkit for **model-specific LLM programs** on Apple Silicon (and Intel Macs /
Hackintoshes with AMD GPUs, see below), with our own compressed weight format. Rust + Metal, no ML
framework at runtime.

- `crates/cllm` — **the framework** (grows over time, reused by every model program)
  - `quant.rs` — our number format: per-group fp16 scale + 2–8-bit index into a learned codebook,
    bit-planar packing, sparse exact exceptions, activation-aware encoder
  - `format.rs` — the `.cq` model file (16 KiB-aligned blobs → mmap → zero-copy Metal buffers)
  - `gpu.rs` — thin Metal layer (objc2-metal): detects GPU capabilities, compiles `kernels.metal`
    (all GPU kernels) with matching preprocessor macros, per-device tuning (`Tune`), buffers
  - `mem.rs` — memory planner (weights / KV cache / activations vs the GPU's budget)
  - `ops.rs` — GPU ops: compressed mat×vec (decode) and mat×mat (prefill), exceptions, embedding,
    RMSNorm, RoPE + KV cache, causal attention, SwiGLU, residual add
  - `tokenizer.rs` (SentencePiece), `bpe.rs` (byte-level BPE), `sampler.rs`, `cpu.rs` (reference ops
    for tests), `bench.rs` (results log)
- `crates/cllm-convert` — compresses a checkpoint into a `.cq` file and prints a compression report
  (reads Hugging Face safetensors directly with `--hf`, or a stream from `tools/export_hf.py`)
- `models/llama` — **a model program**: runs exactly one architecture (LLaMA 1/2, Vicuna, LLaVA's LM)
- `models/qwen2` — **a model program** for Qwen2 / Qwen2.5 (grouped-query attention, q/k/v biases,
  byte-level BPE, ChatML), see "Qwen2.5" below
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
| compare two `eval` logits files (no numpy needed) | `python3 tools/compare_logits.py A.f32 REF.f32` |

Every convert / bench / run / verify appends a JSON line (with git revision) to `results/history.jsonl`.

**How verification works.** `tools/reference.py` runs Hugging Face transformers' own
`LlamaDecoderLayer`, `LlamaRMSNorm` and `LlamaRotaryEmbedding` in float32 on the CPU, streaming one
layer's weights at a time (so the 26 GB model works on 16 GB). Metrics on a fixed text
(`tools/eval_text.txt`): logits error, top-1 agreement, KL divergence, perplexity. With `--split` it
also runs those modules on our *decompressed* weights (decoded by `tools/cq.py`, an independent NumPy
decoder), which separates **engine error** (our Metal code vs transformers on identical weights) from
**compression error** (the cost of the number format). Calibration uses a different text
(`tools/calib_text.txt`) so the quality numbers are not tuned on the test text.

## Qwen2.5 (`cllm-qwen2`)

A second model program for Qwen2 / Qwen2.5 instruct models. Conversion needs no Python: the
converter reads the safetensors shards, `config.json` and `tokenizer.json` directly.

```sh
# download + convert (keeps the shards; add --fetch to download them shard by shard instead and
# delete each one after it is converted: peak disk = one shard + output)
HF=work/hf/Qwen2.5-7B-Instruct   # config.json, generation_config.json, tokenizer*.json, *.safetensors
target/release/cllm-convert --hf $HF --out work/qwen2.5-7b-instruct-q4.cq --bits 4 --head-bits 6
#   or: --fetch https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main (with only the json files in $HF)

target/release/cllm-qwen2 chat -m work/qwen2.5-7b-instruct-q4.cq         # /reset /stats /quit
target/release/cllm-qwen2 run  -m work/qwen2.5-7b-instruct-q4.cq -p "Prove that sqrt(2) is irrational."
target/release/cllm-qwen2 info -m work/qwen2.5-7b-instruct-q4.cq         # which --ctx fits
.venv/bin/python tools/verify_qwen2.py --hf $HF --model work/qwen2.5-7b-instruct-q4.cq
```

Chat defaults follow Qwen's generation config: temperature 0.7, top-p 0.8, top-k 20 (`--temp 0` for
deterministic answers), context 4096, answers up to 1024 tokens (`--n`). Stop tokens come from
`generation_config.json` (`<|im_end|>`, `<|endoftext|>`); logit rows beyond the tokenizer's 151,665
ids (the embedding is padded to 152,064) are never sampled. Not implemented: repetition penalty
(Qwen suggests 1.05), sliding-window attention (unused by Qwen2.5), contexts beyond `MAX_CTX` 4096,
activation-aware compression for `--hf` conversions.

**Long answers stay fast.** The first chat test ran at ~30 tok/s on long answers. Two causes,
both fixed: (1) the sampler sorted all 151,665 probabilities on the CPU every token (3.8 ms); with
top-k it now selects the k best in O(n) (1.0 ms). (2) Attention used one threadgroup per head and
token, only 28 for a decode step (GQA, 28 heads) on a 40-CU GPU, each walking the whole history:
37.5 ms/token at 1,559 tokens of context vs 21.7 at the start. The split ("flash-decoding")
kernels cut the history into chunks of `Tune::attn_chunk` positions (one threadgroup per head,
token and chunk; a simdgroup scores one position with its lanes splitting the head dimension) and
merge the chunks with the usual max/sum rescaling: 23.5 ms/token at 1,559 tokens. Engine error vs
transformers unchanged (6.5e-4, top-1 100%). On Apple GPUs `attn_chunk` defaults to 0 (the
single-pass kernel, unchanged); try `CLLM_TUNE=attn_chunk=32` there.

**What changed in the framework:** `rope_cache` / `attention` take the number of key/value heads
(grouped-query attention; LLaMA passes n_kv = n_heads, the same arithmetic as before), an
`add_bias` op, the byte-level BPE tokenizer (`cllm::bpe`, NFC + the pre-tokenizer regex via
`fancy-regex` + rank merges + added tokens), optional top-k in the sampler.

**Measured: Qwen2.5-7B-Instruct, 4-bit (4.33 GB, 4.54 bits/weight, 22.95 dB mean SQNR), RX 5700 XT**

| | |
|---|---|
| tokenizer vs Hugging Face `tokenizers` | 13/13 test strings identical (ChatML, NFC, CJK, emoji, code, whitespace runs) |
| engine vs transformers' Qwen2 modules, same decompressed weights | rel. error 6.4e-4, top-1 100%, KL 0.00000, perplexity identical (9.707) |
| total vs transformers on the original bf16 weights | top-1 93%, KL 0.043, perplexity 9.479 -> 9.707 (+2.4%): all of it is 4-bit compression |
| decode | **46.1 tok/s** (21.7 ms/token, 180 GB/s effective = 40% of measured peak); 42.5 tok/s at 1,559 tokens of context |
| chat (temp 0.7, long math answers) | 42.7 tok/s for a 672-token answer, 40.4 tok/s for 966 tokens at 1,738 tokens of context |
| prompt prefill | 163 tok/s (1,559-token prompt) |
| VRAM | 3.9 GB weights + 0.23 GB KV cache at ctx 4096 (GQA: 4 KV heads, 57 KB per token) |
| conversion | 12 min on a 4-core i5-7500 (no Python) |
| the 7 math prompts in `tools/math_prompts.txt` | 7/7 correct proofs / code / explanations (LLaVA-1.5-13B q3a: about 1.5/7) |

## Hackintosh / AMD GPUs

The same code runs on Intel Macs with an AMD GPU (tested: Hackintosh, RX 5700 XT 8 GB, macOS 15.7).
Nothing is selected at compile time: `Gpu::new` asks Metal what the GPU can do and compiles the
kernels for it (`cllm-llama info` prints what it found).

**Requirements:** macOS 15 with a Metal 3 AMD GPU, Xcode Command Line Tools, Rust (rustup).
`cargo build --release` as above; Python is only needed for converting / verifying (do that on a
Mac with enough RAM and copy the `.cq` file over).

**What differs from Apple Silicon**

| | Apple Silicon (unchanged) | AMD / other GPUs |
|---|---|---|
| prefill GEMM `qmm` | simdgroup_matrix 8x8 MMA (Apple7+) | portable tiled GEMM in threadgroup memory (same 64x32 tile, 4x4 per thread) |
| SIMD width | compile-time 32 | read at runtime (`[[threads_per_simdgroup]]`), host uses the pipeline's `threadExecutionWidth` |
| decode `qmv` (`gpu::Tune`) | 4 rows/simdgroup, 256 threads, full unroll | 2 rows/simdgroup, 64 threads, unroll 8 (swept on the 5700 XT) |
| weights | zero-copy views of the mmap'd file | copied into VRAM (private buffers) at load, via blits |
| KV cache, activations | shared memory | VRAM |
| attention | single pass, one threadgroup per head and token | split into 32-position chunks + merge (`Tune::attn_chunk`; LLaMA decode 28.0 -> 28.7 tok/s, Qwen 1.6x faster at long context) |
| embedding table | zero-copy | stays in system RAM (one row per token is read) |
| memory budget | warning if exceeded (paging) | must fit: error with the largest `--ctx` that fits, or `--host-layers N\|auto` |

**Measured on the RX 5700 XT** (q3a 13B, `llava13b-q3a.cq`, 5.44 GB; M1 numbers for comparison)

| | RX 5700 XT | M1 |
|---|---|---|
| memory bandwidth (bench probe) | 444.6 GB/s (99% of 448 spec) | 52 GB/s in the q3a bench (68 spec) |
| decode | **28.1-28.6 tok/s** (35 ms/tok) | 5.2 tok/s |
| decode kernels, q3 / q6 (lm_head) | 136-169 GB/s (31-38% of peak) / 332 GB/s (75%) | |
| prompt prefill | 78 tok/s (679-token prompt), 67 tok/s (45 tokens) | ~24 tok/s (q4a) |
| prefill GEMM (32 tokens) | 2.6-3.0 TFLOP/s | |
| `eval` 128 tokens | 88.8 tok/s batched | |
| load (weights -> VRAM) | 3-5 s from the file cache, ~14 s cold | |
| batched vs token-by-token logits | 1.0e-4 mean relative L2, top-1 128/128 | |

What fits in 8 GB (usable 8.04 GB = Metal budget 8.57 GB minus a 512 MiB reserve for displays and
driver; measured: full speed with 7.99 GB allocated, 20% slower at 8.41 GB, 2.6x slower at
8.83 GB): q3a with `--ctx` up to 3072 runs fully in VRAM; `--ctx 4096` needs `--host-layers 5`
(those 0.65 GB are read over PCIe every token: 11 tok/s). For q4a (7.03 GB) run
`cllm-llama info -m work/llava13b-q4a.cq`, which prints which `--ctx` fits (by the same arithmetic
about ctx 1024 fits, 2048 needs a few `--host-layers`).

**Why decode is at ~35% of the roofline and not more.** Removing work from the kernel one piece at a
time (experiment macros, not committed): codebook lookup and code extraction cost ~nothing; the
float32 activation loads cost ~25% (4 bytes of `x` per weight per row vs 0.42 bytes of weights);
the rest is memory latency per lane (each lane processes 2-3 groups per row, one after another).
4 rows per simdgroup or 2 groups per lane in flight both lose occupancy on RDNA. Next steps would
be half-precision activations in the mat x vec, or a layout where a simdgroup streams a row with
fewer, larger loads.

**Knobs (environment variables, for experiments)**

| variable | effect |
|---|---|
| `CLLM_TUNE=qmv_rmax=2,qmv_tg=64,qmv_unroll=8,attn_chunk=32` | override `gpu::Tune` (kernels and host stay consistent; `attn_chunk=0` = single-pass attention) |
| `CLLM_PORTABLE=1` | force the portable kernels + runtime SIMD width (also on Apple GPUs, to test them there) |
| `CLLM_VRAM_RESERVE_MB=512` | VRAM kept free by the memory planner (discrete GPUs) |
| `CLLM_MSL_DEFINES=NAME=VALUE,...` | extra preprocessor macros for `kernels.metal` |

**Known issue worked around:** the macOS 15 AMD shader compiler miscompiles the fully unrolled
`qmv` for 2-bit / group 128 (row 1 of every 4 wrong). Off Apple the inner loop is unrolled at most
8x (`Tune::qmv_unroll`, must stay <= 16); `qmv_matches_cpu_all_formats` catches it. The 5700 XT
runs Metal kernels 32 wide; the 64-wide code path (`RED_N`, runtime `SW`) is implemented but has
not run on a 64-wide GPU yet.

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
