#!/usr/bin/env python3
"""Stream a Hugging Face LLaMA-family checkpoint into cllm-convert.

    python tools/export_hf.py HF_DIR [--layers N] | target/release/cllm-convert --out work/m.cq --bits 4

Writes [u32 header length][JSON header][raw tensor bytes] records to stdout: one "meta" record
(config + tokenizer vocab/scores), one "tensor" record per language-model weight, then "end".
--layers N keeps only the first N transformer layers (small models for exact verification).
"""
import argparse
import json
import os
import struct
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from hf import LLAMA_KEEP, Weights, find_dir, load_config  # noqa: E402

DTYPES = {torch.float16: "F16", torch.bfloat16: "BF16", torch.float32: "F32"}


def tokenizer_record(d):
    import sentencepiece as spm

    path = os.path.join(d, "tokenizer.model")
    if not os.path.exists(path):
        raise SystemExit("only sentencepiece tokenizers (tokenizer.model) are supported so far")
    sp = spm.SentencePieceProcessor(model_file=path)
    n = sp.get_piece_size()
    return {
        "type": "sentencepiece-bpe",
        "pieces": [sp.id_to_piece(i) for i in range(n)],
        "scores": [sp.get_score(i) for i in range(n)],
        "bos": sp.bos_id(),
        "eos": sp.eos_id(),
    }


def emit(out, header, payload=b""):
    h = json.dumps(header).encode()
    out.write(struct.pack("<I", len(h)))
    out.write(h)
    out.write(payload)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--act", default=None, help="activation stats from tools/calibrate.py (activation-aware compression)")
    a = ap.parse_args()
    act = None
    if a.act:
        import numpy as np

        act = np.load(a.act)
    d = find_dir(a.hf_dir)
    cfg = load_config(d)
    n_layers = cfg["num_hidden_layers"] if a.layers is None else min(a.layers, cfg["num_hidden_layers"])
    cfg["num_hidden_layers"] = n_layers
    out = sys.stdout.buffer
    emit(out, {"kind": "meta", "config": cfg, "tokenizer": tokenizer_record(d), "source": d})

    W = Weights(d)
    names = [k for k in W.names() if LLAMA_KEEP.match(k)]
    names = [k for k in names if not (LLAMA_KEEP.match(k).group(2) and int(LLAMA_KEEP.match(k).group(2)) >= n_layers)]
    if "lm_head.weight" not in names:  # tied embeddings
        names.append("lm_head.weight")
    expected = 3 + 9 * n_layers
    if len(names) != expected:
        raise SystemExit(f"expected {expected} tensors, found {len(names)}")
    for i, k in enumerate(names):
        t = W[k] if k in W else W["model.embed_tokens.weight"]
        t = t.contiguous()
        if t.dtype not in DTYPES:
            t = t.float()
        b = t.view(torch.uint8).numpy().tobytes()
        hdr = {"kind": "tensor", "name": k, "dtype": DTYPES[t.dtype], "shape": list(t.shape), "nbytes": len(b)}
        if act is not None and k in act.files:
            ab = act[k].astype("<f4").tobytes()
            hdr["act_nbytes"] = len(ab)
            b += ab
        emit(out, hdr, b)
        print(f"[export {i + 1}/{len(names)}] {k}", file=sys.stderr, flush=True)
    emit(out, {"kind": "end"})
    out.flush()


if __name__ == "__main__":
    main()
