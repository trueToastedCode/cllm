#!/usr/bin/env python3
"""Check cllm against Hugging Face transformers and measure what compression costs.

    python tools/verify.py --hf HF_DIR --model work/m.cq [--layers N] [--ntok 128]

1. tokenizer : our Rust tokenizer vs the original sentencepiece model on several strings
2. reference : logits from transformers' LLaMA modules (float32, CPU; cached in work/)
3. ours      : logits from `cllm-llama eval` (Metal)
4. metrics   : logit rel. error, top-1 agreement, KL(ref || ours), perplexity of both

--layers N must match the N used when exporting a truncated model (exactness checks).
Results are printed and appended to results/history.jsonl.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from hf import find_dir, load_config  # noqa: E402

BIN = os.path.join(ROOT, "target", "release", "cllm-llama")
WORK = os.path.join(ROOT, "work")


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def check_tokenizer(hf_dir, model):
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=os.path.join(hf_dir, "tokenizer.model"))
    samples = [
        "Hello world",
        "The quick brown fox jumps over the lazy dog.",
        "  leading spaces and   multiple   gaps",
        "Zahlen: 3.14159, 2^10 = 1024; ümlaut café naïve — emoji 🙂 and 中文字符",
        "def f(x):\n    return x * 2\n",
        open(os.path.join(HERE, "eval_text.txt")).read()[:600],
    ]
    bad = 0
    for s in samples:
        ref = [sp.bos_id()] + sp.encode(s)
        ours = json.loads(subprocess.check_output([BIN, "tokenize", "-m", model, "-p", s], text=True))
        if ours != ref:
            bad += 1
            print(f"  tokenizer MISMATCH on {s[:40]!r}\n    ref  {ref[:20]}\n    ours {ours[:20]}")
    print(f"tokenizer: {len(samples) - bad}/{len(samples)} strings identical to sentencepiece")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--ntok", type=int, default=128)
    ap.add_argument("--text", default=os.path.join(HERE, "eval_text.txt"))
    a = ap.parse_args()
    hf_dir = find_dir(a.hf)
    os.makedirs(WORK, exist_ok=True)
    print(f"== verify {a.model}\n   reference: {hf_dir} (layers: {a.layers or 'all'})")

    tok_ok = check_tokenizer(hf_dir, a.model)

    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=os.path.join(hf_dir, "tokenizer.model"))
    ids = ([sp.bos_id()] + sp.encode(open(a.text).read()))[: a.ntok]
    T = len(ids)

    key = hashlib.sha1(json.dumps([hf_dir, a.layers, ids]).encode()).hexdigest()[:12]
    ref_path = os.path.join(WORK, f"ref_{key}.npy")
    if os.path.exists(ref_path):
        ref = np.load(ref_path)
        print(f"reference: cached {ref_path}")
    else:
        from reference import reference_logits

        t = time.time()
        print("reference: running transformers (float32, CPU, layer streaming)...")
        ref = reference_logits(hf_dir, ids, a.layers)
        np.save(ref_path, ref)
        print(f"reference: {time.time() - t:.0f}s")

    tok_path = os.path.join(WORK, "verify_tokens.u32")
    np.array(ids, dtype=np.uint32).tofile(tok_path)
    out_path = os.path.join(WORK, "verify_ours.f32")
    t = time.time()
    subprocess.check_call([BIN, "eval", "-m", a.model, "--tokens-file", tok_path, "--out", out_path])
    ours = np.fromfile(out_path, dtype=np.float32).reshape(T, -1)
    ours_s = time.time() - t

    lr, lo = log_softmax(ref), log_softmax(ours)
    pr = np.exp(lr)
    kl = float((pr * (lr - lo)).sum(-1).mean())
    top1 = float((ref.argmax(-1) == ours.argmax(-1)).mean())
    rel = float(np.linalg.norm(ours - ref) / np.linalg.norm(ref))
    maxabs = float(np.abs(ours - ref).max())
    tgt = np.array(ids[1:])
    ppl_ref = float(np.exp(-lr[np.arange(T - 1), tgt].mean()))
    ppl_ours = float(np.exp(-lo[np.arange(T - 1), tgt].mean()))

    print(f"\n== results ({T} tokens)")
    print(f"logits relative error   {rel:.2e}   (max abs diff {maxabs:.3f})")
    print(f"top-1 token agreement   {100 * top1:.1f}%")
    print(f"KL(reference || ours)   {kl:.5f} nats/token")
    print(f"perplexity              reference {ppl_ref:.3f}   ours {ppl_ours:.3f}   ({100 * (ppl_ours / ppl_ref - 1):+.2f}%)")
    meta = {}
    try:
        meta = json.loads(subprocess.check_output([BIN, "info", "-m", a.model], text=True).split("meta      ")[1].split("\n")[0])
    except Exception:
        pass
    rec = {
        "kind": "verify", "model": a.model, "layers": a.layers, "tokens": T, "tokenizer_ok": tok_ok,
        "logit_rel_err": rel, "max_abs": maxabs, "top1": top1, "kl": kl, "ppl_ref": ppl_ref,
        "ppl_ours": ppl_ours, "bits_per_weight": meta.get("bits_per_weight"), "dense": meta.get("dense"),
        "eval_seconds": ours_s, "time": int(time.time()),
    }
    try:
        rec["git"] = subprocess.check_output(["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True).strip()
    except Exception:
        pass
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "history.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    if meta.get("dense"):
        ok = rel < 1e-2 and top1 == 1.0 and tok_ok
        print(f"\nEXACTNESS CHECK (dense fp16 weights): {'PASS' if ok else 'FAIL'}  (need rel err < 1e-2, top-1 100%)")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
