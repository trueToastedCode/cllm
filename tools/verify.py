#!/usr/bin/env python3
"""Check cllm against Hugging Face transformers and measure what compression costs.

    python tools/verify.py --hf HF_DIR --model work/m.cq [--layers N] [--ntok 128] [--split]

1. tokenizer : our Rust tokenizer vs the original sentencepiece model on several strings
2. reference : logits from transformers' LLaMA modules on the ORIGINAL weights (fp32, CPU, cached)
3. ours      : logits from `cllm-llama eval` (Metal, compressed weights)
4. metrics   : logit rel. error, top-1 agreement, KL(ref || ours), perplexity

--split additionally runs transformers on OUR DECOMPRESSED weights (decoded by tools/cq.py, an
independent NumPy decoder) and splits the total error into
    engine error      = ours vs HF(decompressed)   -> bugs / numerics of our Metal engine
    compression error = HF(decompressed) vs HF(original) -> the price of the number format
--layers N must match a truncated export. Results go to results/history.jsonl.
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
from hf import find_dir  # noqa: E402

BIN = os.path.join(ROOT, "target", "release", "cllm-llama")
WORK = os.path.join(ROOT, "work")


def log_softmax(x):
    x = x.astype(np.float64)
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def compare(ref, ours, ids):
    lr, lo = log_softmax(ref), log_softmax(ours)
    T = len(ids)
    tgt = np.array(ids[1:])
    return {
        "logit_rel_err": float(np.linalg.norm(ours - ref) / np.linalg.norm(ref)),
        "max_abs": float(np.abs(ours - ref).max()),
        "top1": float((ref.argmax(-1) == ours.argmax(-1)).mean()),
        "kl": float((np.exp(lr) * (lr - lo)).sum(-1).mean()),
        "ppl_ref": float(np.exp(-lr[np.arange(T - 1), tgt].mean())),
        "ppl_ours": float(np.exp(-lo[np.arange(T - 1), tgt].mean())),
    }


def show(title, m):
    print(f"\n== {title}")
    print(f"logits relative error   {m['logit_rel_err']:.2e}   (max abs diff {m['max_abs']:.3f})")
    print(f"top-1 token agreement   {100 * m['top1']:.1f}%")
    print(f"KL                      {m['kl']:.5f} nats/token")
    print(f"perplexity              {m['ppl_ref']:.3f} -> {m['ppl_ours']:.3f}   ({100 * (m['ppl_ours'] / m['ppl_ref'] - 1):+.2f}%)")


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


def cached_reference(hf_dir, ids, layers, weights=None, tag="orig"):
    key = hashlib.sha1(json.dumps([hf_dir, layers, ids, tag]).encode()).hexdigest()[:12]
    path = os.path.join(WORK, f"ref_{key}.npy")
    if os.path.exists(path):
        print(f"reference[{os.path.basename(tag)}]: cached")
        return np.load(path)
    from reference import reference_logits

    t = time.time()
    print(f"reference[{os.path.basename(tag)}]: running transformers (fp32, CPU, layer streaming)...")
    ref = reference_logits(hf_dir, ids, layers, weights=weights)
    np.save(path, ref)
    print(f"reference[{os.path.basename(tag)}]: {time.time() - t:.0f}s")
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--ntok", type=int, default=128)
    ap.add_argument("--split", action="store_true", help="also run HF on our decompressed weights")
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

    tok_path, out_path = os.path.join(WORK, "verify_tokens.u32"), os.path.join(WORK, "verify_ours.f32")
    np.array(ids, dtype=np.uint32).tofile(tok_path)
    t = time.time()
    subprocess.check_call([BIN, "eval", "-m", a.model, "--tokens-file", tok_path, "--out", out_path])
    ours = np.fromfile(out_path, dtype=np.float32).reshape(T, -1)
    ours_s = time.time() - t

    ref = cached_reference(hf_dir, ids, a.layers)
    total = compare(ref, ours, ids)
    show(f"TOTAL: ours vs transformers on original weights ({T} tokens)", total)
    rec = {"kind": "verify", "model": a.model, "layers": a.layers, "tokens": T, "tokenizer_ok": tok_ok, "eval_seconds": ours_s, **total}

    if a.split:
        from cq import CQ

        cq = CQ(a.model)
        tag = f"{os.path.abspath(a.model)}:{os.path.getmtime(a.model)}"
        dq = cached_reference(hf_dir, ids, a.layers, weights=cq, tag=tag)
        eng, comp = compare(dq, ours, ids), compare(ref, dq, ids)
        show("ENGINE error: ours vs transformers on the SAME decompressed weights", eng)
        show("COMPRESSION error: transformers(decompressed) vs transformers(original)", comp)
        rec["engine"], rec["compression"] = eng, comp

    meta = json.loads(subprocess.check_output([BIN, "info", "-m", a.model], text=True).split("meta      ")[1].split("\n")[0])
    rec.update({"bits_per_weight": meta.get("bits_per_weight"), "dense": meta.get("dense"), "time": int(time.time())})
    try:
        rec["git"] = subprocess.check_output(["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True).strip()
    except Exception:
        pass
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "history.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    if meta.get("dense"):
        ok = total["logit_rel_err"] < 1e-2 and total["top1"] == 1.0 and tok_ok
        print(f"\nEXACTNESS CHECK (dense fp16 weights): {'PASS' if ok else 'FAIL'}  (need rel err < 1e-2, top-1 100%)")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
