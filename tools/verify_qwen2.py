#!/usr/bin/env python3
"""Check cllm-qwen2 against Hugging Face (tokenizers + transformers).

    python tools/verify_qwen2.py --hf HF_DIR --tokenizer-only
    python tools/verify_qwen2.py --hf HF_DIR --model work/qwen.cq [--ntok 128] [--layers N]

1. tokenizer : our Rust byte-level BPE (cllm-qwen2 tokenize) vs the `tokenizers` library on
               tricky strings (ChatML special tokens, unicode, code, numbers, whitespace runs)
2. engine    : logits of `cllm-qwen2 eval` vs transformers' own Qwen2DecoderLayer / RMSNorm /
               RotaryEmbedding run in fp32 on OUR DECOMPRESSED weights (decoded by tools/cq.py,
               an independent NumPy decoder). Same weights on both sides, so any difference is
               engine error (bugs / numerics of the Metal code). Needs only the .cq file and the
               HF directory's config/tokenizer, not the original weights.
3. original  : if the original safetensors are present, also transformers on the original
               weights -> total and compression error.
Results go to results/history.jsonl.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from hf import find_dir  # noqa: E402
from verify import compare, show  # noqa: E402

BIN = os.path.join(ROOT, "target", "release", "cllm-qwen2")
WORK = os.path.join(ROOT, "work")

SAMPLES = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "  leading spaces and   multiple   gaps   ",
    "I'm sure they've said it's what we'd do, isn't it? DON'T SHOUT'S",
    "Zahlen: 3.14159, 2^10 = 1024; 12345678901234567890 ümlaut café naïve — emoji 🙂👍🏽 and 中文字符 日本語 한국어",
    "def f(x):\n    return x * 2\n\n\n\tindented\r\nwindows line\n",
    "Combining: é vs é, Å vs Å (NFC)",
    "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n",
    "text<|endoftext|>more<|im_end|><|im_start|>",
    "Prove that √2 is irrational: assume √2 = a/b with gcd(a, b) = 1 ⇒ a² = 2b² …",
    "x" * 300 + " " + "ab" * 50,
    "",
]


def check_tokenizer(hf_dir, model=None):
    from tokenizers import Tokenizer

    ref_tok = Tokenizer.from_file(os.path.join(hf_dir, "tokenizer.json"))
    texts = list(SAMPLES) + [open(os.path.join(HERE, "eval_text.txt")).read()]
    bad = 0
    for s in texts:
        ref = ref_tok.encode(s, add_special_tokens=False).ids
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(s)
        src = ["-m", model] if model else ["--hf", hf_dir]
        ours = json.loads(subprocess.check_output([BIN, "tokenize", *src, "--prompt-file", f.name], text=True))
        os.unlink(f.name)
        if ours != ref:
            bad += 1
            i = next((k for k, (a, b) in enumerate(zip(ours, ref)) if a != b), min(len(ours), len(ref)))
            print(f"  tokenizer MISMATCH on {s[:40]!r} at token {i}\n    ref  {ref[max(0, i - 3):i + 6]}\n    ours {ours[max(0, i - 3):i + 6]}")
    print(f"tokenizer: {len(texts) - bad}/{len(texts)} strings identical to Hugging Face tokenizers")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--model")
    ap.add_argument("--ntok", type=int, default=128)
    ap.add_argument("--layers", type=int, default=None, help="run only the first N layers on both sides")
    ap.add_argument("--tokenizer-only", action="store_true")
    ap.add_argument("--text", default=os.path.join(HERE, "eval_text.txt"))
    a = ap.parse_args()
    hf_dir = find_dir(a.hf)
    print(f"== verify qwen2 {a.model or ''}\n   reference: {hf_dir}")
    tok_ok = check_tokenizer(hf_dir, a.model)
    if a.tokenizer_only or not a.model:
        sys.exit(0 if tok_ok else 1)

    from tokenizers import Tokenizer

    ids = Tokenizer.from_file(os.path.join(hf_dir, "tokenizer.json")).encode(open(a.text).read(), add_special_tokens=False).ids[: a.ntok]
    T = len(ids)
    os.makedirs(WORK, exist_ok=True)
    tok_path, out_path = os.path.join(WORK, "verify_qwen2_tokens.u32"), os.path.join(WORK, "verify_qwen2_ours.f32")
    np.array(ids, dtype=np.uint32).tofile(tok_path)
    t = time.time()
    cmd = [BIN, "eval", "-m", a.model, "--tokens-file", tok_path, "--out", out_path]
    if a.layers:
        cmd += ["--layers", str(a.layers)]
    subprocess.check_call(cmd)
    ours = np.fromfile(out_path, dtype=np.float32).reshape(T, -1)
    ours_s = time.time() - t

    from cq import CQ
    from reference import reference_logits

    t = time.time()
    print(f"reference: transformers Qwen2 modules on our decompressed weights (fp32, CPU, {a.layers or 'all'} layers)...")
    dq = reference_logits(hf_dir, ids, a.layers, weights=CQ(a.model))
    print(f"reference: {time.time() - t:.0f}s")
    eng = compare(dq, ours, ids)
    show(f"ENGINE error: ours vs transformers on the SAME decompressed weights ({T} tokens)", eng)
    rec = {"kind": "verify", "model": a.model, "arch": "qwen2", "layers": a.layers, "tokens": T, "tokenizer_ok": tok_ok, "eval_seconds": ours_s, "engine": eng}

    if glob.glob(os.path.join(hf_dir, "*.safetensors")) and all(
        os.path.exists(os.path.join(hf_dir, f)) for f in set(json.load(open(os.path.join(hf_dir, "model.safetensors.index.json")))["weight_map"].values())
    ):
        ref = reference_logits(hf_dir, ids, a.layers)
        total, comp = compare(ref, ours, ids), compare(ref, dq, ids)
        show("TOTAL: ours vs transformers on the original weights", total)
        show("COMPRESSION error: transformers(decompressed) vs transformers(original)", comp)
        rec.update(total)
        rec["compression"] = comp
    else:
        print("\n(original weights not present: total / compression error skipped)")

    meta = json.loads(subprocess.check_output([BIN, "info", "-m", a.model], text=True).split("meta      ")[1].split("\n")[0])
    rec.update({"bits_per_weight": meta.get("bits_per_weight"), "time": int(time.time())})
    try:
        rec["git"] = subprocess.check_output(["git", "describe", "--always", "--dirty"], cwd=ROOT, text=True).strip()
    except Exception:
        pass
    with open(os.path.join(ROOT, "results", "history.jsonl"), "a") as f:
        f.write(json.dumps(rec) + "\n")
    ok = tok_ok and eng["logit_rel_err"] < 1e-2 and eng["top1"] >= 0.99
    print(f"\nENGINE CHECK: {'PASS' if ok else 'FAIL'}  (need tokenizer identical, engine rel err < 1e-2, top-1 >= 99%)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
