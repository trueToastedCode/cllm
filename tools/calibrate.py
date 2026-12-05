#!/usr/bin/env python3
"""Measure how large the activations entering every linear layer are (per input channel).

    python tools/calibrate.py HF_DIR --out work/llava13b_act.npz [--ntok 256]

Runs transformers' LLaMA (fp32, CPU, layer streaming) over tools/calib_text.txt — a different
text than the evaluation text — and stores RMS(x[:, k]) for each input channel k of each weight.
The converter uses this for activation-aware compression (export_hf.py --act FILE).
"""
import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hf import find_dir  # noqa: E402
from reference import reference_logits  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("hf")
ap.add_argument("--out", required=True)
ap.add_argument("--ntok", type=int, default=256)
ap.add_argument("--text", default=os.path.join(HERE, "calib_text.txt"))
a = ap.parse_args()
d = find_dir(a.hf)

import sentencepiece as spm  # noqa: E402

sp = spm.SentencePieceProcessor(model_file=os.path.join(d, "tokenizer.model"))
ids = ([sp.bos_id()] + sp.encode(open(a.text).read()))[: a.ntok]
t = time.time()
cap = {}
reference_logits(d, ids, capture=cap)
np.savez(a.out, **cap)
massive = []
for k, v in cap.items():
    med = float(np.median(v))
    top = np.argsort(v)[::-1][:2]
    if v[top[0]] > 16 * med:
        massive.append(f"{k.replace('model.layers.', 'L').replace('.weight', '')}: ch {top[0]} = {v[top[0]] / med:.0f}x median")
print(f"calibrated on {len(ids)} tokens in {time.time() - t:.0f}s -> {a.out} ({len(cap)} tensors)")
print(f"{len(massive)} tensors see massive input channels, e.g.:")
for m in massive[:8]:
    print("  " + m)
