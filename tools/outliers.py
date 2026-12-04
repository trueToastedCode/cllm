#!/usr/bin/env python3
"""Find the largest-magnitude weights of a model and show how each .cq file reconstructs them.

    python tools/outliers.py HF_DIR work/a.cq [work/b.cq ...] [--layers 0-3] [--top 3]
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from cq import CQ  # noqa: E402
from hf import Weights, find_dir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("hf")
ap.add_argument("models", nargs="+")
ap.add_argument("--layers", default="0-3")
ap.add_argument("--top", type=int, default=3)
ap.add_argument("--kinds", default="mlp.down_proj,mlp.up_proj,self_attn.o_proj")
a = ap.parse_args()
W = Weights(find_dir(a.hf))
cqs = [CQ(m) for m in a.models]
lo, hi = map(int, a.layers.split("-"))
print(f"{'tensor':<40}{'row,col':>14}{'orig':>9}{'tensor std':>11}" + "".join(f"{os.path.basename(m)[:16]:>18}" for m in a.models))
for i in range(lo, hi + 1):
    for kind in a.kinds.split(","):
        name = f"model.layers.{i}.{kind}.weight"
        w = W[name].float().numpy()
        flat = np.argsort(np.abs(w).ravel())[::-1][: a.top]
        dqs = [c.decode(name) for c in cqs]
        for f in flat:
            r, c = divmod(int(f), w.shape[1])
            cells = "".join(f"{d[r, c]:>18.4f}" for d in dqs)
            print(f"{name[13:]:<40}{f'{r},{c}':>14}{w[r, c]:>9.3f}{w.std():>11.4f}{cells}")
