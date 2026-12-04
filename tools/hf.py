"""Shared helpers: locate a Hugging Face checkpoint and read its tensors lazily.

Works with .safetensors and legacy pytorch .bin shards (memory-mapped), so a 26 GB model is never
loaded into RAM at once.
"""
import glob
import json
import os
import re

import torch

LLAMA_KEEP = re.compile(
    r"^(model\.embed_tokens|model\.norm|lm_head|model\.layers\.(\d+)\."
    r"(self_attn\.[qkvo]_proj|mlp\.(gate|up|down)_proj|input_layernorm|post_attention_layernorm))\.weight$"
)


def find_dir(path):
    """Accept a checkpoint dir or a HF cache 'models--x--y' dir (uses its snapshot)."""
    path = os.path.expanduser(path)
    if os.path.exists(os.path.join(path, "config.json")):
        return path
    snaps = sorted(glob.glob(os.path.join(path, "snapshots", "*")))
    for s in snaps:
        if os.path.exists(os.path.join(s, "config.json")):
            return s
    raise SystemExit(f"no config.json under {path}")


def load_config(d):
    with open(os.path.join(d, "config.json")) as f:
        return json.load(f)


class Weights:
    """name -> torch tensor (lazy; nothing is read until a tensor is used)."""

    def __init__(self, d):
        self.d = d
        st = sorted(glob.glob(os.path.join(d, "*.safetensors")))
        self.where = {}
        if st:
            from safetensors import safe_open

            self.files = [safe_open(f, framework="pt") for f in st]
            for f in self.files:
                for k in f.keys():
                    self.where[k] = f
            self.kind = "safetensors"
        else:
            bins = sorted(glob.glob(os.path.join(d, "pytorch_model*.bin")))
            if not bins:
                raise SystemExit(f"no weights in {d}")
            self.files = [torch.load(b, mmap=True, weights_only=True, map_location="cpu") for b in bins]
            for sd in self.files:
                for k in sd:
                    self.where[k] = sd
            self.kind = "bin"

    def names(self):
        return list(self.where)

    def __contains__(self, k):
        return k in self.where

    def __getitem__(self, k):
        src = self.where[k]
        return src.get_tensor(k) if self.kind == "safetensors" else src[k]
