"""Reference logits from Hugging Face transformers' own LLaMA implementation (the 'proven thing').

We call transformers' LlamaDecoderLayer / LlamaRMSNorm / LlamaRotaryEmbedding modules directly,
in float32 on the CPU, loading ONE layer's weights at a time (layer streaming). That way even the
26 GB 13B model can be evaluated on a 16 GB Mac, and the math is transformers' — not ours.
"""
import os
import time

import numpy as np
import torch
from transformers import LlamaConfig
from transformers.models.llama import modeling_llama as ml

from hf import Weights, load_config


def make_config(cfg_json, n_layers):
    c = LlamaConfig(
        vocab_size=cfg_json["vocab_size"],
        hidden_size=cfg_json["hidden_size"],
        intermediate_size=cfg_json["intermediate_size"],
        num_hidden_layers=n_layers,
        num_attention_heads=cfg_json["num_attention_heads"],
        num_key_value_heads=cfg_json.get("num_key_value_heads", cfg_json["num_attention_heads"]),
        max_position_embeddings=cfg_json.get("max_position_embeddings", 4096),
        rms_norm_eps=cfg_json.get("rms_norm_eps", 1e-5),
        rope_theta=cfg_json.get("rope_theta", 10000.0),
        hidden_act="silu",
    )
    c._attn_implementation = "eager"
    return c


@torch.no_grad()
def reference_logits(hf_dir, ids, n_layers=None, log=print, weights=None):
    """weights: optional tensor source (e.g. tools/cq.CQ to run HF on our decompressed weights)."""
    torch.set_num_threads(os.cpu_count() or 8)
    cj = load_config(hf_dir)
    L = cj["num_hidden_layers"] if n_layers is None else n_layers
    cfg = make_config(cj, L)
    W = weights if weights is not None else Weights(hf_dir)
    T = len(ids)
    t0 = time.time()
    h = W["model.embed_tokens.weight"][torch.tensor(ids)].float()[None]  # [1, T, D]
    pos = torch.arange(T)[None]
    cos, sin = ml.LlamaRotaryEmbedding(config=cfg)(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    layer = ml.LlamaDecoderLayer(cfg, layer_idx=0).float().eval()
    keys = list(layer.state_dict().keys())
    for i in range(L):
        layer.load_state_dict({k: W[f"model.layers.{i}.{k}"].float() for k in keys})
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
        h = out[0] if isinstance(out, tuple) else out
        if (i + 1) % 10 == 0 or i + 1 == L:
            log(f"  [reference] layer {i + 1}/{L}  {time.time() - t0:.0f}s")
    norm = ml.LlamaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.copy_(W["model.norm.weight"].float())
    head = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]
    logits = norm(h)[0] @ head.float().T
    return logits.numpy().astype(np.float32)
