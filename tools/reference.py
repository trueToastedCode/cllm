"""Reference logits from Hugging Face transformers' own LLaMA / Qwen2 implementation (the 'proven thing').

We call transformers' {Llama,Qwen2}DecoderLayer / RMSNorm / RotaryEmbedding modules directly,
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


class _Arch:
    """transformers modules for one architecture: config class, decoder layer, norm, rotary."""

    def __init__(self, model_type):
        if model_type == "qwen2":
            from transformers import Qwen2Config
            from transformers.models.qwen2 import modeling_qwen2 as mq

            self.Config, self.Layer, self.Norm, self.Rotary = Qwen2Config, mq.Qwen2DecoderLayer, mq.Qwen2RMSNorm, mq.Qwen2RotaryEmbedding
        else:
            self.Config, self.Layer, self.Norm, self.Rotary = LlamaConfig, ml.LlamaDecoderLayer, ml.LlamaRMSNorm, ml.LlamaRotaryEmbedding


def make_config(cfg_json, n_layers, Config=LlamaConfig):
    extra = {"use_sliding_window": False} if cfg_json.get("model_type") == "qwen2" else {}
    c = Config(**extra,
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
def reference_logits(hf_dir, ids, n_layers=None, log=print, weights=None, capture=None):
    """weights: optional tensor source (e.g. tools/cq.CQ to run HF on our decompressed weights).
    capture: optional dict; filled with the per-input-channel RMS of the activations entering every
    linear layer, keyed by that layer's weight name (used for activation-aware compression)."""
    torch.set_num_threads(os.cpu_count() or 8)
    cj = load_config(hf_dir)
    L = cj["num_hidden_layers"] if n_layers is None else n_layers
    A = _Arch(cj.get("model_type", "llama"))
    cfg = make_config(cj, L, A.Config)
    W = weights if weights is not None else Weights(hf_dir)
    T = len(ids)
    t0 = time.time()
    h = W["model.embed_tokens.weight"][torch.tensor(ids)].float()[None]  # [1, T, D]
    pos = torch.arange(T)[None]
    cos, sin = A.Rotary(config=cfg)(h, pos)
    mask = torch.full((T, T), float("-inf")).triu(1)[None, None]
    layer = A.Layer(cfg, layer_idx=0).float().eval()
    keys = list(layer.state_dict().keys())
    cur = {"i": 0}
    if capture is not None:
        def hook_for(name):
            def hook(_mod, args):
                x = args[0].detach().float().reshape(-1, args[0].shape[-1])
                capture[f"model.layers.{cur['i']}.{name}.weight"] = x.pow(2).mean(0).sqrt().numpy()
            return hook

        for name in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]:
            layer.get_submodule(name).register_forward_pre_hook(hook_for(name))
    for i in range(L):
        cur["i"] = i
        layer.load_state_dict({k: W[f"model.layers.{i}.{k}"].float() for k in keys})
        out = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=(cos, sin))
        h = out[0] if isinstance(out, tuple) else out
        if (i + 1) % 10 == 0 or i + 1 == L:
            log(f"  [reference] layer {i + 1}/{L}  {time.time() - t0:.0f}s")
    norm = A.Norm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    norm.weight.copy_(W["model.norm.weight"].float())
    head = W["lm_head.weight"] if "lm_head.weight" in W else W["model.embed_tokens.weight"]
    hn = norm(h)[0]
    if capture is not None:
        capture["lm_head.weight"] = hn.pow(2).mean(0).sqrt().numpy()
    logits = hn @ head.float().T
    return logits.numpy().astype(np.float32)
