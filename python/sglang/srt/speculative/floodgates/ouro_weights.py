# SPDX-License-Identifier: Apache-2.0
# Adapted from Floodgates for SGLang inference. See NOTICE for revision and changes.
"""Ouro (ByteDance) checkpoint adapter with sandwich-norm decoder layers looped
total_ut_steps=4 times, the model norm applied after EVERY loop (and fed to the next loop), untied lm_head on the last loop
(LoopSpec serves fixed depth R=4 and never evaluates the early-exit gate).  Exposes the last loop's per-layer K/V so draft
slots can attend to the verified context (see drafter.py)."""

import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file


class RMSNorm(nn.Module):
    def __init__(self, d, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


def rope_cos_sin(positions, head_dim, theta, dtype):
    """positions: (..., T) long -> cos, sin (..., T, head_dim) in fp32 then cast, as OuroRotaryEmbedding."""
    inv = 1.0 / (
        theta
        ** (
            torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32)
            / head_dim
        )
    )
    f = positions.float()[..., None] * inv
    emb = torch.cat([f, f], dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_rope(x, cos, sin):
    """x (B, H, T, D); cos/sin (B, T, D)."""
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


class Layer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, f, eps = c["hidden_size"], c["intermediate_size"], c["rms_norm_eps"]
        self.H, self.D = c["num_attention_heads"], c["head_dim"]
        self.q_proj = nn.Linear(d, self.H * self.D, bias=False)
        self.k_proj = nn.Linear(d, self.H * self.D, bias=False)
        self.v_proj = nn.Linear(d, self.H * self.D, bias=False)
        self.o_proj = nn.Linear(self.H * self.D, d, bias=False)
        self.gate_proj = nn.Linear(d, f, bias=False)
        self.up_proj = nn.Linear(d, f, bias=False)
        self.down_proj = nn.Linear(f, d, bias=False)
        self.input_layernorm = RMSNorm(d, eps)
        self.input_layernorm_2 = RMSNorm(d, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.post_attention_layernorm_2 = RMSNorm(d, eps)

    def qkv(self, h, cos, sin, lora=None):
        B, T, _ = h.shape

        def proj(name):
            y = getattr(self, name)(h)
            if lora is not None and name in lora:
                y = y + lora[name](h)
            return y.view(B, T, self.H, self.D).transpose(1, 2)

        q, k, v = proj("q_proj"), proj("k_proj"), proj("v_proj")
        return apply_rope(q, cos, sin), apply_rope(k, cos, sin), v

    def out(self, name, x, lora=None):
        y = getattr(self, name)(x)
        if lora is not None and name in lora:
            y = y + lora[name](x)
        return y

    def mlp(self, h, lora=None):
        return self.out(
            "down_proj",
            F.silu(self.out("gate_proj", h, lora)) * self.out("up_proj", h, lora),
            lora,
        )

    def forward(self, x, cos, sin, attn_fn, lora=None):
        """attn_fn(q, k, v) -> (B, H, T, D) with any cache / mask handling; returns (x_out, k, v)."""
        h = self.input_layernorm(x)
        q, k, v = self.qkv(h, cos, sin, lora)
        a = attn_fn(q, k, v)
        a = a.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1)
        x = x + self.input_layernorm_2(self.out("o_proj", a, lora))
        x = x + self.post_attention_layernorm_2(
            self.mlp(self.post_attention_layernorm(x), lora)
        )
        return x, k, v


class OuroMin(nn.Module):
    def __init__(self, model_dir, device="cuda", dtype=torch.bfloat16):
        super().__init__()
        c = json.load(open(os.path.join(model_dir, "config.json")))
        self.c, self.R, self.L = c, c["total_ut_steps"], c["num_hidden_layers"]
        d, V = c["hidden_size"], c["vocab_size"]
        self.embed_tokens = nn.Embedding(V, d)
        self.layers = nn.ModuleList([Layer(c) for _ in range(self.L)])
        self.norm = RMSNorm(d, c["rms_norm_eps"])
        self.lm_head = nn.Linear(d, V, bias=False)
        sd = load_file(os.path.join(model_dir, "model.safetensors"))
        own = {}
        for k, v in sd.items():
            if k.startswith("model.early_exit_gate"):
                continue
            k = k.replace("model.", "", 1) if k.startswith("model.") else k
            own[k.replace(".self_attn.", ".").replace(".mlp.", ".")] = v
        self.load_state_dict(own, strict=True, assign=True)
        self.to(device=device, dtype=dtype).eval().requires_grad_(False)
        self.device, self.dtype = device, dtype
        self.theta, self.D = c["rope_theta"], c["head_dim"]

    def rope(self, positions):
        return rope_cos_sin(positions, self.D, self.theta, self.dtype)
