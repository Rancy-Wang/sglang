"""Independent, single-sequence PyTorch reference for the raw 507-tensor file.

No SGLang layers, packed projections, paged memory, fused RoPE, or shared
checkpoint conversion. In last_loop only the final pass extends the cache.
"""

import json
from types import SimpleNamespace

import torch
from safetensors import safe_open
from torch.nn import functional as F


def normalize(x):
    data = x.float()
    return (data * torch.rsqrt(data.square().sum(dim=-1, keepdim=True) + 1e-6)).to(
        x.dtype
    )


class Reference:
    def __init__(self, model, loops, mode):
        self.c = SimpleNamespace(**json.loads((model / "config.json").read_text()))
        self.loops, self.mode = loops, mode
        with safe_open(model / "model.safetensors", framework="pt", device="cpu") as sf:
            assert len(sf.keys()) == 507
            self.weights = {k: sf.get_tensor(k).cuda() for k in sf.keys()}
        self.reset()

    def reset(self):
        self.offset = 0
        self.past = {}

    def attention(self, h, w, index, depth):
        c = self.c
        d = c.head_dim
        kind = c.layer_types[index]
        base = c.rope_parameters[kind]["rope_theta"]
        inv = 1.0 / (base ** (torch.arange(0, d, 2, device=h.device).float() / d))
        angles = torch.outer(self.positions.float(), inv)
        cos, sin = angles.cos()[:, None, :], angles.sin()[:, None, :]

        def rotate(x):
            u, v = x.float().reshape(len(h), -1, d).chunk(2, -1)
            return normalize(
                torch.cat([u * cos - v * sin, v * cos + u * sin], -1).to(h.dtype)
            )

        query = rotate(F.linear(h, w("q_proj.weight")))
        query = (
            query.float()
            * (w("sqk").view(-1, d).float() * (d**0.5 / c.initializer_range)).square()
        ).to(h.dtype)
        key = rotate(F.linear(h, w("k_proj.weight")))
        value = F.linear(h, w("v_proj.weight")).reshape(len(h), -1, d)
        slot = (index, depth if self.mode == "per_loop" else None)
        if self.offset:
            old_k, old_v = self.past[slot]
            assert len(old_k) == len(old_v) == self.offset
            key = torch.cat((old_k, key))
            value = torch.cat((old_v, value))
        if depth is None or self.mode == "per_loop" or depth == self.loops - 1:
            self.past[slot] = key, value

        allowed = self.distance >= 0
        if kind == "sliding_attention":
            allowed &= self.distance < c.sliding_window
        q, k, v = (a.transpose(0, 1).unsqueeze(0) for a in (query, key, value))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=allowed, enable_gqa=True
        )
        out = out[0].transpose(0, 1).reshape(len(h), -1)
        gate = F.linear(h, w("g_proj.weight"))
        gain = (
            w("s_gate").float() * (c.hidden_size**0.25 / c.initializer_range)
        ).square()
        gated = (out.float() * torch.sigmoid(gate.float() * gain)).to(h.dtype)
        return F.linear(normalize(gated), w("o_proj.weight"))

    def mlp(self, h, w):
        def project(name):
            z = F.linear(h, w(name + "_proj.weight"))
            return (
                z.float() * (w("suv_" + name).float() * self.c.hidden_size**0.5)
            ).to(h.dtype)

        y = (F.silu(project("gate").float()) * project("up").float()).to(h.dtype)
        return F.linear(normalize(y), w("down_proj.weight"))

    def section(self, h, start, end, depth=None):
        for i in range(start, end):
            prefix = f"backbone.layers.{i}."

            def weight(name, prefix=prefix):
                return self.weights[prefix + "mixer." + name]

            is_mlp = self.c.layer_types[i] == "mlp"
            mixed = (
                self.mlp(h, weight) if is_mlp else self.attention(h, weight, i, depth)
            )
            a = self.weights[prefix + ("mlp_alpha" if is_mlp else "attn_alpha")]
            r = (a.float() * (self.c.ngpt_alpha_init / self.c.initializer_range)).abs()
            old = normalize(h).float()
            h = normalize(old + (normalize(mixed).float() - old) * r).to(h.dtype)
        return h

    @torch.inference_mode()
    def forward(self, ids):
        self.positions = torch.arange(
            self.offset, self.offset + len(ids), device="cuda"
        )
        self.distance = self.positions[:, None] - torch.arange(
            self.offset + len(ids), device="cuda"
        )
        h = F.embedding(
            torch.tensor(ids, device="cuda"), self.weights["backbone.embeddings.weight"]
        )
        start = self.c.n_input_layers
        end = start + self.c.n_recurrent_layers
        initial = self.section(h, 0, start)
        state = initial
        for j in range(self.loops):
            state = normalize(self.section(normalize(initial + state), start, end, j))
        final = self.section(state, end, self.c.num_hidden_layers)
        self.offset += len(ids)
        logits = F.linear(final[-1:], self.weights["lm_head.weight"])
        return (
            logits.float()
            * (self.weights["lm_head.logit_scale"].float() / self.c.initializer_range)
        )[0]
