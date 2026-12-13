# SPDX-License-Identifier: Apache-2.0
# Adapted from Floodgates for SGLang inference. See NOTICE for revision and changes.
import math

import torch
import torch.nn as nn

LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRA(nn.Module):
    def __init__(self, din, dout, r):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, din) / math.sqrt(din))
        self.B = nn.Parameter(torch.zeros(dout, r))

    def forward(self, x):
        return (x.float() @ self.A.t() @ self.B.t()).to(x.dtype)


def sinusoidal(t, dim):
    half = dim // 2
    f = torch.exp(
        -math.log(10000.0)
        * torch.arange(half, device=t.device, dtype=torch.float32)
        / half
    )
    a = t.float()[..., None] * f * 1000.0
    return torch.cat([a.sin(), a.cos()], dim=-1)


class LoopFlowDrafter(nn.Module):
    def __init__(
        self,
        ouro,
        k=8,
        rank=32,
        kappa=4.0,
        use_state=True,
        use_noise=True,
        flowmap=False,
        shift=False,
        ctx_loop=None,
        feedback=False,
        markov_rank=0,
    ):
        super().__init__()
        self.markov_rank = markov_rank  # > 0: low-rank bias on slot j's logits from the token drafted at slot j-1 (DSpark-style)
        self.feedback = feedback  # rounds > 1 take the previous round's drafted TOKENS as slot inputs (trained refinement)
        self.ouro, self.k, self.use_state, self.use_noise, self.flowmap = (
            ouro,
            k,
            use_state,
            use_noise,
            flowmap,
        )
        self.ctx_loop = ctx_loop  # which loop's K/V the slots read for the context (None = final loop; 0 = first loop, ablation)
        self.shift = shift  # next-token-aligned slots: slot j (incl. the clean slot 0) predicts the token at cut+j+1
        c = ouro.c
        d, f, V = c["hidden_size"], c["intermediate_size"], c["vocab_size"]
        self.d, self.V = d, V
        dims = {
            "q_proj": (d, d),
            "k_proj": (d, d),
            "v_proj": (d, d),
            "o_proj": (d, d),
            "gate_proj": (d, f),
            "up_proj": (d, f),
            "down_proj": (f, d),
        }
        self.lora = nn.ModuleList(
            [
                nn.ModuleDict({n: LoRA(*dims[n], rank) for n in LORA_TARGETS})
                for _ in range(ouro.L)
            ]
        )
        self.time_mlp = nn.Sequential(nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.time_mlp[2].weight)
        nn.init.zeros_(self.time_mlp[2].bias)
        if flowmap:  # flow map D_{s,t}: second time embedding of the jump t - s (zero-init: D_{s,t} = D_{s,s} at init)
            self.time_end_mlp = nn.Sequential(
                nn.Linear(256, d), nn.SiLU(), nn.Linear(d, d)
            )
            nn.init.zeros_(self.time_end_mlp[2].weight)
            nn.init.zeros_(self.time_end_mlp[2].bias)
        self.state_proj = nn.Linear(d, d, bias=False)
        nn.init.zeros_(self.state_proj.weight)
        self.mask_emb = nn.Parameter(
            torch.zeros(d)
        )  # "no flow" ablation: a learned mask input instead of noise
        self.draft_emb = nn.Parameter(
            torch.zeros(d)
        )  # added to fed-back draft tokens (marks them as provisional)
        # noise scale in vocab space: RMS(eps @ E) = kappa * RMS(token embedding)
        # eps ~ N(0, sigma^2 I_V) => RMS(eps @ E) = sigma * sqrt(V * mean(E^2)) = kappa * RMS(E) for sigma = kappa / sqrt(V)
        self.sigma = kappa / math.sqrt(V)
        if markov_rank:
            self.mk_a = nn.Embedding(V, markov_rank)
            nn.init.normal_(self.mk_a.weight, std=0.02)
            self.mk_b = nn.Linear(markov_rank, V, bias=False)
            nn.init.zeros_(self.mk_b.weight)  # zero-init: no effect at start
        self.to(ouro.device)

    def slot_inputs(self, x_vocab, clean_ids, is_clean, t, state, t_end=None):
        """x_vocab (N, S, V) float (noisy slots); clean_ids (N, S) long; is_clean (N, S) bool; t (N, S); state (N, S, d);
        t_end (N, S) end time of the flow-map jump (flowmap only; None = diagonal t_end = t)."""
        E = self.ouro.embed_tokens.weight
        if self.use_noise:
            noisy = x_vocab.to(E.dtype) @ E  # (N, S, d)
        else:
            noisy = self.mask_emb.to(E.dtype).expand(*clean_ids.shape, self.d)
        e = torch.where(is_clean[..., None], self.ouro.embed_tokens(clean_ids), noisy)
        e = e + self.time_mlp(sinusoidal(t, 256)).to(e.dtype)
        if self.flowmap:
            gap = torch.zeros_like(t) if t_end is None else t_end - t
            e = e + self.time_end_mlp(sinusoidal(gap, 256)).to(e.dtype)
        if self.use_state and state is not None:
            e = e + self.state_proj(self.ouro.norm(state).float()).to(e.dtype)
        return e


class RavenSelfDrafter(nn.Module):
    def __init__(
        self,
        m,
        k=8,
        rank=32,
        shift=False,
        feedback=False,
        iters=1,
        carry=False,
        causal=False,
    ):
        super().__init__()
        self.causal = causal  # slots attend causally to earlier slots (as the DAS-Wave window) instead of bidirectionally
        self.carry = carry  # rounds continue the core recurrence from the previous round's latent (depth accumulates)
        self.iters = iters  # core iterations inside one draft pass (LoRA shared across them, like the model's loop)
        self.shift = shift  # next-token-aligned slots: slot j (incl. clean slot 0) predicts the token at cut+j+1
        self.feedback = feedback  # rounds > 1 take the previous round's drafted TOKENS as slot inputs (trained refinement)
        self.m, self.k = m, k
        c = m.c
        d, f, V = c["n_embd"], c["intermediate_size"], c["padded_vocab_size"]
        H, KV = c["n_heads"], c["num_key_value_heads"]
        D = d // H
        self.d, self.V = d, V
        self.nP, self.nC, self.nO = len(m.prelude), len(m.core), len(m.coda)
        dims = {
            "Wqkv": (d, (H + 2 * KV) * D),
            "proj": (d, d),
            "fc": (d, 2 * f),
            "mlp_proj": (f, d),
        }
        self.lora = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        n: LoRA(*dims[n], rank)
                        for n in ("Wqkv", "proj", "fc", "mlp_proj")
                    }
                )
                for _ in range(self.nP + self.nC + self.nO)
            ]
        )
        self.lora_adapter = LoRA(2 * d, d, rank)
        self.mask_emb = nn.Parameter(torch.zeros(d))  # input of slots 1..k
        self.state_proj = nn.Linear(
            d, d, bias=False
        )  # carried state (rounds > 1), zero-init: round 1 = no state
        nn.init.zeros_(self.state_proj.weight)
        self.draft_emb = nn.Parameter(
            torch.zeros(d)
        )  # added to fed-back draft tokens (marks them as provisional)
        self.to(m.device)

    # ---- inputs -------------------------------------------------------------------------------------------------
    def slot_inputs(self, sid, is_clean):
        """sid (N, S) long (slot 0 = y_m), is_clean (N, S) bool -> (N, S, d) token embedding (clean) or mask embedding."""
        clean = self.m.wte(sid) * self.m.emb_scale
        return torch.where(
            is_clean[..., None], clean, self.mask_emb.to(clean.dtype).expand_as(clean)
        )
