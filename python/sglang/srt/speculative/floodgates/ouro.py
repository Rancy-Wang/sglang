# SPDX-License-Identifier: Apache-2.0
# Adapted from Floodgates for SGLang inference. See NOTICE for revision and changes.
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from . import gemm as fg
from .attention import BatchDecodeAttention

GEMM_TMAX = int(os.environ.get("GEMM_TMAX", 64))  # 0 = cuBLAS everywhere


@triton.jit
def _rope_kernel(Y, COS, SIN, QO, KO, syt, H: tl.constexpr, D: tl.constexpr):
    """Y (N, 3*H*D) fused q,k,v projection; COS/SIN (N, D); QO/KO (N, H, D): RoPE'd q, k computed in fp32 with one bf16
    rounding (= the inductor-compiled engine.rope_split)."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    rd = tl.arange(0, D)
    rr = (rd + HALF) % D
    sgn = tl.where(rd < HALF, -1.0, 1.0)
    c = tl.load(COS + t * D + rd).to(tl.float32)
    s = tl.load(SIN + t * D + rd).to(tl.float32)
    base = Y + t * syt + h * D
    q = tl.load(base + rd).to(tl.float32)
    qr = tl.load(base + rr).to(tl.float32)
    tl.store(QO + (t * H + h) * D + rd, (q * c + sgn * qr * s).to(tl.bfloat16))
    kb = base + H * D
    k = tl.load(kb + rd).to(tl.float32)
    kr = tl.load(kb + rr).to(tl.float32)
    tl.store(KO + (t * H + h) * D + rd, (k * c + sgn * kr * s).to(tl.bfloat16))


@triton.jit
def _silu_mul_kernel(GU, M, FF: tl.constexpr, BLOCK: tl.constexpr):
    """GU (T, 2 FF) = [gate | up] (bf16 GEMM output) -> M (T, FF) = silu(gate) * up with the rounding of the eager /
    fused_gemm epilogue (silu rounded to bf16, product rounded to bf16)."""
    t = tl.program_id(0)
    pb = tl.program_id(1)
    r = pb * BLOCK + tl.arange(0, BLOCK)
    m = r < FF
    g = tl.load(GU + t * 2 * FF + r, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + t * 2 * FF + FF + r, mask=m, other=0.0).to(tl.float32)
    s = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    tl.store(M + t * FF + r, (s * u).to(tl.bfloat16), mask=m)


def rope_qk(y, cos, sin, H, D):
    N = y.shape[0]
    q = torch.empty(N, H, D, device=y.device, dtype=y.dtype)
    k = torch.empty_like(q)
    _rope_kernel[(N, H)](y, cos, sin, q, k, y.stride(0), H=H, D=D, num_warps=1)
    return q, k


# fused_gemm configs (BN, BK, num_warps) per (padded rows TP, N, K) and the Triton/cuBLAS split, from
# runs/batch/dev/tune_gemm.py (A100-80GB, CUDA graphs, L2-defeating weight rotation): Triton wins every shape up to 32 rows
# and the K = 2048 shapes up to 64 rows; the down projection (K = 5632) goes to cuBLAS above 32 rows.
GCFG = {
    (16, 6144, 2048): (64, 128, 4),
    (32, 6144, 2048): (64, 128, 8),
    (64, 6144, 2048): (64, 128, 4),
    (16, 2048, 2048): (32, 512, 4),
    (32, 2048, 2048): (32, 512, 4),
    (64, 2048, 2048): (32, 256, 4),
    (16, 5632, 2048): (64, 128, 4),
    (32, 5632, 2048): (64, 128, 4),
    (64, 5632, 2048): (64, 128, 4),
    (16, 2048, 5632): (32, 512, 4),
    (32, 2048, 5632): (32, 512, 4),
}


def mm(h, W, silu=False):
    """h (T, K) @ W^T: fused_gemm small-M Triton kernels where they beat cuBLAS (GCFG), cuBLAS otherwise (+ SiLU*up kernel)."""
    T, K = h.shape
    Nout = W.shape[0] // 2 if silu else W.shape[0]
    TP = max(16, triton.next_power_of_2(T))
    cfg = GCFG.get((TP, Nout, K)) if T <= GEMM_TMAX else None
    if cfg is not None:
        return fg.gemm(h, W, silu, cfg)
    y = h @ W.t()
    if not silu:
        return y
    FF = y.shape[1] // 2
    m = torch.empty(T, FF, device=y.device, dtype=y.dtype)
    _silu_mul_kernel[(T, triton.cdiv(FF, 1024))](y, m, FF=FF, BLOCK=1024, num_warps=4)
    return m


class OuroStack:
    def __init__(self, ouro, dr, B, tmax):
        o = ouro
        c = o.c
        self.o, self.dr, self.B, self.tmax = o, dr, B, tmax
        self.R, self.NL, self.H, self.D = (
            o.R,
            o.L,
            c["num_attention_heads"],
            c["head_dim"],
        )
        self.eps = c["rms_norm_eps"]
        dev, dt = o.device, o.dtype
        self.dev = dev
        self.kc = torch.zeros(
            self.R, self.NL, B, self.H, tmax, self.D, device=dev, dtype=dt
        )
        self.vc = torch.zeros_like(self.kc)
        self.k = dr.k if dr is not None else 0
        k1 = self.k + 1
        self.k1 = k1
        self.fp32p = os.environ.get("FP32P", "1") == "1"
        self.atts = {}
        self.ar = torch.arange(max(B, k1) + 1, device=dev)
        self.ones = torch.ones(B, dtype=torch.long, device=dev)
        self.Lc = torch.zeros(B, dtype=torch.long, device=dev)
        self.y = torch.zeros(B, dtype=torch.long, device=dev)
        self.sid = torch.zeros(B, k1, dtype=torch.long, device=dev)
        self.is_clean = torch.zeros(B, k1, dtype=torch.bool, device=dev)
        self.is_clean[:, 0] = True
        self.t_in = self.is_clean.float()
        self.W = []
        for ly in o.layers:
            self.W.append(
                dict(
                    qkv=torch.cat(
                        [ly.q_proj.weight, ly.k_proj.weight, ly.v_proj.weight]
                    ).contiguous(),
                    o=ly.o_proj.weight,
                    gu=torch.cat([ly.gate_proj.weight, ly.up_proj.weight]).contiguous(),
                    d=ly.down_proj.weight,
                    n1=ly.input_layernorm.weight,
                    n2=ly.input_layernorm_2.weight,
                    n3=ly.post_attention_layernorm.weight,
                    n4=ly.post_attention_layernorm_2.weight,
                )
            )
        self.Wd = []
        for W, lm in zip(self.W, dr.lora):

            def dw(n):
                return lm[n].B.float() @ lm[n].A.float()

            qkv = W["qkv"].float() + torch.cat(
                [dw("q_proj"), dw("k_proj"), dw("v_proj")]
            )
            gu = W["gu"].float() + torch.cat([dw("gate_proj"), dw("up_proj")])
            self.Wd.append(
                dict(
                    W,
                    qkv=qkv.to(dt).contiguous(),
                    o=(W["o"].float() + dw("o_proj")).to(dt).contiguous(),
                    gu=gu.to(dt).contiguous(),
                    d=(W["d"].float() + dw("down_proj")).to(dt).contiguous(),
                )
            )
        self.meta = {}

    # ---- per sub-batch helpers ---------------------------------------------------------------------------------------
    def _att(self, Bs):
        a = self.atts.get(Bs)
        if a is None:
            a = self.atts[Bs] = BatchDecodeAttention(
                Bs,
                self.H,
                self.D,
                self.tmax,
                self.dev,
                nqp=max(16, triton.next_power_of_2(self.k1)),
                fp32p=self.fp32p,
            )
        return a

    def _meta(self, Bs):
        m = self.meta.get(Bs)
        if m is None:
            k1 = self.k1
            m = self.meta[Bs] = dict(
                qs1=torch.arange(Bs, device=self.dev),
                qc1=torch.ones(Bs, dtype=torch.long, device=self.dev),
                qsd=torch.arange(Bs, device=self.dev) * k1,
                qcd=torch.full((Bs,), k1, dtype=torch.long, device=self.dev),
            )
        return m

    def _stack(self, Bs, N, ids, pos, lens, qs, qc, one):
        o, eps, ns, H, D = self.o, self.eps, self.o.norm.weight, self.H, self.D
        cos, sin = o.rope(pos[None])
        cos, sin = cos[0], sin[0]
        att = self._att(Bs)
        res, dn, n_prev = o.embed_tokens(ids), None, None
        for ut in range(self.R):
            for li in range(self.NL):
                W = self.W[li]
                xo, h = fg.prep(
                    res, dn, n_prev, ns if (li == 0 and ut > 0) else None, W["n1"], eps
                )
                y = mm(h, W["qkv"])
                q, k = rope_qk(y, cos, sin, H, D)
                v = y.view(N, 3, H, D)[:, 2]
                a = att(
                    q.view(1, N, H, D).transpose(1, 2),
                    k.view(1, N, H, D).transpose(1, 2),
                    v.unsqueeze(0).transpose(1, 2),
                    self.kc[ut, li, :Bs],
                    self.vc[ut, li, :Bs],
                    lens,
                    qs,
                    qc,
                    full=False,
                    write=True,
                    one=one,
                )
                x1, h2 = fg.prep(
                    xo,
                    mm(a.transpose(1, 2).reshape(N, H * D), W["o"]),
                    W["n2"],
                    None,
                    W["n3"],
                    eps,
                )
                dn = mm(mm(h2, W["gu"], silu=True), W["d"])
                res, n_prev = x1, W["n4"]
        xf, _ = fg.prep(res, dn, n_prev, ns, ns, eps)
        return xf

    def target(self, ids, pos, owners, starts, counts):
        xf = self._stack(
            self.B,
            ids.numel(),
            ids,
            pos,
            self.Lc,
            starts,
            counts,
            ids.numel() == self.B,
        )
        return self.o.lm_head(xf)

    def draft(self):
        Bs = self.B
        o, dr, k1, eps, H, D = self.o, self.dr, self.k1, self.eps, self.H, self.D
        m = self._meta(Bs)
        Nd = Bs * k1
        L = self.Lc[:Bs]
        pos = (L[:, None] + self.ar[:k1][None, :]).reshape(1, Nd)
        cos, sin = o.rope(pos)
        self.sid[:Bs, 0].copy_(self.y[:Bs])
        h = dr.slot_inputs(
            None, self.sid[:Bs], self.is_clean[:Bs], self.t_in[:Bs], None
        ).reshape(1, Nd, -1)
        att = self._att(Bs)
        res, dn, n_prev, ns = h[0].contiguous(), None, None, o.norm.weight
        for li in range(self.NL):
            W = self.Wd[li]
            xo, hh = fg.prep(res, dn, n_prev, None, W["n1"], eps)
            y = mm(hh, W["qkv"])
            q, kk = rope_qk(y, cos[0], sin[0], H, D)
            v = y.view(Nd, 3, H, D)[:, 2]
            a = att(
                q.view(1, Nd, H, D).transpose(1, 2),
                kk.view(1, Nd, H, D).transpose(1, 2),
                v.unsqueeze(0).transpose(1, 2),
                self.kc[self.R - 1, li, :Bs],
                self.vc[self.R - 1, li, :Bs],
                L,
                m["qsd"],
                m["qcd"],
                full=True,
                write=False,
            )
            x1, h2 = fg.prep(
                xo,
                mm(a.transpose(1, 2).reshape(Nd, H * D), W["o"]),
                W["n2"],
                None,
                W["n3"],
                eps,
            )
            dn = mm(mm(h2, W["gu"], silu=True), W["d"])
            res, n_prev = x1, W["n4"]
        xf, _ = fg.prep(res, dn, n_prev, ns, ns, eps)
        lg = o.lm_head(xf).float().view(Bs, k1, -1)[:, 1:]

        return lg

    def prefill(self, prompts):
        rows = list(range(len(prompts)))
        o, dev, H, D, eps = self.o, self.dev, self.H, self.D, self.eps
        n = len(prompts)
        P = [len(p) for p in prompts]
        Pm = max(P)
        ids = torch.zeros(n, Pm, dtype=torch.long)
        for i, p in enumerate(prompts):
            ids[i, : len(p)] = torch.tensor(p)
        ids = ids.to(dev)
        pos = torch.arange(Pm, device=dev)[None].expand(n, Pm)
        cos, sin = o.rope(pos)
        ridx = torch.tensor(rows, device=dev)
        Pt = torch.tensor(P, device=dev)
        last = torch.arange(n, device=dev) * Pm + Pt - 1
        T, ns = n * Pm, o.norm.weight
        cos, sin = cos.reshape(T, D), sin.reshape(T, D)
        res, dn, n_prev = o.embed_tokens(ids.reshape(T)), None, None
        for ut in range(self.R):
            for li in range(self.NL):
                W = self.W[li]
                xo, h = fg.prep(
                    res, dn, n_prev, ns if (li == 0 and ut > 0) else None, W["n1"], eps
                )
                y = h @ W["qkv"].t()
                q, k = rope_qk(y, cos, sin, H, D)
                q = q.view(n, Pm, H, D).transpose(1, 2)
                k = k.view(n, Pm, H, D).transpose(1, 2)
                v = y.view(n, Pm, 3, H, D)[:, :, 2].transpose(1, 2)
                self.kc[ut, li][ridx, :, :Pm] = k
                self.vc[ut, li][ridx, :, :Pm] = v
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x1, h2 = fg.prep(
                    xo,
                    a.transpose(1, 2).reshape(T, H * D) @ W["o"].t(),
                    W["n2"],
                    None,
                    W["n3"],
                    eps,
                )
                gu = h2 @ W["gu"].t()
                FF = gu.shape[1] // 2
                m = torch.empty(T, FF, device=dev, dtype=gu.dtype)
                _silu_mul_kernel[(T, triton.cdiv(FF, 1024))](
                    gu, m, FF=FF, BLOCK=1024, num_warps=4
                )
                dn = m @ W["d"].t()
                res, n_prev = x1, W["n4"]
        xl, _ = fg.prep(
            res[last].contiguous(), dn[last].contiguous(), n_prev, ns, ns, eps
        )

        self.Lc[ridx] = Pt
        return o.lm_head(xl)
