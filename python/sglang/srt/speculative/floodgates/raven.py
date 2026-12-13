# SPDX-License-Identifier: Apache-2.0
# Adapted from Floodgates for SGLang inference. See NOTICE for revision and changes.
import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from sglang.srt.models.raven import initialize_recurrent_state

from . import gemm as fg
from .raven_weights import rope_interleaved, rotate_half


def _rms(x, w, eps: float):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).type_as(x) * w


def prep(res, dn, n_res, n_h, eps: float, sandwich: bool):
    """Previous layer's residual add (x = res + dn; sandwich: x = rms(x) * n_res) fused with this layer's norm_1.
    Returns (x, rms(x) * n_h); dn None: x = res."""
    if dn is None:
        x = res
    elif sandwich:
        x = _rms(res + dn, n_res, eps)
    else:
        x = res + dn
    return x, _rms(x, n_h, eps)


def finish(res, dn, n_res, eps: float, sandwich: bool):
    return _rms(res + dn, n_res, eps) if sandwich else res + dn


def rope_write(
    y, cos, sin, qk_bias, Kb, Vb, pos, H: int, KV: int, D: int, interleaved: bool
):
    """y (T, (H+2KV)*D) = fused qkv projection -> (qk bias) -> RoPE; writes k, v into rows `pos` of the caches
    (1, KV, tmax, D) in place; returns q (1, H, T, D) (strided view of the RoPE'd projection)."""
    T = y.shape[0]
    q, k, v = y.split([H * D, KV * D, KV * D], dim=-1)
    q = q.view(1, T, H, D)
    k = k.view(1, T, KV, D)
    v = v.view(1, T, KV, D)
    if qk_bias is not None:
        qb, kb = qk_bias.split(1, dim=0)
        q, k = (q + qb).to(q.dtype), (k + kb).to(q.dtype)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    if interleaved:
        q, k = rope_interleaved(q, cos, sin), rope_interleaved(k, cos, sin)
    else:
        q = q * cos[:, None] + rotate_half(q) * sin[:, None]
        k = k * cos[:, None] + rotate_half(k) * sin[:, None]
    Kb[:, :, pos] = k
    Vb[:, :, pos] = v
    return q  # (1, H, T, D) view; the attention kernel takes strides


def silu_mul(gu):
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def post_mid(x, o, n2, n3, eps: float, sandwich: bool):
    """x (T, d) residual stream, o = proj(attn) -> (x1, rms(x1) * n_mlp)  (sandwich: x1 = rms(o + x) * n2, norm n3)."""
    if sandwich:
        x1 = _rms(o + x, n2, eps)
        return x1, _rms(x1, n3, eps)
    x1 = x + o
    return x1, _rms(x1, n2, eps)


# fused_gemm.gemm configs (BN, BK, num_warps) per (padded rows TP, N, K) for the Raven shapes (runs/raven/tune_gemm.py, A100)
GEMM_CFG = {
    (16, 3072, 2048): (64, 256, 4),
    (16, 2048, 2048): (32, 512, 4),
    (16, 8192, 2048): (32, 64, 4),  # RL32 (Llama-3.2-1B dims)
    (16, 2048, 8192): (32, 512, 4),
    (16, 2048, 4096): (32, 512, 4),
    (16, 15840, 5280): (32, 256, 4),
    (16, 5280, 5280): (64, 256, 4),
    (16, 17920, 5280): (64, 256, 4),  # Huginn-0125
    (16, 5280, 17920): (64, 256, 4),
    (16, 5280, 10560): (64, 256, 4),
    (16, 128256, 2048): (128, 128, 4),
    (16, 65536, 5280): (128, 256, 4),
}  # lm_heads


# ---- split-KV decode attention (Triton): q (1, H, NQ, D) over the cache rows [0, pos0 + NQ) of ONE buffer -------------
# GQA (kv head = h // G), head dim padded to a power of 2 (Huginn: 96 -> 128), bf16 QK^T / PV on tensor cores, fp32 online
# softmax, P cast to bf16 before PV (flash-attention numerics).  CAUSAL: key j allowed for query t iff j <= pos0 + t
# (the new rows were written at pos0 .. pos0+NQ-1 by rope_write); FULL: all keys < pos0 + NQ (the drafter's slots see the
# context < cut and each other).  Grid (H, chunks of CH rows) -> partial (m, l, acc) -> combine -> (NQ, H*D) bf16.
# NQ = 1 and NQ = k+2 run the SAME kernel configuration, so the rows' results are bitwise identical between the plain
# step and the verification step (masked keys contribute exact zeros).
ATT_CH, ATT_BT = 256, 64


@triton.jit
def _att_combine(
    OP,
    MP,
    LP,
    O,
    soph,
    sops,
    sopt,
    smh,
    sms,
    sot,
    NS: tl.constexpr,
    NSP: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1)
    rs = tl.arange(0, NSP)
    sm = rs < NS
    m = tl.load(MP + h * smh + rs * sms + t, mask=sm, other=float("-inf"))
    l = tl.load(LP + h * smh + rs * sms + t, mask=sm, other=0.0)
    mx = tl.max(m, 0)
    w = tl.exp(m - mx)
    den = tl.sum(w * l, 0)
    rd = tl.arange(0, DP)
    dm = rd < D
    o = tl.load(
        OP + h * soph + rs[:, None] * sops + t * sopt + rd[None, :],
        mask=sm[:, None] & dm[None, :],
        other=0.0,
    )
    out = tl.sum(o * w[:, None], 0) / den
    tl.store(O + t * sot + h * D + rd, out.to(tl.bfloat16), mask=dm)


@triton.jit
def _gemm_lora_kernel(
    H,
    W,
    U,
    Bm,
    Y,
    N,
    K,
    T,
    swn,
    syt,
    sbn,
    TP: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    RP: tl.constexpr,
):
    pid = tl.program_id(0)
    rn = pid * BN + tl.arange(0, BN)
    rt = tl.arange(0, TP)
    rr = tl.arange(0, RP)
    acc = tl.zeros([TP, BN], tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        h = tl.load(
            H + rt[:, None] * K + rk[None, :],
            mask=(rt[:, None] < T) & (rk[None, :] < K),
            other=0.0,
        )
        w = tl.load(
            W + rn[:, None] * swn + rk[None, :],
            mask=(rn[:, None] < N) & (rk[None, :] < K),
            other=0.0,
        )
        acc += tl.dot(h, tl.trans(w))
    u = tl.load(U + rt[:, None] * RP + rr[None, :], mask=rt[:, None] < T, other=0.0)
    b = tl.load(Bm + rn[:, None] * sbn + rr[None, :], mask=rn[:, None] < N, other=0.0)
    delta = tl.dot(u, tl.trans(b), input_precision="ieee")
    out = acc.to(tl.bfloat16).to(tl.float32) + delta.to(tl.bfloat16).to(tl.float32)
    tl.store(
        Y + rt[:, None] * syt + rn[None, :],
        out.to(tl.bfloat16),
        mask=(rt[:, None] < T) & (rn[None, :] < N),
    )


def gemm_lora(h, W, u, B, cfg):
    """h (T, K) bf16, W (N, K) bf16, u (T, R) fp32 contiguous (R a power of 2), B (N, R) fp32 -> (T, N) bf16."""
    T, K = h.shape
    N = W.shape[0]
    R = u.shape[1]
    TP = max(16, triton.next_power_of_2(T))
    BN, BK, nw = cfg or (32, 256, 4)
    y = torch.empty(T, N, device=h.device, dtype=h.dtype)
    _gemm_lora_kernel[(triton.cdiv(N, BN),)](
        h,
        W,
        u,
        B,
        y,
        N,
        K,
        T,
        W.stride(0),
        y.stride(0),
        B.stride(0),
        TP=TP,
        BN=BN,
        BK=BK,
        RP=R,
        num_warps=nw,
    )
    return y


# ---- ragged batched split-KV attention (raven_engine._att_split per row and query tile) --------------------------------
@triton.jit
def _batt_split(
    Q,
    KC,
    VC,
    BASE,
    QS,
    QC,
    ROW,
    OP,
    MP,
    LP,
    sqh,
    sqt,
    skh,
    skt,
    svh,
    svt,
    soph,
    sops,
    sopt,
    smh,
    sms,
    sm_scale,
    TROW,
    NQT: tl.constexpr,
    NQP: tl.constexpr,
    D: tl.constexpr,
    DP: tl.constexpr,
    G: tl.constexpr,
    CH: tl.constexpr,
    BT: tl.constexpr,
    FULL: tl.constexpr,
):
    """Program (row b * NQT + query tile, head, cache chunk).  Row b's queries are packed tokens QS[b] .. QS[b] + QC[b] - 1 at
    positions BASE[b] .. ; its K/V live at flat rows ROW[b] * TROW + j.  CAUSAL: key j allowed for query t iff j <= its position;
    FULL: all keys < BASE[b] + QC[b] (draft slots)."""
    pid = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    b = pid // NQT
    t0 = (pid % NQT) * NQP
    kvh = h // G
    base = tl.load(BASE + b).to(tl.int32)
    q0 = tl.load(QS + b).to(tl.int32) + t0
    nqr = tl.load(QC + b).to(tl.int32)
    nq = nqr - t0
    pos0 = base + t0
    if FULL:
        L = base + nqr
    else:
        L = pos0 + tl.minimum(nq, NQP)
    L = tl.where(nq > 0, L, 0)
    rq = tl.arange(0, NQP)
    rd = tl.arange(0, DP)
    qm = rq < nq
    dm = rd < D
    q = tl.load(
        Q + h * sqh + (q0 + rq)[:, None] * sqt + rd[None, :],
        mask=qm[:, None] & dm[None, :],
        other=0.0,
    )
    m_i = tl.full([NQP], float("-inf"), tl.float32)
    l_i = tl.zeros([NQP], tl.float32)
    acc = tl.zeros([NQP, DP], tl.float32)
    crow = tl.load(ROW + b).to(tl.int32)
    kb = KC + kvh * skh + crow * TROW * skt
    vb = VC + kvh * svh + crow * TROW * svt
    start = s * CH
    end = tl.minimum(start + CH, L)
    for n0 in range(start, end, BT):
        rn = n0 + tl.arange(0, BT)
        km = rn < end
        k = tl.load(
            kb + rn[:, None] * skt + rd[None, :],
            mask=km[:, None] & dm[None, :],
            other=0.0,
        )
        v = tl.load(
            vb + rn[:, None] * svt + rd[None, :],
            mask=km[:, None] & dm[None, :],
            other=0.0,
        )
        qk = tl.dot(q, tl.trans(k)) * sm_scale
        if FULL:
            allowed = km[None, :] & (rq[:, None] < NQP)
        else:
            allowed = km[None, :] & (rn[None, :] <= pos0 + rq[:, None])
        qk = tl.where(allowed, qk, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp(m_i - m_safe)
        p = tl.exp(qk - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new
    tl.store(
        OP + h * soph + s * sops + (q0 + rq)[:, None] * sopt + rd[None, :],
        acc,
        mask=qm[:, None] & dm[None, :],
    )
    tl.store(MP + h * smh + s * sms + q0 + rq, m_i, mask=qm)
    tl.store(LP + h * smh + s * sms + q0 + rq, l_i, mask=qm)


class BatchAttention:
    def __init__(self, H, KV, D, tmax, nmax, device):
        self.H, self.KV, self.D, self.G, self.tmax = H, KV, D, H // KV, tmax
        self.DP = triton.next_power_of_2(D)
        self.scale = 1.0 / math.sqrt(D)
        self.NS = math.ceil(tmax / ATT_CH)
        self.nsc = self.NS  # cache chunks launched / merged by the next call (set per graph by the engine)
        self.op = torch.empty(
            H, self.NS, nmax, self.DP, device=device, dtype=torch.float32
        )
        self.mp = torch.empty(H, self.NS, nmax, device=device, dtype=torch.float32)
        self.lp = torch.empty(H, self.NS, nmax, device=device, dtype=torch.float32)

    def __call__(self, q, Kb, Vb, base, qs, qc, Bs, nqt, nqp, full, rows):
        """q (1, H, N, D) (stride(3) == 1) packed queries; Kb/Vb flat caches (1, KV, B*tmax, D); rows (Bs,) cache row of
        each packed row -> (N, H*D) bf16."""
        H, N, D = q.shape[1], q.shape[2], q.shape[3]
        op, mp, lp, ns = self.op, self.mp, self.lp, self.nsc
        _batt_split[(Bs * nqt, H, ns)](
            q,
            Kb,
            Vb,
            base,
            qs,
            qc,
            rows,
            op,
            mp,
            lp,
            q.stride(1),
            q.stride(2),
            Kb.stride(1),
            Kb.stride(2),
            Vb.stride(1),
            Vb.stride(2),
            op.stride(0),
            op.stride(1),
            op.stride(2),
            mp.stride(0),
            mp.stride(1),
            self.scale,
            self.tmax,
            NQT=nqt,
            NQP=nqp,
            D=D,
            DP=self.DP,
            G=self.G,
            CH=ATT_CH,
            BT=ATT_BT,
            FULL=full,
            num_warps=4,
            num_stages=2,
        )
        out = torch.empty(N, H * D, device=q.device, dtype=q.dtype)
        _att_combine[(H, N)](
            op,
            mp,
            lp,
            out,
            op.stride(0),
            op.stride(1),
            op.stride(2),
            mp.stride(0),
            mp.stride(1),
            out.stride(0),
            NS=ns,
            NSP=triton.next_power_of_2(ns),
            D=D,
            DP=self.DP,
            num_warps=4,
        )
        return out


# ---- row-wise elementwise kernels (ELT=triton; batch-invariant: one program per row, fixed reduction order) -------------
@triton.jit
def _rnd(v):
    """Exact bf16 round-to-nearest-even of an fp32 value in integer arithmetic (never contracted into an FMA)."""
    b = v.to(tl.int32, bitcast=True)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & -65536
    return b.to(tl.float32, bitcast=True)


@triton.jit
def _rms_row(x, w, eps, K: tl.constexpr):
    """raven_min.RMSNorm: (x * rsqrt(mean(x^2) + eps)) rounded to bf16, times the bf16 weight, rounded."""
    inv = tl.rsqrt(tl.sum(x * x, 0) / K + eps)
    return _rnd(_rnd(x * inv) * w)


@triton.jit
def _chain_kernel(
    A,
    Bt,
    W1,
    W2,
    YO,
    HO,
    eps,
    K: tl.constexpr,
    ADD: tl.constexpr,
    NORM1: tl.constexpr,
    OUTY: tl.constexpr,
    OUTH: tl.constexpr,
):
    """x = A [+ Bt (bf16 add)] [-> rms(x) * W1]; YO = x; HO = rms(x) * W2."""
    t = tl.program_id(0)
    rk = tl.arange(0, K)
    x = tl.load(A + t * K + rk).to(tl.float32)
    if ADD:
        x = _rnd(x + tl.load(Bt + t * K + rk).to(tl.float32))
    if NORM1:
        x = _rms_row(x, tl.load(W1 + rk).to(tl.float32), eps, K)
    if OUTY:
        tl.store(YO + t * K + rk, x.to(tl.bfloat16))
    if OUTH:
        h = _rms_row(x, tl.load(W2 + rk).to(tl.float32), eps, K)
        tl.store(HO + t * K + rk, h.to(tl.bfloat16))


def _chain(a, b, w1, w2, eps, add, norm1, outy, outh):
    T, K = a.shape
    yo = torch.empty_like(a) if outy else a
    ho = torch.empty_like(a) if outh else a
    _chain_kernel[(T,)](
        a,
        b if b is not None else a,
        w1 if w1 is not None else w2,
        w2 if w2 is not None else w1,
        yo,
        ho,
        eps,
        K=K,
        ADD=add,
        NORM1=norm1,
        OUTY=outy,
        OUTH=outh,
        num_warps=8,
    )
    return yo, ho


@triton.jit
def _rope_kv_kernel(
    Y,
    COS,
    SIN,
    QO,
    KC,
    VC,
    WPOS,
    syt,
    skh,
    skt,
    svh,
    svt,
    H: tl.constexpr,
    KV: tl.constexpr,
    D: tl.constexpr,
):
    """Non-interleaved RoPE of q (all heads) and k (KV heads) from the fused q,k,v projection (eager bf16 rounding:
    q*cos and rotate_half(q)*sin rounded, then the sum); k (roped) and v written at flat cache row WPOS[t]."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = D // 2
    rd = tl.arange(0, D)
    rr = (rd + HALF) % D
    sgn = tl.where(rd < HALF, -1.0, 1.0)
    c = tl.load(COS + t * D + rd).to(tl.float32)
    s = tl.load(SIN + t * D + rd).to(tl.float32)
    base = Y + t * syt
    q = tl.load(base + h * D + rd).to(tl.float32)
    qr = tl.load(base + h * D + rr).to(tl.float32)
    tl.store(
        QO + (t * H + h) * D + rd, (_rnd(q * c) + _rnd(sgn * qr * s)).to(tl.bfloat16)
    )
    if h < KV:
        kp = base + H * D + h * D
        k = tl.load(kp + rd).to(tl.float32)
        kr = tl.load(kp + rr).to(tl.float32)
        v = tl.load(base + (H + KV) * D + h * D + rd)
        p = tl.load(WPOS + t)
        tl.store(
            KC + h * skh + p * skt + rd,
            (_rnd(k * c) + _rnd(sgn * kr * s)).to(tl.bfloat16),
        )
        tl.store(VC + h * svh + p * svt + rd, v)


@triton.jit
def _silu_mul_kernel(GU, M, FF: tl.constexpr, BLOCK: tl.constexpr):
    """GU (T, 2 FF) = [gate | up] -> silu(gate) (rounded to bf16) * up (rounded)."""
    t = tl.program_id(0)
    pb = tl.program_id(1)
    r = pb * BLOCK + tl.arange(0, BLOCK)
    m = r < FF
    g = tl.load(GU + t * 2 * FF + r, mask=m, other=0.0).to(tl.float32)
    u = tl.load(GU + t * 2 * FF + FF + r, mask=m, other=0.0).to(tl.float32)
    s = _rnd(g / (1.0 + tl.exp(-g)))
    tl.store(M + t * FF + r, (s * u).to(tl.bfloat16), mask=m)


def silu_mul_t(gu):
    T, F2 = gu.shape
    FF = F2 // 2
    m = torch.empty(T, FF, device=gu.device, dtype=gu.dtype)
    _silu_mul_kernel[(T, triton.cdiv(FF, 1024))](gu, m, FF=FF, BLOCK=1024, num_warps=4)
    return m


class RavenStack:
    def __init__(self, m, dr, B, tmax, seed):
        self.seed = seed
        c = m.c
        dev, dt = m.device, m.dtype
        self.m, self.dr, self.B, self.tmax, self.dev = m, dr, B, tmax, dev
        self.H, self.KV = c["n_heads"], c["num_key_value_heads"]
        self.D = c["n_embd"] // self.H
        self.d_model, self.eps = c["n_embd"], c["norm_eps"]

        self.elt = (
            "inductor" if m.interleaved or m.core[0].qk_bias is not None else "triton"
        )
        self.gemm_tmax = int(os.environ.get("GEMM_TMAX", 64))
        self.pre_coda_norm = bool(getattr(m, "pre_coda_norm", False))
        self.sandwich, self.interleaved = m.core[0].sandwich, m.core[0].interleaved
        if self.elt == "triton":
            assert not self.interleaved and m.core[0].qk_bias is None, (
                "ELT=triton: non-interleaved RoPE, no qk bias (use ELT=inductor)"
            )
        assert m.adapter.bias is None
        self.keys_p = [("p", i) for i in range(len(m.prelude))]
        self.keys_c = [[("c", it, i) for i in range(len(m.core))] for it in range(m.R)]
        self.keys_o = [("o", i) for i in range(len(m.coda))]
        self.keys = self.keys_p + [k for ks in self.keys_c for k in ks] + self.keys_o
        self.K = {
            k: torch.zeros(1, self.KV, B * tmax, self.D, device=dev, dtype=dt)
            for k in self.keys
        }
        self.V = {
            k: torch.zeros(1, self.KV, B * tmax, self.D, device=dev, dtype=dt)
            for k in self.keys
        }
        self.k1_dr = (dr.k + 1) if dr is not None else 1
        self.nd_dr = (dr.k + (1 if dr.shift else 0)) if dr is not None else 0

        self.k = self.nd_dr
        self.ar = torch.arange(self.k + 1, device=dev)
        self.rowar = torch.arange(B, device=dev)
        self.Lc = torch.zeros(B, dtype=torch.long, device=dev)
        self.y = torch.zeros_like(self.Lc)
        nmax = B * (self.k + 1)
        self.sid_dr = torch.zeros(B, self.k1_dr, dtype=torch.long, device=dev)
        self.is_clean_dr = torch.zeros(B, self.k1_dr, dtype=torch.bool, device=dev)
        self.is_clean_dr[:, 0] = True
        self.att = BatchAttention(self.H, self.KV, self.D, tmax, nmax, dev)
        if self.elt == "inductor":
            self.c_prep = torch.compile(prep, dynamic=False)
            self.c_finish = torch.compile(finish, dynamic=False)

            self.c_mid = torch.compile(post_mid, dynamic=False)
            self.c_rms = torch.compile(_rms, dynamic=False)
            self.c_silu = torch.compile(silu_mul, dynamic=False)

        self.meta = {}
        self.c_rope = rope_write

    def initial(self, injected, pos, ids):
        return initialize_recurrent_state(
            injected,
            self.m.init_std,
            self.m.emb_scale,
            positions=pos.contiguous(),
            tokens=ids.contiguous(),
            seed=self.seed,
        )

    def target(self, ids, pos, owners, starts, counts):
        wpos = owners * self.tmax + pos
        at = (
            self.Lc,
            starts,
            counts,
            self.B,
            1,
            self._nqp(self.k + 1),
            False,
            self.rowar,
        )
        return self._target(ids, pos, wpos, at)

    def prefill(self, prompts):
        return torch.cat(
            [self.prefill1(prompt, i) for i, prompt in enumerate(prompts)], 0
        )

    # ---- elementwise dispatch ------------------------------------------------------------------------------------------
    def e_prep(self, x, dn, n_res, n_h):
        if self.elt == "inductor":
            return self.c_prep(x, dn, n_res, n_h, self.eps, self.sandwich)
        if dn is None:
            return x, _chain(x, None, None, n_h, self.eps, False, False, False, True)[1]
        return _chain(x, dn, n_res, n_h, self.eps, True, self.sandwich, True, True)

    def e_mid(self, x, o, n2, n3):
        if self.elt == "inductor":
            return self.c_mid(x, o, n2, n3, self.eps, self.sandwich)
        return _chain(
            x,
            o,
            n2,
            n3 if self.sandwich else n2,
            self.eps,
            True,
            self.sandwich,
            True,
            True,
        )

    def e_fin(self, blocks, x, dn):
        n4 = blocks[-1].norm_4.weight if self.sandwich else None
        if self.elt == "inductor":
            return self.c_finish(x, dn, n4, self.eps, self.sandwich)
        return _chain(x, dn, n4, None, self.eps, True, self.sandwich, True, False)[0]

    def e_rms(self, x, w):
        if self.elt == "inductor":
            return self.c_rms(x, w, self.eps)
        return _chain(x, None, w, None, self.eps, False, True, True, False)[0]

    def e_silu(self, gu):
        return self.c_silu(gu) if self.elt == "inductor" else silu_mul_t(gu)

    def e_rope(self, y, cos, sin, b, Kb, Vb, wpos):
        """-> q (1, H, T, D) view; k, v written at the flat cache rows wpos."""
        if self.elt == "inductor":
            return self.c_rope(
                y, cos, sin, b.qk_bias, Kb, Vb, wpos, b.H, b.KV, b.D, b.interleaved
            )
        T = y.shape[0]
        q = torch.empty(T, self.H, self.D, device=y.device, dtype=y.dtype)
        _rope_kv_kernel[(T, self.H)](
            y,
            cos[0],
            sin[0],
            q,
            Kb,
            Vb,
            wpos,
            y.stride(0),
            Kb.stride(1),
            Kb.stride(2),
            Vb.stride(1),
            Vb.stride(2),
            H=self.H,
            KV=self.KV,
            D=self.D,
            num_warps=1,
        )
        return q.view(1, T, self.H, self.D).transpose(1, 2)

    def _pre(self, s):
        return self.e_rms(s, self.m.ln_f.weight) if self.pre_coda_norm else s

    # ---- GEMMs -----------------------------------------------------------------------------------------------------------
    def _mm(self, h, W, silu=False):
        T, K = h.shape
        N = W.shape[0] // 2 if silu else W.shape[0]
        if (
            T <= self.gemm_tmax
        ):  # = raven_engine._mm (GEMM=triton) for every T the batch-1 engine sees
            return fg.gemm(
                h, W, silu, GEMM_CFG.get((max(16, 1 << (T - 1).bit_length()), N, K))
            )
        y = h @ W.t()
        return silu_mul_t(y) if silu else y

    def _lm(self, h):
        return self._mm(h, self.m.lm_head.weight)

    @staticmethod
    def _lora(x, l):
        return (x.float() @ l.A.t() @ l.B.t()).to(x.dtype)

    def _mm_lora(self, h, W, l):
        T, K = h.shape
        if T <= 16 and not (
            l.A.shape[0] & (l.A.shape[0] - 1)
        ):  # = raven_engine._mm_lora (batch-1 shapes)
            u = (h.float() @ l.A.t()).contiguous()
            return gemm_lora(h, W, u, l.B, GEMM_CFG.get((16, W.shape[0], K)))
        return self._mm(h, W) + self._lora(h, l)

    # ---- one stage of blocks over N packed tokens -------------------------------------------------------------------------
    def _stack(self, blocks, keys, x, cos, sin, wpos, at, lora=None):
        """at = (base, qs, qc, Bs, nqt, nqp, full, rows) for the attention.  Returns (x_last, dn_last)."""
        sw = self.sandwich
        n4 = None
        dn = None
        for i, (b, key) in enumerate(zip(blocks, keys)):
            lo = lora[i] if lora is not None else None
            Kb, Vb = self.K[key], self.V[key]
            x, h = self.e_prep(x, dn, n4, b.norm_1.weight)
            y = (
                self._mm(h, b.Wqkv.weight)
                if lo is None
                else self._mm_lora(h, b.Wqkv.weight, lo["Wqkv"])
            )
            q = self.e_rope(y, cos, sin, b, Kb, Vb, wpos)
            a = self.att(q, Kb, Vb, *at)
            o = (
                self._mm(a, b.proj.weight)
                if lo is None
                else self._mm_lora(a, b.proj.weight, lo["proj"])
            )
            x, h2 = self.e_mid(x, o, b.norm_2.weight, b.norm_3.weight if sw else None)
            if lo is None:
                dn = self._mm(self._mm(h2, b.fc.weight, silu=True), b.mlp_proj.weight)
            else:
                mm_ = self.e_silu(self._mm_lora(h2, b.fc.weight, lo["fc"]))
                dn = self._mm_lora(mm_, b.mlp_proj.weight, lo["mlp_proj"])
            n4 = b.norm_4.weight if sw else None
        return x, dn

    def _target(self, ids, pos, wpos, at, last=None):
        """Full model (prelude -> R core iterations -> coda) over packed tokens -> logits (N, V) (only rows `last` if given)."""
        m = self.m
        cos, sin = m.rope(pos[None])
        e = m.wte(ids) * m.emb_scale
        e = self.e_fin(
            m.prelude, *self._stack(m.prelude, self.keys_p, e, cos, sin, wpos, at)
        )
        s = self.initial(e, pos, ids)
        for it in range(m.R):
            s = self._mm(torch.cat([s, e], -1), m.adapter.weight)
            s = self.e_fin(
                m.core, *self._stack(m.core, self.keys_c[it], s, cos, sin, wpos, at)
            )
        s = self.e_fin(
            m.coda, *self._stack(m.coda, self.keys_o, self._pre(s), cos, sin, wpos, at)
        )
        if last is not None:
            s = s.index_select(0, last)
        return self._lm(self.e_rms(s, m.ln_f.weight))

    def _meta(self, Bs):
        mt = self.meta.get(Bs)
        if mt is None:
            ar = torch.arange(Bs, device=self.dev)
            mt = self.meta[Bs] = dict(
                qs1=ar,
                ones=torch.ones(Bs, dtype=torch.long, device=self.dev),
                qsd=ar * self.k1_dr,
                qcd=torch.full((Bs,), self.k1_dr, dtype=torch.long, device=self.dev),
            )
        return mt

    def _nqp(self, n):
        return max(16, triton.next_power_of_2(n))

    def draft(self):
        Bs = self.B
        dr, m, k1 = self.dr, self.m, self.k1_dr
        mt = self._meta(Bs)
        L = self.Lc[:Bs]
        pos = (L[:, None] + self.ar[:k1][None, :]).reshape(-1)
        wpos = (
            self.rowar[:Bs, None] * self.tmax + L[:, None] + self.ar[:k1][None, :]
        ).reshape(-1)
        cos, sin = m.rope(pos[None])
        at = (
            L,
            mt["qsd"],
            mt["qcd"],
            Bs,
            1,
            self._nqp(k1),
            True,
            self.rowar[:Bs],
        )  # full: as RavenEngine._draft
        self.sid_dr[:Bs, 0].copy_(self.y[:Bs])
        e_in = dr.slot_inputs(self.sid_dr[:Bs], self.is_clean_dr[:Bs]).reshape(
            Bs * k1, -1
        )
        nP, nC = dr.nP, dr.nC
        x = self.e_fin(
            m.prelude,
            *self._stack(
                m.prelude, self.keys_p, e_in, cos, sin, wpos, at, dr.lora[:nP]
            ),
        )
        s = self.initial(x, pos, self.sid_dr.flatten())
        for _ in range(getattr(dr, "iters", 1)):
            ae = torch.cat([s, x], -1)
            s = self._mm(ae, m.adapter.weight) + dr.lora_adapter(ae)
            s = self.e_fin(
                m.core,
                *self._stack(
                    m.core,
                    self.keys_c[-1],
                    s,
                    cos,
                    sin,
                    wpos,
                    at,
                    dr.lora[nP : nP + nC],
                ),
            )
        h = self.e_fin(
            m.coda,
            *self._stack(
                m.coda,
                self.keys_o,
                self._pre(s),
                cos,
                sin,
                wpos,
                at,
                dr.lora[nP + nC :],
            ),
        )
        lg = (
            self._lm(self.e_rms(h, m.ln_f.weight))
            .float()
            .view(Bs, k1, -1)[:, (0 if dr.shift else 1) :]
        )

        return lg

    @torch.no_grad()
    def prefill1(self, prompt, row):
        m = self.m
        P = len(prompt)
        o = row * self.tmax
        assert P + 1 < self.tmax
        ids = torch.tensor([prompt], device=self.dev)
        pos = torch.arange(P, device=self.dev)[None]
        cos, sin = m.rope(pos)

        def attn_for(key):
            def attn(q, k, v):
                self.K[key][:, :, o : o + P] = k
                self.V[key][:, :, o : o + P] = v
                return F.scaled_dot_product_attention(
                    q, k, v, is_causal=True, enable_gqa=True
                )

            return attn

        e = m.wte(ids) * m.emb_scale
        for li, b in enumerate(m.prelude):
            e = b(e, cos, sin, attn_for(("p", li)))
        s = self.initial(e[0], pos[0], ids[0])[None]
        for it in range(m.R):
            s = m.adapter(torch.cat([s, e], -1))
            for li, b in enumerate(m.core):
                s = b(s, cos, sin, attn_for(("c", it, li)))
        s = m.ln_f(s) if self.pre_coda_norm else s
        for li, b in enumerate(m.coda):
            s = b(s, cos, sin, attn_for(("o", li)))

        self.Lc[row].fill_(P)
        return m.lm_head(m.ln_f(s[0, -1:]))
