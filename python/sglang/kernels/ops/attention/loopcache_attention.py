# Adapted from LoopCache batching/shared_prefix.py and kernels/indexed_attention.py.
# Upstream MIT license: sglang/srt/speculative/loopcache/LICENSE.
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.ouro_attention import _ouro_attention


@triton.jit
def _partial(
    Q,
    K,
    V,
    ENDS,
    TK,
    TV,
    MASK,
    OUT,
    REQUEST_MAP,
    REQUEST_ROWS,
    BASE,
    TRUSTED,
    PLANES,
    MAP_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    QB: tl.constexpr,
    TB: tl.constexpr,
    UB: tl.constexpr,
    MB: tl.constexpr,
    EB: tl.constexpr,
    QH: tl.constexpr,
    QN: tl.constexpr,
    QD: tl.constexpr,
    KH: tl.constexpr,
    KT: tl.constexpr,
    KD: tl.constexpr,
    VH: tl.constexpr,
    VT: tl.constexpr,
    VD: tl.constexpr,
    TH: tl.constexpr,
    TT: tl.constexpr,
    TD: tl.constexpr,
    UH: tl.constexpr,
    UT: tl.constexpr,
    UD: tl.constexpr,
    MN: tl.constexpr,
    MT: tl.constexpr,
    EN: tl.constexpr,
    N: tl.constexpr,
    HQ: tl.constexpr,
    G: tl.constexpr,
    D: tl.constexpr,
    T: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BD: tl.constexpr,
    S: tl.constexpr,
    L: tl.constexpr,
    SCALE: tl.constexpr,
    TWOTERM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    bh = tl.program_id(1)
    h = bh % HQ
    b = bh // HQ
    sp = tl.program_id(2)
    kh = h // G
    Q += b * QB
    TK += b * TB
    TV += b * UB
    MASK += b * MB
    ENDS += b * EB
    request_row = tl.load(REQUEST_ROWS + b)
    base_pos = tl.load(BASE + b)
    ds = tl.arange(0, BD)
    ends = tl.load(ENDS + rows * EN, rows < N, other=-1)
    q = tl.load(
        Q + h * QH + rows[:, None] * QN + ds[None, :] * QD,
        (rows[:, None] < N) & (ds[None, :] < D),
        other=0,
    )
    m = tl.full((BM,), float("-inf"), tl.float32)
    den = tl.full((BM,), 0.0, tl.float32)
    acc = tl.full((BM, BD), 0.0, tl.float32)
    if sp < S - 1:
        # Static grid and bounded workspace. Distribute only visible tiles
        # across the prefix CTAs on replay, including partially filled batches.
        length = tl.minimum(tl.max(ends, axis=0) + 1, L)
        chunk = tl.cdiv(length, (S - 1) * BN) * BN
        begin = sp * chunk
        end = tl.minimum(begin + chunk, length)
        for start in range(begin, end, BN):
            ts = start + tl.arange(0, BN)
            logical = tl.load(
                REQUEST_MAP + request_row * MAP_STRIDE + ts,
                (ts < end) & (ts < base_pos),
                other=0,
            )
            tentative = tl.load(
                TRUSTED + b * WIDTH + ts - base_pos,
                (ts < end) & (ts >= base_pos) & (ts < base_pos + WIDTH),
                other=0,
            )
            logical = tl.where(ts < base_pos, logical, tentative)
            slots = tl.load(PLANES + logical, ts < end, other=0)
            k = tl.load(
                K + kh * KH + ds[:, None] * KD + slots[None, :] * KT,
                (ds[:, None] < D) & (ts[None, :] < end),
                other=0,
            )
            score = tl.dot(q, k).to(tl.float32) * SCALE
            allow = (
                (rows[:, None] < N)
                & (ts[None, :] < end)
                & (ts[None, :] <= ends[:, None])
            )
            score = tl.where(allow, score, float("-inf"))
            new_m = tl.maximum(m, tl.max(score, axis=1))
            safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
            prob = tl.exp(score - safe_m[:, None])
            alpha = tl.exp(m - safe_m)
            v = tl.load(
                V + kh * VH + slots[:, None] * VT + ds[None, :] * VD,
                (ts[:, None] < end) & (ds[None, :] < D),
                other=0,
            )
            hi = prob.to(q.dtype)
            acc = tl.dot(hi, v, acc * alpha[:, None])
            if TWOTERM:
                lo = (prob - hi.to(tl.float32)).to(q.dtype)
                acc = tl.dot(lo, v, acc)
            den = den * alpha + tl.sum(prob, axis=1)
            m = new_m
    else:
        for tail_start in range(0, T, BN):
            ts = tail_start + tl.arange(0, BN)
            k = tl.load(
                TK + kh * TH + ds[:, None] * TD + ts[None, :] * TT,
                (ds[:, None] < D) & (ts[None, :] < T),
                other=0,
            )
            allowed = tl.load(
                MASK + rows[:, None] * MN + ts[None, :] * MT,
                (rows[:, None] < N) & (ts[None, :] < T),
                other=False,
            )
            score = tl.dot(q, k).to(tl.float32) * SCALE
            score = tl.where(allowed, score, float("-inf"))
            new_m = tl.maximum(m, tl.max(score, axis=1))
            safe_m = tl.where(new_m == float("-inf"), 0.0, new_m)
            prob = tl.exp(score - safe_m[:, None])
            alpha = tl.exp(m - safe_m)
            v = tl.load(
                TV + kh * UH + ts[:, None] * UT + ds[None, :] * UD,
                (ts[:, None] < T) & (ds[None, :] < D),
                other=0,
            )
            hi = prob.to(q.dtype)
            acc = tl.dot(hi, v, acc * alpha[:, None])
            if TWOTERM:
                lo = (prob - hi.to(tl.float32)).to(q.dtype)
                acc = tl.dot(lo, v, acc)
            den = den * alpha + tl.sum(prob, axis=1)
            m = new_m
    base = (((b * N + rows) * HQ + h) * S + sp) * (D + 2)
    tl.store(
        OUT + base[:, None] + ds[None, :], acc, (rows[:, None] < N) & (ds[None, :] < D)
    )
    tl.store(OUT + base + D, m, rows < N)
    tl.store(OUT + base + D + 1, den, rows < N)


@triton.jit
def _merge(
    TMP,
    OUT,
    OH: tl.constexpr,
    ON: tl.constexpr,
    OD: tl.constexpr,
    HQ: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    SPLITS: tl.constexpr,
    BS: tl.constexpr,
):
    row = tl.program_id(0)
    h = tl.program_id(1)
    ss = tl.arange(0, BS)
    ds = tl.arange(0, BD)
    bases = ((row * HQ + h) * SPLITS + ss) * (D + 2)
    m = tl.load(TMP + bases + D, ss < SPLITS, other=float("-inf"))
    den = tl.load(TMP + bases + D + 1, ss < SPLITS, other=0.0)
    gmax = tl.max(m, axis=0)
    alpha = tl.where(den > 0, tl.exp(m - gmax), 0.0)
    acc = tl.load(
        TMP + bases[:, None] + ds[None, :],
        (ss[:, None] < SPLITS) & (ds[None, :] < D),
        other=0.0,
    )
    out = tl.sum(acc * alpha[:, None], axis=0) / tl.maximum(
        tl.sum(den * alpha, axis=0), 1e-30
    )
    tl.store(OUT + h * OH + row * ON + ds * OD, out, ds < D)


def loopcache_shared_prefix(
    q,
    key,
    value,
    ends,
    tail_key,
    tail_value,
    mask,
    request_map,
    request_rows,
    base,
    trusted_slots,
    planes,
    probability_mode="single",
):
    b, h, n, d = q.shape
    t = tail_key.shape[2]
    capacity = request_map.shape[1]
    # One extra split for the speculative tail. Do not specialize on
    # sequence lengths or size the workspace from the context limit.
    splits = min(16, max(2, triton.cdiv(256, b * h))) + 1
    tmp = torch.empty((b * n, h, splits, d + 2), device=q.device, dtype=torch.float32)
    out = torch.empty((b * n, h, d), device=q.device, dtype=q.dtype)
    _partial[triton.cdiv(n, 16), b * h, splits](
        q,
        key,
        value,
        ends,
        tail_key,
        tail_value,
        mask,
        tmp,
        request_map,
        request_rows,
        base,
        trusted_slots,
        planes,
        request_map.stride(0),
        trusted_slots.shape[1],
        q.stride(0),
        tail_key.stride(0),
        tail_value.stride(0),
        mask.stride(0),
        ends.stride(0),
        *q.stride()[1:],
        key.stride(1),
        key.stride(0),
        key.stride(2),
        value.stride(1),
        value.stride(0),
        value.stride(2),
        *tail_key.stride()[1:],
        *tail_value.stride()[1:],
        *mask.stride()[1:],
        ends.stride(1),
        n,
        h,
        h // key.shape[1],
        d,
        t,
        16,
        64,
        triton.next_power_of_2(d),
        splits,
        capacity,
        d ** (-0.5),
        probability_mode == "two_term",
        num_warps=4,
    )
    _merge[b * n, h](
        tmp,
        out,
        out.stride(1),
        out.stride(0),
        out.stride(2),
        h,
        d,
        triton.next_power_of_2(d),
        splits,
        triton.next_power_of_2(splits),
        num_warps=4,
    )
    return out.view(b, n, h, d).transpose(1, 2)


@triton.jit
def _exact_trusted(
    Q,
    K,
    V,
    KC,
    VC,
    OUT,
    REQ_MAP,
    ROWS,
    PAIRS,
    QP,
    STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    QB: tl.constexpr,
    QS: tl.constexpr,
    QH: tl.constexpr,
    KB: tl.constexpr,
    KS: tl.constexpr,
    KH: tl.constexpr,
    VB: tl.constexpr,
    VS: tl.constexpr,
    VH: tl.constexpr,
    CS: tl.constexpr,
    CH: tl.constexpr,
    OS: tl.constexpr,
    OH: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    SCALE: tl.constexpr,
):
    # FixedDepthSlots has one contiguous physical plane per depth. KC/VC
    # already point at that plane. The parent's row lookup at PAIRS+b+b
    # reads [0, prefix] for this request. QP addresses the compact output,
    # so skip the draft half in each of the three strided input views.
    b = tl.program_id(0)
    req = tl.load(ROWS + b)
    _ouro_attention(
        Q + b * (QB - WIDTH * QS),
        K + b * (KB - WIDTH * KS),
        V + b * (VB - WIDTH * VS),
        KC,
        VC,
        OUT,
        PAIRS + b,
        REQ_MAP + req * STRIDE,
        QP,
        QS,
        QH,
        KS,
        KH,
        VS,
        VH,
        CS,
        CH,
        CS,
        CH,
        OS,
        OH,
        GROUP,
        D,
        SCALE,
        False,
        16,
        32,
    )


def exact_trusted(q, k, v, key, value, request_map, rows, pairs, qptr, scale):
    b, n, h, d = q.shape
    out = q.new_empty(q.shape)
    _exact_trusted[b, h, 1](
        q,
        k,
        v,
        key,
        value,
        out,
        request_map,
        rows,
        pairs,
        qptr,
        request_map.stride(0),
        n,
        *q.stride()[:3],
        *k.stride()[:3],
        *v.stride()[:3],
        *key.stride()[:2],
        out.stride(1),
        out.stride(2),
        h // key.shape[1],
        d,
        scale,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
