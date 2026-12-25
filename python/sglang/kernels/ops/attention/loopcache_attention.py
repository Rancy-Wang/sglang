# Adapted from LoopCache batching/shared_prefix.py and kernels/indexed_attention.py.
# Upstream MIT license: sglang/srt/speculative/loopcache/LICENSE.
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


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
    OUT,
    REQ_MAP,
    ROWS,
    BASE,
    PLANE,
    SLOTS,
    VALID,
    STRIDE: tl.constexpr,
    QB: tl.constexpr,
    QN: tl.constexpr,
    QH: tl.constexpr,
    KV: tl.constexpr,
    KH: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    SCALE: tl.constexpr,
    D: tl.constexpr,
    N: tl.constexpr,
):
    # Match ouro_attention's tile order and normalized BF16 probabilities
    # without materializing a flattened index buffer for the maximum context.
    b, head = tl.program_id(0), tl.program_id(1)
    row = tl.load(ROWS + b)
    prefix = tl.load(BASE + b)
    i = tl.arange(0, 16)
    d = tl.arange(0, D)
    active = tl.load(VALID + b * WIDTH + i, i < WIDTH, other=False)
    q = tl.load(
        Q + b * QB + i[:, None] * QN + head * QH + d[None, :], active[:, None], other=0
    )
    maximum = tl.full((16,), -float("inf"), tl.float32)
    denominator = tl.zeros((16,), tl.float32)
    result = tl.zeros((16, D), tl.float32)
    for stage in tl.static_range(2):
        for start in range(0, prefix + WIDTH, N):
            cols = start + tl.arange(0, N)
            old = tl.load(REQ_MAP + row * STRIDE + cols, cols < prefix, other=0)
            new = tl.load(
                SLOTS + b * WIDTH + cols - prefix,
                (cols >= prefix) & (cols < prefix + WIDTH),
                other=0,
            )
            logical = tl.where(cols < prefix, old, new)
            physical = tl.load(PLANE + logical)
            # Inactive slots may belong to a rejected branch and contain NaNs.
            present = (cols < prefix) | tl.load(
                VALID + b * WIDTH + cols - prefix,
                (cols >= prefix) & (cols < prefix + WIDTH),
                other=False,
            )
            offsets = physical * KV + (head // GROUP) * KH
            k = tl.load(K + offsets[None, :] + d[:, None], present[None, :], other=0)
            scores = tl.dot(q, k).to(q.dtype).to(tl.float32)
            scores = (scores * SCALE).to(q.dtype).to(tl.float32)
            scores = tl.where(
                (cols[None, :] <= prefix + i[:, None]) & present[None, :],
                scores,
                -float("inf"),
            )
            if stage == 0:
                nxt = tl.maximum(maximum, tl.max(scores, 1))
                denominator = denominator * libdevice.exp(maximum - nxt) + tl.sum(
                    libdevice.exp(scores - nxt[:, None]), 1
                )
                maximum = nxt
            else:
                probs = tl.div_rn(
                    libdevice.exp(scores - maximum[:, None]), denominator[:, None]
                ).to(q.dtype)
                v = tl.load(
                    V + offsets[:, None] + d[None, :], present[:, None], other=0
                )
                result += tl.dot(probs, v)
    out = ((b * WIDTH + i) * HEADS + head) * D
    tl.store(
        OUT + out[:, None] + d[None, :],
        tl.where(active[:, None], result, 0.0),
        i[:, None] < WIDTH,
    )


def exact_trusted(q, key, value, request_map, rows, base, plane, slots, valid, scale):
    b, h, n, d = q.shape
    out = q.new_empty((b, n, h, d))
    _exact_trusted[b, h](
        q,
        key,
        value,
        out,
        request_map,
        rows,
        base,
        plane,
        slots,
        valid,
        request_map.stride(0),
        q.stride(0),
        q.stride(2),
        q.stride(1),
        key.stride(0),
        key.stride(1),
        n,
        h,
        h // key.shape[1],
        scale,
        d,
        32,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out
