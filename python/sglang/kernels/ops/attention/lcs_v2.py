"""BF16 paged multi-query attention with fused split and causal-tail merge."""

import torch
import triton
import triton.language as tl


@triton.jit
def _ar_verify_row(
    Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
    b, r, h, split,
    QB: tl.constexpr, QQ: tl.constexpr, QH: tl.constexpr,
    KN: tl.constexpr, KH: tl.constexpr, WIDTH: tl.constexpr,
    MB: tl.constexpr, MQ: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr,
    MAP_S: tl.constexpr, WINDOW: tl.constexpr, KV_HEADS: tl.constexpr,
):
    d, n, t = tl.arange(0, D), tl.arange(0, 64), tl.arange(0, W)
    row, prefix = tl.load(Rows + b).to(tl.int64), tl.load(Lengths + b)
    map_offset = tl.load(Depths + b).to(tl.int64) * MAP_S if MAP_S else 0
    valid_tail = tl.load(Mask + b * MB + r * MQ + t) != 0
    length = prefix + tl.sum(valid_tail.to(tl.int32), 0)
    # Clip each query *before* partitioning, including its causal tail.
    left = tl.maximum(length - WINDOW, 0) if WINDOW else 0
    length -= left
    kv_head = h // (H // KV_HEADS)
    # Match decode_attention._fwd_kernel_stage1, including MIN_BLOCK_KV=32.
    chunk = tl.cdiv(tl.cdiv(length, S), 32) * 32
    start, end = left + split * chunk, left + tl.minimum((split + 1) * chunk, length)
    maximum, denominator = -float("inf"), 0.0
    acc = tl.zeros((D,), tl.float32)
    if end > start:
        q = tl.load(Q + b * QB + r * QQ + h * QH + d)
        for offset in range(start, end, 64):
            pos = offset + n
            committed = (pos < prefix) & (pos < end)
            logical = tl.load(Table + row * WIDTH + pos, committed, 0).to(tl.int64)
            slot = tl.load(DepthMap + map_offset + logical, committed, 0).to(tl.int64)
            tail = pos - prefix
            uncommitted = (tail >= 0) & (pos < end)
            pk = tl.load(K + slot[:, None] * KN + kv_head * KH + d[None, :], committed[:, None], 0)
            pv = tl.load(V + slot[:, None] * KN + kv_head * KH + d[None, :], committed[:, None], 0)
            tail_offset = ((b * W + tail[:, None]) * KV_HEADS + kv_head) * D + d[None, :]
            tk = tl.load(VK + tail_offset, uncommitted[:, None], 0)
            tv = tl.load(VV + tail_offset, uncommitted[:, None], 0)
            k = tl.where(committed[:, None], pk, tk)
            v = tl.where(committed[:, None], pv, tv)
            scores = tl.sum((q[None, :] * k).to(tl.float32), 1)
            scores *= SCALE
            scores = tl.where(pos < end, scores, -float("inf"))
            next_maximum = tl.maximum(tl.max(scores, 0), maximum)
            rescale = tl.exp(maximum - next_maximum)
            p = tl.exp(scores - next_maximum)
            acc *= rescale
            acc += tl.sum(p[:, None] * v, 0)
            denominator = denominator * rescale + tl.sum(p, 0)
            maximum = next_maximum
        base = ((b * W + r) * H + h) * S + split
        tl.store(Partial + base * D + d, acc / denominator)
        tl.store(LSE + base, maximum + tl.log(denominator))


@triton.jit
def _ar_verify_stage1(
    Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
    QB: tl.constexpr, QQ: tl.constexpr, QH: tl.constexpr,
    KN: tl.constexpr, KH: tl.constexpr, WIDTH: tl.constexpr,
    MB: tl.constexpr, MQ: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr,
    MAP_S: tl.constexpr, WINDOW: tl.constexpr, KV_HEADS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    rh, split = tl.program_id(1), tl.program_id(2)
    _ar_verify_row(Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
                   b, rh // H, rh % H, split, QB, QQ, QH, KN, KH, WIDTH, MB, MQ,
                   H, D, W, S, SCALE, MAP_S, WINDOW, KV_HEADS)


@triton.jit
def _ar_verify_pair_stage1(
    Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
    QB: tl.constexpr, QQ: tl.constexpr, QH: tl.constexpr,
    KN: tl.constexpr, KH: tl.constexpr, WIDTH: tl.constexpr,
    MB: tl.constexpr, MQ: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr,
    MAP_S: tl.constexpr, WINDOW: tl.constexpr, KV_HEADS: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    rh, split = tl.program_id(1), tl.program_id(2)
    r, h = 2 * (rh // H), rh % H
    d, n, t = tl.arange(0, D), tl.arange(0, 64), tl.arange(0, W)
    row, prefix = tl.load(Rows + b).to(tl.int64), tl.load(Lengths + b)
    map_offset = tl.load(Depths + b).to(tl.int64) * MAP_S if MAP_S else 0
    length0 = prefix + tl.sum((tl.load(Mask + b * MB + r * MQ + t) != 0).to(tl.int32), 0)
    length1 = prefix + tl.sum((tl.load(Mask + b * MB + (r + 1) * MQ + t) != 0).to(tl.int32), 0)
    kv_head = h // (H // KV_HEADS)
    # Neighbouring queries may have different left edges. The full-attention
    # specialization retains its paired load and has no window comparisons.
    clipped = (tl.maximum(length0, length1) > WINDOW) if WINDOW else False
    chunk0 = tl.cdiv(tl.cdiv(length0, S), 32) * 32
    chunk1 = tl.cdiv(tl.cdiv(length1, S), 32) * 32
    if (chunk0 != chunk1) | clipped:
        # Preserve native per-query partitions at a 32*S boundary.
        for i in tl.static_range(2):
            _ar_verify_row(Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
                           b, r + i, h, split, QB, QQ, QH, KN, KH, WIDTH, MB, MQ,
                           H, D, W, S, SCALE, MAP_S, WINDOW, KV_HEADS)
    else:
        start = split * chunk0
        end0 = tl.minimum((split + 1) * chunk0, length0)
        end1 = tl.minimum((split + 1) * chunk0, length1)
        end = tl.maximum(end0, end1)
        maximum0, denominator0 = -float("inf"), 0.0
        maximum1, denominator1 = -float("inf"), 0.0
        acc0, acc1 = tl.zeros((D,), tl.float32), tl.zeros((D,), tl.float32)
        if end > start:
            q0 = tl.load(Q + b * QB + r * QQ + h * QH + d)
            q1 = tl.load(Q + b * QB + (r + 1) * QQ + h * QH + d)
            for offset in range(start, end, 64):
                pos = offset + n
                committed = (pos < prefix) & (pos < end)
                logical = tl.load(Table + row * WIDTH + pos, committed, 0).to(tl.int64)
                slot = tl.load(DepthMap + map_offset + logical, committed, 0).to(tl.int64)
                tail = pos - prefix
                uncommitted = (tail >= 0) & (pos < end)
                pk = tl.load(K + slot[:, None] * KN + kv_head * KH + d[None, :], committed[:, None], 0)
                pv = tl.load(V + slot[:, None] * KN + kv_head * KH + d[None, :], committed[:, None], 0)
                tail_offset = ((b * W + tail[:, None]) * KV_HEADS + kv_head) * D + d[None, :]
                tk = tl.load(VK + tail_offset, uncommitted[:, None], 0)
                tv = tl.load(VV + tail_offset, uncommitted[:, None], 0)
                k = tl.where(committed[:, None], pk, tk)
                v = tl.where(committed[:, None], pv, tv)
                scores0 = tl.sum((q0[None, :] * k).to(tl.float32), 1)
                scores0 *= SCALE
                scores0 = tl.where(pos < end0, scores0, -float("inf"))
                next0 = tl.maximum(tl.max(scores0, 0), maximum0)
                rescale0 = tl.exp(maximum0 - next0)
                p0 = tl.exp(scores0 - next0)
                acc0 *= rescale0
                acc0 += tl.sum(p0[:, None] * v, 0)
                denominator0 = denominator0 * rescale0 + tl.sum(p0, 0)
                maximum0 = next0
                scores1 = tl.sum((q1[None, :] * k).to(tl.float32), 1)
                scores1 *= SCALE
                scores1 = tl.where(pos < end1, scores1, -float("inf"))
                next1 = tl.maximum(tl.max(scores1, 0), maximum1)
                rescale1 = tl.exp(maximum1 - next1)
                p1 = tl.exp(scores1 - next1)
                acc1 *= rescale1
                acc1 += tl.sum(p1[:, None] * v, 0)
                denominator1 = denominator1 * rescale1 + tl.sum(p1, 0)
                maximum1 = next1
            base = ((b * W + r) * H + h) * S + split
            if end0 > start:
                tl.store(Partial + base * D + d, acc0 / denominator0)
                tl.store(LSE + base, maximum0 + tl.log(denominator0))
            if end1 > start:
                tl.store(Partial + (base + H * S) * D + d, acc1 / denominator1)
                tl.store(LSE + base + H * S, maximum1 + tl.log(denominator1))


@triton.jit
def _ar_verify_stage2(
    Partial, LSE, Out, Lengths, Mask,
    OB: tl.constexpr, OQ: tl.constexpr, OH: tl.constexpr,
    MB: tl.constexpr, MQ: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, S: tl.constexpr, WINDOW: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    rh = tl.program_id(1)
    r, h = rh // H, rh % H
    d, t = tl.arange(0, D), tl.arange(0, W)
    prefix = tl.load(Lengths + b)
    valid_tail = tl.load(Mask + b * MB + r * MQ + t) != 0
    length = prefix + tl.sum(valid_tail.to(tl.int32), 0)
    if WINDOW:
        length = tl.minimum(length, WINDOW)
    chunk = tl.cdiv(tl.cdiv(length, S), 32) * 32
    maximum, denominator = -float("inf"), 0.0
    acc = tl.zeros((D,), tl.float32)
    base = ((b * W + r) * H + h) * S
    # Same sequential reduction and compiler staging as native AR stage2.
    for split in tl.range(0, S, num_stages=2):
        start, end = split * chunk, tl.minimum((split + 1) * chunk, length)
        if end > start:
            value = tl.load(Partial + (base + split) * D + d)
            logit = tl.load(LSE + base + split)
            next_maximum = tl.maximum(logit, maximum)
            old_scale = tl.exp(maximum - next_maximum)
            acc *= old_scale
            weight = tl.exp(logit - next_maximum)
            acc += weight * value
            denominator = denominator * old_scale + weight
            maximum = next_maximum
    tl.store(Out + b * OB + r * OQ + h * OH + d, acc / denominator)


def ar_equivalent_verify(q, k, v, table, rows, depth_map, lengths, vk, vv,
                         mask, out, partial, lse, splits, paired=True, depths=None,
                         sliding_window=0):
    """Read causal target tails without committing them into the target pool."""
    b, _, h, d = q.shape
    width = vk.shape[1]
    kv_heads = vk.shape[2]
    if h % kv_heads or sliding_window < 0 or width not in (1, 2, 4, 8):
        raise ValueError("Unsupported causal verify shape or window")
    paired = paired and width > 1
    stage1 = _ar_verify_pair_stage1 if paired else _ar_verify_stage1
    stage1[(b, (width // 2 if paired else width) * h, splits)](
        q, k, v, table, rows, depth_map, depths, lengths, vk, vv, mask, partial, lse,
        *q.stride()[:3], *k.stride()[:2], table.stride(0), *mask.stride()[:2],
        h, d, width, splits, d**-0.5, depth_map.stride(0) if depths is not None else 0,
        sliding_window, kv_heads, num_warps=8 if d == 256 else 4,
        num_stages=1 if d == 256 else 2,
    )
    _ar_verify_stage2[(b, width * h)](
        partial, lse, out, lengths, mask, *out.stride()[:3], *mask.stride()[:2],
        h, d, width, splits, sliding_window, num_warps=4, num_stages=2,
    )
    return out


@triton.jit
def _crop_causal_indices(FullPtr, Full, LocalPtr, Local, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    stop = tl.load(FullPtr + row + 1)
    a = tl.load(LocalPtr + row)
    size = tl.load(LocalPtr + row + 1) - a
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(Full + stop - size + offset, offset < size, 0)
    tl.store(Local + a + offset, ids, offset < size)


def crop_causal_indices(ptr, indices, local_ptr, local_indices, window):
    """Gather the visible suffix once per role, shared by its local layers."""
    _crop_causal_indices[(ptr.numel() - 1, triton.cdiv(window, 256))](
        ptr, indices, local_ptr, local_indices, 256,
    )


@triton.jit
def _bf16_paged_mq_stage1(
    Q,
    K,
    V,
    Table,
    Rows,
    DepthMap,
    Depths,
    L_ptr,
    PO,
    PL,
    QB: tl.constexpr,
    QQ: tl.constexpr,
    QH: tl.constexpr,
    KN: tl.constexpr,
    KH: tl.constexpr,
    WIDTH: tl.constexpr,
    Q_ROWS: tl.constexpr,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    SCALE: tl.constexpr,
    MAP_S: tl.constexpr,
    WINDOW: tl.constexpr = 0,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 32,
):
    b, h, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(Rows + b).to(tl.int64)
    map_offset = tl.load(Depths + b).to(tl.int64) * MAP_S if MAP_S else 0
    length = tl.load(L_ptr + b)
    # Only hybrid draft attention has a window. The first query is at
    # position length, each subsequent slot advances the left edge by one.
    left = tl.maximum(0, length - WINDOW + 1) if WINDOW else 0
    chunk = tl.cdiv(tl.cdiv(length - left, BN), S) * BN
    start, end = left + s * chunk, tl.minimum(left + (s + 1) * chunk, length)
    r, d, n = tl.arange(0, BM), tl.arange(0, D), tl.arange(0, BN)
    q = tl.load(
        Q + b * QB + r[:, None] * QQ + h * QH + d[None, :], r[:, None] < Q_ROWS, 0
    )
    m = tl.full((BM,), -1.0e30, tl.float32)
    den = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    for offset in range(start, end, BN):
        pos = offset + n
        logical = tl.load(Table + row * WIDTH + pos, pos < end, 0).to(tl.int64)
        slot = tl.load(DepthMap + map_offset + logical, pos < end, 0).to(tl.int64)
        k = tl.load(K + slot[:, None] * KN + (h // (H // KVH)) * KH + d[None, :], pos[:, None] < end, 0)
        v = tl.load(V + slot[:, None] * KN + (h // (H // KVH)) * KH + d[None, :], pos[:, None] < end, 0)
        scores = tl.dot(q, tl.trans(k))
        visible = pos[None, :] < end
        if WINDOW:
            visible = visible & (length + r[:, None] - pos[None, :] < WINDOW)
        scores = tl.where(visible, scores * SCALE, -1.0e30)
        nm = tl.maximum(m, tl.max(scores, 1))
        p = tl.where(visible, tl.exp(scores - nm[:, None]), 0.0)
        alpha = tl.exp(m - nm)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        den = den * alpha + tl.sum(p, 1)
        m = nm
    base = ((b * Q_ROWS + r) * H + h) * S + s
    tl.store(
        PO + base[:, None] * D + d[None, :],
        acc / tl.maximum(den[:, None], 1.0e-30),
        r[:, None] < Q_ROWS,
    )
    tl.store(PL + base, tl.where(den > 0, m + tl.log(den), -1.0e30), r < Q_ROWS)


@triton.jit
def _merge_splits_and_tail_kernel(
    Q,
    PO,
    PL,
    VK,
    VV,
    SK,
    SV,
    Mask,
    Out,
    BankIDs,
    TailDepths,
    BANKED: tl.constexpr,
    VS: tl.constexpr,
    VB: tl.constexpr,
    SB: tl.constexpr,
    QB: tl.constexpr,
    QQ: tl.constexpr,
    QH: tl.constexpr,
    OB: tl.constexpr,
    OQ: tl.constexpr,
    OH: tl.constexpr,
    MB: tl.constexpr,
    MQ: tl.constexpr,
    Q_ROWS: tl.constexpr,
    H: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    SCALE: tl.constexpr,
):
    b, rh = tl.program_id(0), tl.program_id(1)
    r, h = rh // H, rh % H
    d, t, s = tl.arange(0, D), tl.arange(0, 8 if W == 7 else W), tl.arange(0, S)
    q = tl.load(Q + b * QB + r * QQ + h * QH + d)
    mask = Mask + b * MB + r * MQ
    # Physical stride is still W. Never read the next mask row for lane 7.
    vm = tl.load(mask + t, t < W, 0) != 0
    sm = tl.load(mask + W + t, t < W, 0) != 0
    owner = tl.load(BankIDs + b).to(tl.int64) if BANKED else b
    depth = tl.load(TailDepths + b).to(tl.int64) if BANKED else 0
    offsets = (t[:, None] * KVH + h // (H // KVH)) * D + d[None, :]
    voffsets = depth * VS + owner * VB + offsets
    soffsets = owner * SB + offsets
    # Mask loads: invalid old branches can hold NaNs, not just arbitrary values.
    vk = tl.load(VK + voffsets, vm[:, None], 0).to(tl.float32)
    vv = tl.load(VV + voffsets, vm[:, None], 0).to(tl.float32)
    sk = tl.load(SK + soffsets, sm[:, None], 0).to(tl.float32)
    sv = tl.load(SV + soffsets, sm[:, None], 0).to(tl.float32)
    vprod = vk * q[None, :].to(tl.float32)
    sprod = sk * q[None, :].to(tl.float32)
    vs = tl.where(vm, tl.sum(vprod, 1) * SCALE, -1.0e30)
    ss = tl.where(sm, tl.sum(sprod, 1) * SCALE, -1.0e30)
    base = ((b * Q_ROWS + r) * H + h) * S
    lse = tl.load(PL + base + s)
    m = tl.maximum(tl.max(lse, 0), tl.maximum(tl.max(vs, 0), tl.max(ss, 0)))
    pw = tl.where(lse > -1.0e29, tl.exp(lse - m), 0.0)
    vw, sw = tl.where(vm, tl.exp(vs - m), 0.0), tl.where(sm, tl.exp(ss - m), 0.0)
    po = tl.load(PO + (base + s[:, None]) * D + d[None, :])
    acc = (
        tl.sum(po * pw[:, None], 0)
        + tl.sum(vv * vw[:, None], 0)
        + tl.sum(sv * sw[:, None], 0)
    )
    den = tl.sum(pw, 0) + tl.sum(vw, 0) + tl.sum(sw, 0)
    tl.store(Out + b * OB + r * OQ + h * OH + d, acc / tl.maximum(den, 1.0e-30))


def paged_mq_bf16(
    q,
    k,
    v,
    table,
    rows,
    depth_map,
    lengths,
    vk,
    vv,
    sk,
    sv,
    mask,
    out,
    partial,
    lse,
    splits,
    depths=None,
    bank_ids=None,
    sliding_window=0,
):
    b, qr, h, d = q.shape
    width = vk.shape[-3]
    kv_heads = k.shape[-2]
    if h % kv_heads or vk.shape[-2] != kv_heads or sk.shape[-2] != kv_heads:
        raise ValueError("LCS MQ query/KV head layout mismatch")
    if any(x.dtype != torch.bfloat16 for x in (q, k, v, vk, vv, sk, sv)):
        raise ValueError("LCS-v2 requires BF16 Q/K/V, including temporary tails")
    _bf16_paged_mq_stage1[(b, h, splits)](
        q,
        k,
        v,
        table,
        rows,
        depth_map,
        depths,
        lengths,
        partial,
        lse,
        *q.stride()[:3],
        *k.stride()[:2],
        table.stride(0),
        qr,
        h,
        kv_heads,
        d,
        width,
        splits,
        d**-0.5,
        depth_map.stride(0) if depths is not None else 0,
        WINDOW=sliding_window,
        BN=64,
        num_warps=4,
        num_stages=3,
    )
    _merge_splits_and_tail_kernel[(b, qr * h)](
        q,
        partial,
        lse,
        vk,
        vv,
        sk,
        sv,
        mask,
        out,
        bank_ids,
        depths,
        bank_ids is not None,
        vk.stride(0) if bank_ids is not None else 0,
        vk.stride(-4),
        sk.stride(0),
        *q.stride()[:3],
        *out.stride()[:3],
        *mask.stride()[:2],
        qr,
        h,
        kv_heads,
        d,
        width,
        splits,
        d**-0.5,
        num_warps=4,
    )
    return out


@triton.jit
def _private_mq_split(Q, K, V, Table, Owners, Map, Depths, Lengths, Tail, Mask,
                      Partial, LSE, Positions,
                      R: tl.constexpr, H: tl.constexpr, KH: tl.constexpr,
                      D: tl.constexpr, BD: tl.constexpr, S: tl.constexpr,
                      WIDTH: tl.constexpr, MAP_S: tl.constexpr,
                      QB: tl.constexpr, QR: tl.constexpr, QH: tl.constexpr,
                      DEPTH_B: tl.constexpr, DEPTH_R: tl.constexpr,
                      TAIL_B: tl.constexpr, MASK_B: tl.constexpr, MASK_R: tl.constexpr,
                      T: tl.constexpr, KN: tl.constexpr, KS: tl.constexpr,
                      SCALE: tl.constexpr, SPEC_LOOPS: tl.constexpr = 4,
                      BN: tl.constexpr = 64, WINDOW: tl.constexpr = 0,
                      GROUP: tl.constexpr = 1, BR: tl.constexpr = 16):
    """One scan per Q head or KV group. Dory packs the partial prefix tile."""
    b, tile, split = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    lane, d, n = tl.arange(0, BR), tl.arange(0, BD), tl.arange(0, BN)
    r = lane // GROUP
    h = tile * GROUP + lane % GROUP
    kv_head = tile // ((H // KH) // GROUP)
    owner = tl.load(Owners + b).to(tl.int64)
    length = tl.where(owner != 0, tl.load(Lengths + b), 0)
    depth = tl.load(Depths + b * DEPTH_B).to(tl.int64) if MAP_S else 0
    q = tl.load(Q + b * QB + r[:, None] * QR + h[:, None] * QH + d[None, :],
                (r[:, None] < R) & (d[None, :] < D), 0)
    if WINDOW:
        # Compact tail counts cannot recover positions after a skipped slot.
        query_pos = tl.load(Positions + b * R + r, r < R, 0)
        left = tl.maximum(query_pos + 1 - WINDOW, 0)
        first = tl.min(tl.where(r < R, tl.minimum(left, length), length), 0)
    else:
        first = 0
    # Dory shares the last partial prefix tile with the causal tail. Keeping
    # the slots in order avoids a second BF16 P@V reduction for short inputs.
    extent = length + T if D == 256 else length
    chunk = tl.cdiv(tl.cdiv(extent - first, S), BN) * BN
    start = first + split * chunk
    end = tl.minimum(start + chunk, extent)
    maximum = tl.full((BR,), -float("inf"), tl.float32)
    denominator = tl.zeros((BR,), tl.float32)
    acc = tl.zeros((BR, BD), tl.float32)
    for offset in range(start, end, BN):
        pos = offset + n
        valid = (pos < end) & (owner != 0)
        prefix = valid & (pos < length) if D == 256 else valid
        logical = tl.load(Table + owner * WIDTH + pos, prefix, 0).to(tl.int64)
        allowed = prefix[None, :] & (r[:, None] < R)
        if WINDOW:
            allowed = allowed & (pos[None, :] >= left[:, None])
        if D == 256:
            # Slots are at most T positions from the query. Their visibility
            # is determined by the branch mask, not by compacted row lengths.
            t = pos - length
            causal = tl.load(Mask + b * MASK_B + r[:, None] * MASK_R + t[None, :],
                             (r[:, None] < R) & ((t >= 0) & valid)[None, :], 0)
            allowed = allowed | causal
            # Do not fetch unpublished slots, even when their P would be 0:
            # stale V can be NaN. Draft reads wrap only over the draft planes.
            used = tl.max(causal.to(tl.int32), 0) != 0
            tail = tl.load(Tail + b * TAIL_B + t, used, 0).to(tl.int64)
            logical = tl.where(used, tail, logical)
            valid = prefix | used
            plane = tl.where(t < T // 2, depth, depth % SPEC_LOOPS) if MAP_S else 0
            physical = tl.load(Map + plane * MAP_S + logical, valid, 0).to(tl.int64)
        else:
            physical = tl.load(Map + depth * MAP_S + logical, valid, 0).to(tl.int64)
        k = tl.load(K + physical[:, None] * KN + kv_head * KS + d[None, :],
                    valid[:, None] & (d[None, :] < D), 0)
        v = tl.load(V + physical[:, None] * KN + kv_head * KS + d[None, :],
                    valid[:, None] & (d[None, :] < D), 0)
        score = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE
        score = tl.where(allowed, score, -float("inf"))
        new_maximum = tl.maximum(maximum, tl.max(score, 1))
        safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
        rescale = tl.exp(maximum - safe_maximum)
        p = tl.exp(score - safe_maximum[:, None])
        acc = acc * rescale[:, None] + tl.dot(p.to(v.dtype), v)
        denominator = denominator * rescale + tl.sum(p, 1)
        maximum = new_maximum
    # Huginn/Raven retain their existing split-zero private block.
    if D != 256:
        if split == 0:
            valid = (n < T) & (owner != 0)
            causal = tl.load(Mask + b * MASK_B + r[:, None] * MASK_R + n[None, :],
                             (r[:, None] < R) & (n[None, :] < T), 0)
            allowed = valid[None, :] & causal & (r[:, None] < R)
            logical = tl.load(Tail + b * TAIL_B + n, valid, 0).to(tl.int64)
            # Verify tail slots [0, T//2) live at target depth; spec tail slots [T//2, T) wrap over step 0..SPEC_LOOPS-1.
            slot_depth = tl.where(n < (T // 2), depth, depth % SPEC_LOOPS) if MAP_S else 0
            physical = tl.load(Map + slot_depth * MAP_S + logical, valid, 0).to(tl.int64)
            k = tl.load(K + physical[:, None] * KN + kv_head * KS + d[None, :],
                        valid[:, None] & (d[None, :] < D), 0)
            v = tl.load(V + physical[:, None] * KN + kv_head * KS + d[None, :],
                        valid[:, None] & (d[None, :] < D), 0)
            score = tl.dot(q, tl.trans(k)).to(tl.float32) * SCALE
            score = tl.where(allowed, score, -float("inf"))
            new_maximum = tl.maximum(maximum, tl.max(score, 1))
            safe_maximum = tl.where(new_maximum == -float("inf"), 0., new_maximum)
            rescale = tl.exp(maximum - safe_maximum)
            p = tl.exp(score - safe_maximum[:, None])
            acc = acc * rescale[:, None] + tl.dot(p.to(v.dtype), v)
            denominator = denominator * rescale + tl.sum(p, 1)
            maximum = new_maximum
    base = ((b * H + h) * S + split) * R + r
    tl.store(Partial + base[:, None] * D + d[None, :],
             acc / tl.maximum(denominator[:, None], 1.e-20),
             (r[:, None] < R) & (d[None, :] < D))
    tl.store(LSE + base, tl.where(denominator > 0, maximum + tl.log(denominator), -float("inf")), r < R)


@triton.jit
def _private_mq_merge(Partial, LSE, Output, R: tl.constexpr, H: tl.constexpr,
                      D: tl.constexpr, BD: tl.constexpr, S: tl.constexpr,
                      BS: tl.constexpr):
    b, h, r = tl.program_id(0).to(tl.int64), tl.program_id(1), tl.program_id(2)
    s, d = tl.arange(0, BS), tl.arange(0, BD)
    base = ((b * H + h) * S + s) * R + r
    lse = tl.load(LSE + base, s < S, -float("inf"))
    maximum = tl.max(lse, 0)
    maximum = tl.where(maximum == -float("inf"), 0., maximum)
    p = tl.exp(lse - maximum)
    values = tl.load(Partial + base[:, None] * D + d[None, :],
                     (s[:, None] < S) & (d[None, :] < D), 0)
    result = tl.sum(values * p[:, None], 0) / tl.maximum(tl.sum(p, 0), 1.e-20)
    tl.store(Output + ((b * R + r) * H + h) * D + d, result, d < D)


def private_mq_attention(q, k, v, table, owners, depth_map, depths, lengths,
                         tail_slots, tail_mask, partial, lse, output,
                         spec_loops=4, *, positions=None, window=0,
                         group=1, bn=64, warps=4, stages=3):
    batch, rows, heads, dim = q.shape
    splits = partial.shape[2]
    if window and (positions is None or positions.numel() != batch * rows
                   or not positions.is_contiguous()):
        raise ValueError("Windowed shared attention needs one position per query")
    if group < 1 or heads % (k.shape[1] * group):
        raise ValueError("Query tile cannot cross KV heads")
    br = max(16, triton.next_power_of_2(rows * group))
    compiled = _private_mq_split[(batch, heads // group, splits)](
        q, k, v, table, owners, depth_map, depths, lengths, tail_slots, tail_mask,
        partial, lse, positions, rows, heads, k.shape[1], dim, triton.next_power_of_2(dim), splits,
        table.shape[1], depth_map.stride(0) if depth_map.shape[0] > 1 else 0,
        q.stride(0), q.stride(1), q.stride(2), depths.stride(0), depths.stride(1), tail_slots.stride(0),
        tail_mask.stride(0), tail_mask.stride(1), tail_slots.shape[1],
        k.stride(0), k.stride(1), dim ** -.5, spec_loops, bn, window, group, br,
        num_warps=warps, num_stages=stages)
    _private_mq_merge[(batch, heads, rows)](
        partial, lse, output, rows, heads, dim, triton.next_power_of_2(dim),
        splits, triton.next_power_of_2(splits), num_warps=4)
    return compiled
