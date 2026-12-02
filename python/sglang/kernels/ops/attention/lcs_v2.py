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
    MAP_S: tl.constexpr,
):
    d, n, t = tl.arange(0, D), tl.arange(0, 64), tl.arange(0, W)
    row, prefix = tl.load(Rows + b).to(tl.int64), tl.load(Lengths + b)
    map_offset = tl.load(Depths + b).to(tl.int64) * MAP_S if MAP_S else 0
    valid_tail = tl.load(Mask + b * MB + r * MQ + t) != 0
    length = prefix + tl.sum(valid_tail.to(tl.int32), 0)
    # Match decode_attention._fwd_kernel_stage1, including MIN_BLOCK_KV=32.
    chunk = tl.cdiv(tl.cdiv(length, S), 32) * 32
    start, end = split * chunk, tl.minimum((split + 1) * chunk, length)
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
            pk = tl.load(K + slot[:, None] * KN + h * KH + d[None, :], committed[:, None], 0)
            pv = tl.load(V + slot[:, None] * KN + h * KH + d[None, :], committed[:, None], 0)
            tail_offset = ((b * W + tail[:, None]) * H + h) * D + d[None, :]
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
    MAP_S: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    rh, split = tl.program_id(1), tl.program_id(2)
    _ar_verify_row(Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
                   b, rh // H, rh % H, split, QB, QQ, QH, KN, KH, WIDTH, MB, MQ,
                   H, D, W, S, SCALE, MAP_S)


@triton.jit
def _ar_verify_pair_stage1(
    Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
    QB: tl.constexpr, QQ: tl.constexpr, QH: tl.constexpr,
    KN: tl.constexpr, KH: tl.constexpr, WIDTH: tl.constexpr,
    MB: tl.constexpr, MQ: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr,
    MAP_S: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    rh, split = tl.program_id(1), tl.program_id(2)
    r, h = 2 * (rh // H), rh % H
    d, n, t = tl.arange(0, D), tl.arange(0, 64), tl.arange(0, W)
    row, prefix = tl.load(Rows + b).to(tl.int64), tl.load(Lengths + b)
    map_offset = tl.load(Depths + b).to(tl.int64) * MAP_S if MAP_S else 0
    length0 = prefix + tl.sum((tl.load(Mask + b * MB + r * MQ + t) != 0).to(tl.int32), 0)
    length1 = prefix + tl.sum((tl.load(Mask + b * MB + (r + 1) * MQ + t) != 0).to(tl.int32), 0)
    chunk0 = tl.cdiv(tl.cdiv(length0, S), 32) * 32
    chunk1 = tl.cdiv(tl.cdiv(length1, S), 32) * 32
    if chunk0 != chunk1:
        # Preserve native per-query partitions at a 32*S boundary.
        for i in tl.static_range(2):
            _ar_verify_row(Q, K, V, Table, Rows, DepthMap, Depths, Lengths, VK, VV, Mask, Partial, LSE,
                           b, r + i, h, split, QB, QQ, QH, KN, KH, WIDTH, MB, MQ,
                           H, D, W, S, SCALE, MAP_S)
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
                pk = tl.load(K + slot[:, None] * KN + h * KH + d[None, :], committed[:, None], 0)
                pv = tl.load(V + slot[:, None] * KN + h * KH + d[None, :], committed[:, None], 0)
                tail_offset = ((b * W + tail[:, None]) * H + h) * D + d[None, :]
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
    H: tl.constexpr, D: tl.constexpr, W: tl.constexpr, S: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    rh = tl.program_id(1)
    r, h = rh // H, rh % H
    d, t = tl.arange(0, D), tl.arange(0, W)
    prefix = tl.load(Lengths + b)
    valid_tail = tl.load(Mask + b * MB + r * MQ + t) != 0
    length = prefix + tl.sum(valid_tail.to(tl.int32), 0)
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
                         mask, out, partial, lse, splits, paired=True, depths=None):
    """Read causal target tails without committing them into the target pool."""
    b, _, h, d = q.shape
    width = vk.shape[1]
    stage1 = _ar_verify_pair_stage1 if paired else _ar_verify_stage1
    stage1[(b, (width // 2 if paired else width) * h, splits)](
        q, k, v, table, rows, depth_map, depths, lengths, vk, vv, mask, partial, lse,
        *q.stride()[:3], *k.stride()[:2], table.stride(0), *mask.stride()[:2],
        h, d, width, splits, d**-0.5, depth_map.stride(0) if depths is not None else 0,
        num_warps=4, num_stages=2,
    )
    _ar_verify_stage2[(b, width * h)](
        partial, lse, out, lengths, mask, *out.stride()[:3], *mask.stride()[:2],
        h, d, width, splits, num_warps=4, num_stages=2,
    )
    return out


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
    D: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    SCALE: tl.constexpr,
    MAP_S: tl.constexpr,
    BM: tl.constexpr = 16,
    BN: tl.constexpr = 32,
):
    b, h, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(Rows + b).to(tl.int64)
    map_offset = tl.load(Depths + b).to(tl.int64) * MAP_S if MAP_S else 0
    length = tl.load(L_ptr + b)
    chunk = tl.cdiv(tl.cdiv(length, BN), S) * BN
    start, end = s * chunk, tl.minimum((s + 1) * chunk, length)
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
        k = tl.load(K + slot[:, None] * KN + h * KH + d[None, :], pos[:, None] < end, 0)
        v = tl.load(V + slot[:, None] * KN + h * KH + d[None, :], pos[:, None] < end, 0)
        scores = tl.dot(q, tl.trans(k))
        if Q_ROWS > 1:
            # The frozen SGLang AR target rounds each BF16 Q*K product
            # before its FP32 reduction. Reproduce that reduction directly;
            # all four target rows still share this single paged K/V load.
            # The fifth (draft) row keeps the Tensor Core arithmetic.
            for i in tl.static_range(W):
                qi = tl.load(Q + b * QB + i * QQ + h * QH + d)
                rounded_score = tl.sum((qi[None, :] * k).to(tl.float32), 1)
                scores = tl.where(r[:, None] == i, rounded_score[None, :], scores)
        scores = tl.where(pos[None, :] < end, scores * SCALE, -1.0e30)
        nm = tl.maximum(m, tl.max(scores, 1))
        p = tl.where(pos[None, :] < end, tl.exp(scores - nm[:, None]), 0.0)
        alpha = tl.exp(m - nm)
        # Preserve FP32 softmax weights using three BF16 Tensor Core products.
        # V is loaded once; the residual stays in registers (no KV quantization).
        p_hi = p.to(tl.bfloat16)
        residual = p - p_hi.to(tl.float32)
        p_lo = residual.to(tl.bfloat16)
        p_rest = (residual - p_lo.to(tl.float32)).to(tl.bfloat16)
        acc = (
            acc * alpha[:, None] + tl.dot(p_hi, v) + tl.dot(p_lo, v) + tl.dot(p_rest, v)
        )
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
    D: tl.constexpr,
    W: tl.constexpr,
    S: tl.constexpr,
    SCALE: tl.constexpr,
):
    b, rh = tl.program_id(0), tl.program_id(1)
    r, h = rh // H, rh % H
    d, t, s = tl.arange(0, D), tl.arange(0, W), tl.arange(0, S)
    q = tl.load(Q + b * QB + r * QQ + h * QH + d)
    mask = Mask + b * MB + r * MQ
    vm, sm = tl.load(mask + t) != 0, tl.load(mask + W + t) != 0
    offsets = ((b * W + t[:, None]) * H + h) * D + d[None, :]
    # Mask loads: invalid old branches can hold NaNs, not just arbitrary values.
    vk = tl.load(VK + offsets, vm[:, None], 0).to(tl.float32)
    vv = tl.load(VV + offsets, vm[:, None], 0).to(tl.float32)
    sk = tl.load(SK + offsets, sm[:, None], 0).to(tl.float32)
    sv = tl.load(SV + offsets, sm[:, None], 0).to(tl.float32)
    vprod = vk * q[None, :].to(tl.float32)
    sprod = sk * q[None, :].to(tl.float32)
    if Q_ROWS > 1:
        vprod = tl.where(r < W, vprod.to(tl.bfloat16).to(tl.float32), vprod)
        sprod = tl.where(r < W, sprod.to(tl.bfloat16).to(tl.float32), sprod)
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
):
    b, qr, h, d = q.shape
    width = vk.shape[1]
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
        d,
        width,
        splits,
        d**-0.5,
        depth_map.stride(0) if depths is not None else 0,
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
        *q.stride()[:3],
        *out.stride()[:3],
        *mask.stride()[:2],
        qr,
        h,
        d,
        width,
        splits,
        d**-0.5,
        num_warps=4,
    )
    return out
