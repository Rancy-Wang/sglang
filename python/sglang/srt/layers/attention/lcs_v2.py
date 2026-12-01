"""BF16 paged MQ1/4/5 with graph-safe device lengths and FP32 tail merge.

SGLang page-size-one req_to_token indexes logical slots; depth_map translates
these to physical recurrent slots. Rejected tails never enter the main pool.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_paged_mq_stage1(Q, K, V, Table, Rows, DepthMap, L_ptr, PO, PL,
    QB: tl.constexpr, QQ: tl.constexpr, QH: tl.constexpr,
    KN: tl.constexpr, KH: tl.constexpr, WIDTH: tl.constexpr,
    Q_ROWS: tl.constexpr, H: tl.constexpr, D: tl.constexpr, S: tl.constexpr,
    SCALE: tl.constexpr, BM: tl.constexpr = 16, BN: tl.constexpr = 32):
    b, h, s = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.load(Rows + b).to(tl.int64)
    length = tl.load(L_ptr + b)
    chunk = tl.cdiv(tl.cdiv(length, BN), S) * BN
    start, end = s * chunk, tl.minimum((s + 1) * chunk, length)
    r, d, n = tl.arange(0, BM), tl.arange(0, D), tl.arange(0, BN)
    q = tl.load(Q + b * QB + r[:, None] * QQ + h * QH + d[None, :], r[:, None] < Q_ROWS, 0)
    m = tl.full((BM,), -1.e30, tl.float32)
    den = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    for offset in range(start, end, BN):
        pos = offset + n
        logical = tl.load(Table + row * WIDTH + pos, pos < end, 0).to(tl.int64)
        slot = tl.load(DepthMap + logical, pos < end, 0).to(tl.int64)
        k = tl.load(K + slot[:, None] * KN + h * KH + d[None, :], pos[:, None] < end, 0)
        v = tl.load(V + slot[:, None] * KN + h * KH + d[None, :], pos[:, None] < end, 0)
        scores = tl.dot(q, tl.trans(k))
        if Q_ROWS > 1:
            # The frozen SGLang AR target rounds each BF16 Q*K product
            # before its FP32 reduction. Reproduce that reduction directly;
            # all four target rows still share this single paged K/V load.
            # The fifth (draft) row keeps the Tensor Core arithmetic.
            for i in tl.static_range(4):
                qi = tl.load(Q + b * QB + i * QQ + h * QH + d)
                rounded_score = tl.sum((qi[None, :] * k).to(tl.float32), 1)
                scores = tl.where(r[:, None] == i, rounded_score[None, :], scores)
        scores = tl.where(pos[None, :] < end, scores * SCALE, -1.e30)
        nm = tl.maximum(m, tl.max(scores, 1))
        p = tl.where(pos[None, :] < end, tl.exp(scores - nm[:, None]), 0.)
        alpha = tl.exp(m - nm)
        # Preserve FP32 softmax weights using three BF16 Tensor Core products.
        # V is loaded once; the residual stays in registers (no KV quantization).
        p_hi = p.to(tl.bfloat16)
        residual = p - p_hi.to(tl.float32)
        p_lo = residual.to(tl.bfloat16)
        p_rest = (residual - p_lo.to(tl.float32)).to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot(p_hi, v) + tl.dot(p_lo, v) + tl.dot(p_rest, v)
        den = den * alpha + tl.sum(p, 1)
        m = nm
    base = ((b * Q_ROWS + r) * H + h) * S + s
    tl.store(PO + base[:, None] * D + d[None, :], acc / tl.maximum(den[:, None], 1.e-30), r[:, None] < Q_ROWS)
    tl.store(PL + base, tl.where(den > 0, m + tl.log(den), -1.e30), r < Q_ROWS)


@triton.jit
def _merge_splits_and_tail_kernel(Q, PO, PL, VK, VV, SK, SV, Mask, Out,
    QB: tl.constexpr, QQ: tl.constexpr, QH: tl.constexpr,
    OB: tl.constexpr, OQ: tl.constexpr, OH: tl.constexpr,
    MB: tl.constexpr, MQ: tl.constexpr, Q_ROWS: tl.constexpr,
    H: tl.constexpr, D: tl.constexpr, S: tl.constexpr, SCALE: tl.constexpr):
    b, rh = tl.program_id(0), tl.program_id(1)
    r, h = rh // H, rh % H
    d, t, s = tl.arange(0, D), tl.arange(0, 4), tl.arange(0, S)
    q = tl.load(Q + b * QB + r * QQ + h * QH + d)
    mask = Mask + b * MB + r * MQ
    vm, sm = tl.load(mask + t) != 0, tl.load(mask + 4 + t) != 0
    offsets = ((b * 4 + t[:, None]) * H + h) * D + d[None, :]
    # Mask loads: invalid old branches can hold NaNs, not just arbitrary values.
    vk = tl.load(VK + offsets, vm[:, None], 0).to(tl.float32)
    vv = tl.load(VV + offsets, vm[:, None], 0).to(tl.float32)
    sk = tl.load(SK + offsets, sm[:, None], 0).to(tl.float32)
    sv = tl.load(SV + offsets, sm[:, None], 0).to(tl.float32)
    vprod = vk * q[None, :].to(tl.float32)
    sprod = sk * q[None, :].to(tl.float32)
    if Q_ROWS > 1:
        vprod = tl.where(r < 4, vprod.to(tl.bfloat16).to(tl.float32), vprod)
        sprod = tl.where(r < 4, sprod.to(tl.bfloat16).to(tl.float32), sprod)
    vs = tl.where(vm, tl.sum(vprod, 1) * SCALE, -1.e30)
    ss = tl.where(sm, tl.sum(sprod, 1) * SCALE, -1.e30)
    base = ((b * Q_ROWS + r) * H + h) * S
    lse = tl.load(PL + base + s)
    m = tl.maximum(tl.max(lse, 0), tl.maximum(tl.max(vs, 0), tl.max(ss, 0)))
    pw = tl.where(lse > -1.e29, tl.exp(lse - m), 0.)
    vw, sw = tl.where(vm, tl.exp(vs - m), 0.), tl.where(sm, tl.exp(ss - m), 0.)
    po = tl.load(PO + (base + s[:, None]) * D + d[None, :])
    acc = tl.sum(po * pw[:, None], 0) + tl.sum(vv * vw[:, None], 0) + tl.sum(sv * sw[:, None], 0)
    den = tl.sum(pw, 0) + tl.sum(vw, 0) + tl.sum(sw, 0)
    tl.store(Out + b * OB + r * OQ + h * OH + d, acc / tl.maximum(den, 1.e-30))


def pick_splits(batch, heads, max_length, sm_count=108):
    occupancy = triton.next_power_of_2(triton.cdiv(sm_count * 2, batch * heads))
    work = triton.next_power_of_2(max(1, triton.cdiv(max_length, 256)))
    return max(1, min(32, occupancy, work))


class PagedMQAttention:
    """Graph-owned scratch; Q/Out views may have non-contiguous row strides."""
    def __init__(self, batch, rows, heads, dim, max_length, device, sm_count=108):
        if rows not in (1, 4, 5) or dim not in (64, 128):
            raise ValueError("LCS-v2 requires MQ1/4/5 and head dimension 64/128")
        self.splits = pick_splits(batch, heads, max_length, sm_count)
        self.partial = torch.empty((batch, rows, heads, self.splits, dim), device=device, dtype=torch.float32)
        self.lse = torch.empty((batch, rows, heads, self.splits), device=device, dtype=torch.float32)

    def __call__(self, q, k, v, table, rows, depth_map, lengths, vk, vv, sk, sv, mask, out):
        return PagedMQAttention.paged_mq_bf16(
            q, k, v, table, rows, depth_map, lengths, vk, vv, sk, sv, mask, out,
            self.partial, self.lse, self.splits)

    @staticmethod
    def paged_mq_bf16(q, k, v, table, rows, depth_map, lengths, vk, vv, sk, sv, mask, out,
                      partial, lse, splits):
        b, qr, h, d = q.shape
        if any(x.dtype != torch.bfloat16 for x in (q, k, v, vk, vv, sk, sv)):
            raise ValueError("LCS-v2 requires BF16 Q/K/V, including temporary tails")
        _bf16_paged_mq_stage1[(b, h, splits)](
            q, k, v, table, rows, depth_map, lengths, partial, lse,
            *q.stride()[:3], *k.stride()[:2], table.stride(0), qr, h, d,
            splits, d ** -.5, num_warps=4, num_stages=3)
        _merge_splits_and_tail_kernel[(b, qr * h)](
            q, partial, lse, vk, vv, sk, sv, mask, out,
            *q.stride()[:3], *out.stride()[:3], *mask.stride()[:2], qr, h, d,
            splits, d ** -.5, num_warps=4)
        return out


@triton.jit
def _commit_verified_tail(KPtrs, VPtrs, VK, VV, Slots, Counts, Offsets, DepthMap, Table, Rows, Lengths,
    B: tl.constexpr, LAYERS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    MAP_S: tl.constexpr, REQ_S: tl.constexpr, BLOCK: tl.constexpr):
    owner, plane, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, row = owner // 4, owner % 4
    ut, layer = plane // LAYERS, plane % LAYERS
    if row < tl.load(Counts + b):
        logical = tl.load(Slots + tl.load(Offsets + b) + row).to(tl.int64)
        physical = tl.load(DepthMap + ut * MAP_S + logical).to(tl.int64)
        x = tile * BLOCK + tl.arange(0, BLOCK)
        source = ((plane * B + b) * 4 + row) * H * D + x
        k, v = tl.load(VK + source, x < H * D, 0), tl.load(VV + source, x < H * D, 0)
        kp = tl.load(KPtrs + layer).to(tl.pointer_type(tl.bfloat16))
        vp = tl.load(VPtrs + layer).to(tl.pointer_type(tl.bfloat16))
        tl.store(kp + physical * H * D + x, k, x < H * D)
        tl.store(vp + physical * H * D + x, v, x < H * D)
        if plane == 0 and tile == 0:
            req = tl.load(Rows + b).to(tl.int64)
            length = tl.load(Lengths + b)
            tl.store(Table + req * REQ_S + length + row, logical)


def commit_verified_tail(k_ptrs, v_ptrs, vk, vv, slots, counts, depth_map, table, rows, lengths):
    """Publish accepted rows after all four target loops; lengths are old values.

    Use the first sum(counts) reserved slots, compacted by request. This leaves
    one contiguous reservation suffix to release, even though the slot IDs and
    their physical pages can be noncontiguous. Lengths advance after this op.
    """
    repeats, layers, b, width, h, d = vk.shape
    assert repeats == width == 4
    offsets = counts.cumsum(0) - counts
    _commit_verified_tail[(b * 4, repeats * layers, triton.cdiv(h * d, 256))](
        k_ptrs, v_ptrs, vk, vv, slots, counts, offsets, depth_map, table, rows, lengths,
        b, layers, h, d, depth_map.stride(0), table.stride(0), 256)
