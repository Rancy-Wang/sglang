"""Page-one Context attention over request-local half-open key lifetimes."""

import itertools
from dataclasses import dataclass

import numpy as np
import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
except ImportError:
    # Metadata and the reference implementation also run on CPU-only hosts.
    triton = None


@dataclass(frozen=True)
class IntervalPlan:
    qo: torch.Tensor
    kv: torch.Tensor
    tile_ptr: torch.Tensor
    slots: torch.Tensor
    valid_from: torch.Tensor
    valid_until: torch.Tensor
    extrema: torch.Tensor
    max_q: int
    block_n: int

    @classmethod
    def build(cls, requests, occurrence_slots, block_n=64):
        """Pack per-request (query count, occurrence IDs, from, until) once."""
        if block_n < 16 or block_n & (block_n - 1):
            raise ValueError("Interval tile size must be a power of two >= 16")
        qlens, ids, starts, ends = zip(*requests)
        klens = list(map(len, ids))
        if min(qlens) <= 0 or min(klens) <= 0:
            raise ValueError("Empty Context interval request")
        qo = np.cumsum([0, *qlens], dtype=np.int64)
        kv = np.cumsum([0, *klens], dtype=np.int64)
        if max(kv[-1], qo[-1]) > np.iinfo(np.int32).max:
            raise ValueError("Interval metadata exceeds int32 capacity")
        ntiles = (np.asarray(klens) + block_n - 1) // block_n
        tile_ptr = np.cumsum(np.r_[0, ntiles])
        offsets = np.concatenate(
            [np.arange(a, b, block_n) for a, b in itertools.pairwise(kv)]
        )
        start, end = np.concatenate(starts), np.concatenate(ends)
        # reduceat stops at the next tile start, including short tails at
        # request boundaries. Padding must not affect any of the four extrema.
        extrema = np.stack(
            (
                np.minimum.reduceat(start, offsets),
                np.maximum.reduceat(start, offsets),
                np.minimum.reduceat(end, offsets),
                np.maximum.reduceat(end, offsets),
            ),
            axis=1,
        )
        fields = (qo, kv, tile_ptr, np.concatenate(ids), start, end, extrema.ravel())
        data = torch.from_numpy(np.concatenate(fields).astype(np.int32)).to(
            occurrence_slots.device, non_blocking=True
        )
        q, k, tiles, occurrences, lo, hi, limits = data.split(list(map(len, fields)))
        slots = occurrence_slots.index_select(0, occurrences)
        return cls(q, k, tiles, slots, lo, hi, limits.view(-1, 4), max(qlens), block_n)


def pack_context_masks(masks, qo, lengths, byte_ptr, device):
    """Little-endian row-major bits, rounded to bytes only between requests.

    The source is one packed pattern per segment plus two ints per query.
    GPU workers write a byte exactly once even when it spans query rows.
    """
    rows, patterns = zip(*masks)
    total = int(byte_ptr[-1])
    if device.type == "cpu":
        out = np.zeros(total, dtype=np.uint8)
        for (layout, bitmap), width, ptr in zip(masks, lengths, byte_ptr.tolist()):
            # Bound temporary storage even when testing full-size prompts.
            bits = len(layout) * width
            for first in range(0, bits, 1 << 18):
                idx = np.arange(first, min(first + (1 << 18), bits))
                r, c = np.divmod(idx, width)
                byte = bitmap[layout[r, 0] + c // 8]
                live = (c <= layout[r, 1]) & ((byte >> (c % 8)) & 1).astype(bool)
                chunk = np.packbits(live, bitorder="little")
                start = ptr + first // 8
                out[start : start + len(chunk)] = chunk
        return torch.from_numpy(out)
    if triton is None:
        raise RuntimeError("Context mask packing requires Triton")
    params = np.stack(
        (
            qo[:-1].numpy(),
            np.diff(qo.numpy()),
            lengths,
            byte_ptr[:-1].numpy(),
            np.cumsum([0] + [len(p) for p in patterns[:-1]]),
        ),
        axis=1,
    )
    if sum(map(len, patterns)) > np.iinfo(np.int32).max:
        raise ValueError("Segment bitmap offsets exceed int32 capacity")
    config = torch.from_numpy(params.astype(np.int32)).to(device, non_blocking=True)
    layout = torch.from_numpy(np.concatenate(rows)).to(device, non_blocking=True)
    bitmap = torch.from_numpy(np.concatenate(patterns)).to(device, non_blocking=True)
    result = torch.empty(total, dtype=torch.uint8, device=device)
    block = 2048
    grid = (
        triton.cdiv(max(int(n) * k for n, k in zip(params[:, 1], lengths)), block),
        len(masks),
    )
    _pack_mask_kernel[grid](config, layout, bitmap, result, BLOCK=block)
    return result


def context_interval_attention_ref(
    q,
    k_pool,
    v_pool,
    plan,
    *,
    sm_scale=None,
    logit_cap=0.0,
    sinks=None,
    return_lse=False,
):
    """Dense FP32 reference. Duplicate slots represent disjoint lifetimes."""
    scale = q.shape[-1] ** -0.5 if sm_scale is None else sm_scale
    if q.shape[1] % k_pool.shape[1]:
        raise ValueError("GQA needs an integral group size")
    groups = q.shape[1] // k_pool.shape[1]
    result, normalizers = [], []
    qo, kv = plan.qo.tolist(), plan.kv.tolist()
    for a, b, x, y in zip(qo, qo[1:], kv, kv[1:]):
        rows = torch.arange(b - a, device=q.device)[:, None]
        live = (rows >= plan.valid_from[x:y]) & (rows < plan.valid_until[x:y])
        ids = plan.slots[x:y].long()
        keys = k_pool[ids].float().repeat_interleave(groups, dim=1)
        values = v_pool[ids].float().repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q[a:b].float(), keys) * scale
        if logit_cap:
            scores = logit_cap * torch.tanh(scores / logit_cap)
        scores.masked_fill_(~live[:, None, :], -torch.inf)
        lse = scores.logsumexp(-1)
        if sinks is not None:
            lse = torch.logaddexp(lse, sinks.float())
        safe = torch.where(lse == -torch.inf, 0.0, lse)
        weights = torch.exp(scores - safe[:, :, None])
        result.append(torch.einsum("qhk,khd->qhd", weights, values))
        normalizers.append(lse)
    out = torch.cat(result).to(q.dtype)
    return (out, torch.cat(normalizers)) if return_lse else out


if triton is not None:

    @triton.jit
    def _pack_mask_kernel(Config, Layout, Patterns, Result, BLOCK: tl.constexpr):
        cfg = Config + tl.program_id(1) * 5
        q0 = tl.load(cfg).to(tl.int64)
        nq = tl.load(cfg + 1).to(tl.int64)
        width = tl.load(cfg + 2).to(tl.int64)
        dst = tl.load(cfg + 3).to(tl.int64)
        source = tl.load(cfg + 4).to(tl.int64)
        first = tl.program_id(0).to(tl.int64) * BLOCK
        if first >= nq * width:
            return
        index = first + tl.arange(0, BLOCK)
        row = index // width
        col = index - row * width
        valid = row < nq
        rowptr = Layout + (q0 + row) * 2
        pattern = tl.load(rowptr, mask=valid, other=0).to(tl.int64)
        cutoff = tl.load(rowptr + 1, mask=valid, other=0)
        byte = tl.load(Patterns + source + pattern + col // 8, mask=valid, other=0)
        value = ((byte.to(tl.int32) >> (col % 8)) & 1) & (col <= cutoff).to(tl.int32)
        value = tl.where(valid, value, 0)
        lanes = value << (tl.arange(0, BLOCK) % 8)
        packed = tl.sum(tl.reshape(lanes, (BLOCK // 8, 8)), axis=1)
        offset = first // 8 + tl.arange(0, BLOCK // 8)
        tl.store(
            Result + dst + offset, packed.to(tl.uint8), mask=offset * 8 < nq * width
        )

    @triton.jit
    def _interval_kernel(
        Q,
        K,
        V,
        O,
        LSE,
        Sinks,
        QO,
        KV,
        TilePtr,
        Slots,
        ValidFrom,
        ValidUntil,
        Extrema,
        scale,
        stride_qn,
        stride_qh,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        HEADS: tl.constexpr,
        GROUP: tl.constexpr,
        DIM: tl.constexpr,
        CAP: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        req = tl.program_id(2)
        head = tl.program_id(1)
        kv_head = head // GROUP
        q_base = tl.load(QO + req)
        length = tl.load(QO + req + 1) - q_base
        left = tl.program_id(0) * BLOCK_M
        if left >= length:
            return
        right = tl.minimum(length, left + BLOCK_M) - 1
        qi = left + tl.arange(0, BLOCK_M)
        d = tl.arange(0, BLOCK_D)
        rows = (q_base + qi).to(tl.int64)
        valid = (qi[:, None] < length) & (d[None, :] < DIM)
        q = tl.load(
            Q + rows[:, None] * stride_qn + head * stride_qh + d[None, :],
            mask=valid,
            other=0.0,
        )
        m = tl.full((BLOCK_M,), -float("inf"), tl.float32)
        denom = tl.zeros((BLOCK_M,), tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
        lo = tl.load(TilePtr + req)
        hi = tl.load(TilePtr + req + 1)
        k_start = tl.load(KV + req)
        k_end = tl.load(KV + req + 1)
        for tile in range(lo, hi):
            bounds = Extrema + 4 * tile
            min_from = tl.load(bounds)
            max_until = tl.load(bounds + 3)
            # Dead tiles do not even load the physical slot IDs.
            if (max_until > left) & (min_from <= right):
                max_from = tl.load(bounds + 1)
                min_until = tl.load(bounds + 2)
                col = k_start + (tile - lo) * BLOCK_N + tl.arange(0, BLOCK_N)
                keep = col < k_end
                loc = tl.load(Slots + col, mask=keep, other=0).to(tl.int64)
                valid_k = keep[:, None] & (d[None, :] < DIM)
                keys = tl.load(
                    K + loc[:, None] * stride_kn + kv_head * stride_kh + d[None, :],
                    mask=valid_k,
                    other=0.0,
                )
                logits = tl.dot(q, tl.trans(keys)) * scale
                if CAP > 0:
                    logits = CAP * libdevice.tanh(logits / CAP)
                if (max_from <= left) & (min_until > right):
                    # Fully live. Only the final partial tile needs padding.
                    if k_start + (tile - lo + 1) * BLOCK_N > k_end:
                        logits = tl.where(keep[None, :], logits, -float("inf"))
                else:
                    start = tl.load(ValidFrom + col, mask=keep, other=0)
                    end = tl.load(ValidUntil + col, mask=keep, other=0)
                    active = (qi[:, None] >= start[None, :]) & (
                        qi[:, None] < end[None, :]
                    )
                    logits = tl.where(active & keep[None, :], logits, -float("inf"))

                # In a boundary tile a row can have no visible key at all.
                # Substitute a finite subtraction origin before either exp.
                new_m = tl.maximum(m, tl.max(logits, axis=1))
                origin = tl.where(new_m == -float("inf"), 0.0, new_m)
                alpha = tl.exp(m - origin)
                p = tl.exp(logits - origin[:, None])
                values = tl.load(
                    V + loc[:, None] * stride_vn + kv_head * stride_vh + d[None, :],
                    mask=valid_k,
                    other=0.0,
                )
                acc = acc * alpha[:, None] + tl.dot(p.to(values.dtype), values)
                denom = denom * alpha + tl.sum(p, axis=1)
                m = new_m
        if Sinks is not None:
            sink = tl.load(Sinks + head).to(tl.float32)
            new_m = tl.maximum(m, sink)
            origin = tl.where(new_m == -float("inf"), 0.0, new_m)
            alpha = tl.exp(m - origin)
            denom = denom * alpha + tl.exp(sink - origin)
            acc *= alpha[:, None]
            m = new_m
        normalizer = tl.where(denom > 0.0, denom, 1.0)
        out_idx = rows * HEADS + head
        tl.store(
            O + out_idx[:, None] * DIM + d[None, :],
            acc / normalizer[:, None],
            mask=valid,
        )
        if LSE is not None:
            tl.store(LSE + out_idx, m + tl.log(normalizer), mask=qi < length)


def context_interval_attention_fwd(
    q,
    k_pool,
    v_pool,
    plan,
    *,
    sm_scale=None,
    logit_cap=0.0,
    sinks=None,
    return_lse=False,
):
    """Consume a bound IntervalPlan without copying any KV or reading it on CPU."""
    if triton is None or not q.is_cuda:
        raise RuntimeError("Interval attention needs CUDA Triton")
    n, heads, dim = q.shape
    nkv = k_pool.shape[1]
    if (
        q.dtype not in (torch.float16, torch.bfloat16)
        or k_pool.shape != v_pool.shape
        or k_pool.shape[-1] != dim
        or heads % nkv
        or dim > 256
        or any(
            t.stride(-1) != 1 or t.dtype != q.dtype or t.device != q.device
            for t in (q, k_pool, v_pool)
        )
        or (sinks is not None and (sinks.numel() != heads or not sinks.is_contiguous()))
    ):
        raise ValueError("Expected NHD FP16/BF16 GQA with one optional sink per head")
    out = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    lse = (
        torch.empty((n, heads), device=q.device, dtype=torch.float32)
        if return_lse
        else None
    )
    block_m = 64 if dim <= 128 else 32
    grid = (triton.cdiv(plan.max_q, block_m), heads, len(plan.qo) - 1)
    _interval_kernel[grid](
        q,
        k_pool,
        v_pool,
        out,
        lse,
        sinks,
        plan.qo,
        plan.kv,
        plan.tile_ptr,
        plan.slots,
        plan.valid_from,
        plan.valid_until,
        plan.extrema,
        dim**-0.5 if sm_scale is None else sm_scale,
        *q.stride()[:2],
        *k_pool.stride()[:2],
        *v_pool.stride()[:2],
        HEADS=heads,
        GROUP=heads // nkv,
        DIM=dim,
        CAP=logit_cap or 0.0,
        BLOCK_D=max(16, triton.next_power_of_2(dim)),
        BLOCK_M=block_m,
        BLOCK_N=plan.block_n,
        num_warps=4,
        num_stages=2,
    )
    return (out, lse) if return_lse else out
