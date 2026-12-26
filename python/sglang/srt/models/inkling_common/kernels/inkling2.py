"""SM80 Inkling2 Triton paths adapted from upstream 5c7b970."""

import torch
import triton
import triton.language as tl


@triton.jit
def inkling2_score(
    qk, q_pos, kv_pos, q_idx, head, mask, Aux0, aux0_stride_t, aux0_stride_h, aux0_len
):
    # Shift every logit by -sink, including distant keys. The virtual
    # token now has a static zero score, supported by the Triton backend.
    row = Aux0 + q_idx * aux0_stride_t + head * aux0_stride_h
    distance = q_pos - kv_pos
    # q_idx/head may be scalar (decode) or [M, 1] (GQA/prefill).
    # tl.load requires its pointer to have the full mask shape.
    sink = tl.load(row + aux0_len - 1 + 0 * distance, mask=mask, other=0.0)
    bias = tl.load(
        row + distance,
        mask=mask & (distance >= 0) & (distance < aux0_len - 1),
        other=0.0,
    )
    return qk + bias.to(tl.float32) - sink.to(tl.float32)


@triton.jit
def _sconv(
    X,
    W,
    Dynamic,
    Cache,
    Slots,
    Mask,
    Cu,
    Seq,
    Y,
    Track,
    Dest,
    SX: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    SC0: tl.constexpr,
    SC1: tl.constexpr,
    SC2: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    HEAD: tl.constexpr,
    DYNAMIC: tl.constexpr,
    DECODE: tl.constexpr,
    TRACK: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = col < D
    seq = row if DECODE else tl.load(Seq + row)
    bos = row if DECODE else tl.load(Cu + seq)
    slot = tl.load(Slots + seq).to(tl.int64)
    has_cache = (tl.load(Mask + seq) != 0) & (slot > 0)
    current = tl.load(X + row * SX + col, valid, other=0.0).to(tl.float32)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(K):
        lag = tap if DYNAMIC else K - 1 - tap
        src = row - lag
        from_x = src >= bos
        x = tl.load(X + src * SX + col, valid & from_x, other=0.0).to(tl.float32)
        old = tl.load(
            Cache + slot * SC0 + (src - bos + K - 1) * SC1 + col * SC2,
            valid & ~from_x & has_cache,
            other=0.0,
        ).to(tl.float32)
        value = tl.where(from_x, x, old)
        if DYNAMIC:
            dw = tl.load(
                Dynamic + row * (D // HEAD) * K + (col // HEAD) * K + lag,
                valid,
                other=0.0,
            )
            w = tl.load(W + lag * SW0 + col * SW1, valid, other=0.0).to(
                tl.float32
            ) + dw.to(tl.float32)
        else:
            w = tl.load(W + col * SW0 + tap * SW1, valid, other=0.0).to(tl.float32)
        acc = tl.fma(value, w, acc)
    tl.store(Y + row * D + col, (acc + current) * SCALE, valid)
    if DECODE:
        for tap in tl.static_range(K - 1):
            if tap == K - 2:
                z = current
            else:
                z = tl.load(
                    Cache + slot * SC0 + (tap + 1) * SC1 + col * SC2,
                    valid & has_cache,
                    other=0.0,
                )
            tl.store(Cache + slot * SC0 + tap * SC1 + col * SC2, z, valid & has_cache)
            if TRACK:
                dest = tl.load(Dest + seq).to(tl.int64)
                keep = tl.load(Track + seq)
                tl.store(
                    Cache + dest * SC0 + tap * SC1 + col * SC2,
                    z,
                    valid & has_cache & keep,
                )


def short_convolution(
    x, weight, cache, metadata, *, dynamic_weights, decode, track_mask, track_indices
):
    dynamic = dynamic_weights is not None
    width = weight.shape[0] if dynamic else weight.shape[1]
    head = x.shape[1] // dynamic_weights.shape[1] if dynamic else x.shape[1]
    scale = (width * (2 if dynamic else 1) + 1) ** -0.5
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    if x.shape[0]:
        assert x.stride(-1) == 1 and cache.shape[1:] == (width - 1, x.shape[1])
        assert track_mask is None or track_indices is not None
        _sconv[(x.shape[0], triton.cdiv(x.shape[1], 256))](
            x,
            weight,
            dynamic_weights,
            cache,
            metadata["safe_idx"],
            metadata["cache_mask"],
            metadata["cu"],
            metadata["si"],
            output,
            track_mask,
            track_indices,
            x.stride(0),
            *weight.stride(),
            *cache.stride(),
            x.shape[1],
            width,
            head,
            dynamic,
            decode,
            track_mask is not None,
            scale,
            256,
            enable_fp_fusion=False,
        )
    return output


@triton.jit
def _routed_matmul(
    X,
    W,
    Scale,
    Table,
    Order,
    Experts,
    Count,
    Out,
    ROWS,
    DIVISOR: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    PACKED: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    block = tl.program_id(0)
    if block * BM >= tl.load(Count):
        return
    expert = tl.load(Experts + block).to(tl.int64)
    route = tl.load(Order + block * BM + tl.arange(0, BM))
    active = (route >= 0) & (route < ROWS)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    row = expert * N + n
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for tile in range(tl.cdiv(K, BK)):
        k = tile * BK + tl.arange(0, BK)
        x = tl.load(
            X + (route[:, None] // DIVISOR) * K + k[None, :],
            active[:, None] & (k[None, :] < K),
            other=0.0,
        )
        mask = (n[:, None] < N) & (k[None, :] < K)
        if PACKED:
            byte = tl.load(W + row[:, None] * (K // 2) + k[None, :] // 2, mask, other=0)
            code = (byte.to(tl.int32) >> ((k[None, :] % 2) * 4)) & 15
            scale = tl.load(
                Scale + row[:, None] * (K // 16) + k[None, :] // 16, mask, other=0.0
            )
            w = (tl.load(Table + code) * scale).to(tl.bfloat16)
        else:
            w = tl.load(W + row[:, None] * K + k[None, :], mask, other=0.0)
        acc += tl.dot(x, tl.trans(w))
    tl.store(
        Out + route[:, None] * N + n[None, :], acc, active[:, None] & (n[None, :] < N)
    )


def expert_linear(x, weight, scale, table, alignment, routes, divisor, block):
    order, experts, count = alignment
    n, k = weight.shape[1], x.shape[-1]
    out = x.new_empty((routes, n))
    _routed_matmul[(triton.cdiv(order.numel(), block), triton.cdiv(n, 64))](
        x.contiguous(),
        weight,
        scale,
        table,
        order,
        experts,
        count,
        out,
        routes,
        divisor,
        n,
        k,
        scale is not None,
        block,
        64,
        64,
    )
    return out
