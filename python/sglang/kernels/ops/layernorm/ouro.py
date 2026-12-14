# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Ouro BF16 sandwich blocks for SGLang's optimized single-GPU path.

Apply weights before narrowing, and materialize the residual after every
addition. Loop boundaries and DFlash feature capture remain in the model.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _weighted(x, weight, eps, width: tl.constexpr):
    scale = tl.rsqrt(tl.sum(x * x, 0) / width + eps)
    return (x * scale) * weight


@triton.jit
def _sandwich(
    X,
    Branch,
    Post,
    Pre,
    State,
    Out,
    eps,
    WIDTH: tl.constexpr,
    ADD: tl.constexpr,
    NORMALIZE: tl.constexpr,
):
    col = tl.arange(0, WIDTH)
    i = tl.program_id(0) * WIDTH + col
    x = tl.load(X + i).to(tl.float32)
    if ADD:
        y = tl.load(Branch + i).to(tl.float32)
        w = tl.load(Post + col).to(tl.float32)
        state = (x + _weighted(y, w, eps, WIDTH)).to(tl.bfloat16)
        tl.store(State + i, state)
        x = state.to(tl.float32)
    if NORMALIZE:
        w = tl.load(Pre + col).to(tl.float32)
        tl.store(Out + i, _weighted(x, w, eps, WIDTH).to(tl.bfloat16))


def sandwich(x, eps, *, branch=None, post=None, pre=None):
    """Return the materialized stream and optionally the next projection input."""
    assert x.is_contiguous() and x.dtype == torch.bfloat16
    width = x.shape[-1]
    assert triton.next_power_of_2(width) == width
    if branch is not None:
        assert branch.is_contiguous() and branch.shape == x.shape
        assert post is not None and post.numel() == width
    if pre is not None:
        assert pre.numel() == width
    state = torch.empty_like(x) if branch is not None else x
    out = torch.empty_like(x) if pre is not None else None
    if x.numel():
        _sandwich[(x.numel() // width,)](
            x,
            branch,
            post,
            pre,
            state,
            out,
            eps,
            width,
            branch is not None,
            pre is not None,
            num_warps=4,
        )
    return state, out


@triton.jit
def _ouro_silu_mul(X, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    lane = row * 2 * WIDTH + d
    gate = tl.load(X + lane, d < WIDTH, 0.0).to(tl.float32)
    up = tl.load(X + lane + WIDTH, d < WIDTH, 0.0).to(tl.float32)
    act = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16)
    tl.store(Out + row * WIDTH + d, act.to(tl.float32) * up, d < WIDTH)


def silu_mul(packed):
    assert packed.is_contiguous() and packed.dtype == torch.bfloat16
    width = packed.shape[-1] // 2
    out = packed.new_empty((*packed.shape[:-1], width))
    if out.numel():
        _ouro_silu_mul[(out.numel() // width, triton.cdiv(width, 1024))](
            packed, out, width, 1024, num_warps=4
        )
    return out


@triton.jit
def _rotate_pair(X, Out, offset, dst, c, s, HALF: tl.constexpr):
    a = tl.load(X + offset).to(tl.float32)
    b = tl.load(X + offset + HALF).to(tl.float32)
    tl.store(Out + dst, a * c - b * s)
    tl.store(Out + dst + HALF, b * c + a * s)


@triton.jit
def _ouro_rope(
    Q, K, Pos, Cache, QO, KO, stride, HEADS: tl.constexpr, DIM: tl.constexpr
):
    # SGLang stores cos then sin, each half a NeoX head. Round only the
    # phase and final rotation, leaving the shared FP32 buffer intact.
    t, h = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, DIM // 2)
    offset = tl.load(Pos + t) * DIM + d
    c = tl.load(Cache + offset).to(tl.bfloat16).to(tl.float32)
    s = tl.load(Cache + offset + DIM // 2).to(tl.bfloat16).to(tl.float32)
    src = t * stride + h * DIM + d
    dst = (t * HEADS + h) * DIM + d
    _rotate_pair(Q, QO, src, dst, c, s, DIM // 2)
    _rotate_pair(K, KO, src, dst, c, s, DIM // 2)


def rope(positions, q, k, cache):
    assert q.ndim == 2 and q.shape == k.shape and q.stride() == k.stride()
    assert q.stride(1) == 1 and q.dtype == k.dtype == torch.bfloat16
    assert positions.numel() == q.shape[0] and positions.is_contiguous()
    assert cache.ndim == 2 and cache.is_contiguous()
    dim = cache.shape[1]
    assert q.shape[1] % dim == 0
    heads = q.shape[1] // dim
    qo, ko = (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )
    if q.shape[0]:
        _ouro_rope[(q.shape[0], heads)](
            q, k, positions, cache, qo, ko, q.stride(0), heads, dim, num_warps=1
        )
    return qo, ko
