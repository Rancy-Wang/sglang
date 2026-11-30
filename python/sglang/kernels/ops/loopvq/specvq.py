# SPDX-License-Identifier: Apache-2.0
"""Mixed-depth direct VQ reader for recurrent lanes.

Logical ids stay stable across demotion; depth is encoded by Timeline. Only
register tiles are reconstructed, never a historical BF16 tensor. This initial
Triton implementation is an integration reference, not the tuned CUDA reader.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _write(K, V, HK, HV, MAP, LOC, N: tl.constexpr, HP: tl.constexpr,
           H: tl.constexpr, BASE: tl.constexpr, LB: tl.constexpr,
           KS: tl.constexpr, VS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    c = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    encoded = tl.load(LOC + row)
    logical = tl.where(encoded > 0, (encoded - 1) % N + 1, 0)
    depth = tl.maximum(encoded - 1, 0) // N
    physical = tl.load(MAP + logical)
    offset = ((depth * LB + BASE) * HP + physical) * H * 128 + c
    valid = (encoded > 0) & (physical > 0) & (c < H * 128)
    tl.store(HK + offset, tl.load(K + row * KS + c, valid, 0), valid)
    tl.store(HV + offset, tl.load(V + row * VS + c, valid, 0), valid)


def write(k, v, pool, layer, loc):
    k = k.reshape(-1, pool.head_num, 128)
    v = v.reshape_as(k)
    _write[(len(loc), triton.cdiv(pool.head_num * 128, 256))](
        k, v, pool.hp_k, pool.hp_v, pool.hp_map, loc,
        pool.logical_size, pool.hp_size, pool.head_num, layer % pool.base_layers,
        pool.base_layers, k.stride(0), v.stride(0), 256)


@triton.jit
def _load(I, CB, HPTR, RES, RSCALE, MAP, logical, depth, head, positions, dims,
          valid, quant, H: tl.constexpr, NQ: tl.constexpr, HP: tl.constexpr,
          BASE: tl.constexpr, LB: tl.constexpr, RESIDUAL: tl.constexpr):
    layer = (depth * LB + BASE).to(tl.int64)
    ids = logical.to(tl.int64)
    code = tl.load(I + ((BASE * NQ + ids[:, None]) * H + head) * 32 + dims[None, :] // 4,
                   valid[:, None] & quant[:, None], 0).to(tl.int32)
    center = tl.load(CB + (((layer * H + head) * 32 + dims[None, :] // 4) * 256 + code) * 4
                     + dims[None, :] % 4, valid[:, None] & quant[:, None], 0).to(tl.bfloat16)
    if RESIDUAL:
        r = tl.load(RES + ((layer * NQ + ids[:, None]) * H + head) * 64 + dims[None, :] // 2,
                    valid[:, None] & quant[:, None], 0).to(tl.int32)
        nibble = (r >> ((dims[None, :] % 2) * 4)) & 15
        signed = tl.where(nibble >= 8, nibble - 16, nibble)
        scale = tl.load(RSCALE + ((layer * NQ + ids[:, None]) * H + head) * 4 + dims[None, :] // 32,
                        valid[:, None] & quant[:, None], 0).to(tl.float32)
        center = (center.to(tl.float32) + signed * scale).to(tl.bfloat16)
    physical = tl.load(MAP + ids, valid & ~quant, 0).to(tl.int64)
    raw = tl.load(HPTR + ((layer * HP + physical[:, None]) * H + head) * 128 + dims[None, :],
                 valid[:, None] & ~quant[:, None], 0)
    return tl.where(quant[:, None], center, raw)


@triton.jit
def _attn(Q, KI, VI, KC, VC, HK, HV, KR, VR, KS, VS, MAP, PTR, LOC, ROPE, PART, LSE,
          QS: tl.constexpr, QH: tl.constexpr, H: tl.constexpr, N: tl.constexpr,
          NQ: tl.constexpr, HP: tl.constexpr, BASE: tl.constexpr, LB: tl.constexpr,
          PREFIX: tl.constexpr, RECENT: tl.constexpr, SCALE: tl.constexpr,
          RESIDUAL: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr):
    row, head, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    begin, end = tl.load(PTR + row), tl.load(PTR + row + 1)
    length = end - begin
    first = tl.load(LOC + begin, length > 0, 0)
    depth = tl.maximum(first - 1, 0) // N
    boundary = tl.maximum(PREFIX, ((length - 1 - RECENT) // 8) * 8)
    width = tl.cdiv(length, SPLITS * BLOCK) * BLOCK
    start, stop = split * width, tl.minimum((split + 1) * width, length)
    d = tl.arange(0, 128)
    partner = (d + 64) % 128
    sign = tl.where(d < 64, -1., 1.)
    q = tl.load(Q + row * QS + head * QH + d).to(tl.float32)
    m, z = tl.full((), -float('inf'), tl.float32), tl.full((), 0., tl.float32)
    acc = tl.zeros((128,), tl.float32)
    for block in range(start, stop, BLOCK):
        pos = block + tl.arange(0, BLOCK)
        valid = pos < stop
        encoded = tl.load(LOC + begin + pos, valid, 0)
        logical = tl.where(encoded > 0, (encoded - 1) % N + 1, 0)
        quant = (pos >= PREFIX) & (pos < boundary)
        k = _load(KI, KC, HK, KR, KS, MAP, logical, depth, head, pos, d, valid, quant,
                  H, NQ, HP, BASE, LB, RESIDUAL).to(tl.float32)
        kp = _load(KI, KC, HK, KR, KS, MAP, logical, depth, head, pos, partner, valid, quant,
                   H, NQ, HP, BASE, LB, RESIDUAL).to(tl.float32)
        cos = tl.load(ROPE + pos[:, None] * 128 + d[None, :] % 64, valid[:, None], 0).to(tl.float32)
        sin = tl.load(ROPE + pos[:, None] * 128 + 64 + d[None, :] % 64, valid[:, None], 0).to(tl.float32)
        a = (k * cos).to(tl.bfloat16).to(tl.float32)
        b = (kp * sin * sign[None, :]).to(tl.bfloat16).to(tl.float32)
        rotated = (a + b).to(tl.bfloat16).to(tl.float32)
        scores = tl.sum(rotated * q[None, :], 1).to(tl.bfloat16).to(tl.float32)
        scores = (scores * SCALE).to(tl.bfloat16).to(tl.float32)
        scores = tl.where(valid, scores, -float('inf'))
        new_m = tl.maximum(m, tl.max(scores, 0))
        p = tl.exp(scores - new_m)
        alpha = tl.exp(m - new_m)
        val = _load(VI, VC, HV, VR, VS, MAP, logical, depth, head, pos, d, valid, quant,
                    H, NQ, HP, BASE, LB, RESIDUAL).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * val, 0)
        z = z * alpha + tl.sum(p, 0)
        m = new_m
    off = (row * H + head) * SPLITS + split
    tl.store(PART + off * 128 + d, acc / tl.maximum(z, 1e-30))
    tl.store(LSE + off, tl.where(z > 0, m + tl.log(z), -float('inf')))


@triton.jit
def _merge(PART, LSE, OUT, H: tl.constexpr, SPLITS: tl.constexpr, S: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    s, d = tl.arange(0, S), tl.arange(0, 128)
    off = (row * H + head) * SPLITS + s
    lse = tl.load(LSE + off, s < SPLITS, -float('inf'))
    m = tl.max(lse, 0)
    weights = tl.exp(lse - tl.where(m == -float('inf'), 0., m))
    weights /= tl.maximum(tl.sum(weights, 0), 1e-30)
    values = tl.load(PART + off[:, None] * 128 + d[None, :], s[:, None] < SPLITS, 0)
    tl.store(OUT + (row * H + head) * 128 + d, tl.sum(values * weights[:, None], 0))


def attention(q, pool, layer, ptr, loc, rope, scale):
    batch, h, _ = q.shape
    splits = 8
    part = torch.empty((batch, h, splits, 128), dtype=torch.float32, device=q.device)
    lse = torch.empty((batch, h, splits), dtype=torch.float32, device=q.device)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    residual = bool(pool.residual_bits)
    _attn[(batch, h, splits)](
        q, pool.k_indices, pool.v_indices, pool.k_book.cb16, pool.v_book.cb16,
        pool.hp_k, pool.hp_v,
        pool.k_residual if residual else pool.k_indices,
        pool.v_residual if residual else pool.v_indices,
        pool.k_residual_scale if residual else pool.k_indices,
        pool.v_residual_scale if residual else pool.v_indices,
        pool.hp_map, ptr, loc, rope, part, lse,
        q.stride(0), q.stride(1), h, pool.logical_size, pool.quant_size, pool.hp_size,
        layer % pool.base_layers, pool.base_layers, pool.hp_prefix_tokens, pool.hp_recent_tokens,
        float(scale), residual, splits, 32, num_warps=4, enable_fp_fusion=False)
    _merge[(batch, h)](part, lse, out, h, splits, triton.next_power_of_2(splits))
    return out
