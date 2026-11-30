# SPDX-License-Identifier: Apache-2.0
"""Capture-safe depth-aware metadata and optimized SpecVQ attention."""
import os
import torch
import triton
import triton.language as tl
from .official_hp import official_hp_attention
from .official_reduce import official_reduce
from .specvq_cuda import prepare


@triton.jit
def _lengths(PTR, LOC, QPTR, HPTR, QLEN, FULL, DEPTH, QSPLITS,
             B: tl.constexpr, BB: tl.constexpr, N: tl.constexpr,
             PREFIX: tl.constexpr, RECENT: tl.constexpr, CONTEXT: tl.constexpr,
             OCC: tl.constexpr):
    row = tl.arange(0, BB)
    begin = tl.load(PTR + row, row < B, 0)
    n = tl.load(PTR + row + 1, row < B, 0) - begin
    first = tl.load(LOC + begin, (row < B) & (n > 0), 0)
    n = tl.where((row < B) & (first > 0), n, 0)
    tl.device_assert(n <= CONTEXT, 'SpecVQ metadata context exceeded')
    boundary = tl.minimum(n, tl.maximum(PREFIX, ((n - 1 - RECENT) // 8) * 8))
    quant = tl.maximum(0, boundary - PREFIX)
    tl.store(QLEN + row, quant, row < B)
    tl.store(FULL + row, n, row < B)
    tl.store(DEPTH + row, tl.maximum(first - 1, 0) // N, row < B)
    tl.store(QPTR, 0)
    tl.store(HPTR, 0)
    tl.store(QPTR + row + 1, tl.cumsum(quant), row < B)
    tl.store(HPTR + row + 1, tl.cumsum(n - quant), row < B)
    want = tl.maximum(1, tl.cdiv(quant, 2048))
    want = tl.maximum(want, tl.minimum(OCC, tl.maximum(1, tl.cdiv(quant, 256))))
    tl.store(QSPLITS + row, tl.minimum(48, want), row < B)


@triton.jit
def _locations(PTR, LOC, MAP, QPTR, HPTR, QLEN, FULL, DEPTH, QLOC, HLOC, MIXED,
               N: tl.constexpr, HP: tl.constexpr, LB: tl.constexpr,
               NQ: tl.constexpr, PREFIX: tl.constexpr, BLOCK: tl.constexpr,
               RESIDUAL: tl.constexpr):
    row, tile = tl.program_id(0), tl.program_id(1)
    x = tile * BLOCK + tl.arange(0, BLOCK)
    begin = tl.load(PTR + row)
    n, quant, depth = tl.load(FULL + row), tl.load(QLEN + row), tl.load(DEPTH + row)
    end = tl.load(PTR + row + 1)
    enc = tl.load(LOC + begin + x, x < n, 0)
    logical = tl.where(enc > 0, (enc - 1) % N + 1, 0)
    is_quant = (x >= PREFIX) & (x < PREFIX + quant)
    physical = tl.load(MAP + logical, (x < n) & ~is_quant, 0)
    hp = physical + depth * LB * HP
    if RESIDUAL:
        mixed = tl.where(x < n, tl.where(is_quant, logical, NQ + hp), 0)
        tl.store(MIXED + begin + x, mixed, x < end - begin)
    else:
        qbase, hbase = tl.load(QPTR + row), tl.load(HPTR + row)
        tl.store(QLOC + qbase + x - PREFIX, logical, (x < n) & is_quant)
        hpos = tl.where(x < PREFIX, x, x - quant)
        tl.store(HLOC + hbase + hpos, hp, (x < n) & ~is_quant)


class SpecVQAttention:
    def __init__(self, pool, *, max_batch, max_context_len):
        self.pool, self.max_batch, self.context = pool, max_batch, max_context_len
        self.invariant_math = os.environ.get("SPECVQ_INVARIANT_MATH") == "1"
        device = pool.hp_k.device
        self.sm_count = torch.cuda.get_device_properties(device).multi_processor_count
        self.ext = prepare(device, residual=bool(pool.residual_bits), context=max_context_len)
        self.payload = (pool.residual_bits and pool.head_num == 8 and self.sm_count == 108
                        and self.ext['payload'].residual_capacity() == 324)
        alloc = lambda n, dtype=torch.int32: torch.empty(n, dtype=dtype, device=device)
        self.qptr, self.hptr = alloc(max_batch + 1), alloc(max_batch + 1)
        self.qlen, self.full, self.qsplits = (alloc(max_batch) for _ in range(3))
        self.depth = alloc(max_batch, torch.int64)
        self.hsplits = torch.full((max_batch,), 12, dtype=torch.int32, device=device)
        self.qloc, self.hloc, self.mixed = (alloc(max_batch * max_context_len, torch.int64) for _ in range(3))
        self.splits = 32 if pool.residual_bits else 60
        self.partial = alloc((max_batch, pool.head_num, self.splits, 128), torch.float32)
        self.lse = alloc((max_batch, pool.head_num, self.splits), torch.float32)
        self.unit = torch.ones((1,1,1), dtype=torch.float16, device=device).expand(pool.quant_size, pool.head_num, 2)
        self.geometry = alloc(pool.base_layers, torch.float32)

    def update(self, ptr, loc, batch):
        if not 1 <= batch <= self.max_batch:
            raise ValueError('SpecVQ batch exceeds persistent metadata capacity')
        p = self.pool
        _lengths[(1,)](ptr, loc, self.qptr, self.hptr, self.qlen, self.full, self.depth, self.qsplits,
            batch, triton.next_power_of_2(batch), p.logical_size, p.hp_prefix_tokens,
            p.hp_recent_tokens, self.context, max(1, 2*self.sm_count//((1 if self.invariant_math else batch)*p.head_num)),
            num_warps=1, debug=True)
        _locations[(batch, triton.cdiv(self.context, 512))](ptr, loc, p.hp_map,
            self.qptr, self.hptr, self.qlen, self.full, self.depth, self.qloc, self.hloc, self.mixed,
            p.logical_size, p.hp_size, p.base_layers, p.quant_size, p.hp_prefix_tokens, 512,
            bool(p.residual_bits), num_warps=4)

    def forward(self, q, layer, ptr, loc, rope, scale):
        p, batch = self.pool, q.shape[0]
        base = layer % p.base_layers
        if base == 0:
            self.update(ptr, loc, batch)
        partial, lse = self.partial[:batch], self.lse[:batch]
        if p.residual_bits:
            use_payload = self.payload and not self.invariant_math and 4 <= batch <= 16
            extension = self.ext['payload' if use_payload else 'residual']
            target = 0 if self.invariant_math else (-324 if use_payload else max(1, triton.cdiv(2*self.sm_count, batch*p.head_num)))
            extension.residual_cuda(q, p.k_indices[base], p.v_indices[base],
                p.k_book.cb16[base:], p.v_book.cb16[base:], p.k_residual[base:], p.v_residual[base:],
                p.k_residual_scale[base:], p.v_residual_scale[base:], p.hp_k[base], p.hp_v[base],
                ptr, self.mixed, rope, partial, lse, self.depth[:batch],
                p.quant_size, float(scale), target, p.base_layers)
        else:
            lse.fill_(-float('inf'))
            self.ext['quant'].vqwide_v2_cuda(q, p.k_indices[base], p.k_book.cb16[base:],
                p.v_indices[base], p.v_book.cb16[base:], self.unit, self.unit, rope,
                self.depth[:batch], self.geometry, self.qptr[:batch+1], self.qloc, self.qsplits[:batch],
                partial[:,:,12:], lse[:,:,12:], 48, float(scale), p.hp_prefix_tokens, 1, p.base_layers)
            official_hp_attention(q, p.hp_k[base], p.hp_v[base], rope, self.full[:batch],
                partial[:,:,:12], lse[:,:,:12], self.hptr[:batch+1], self.hloc, self.hsplits[:batch],
                sm_scale=scale, prefix_tokens=p.hp_prefix_tokens)
        return official_reduce(partial, lse, torch.empty_like(q))
