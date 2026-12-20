"""Adapt LoopCache prefix and tail attention to native Ouro timeline KV."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.loopcache_attention import loopcache_shared_prefix
from sglang.kernels.ops.attention.ouro_attention import ouro_attention


@dataclass
class CyclicMetadata:
    request_rows: torch.Tensor
    base: torch.Tensor
    slots: torch.Tensor
    trusted: torch.Tensor
    ends: torch.Tensor
    mask: torch.Tensor
    phase: torch.Tensor
    spec_depth: torch.Tensor
    spec: torch.Tensor

    @classmethod
    def allocate(cls, batch_size, width, device):
        def integers(*shape, value=0):
            return torch.full(shape, value, dtype=torch.long, device=device)

        def flags(*shape):
            return torch.zeros(shape, dtype=torch.bool, device=device)

        return cls(
            integers(batch_size), integers(batch_size), integers(batch_size, width),
            flags(batch_size, width), integers(batch_size, width, value=-1),
            flags(batch_size, width, width), integers(), integers(batch_size, width),
            flags(batch_size, width),
        )

    def copy_from(self, source):
        size = len(source.request_rows)
        for name, target in vars(self).items():
            incoming = getattr(source, name)
            if target.ndim == 0:
                target.copy_(incoming)
            else:
                target[:size].copy_(incoming)
                target[size:].fill_(-1 if name == "ends" else 0)


@triton.jit
def _pack_exact_prefix(REQ_MAP, ROWS, BASE, INDPTR, PHASE, INDICES,
                       MAP_STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    row = tl.load(ROWS + b)
    length = tl.load(BASE + b)
    dest = tl.load(INDPTR + b)
    plane = tl.load(PHASE)
    for start in range(0, length, BLOCK):
        local = start + tl.arange(0, BLOCK)
        logical = tl.load(REQ_MAP + row * MAP_STRIDE + local, local < length, other=0)
        tl.store(INDICES + dest + local, plane + logical, local < length)


@triton.jit
def _store_trusted(K, V, KC, VC, SLOTS, VALID, PHASE,
                   KS: tl.constexpr, VS: tl.constexpr, C: tl.constexpr,
                   BLOCK: tl.constexpr):
    lane = tl.program_id(0)
    if tl.load(VALID + lane):
        offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        slot = tl.load(SLOTS + lane) + tl.load(PHASE)
        offset = offset.to(tl.int64)
        key = tl.load(K + lane * KS + offset, offset < C, other=0)
        value = tl.load(V + lane * VS + offset, offset < C, other=0)
        tl.store(KC + slot * C + offset, key, offset < C)
        tl.store(VC + slot * C + offset, value, offset < C)


class CyclicAttention:
    def __init__(self, pool, request_map, metadata, options, routing=None):
        self.token_to_kv_pool = pool
        self.request_map = request_map
        self.meta = metadata
        self.width = metadata.slots.shape[1]
        self.size = len(metadata.request_rows)
        self.options = options
        self.routing = routing
        self.planes = pool.timeline.maps["core"]
        self.phase_offset = metadata.phase * self.planes.stride(0)
        self.write_offset = metadata.phase * pool.logical_size
        self.indptr = torch.nn.functional.pad(metadata.base.cumsum(0, dtype=torch.int32), (1, 0))
        self.indices = torch.empty(
            self.size * request_map.shape[1], dtype=torch.int32, device=request_map.device
        )
        self.query_indptr = torch.arange(
            self.size + 1, dtype=torch.int32, device=request_map.device
        ) * self.width
        _pack_exact_prefix[(self.size,)](
            request_map, metadata.request_rows, metadata.base, self.indptr, self.write_offset,
            self.indices, request_map.stride(0), 256,
        )

    def attend_spec(self, query, cache_k, cache_v, ends, k, v, mask, offset):
        return loopcache_shared_prefix(
            query, cache_k, cache_v, ends, k, v, mask,
            self.request_map, self.meta.request_rows, self.meta.base, self.meta.slots,
            self.planes, offset, self.options["split_size"],
            self.options.get("probability_mode", "single"),
        )

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        del forward_batch
        if not save_kv_cache:
            raise ValueError("LoopCache Ouro core requires current-layer KV")
        m = self.meta
        batch, width = self.size, self.width
        q = q.reshape(batch, 2, width, layer.tp_q_head_num, layer.qk_head_dim)
        k = k.reshape(batch, 2, width, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.reshape_as(k)
        tq, tk, tv = (x[:, 0].flatten(0, 1).contiguous() for x in (q, k, v))
        cache_k = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        cache_v = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        channels = tk.shape[1] * tk.shape[2]
        _store_trusted[(batch * width, triton.cdiv(channels, 256))](
            tk, tv, cache_k, cache_v, m.slots, m.trusted, self.write_offset,
            tk.stride(0), tv.stride(0), channels, 256,
        )
        # Group trusted queries as a short causal extend. This shares each
        # request's prefix and preserves native Ouro's BF16 rounding.
        exact = torch.empty_like(tq)
        ouro_attention(
            tq, tk, tv, cache_k, cache_v, exact, self.indptr, self.indices,
            self.query_indptr, batch, width, layer.scaling,
        )
        sq, sk, sv = (x[:, 1].transpose(1, 2) for x in (q, k, v))
        approx = self.attend_spec(sq, cache_k, cache_v, m.ends, sk, sv, m.mask, self.phase_offset)
        if self.routing is not None:
            approx = self.routing.apply(approx, self, layer.layer_id, sq, k, v, cache_k, cache_v)
        return torch.cat(
            (exact.reshape(batch, width, *exact.shape[1:]), approx.transpose(1, 2)),
            dim=1,
        ).reshape(batch * 2 * width, -1)
