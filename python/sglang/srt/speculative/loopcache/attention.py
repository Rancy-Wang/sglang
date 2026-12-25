"""Cyclic Ouro attention over the scheduler's paged, depth-separated KV."""

from dataclasses import dataclass

import torch
import triton
import triton.language as tl
from sglang.kernels.ops.attention.loopcache_attention import (
    exact_trusted,
    loopcache_shared_prefix,
)


@dataclass
class CyclicMetadata:
    request_rows: torch.Tensor
    base: torch.Tensor
    slots: torch.Tensor
    trusted: torch.Tensor
    ends: torch.Tensor
    mask: torch.Tensor
    phase: int
    spec_depth: torch.Tensor
    spec: torch.Tensor


@triton.jit
def _store_trusted(
    K,
    V,
    KC,
    VC,
    SLOTS,
    VALID,
    PLANE,
    KS: tl.constexpr,
    VS: tl.constexpr,
    C: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(0)
    if tl.load(VALID + lane):
        # The fused QKV view alternates WIDTH trusted and WIDTH draft rows.
        src = lane + (lane // WIDTH) * WIDTH
        offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        slot = tl.load(PLANE + tl.load(SLOTS + lane))
        key = tl.load(K + src * KS + offset, offset < C, other=0)
        value = tl.load(V + src * VS + offset, offset < C, other=0)
        tl.store(KC + slot * C + offset, key, offset < C)
        tl.store(VC + slot * C + offset, value, offset < C)


class CyclicAttention:
    def __init__(
        self, pool, request_map, metadata, options, routing=None, *, optimized
    ):
        self.token_to_kv_pool = pool
        self.request_map = request_map
        self.meta = m = metadata
        self.size, self.width = m.slots.shape
        self.options = options
        self.routing = routing
        self.planes = pool.timeline.maps["core"]
        self.plane = self.planes[m.phase]
        self.optimized = optimized
        # Trusted ancestors are visible through the current plane only. No
        # speculative K/V is ever written to that plane by this operation.
        if optimized:
            positions = m.base[:, None] + torch.arange(self.width, device=m.base.device)
            self.ends = torch.cat((torch.where(m.trusted, positions, -1), m.ends), 1)
            self.mask = torch.cat((torch.zeros_like(m.mask), m.mask), 1)
        else:
            self.ends, self.mask = m.ends, m.mask
            # Pairs of [0, prefix] let each CTA consume the original row of
            # the request map. The graph never allocates packed KV indices.
            self.kv_pairs = torch.stack((torch.zeros_like(m.base), m.base), 1).int()
            self.qptr = (
                torch.arange(self.size + 1, device=m.base.device, dtype=torch.int32)
                * self.width
            )
            self.shift = m.phase * (self.planes.size(1) - 1)

    def attend_spec(self, query, cache_k, cache_v, ends, k, v, mask, plane):
        return loopcache_shared_prefix(
            query,
            cache_k,
            cache_v,
            ends,
            k,
            v,
            mask,
            self.request_map,
            self.meta.request_rows,
            self.meta.base,
            self.meta.slots,
            plane,
            self.options.get("probability_mode", "single"),
        )

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        if not save_kv_cache:
            raise ValueError("LoopCache Ouro core requires current-layer KV")
        m = self.meta
        batch, width = self.size, self.width
        cache_k = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        cache_v = self.token_to_kv_pool.get_value_buffer(layer.layer_id)
        channels = layer.tp_k_head_num * layer.qk_head_dim
        _store_trusted[(batch * width, triton.cdiv(channels, 256))](
            k,
            v,
            cache_k,
            cache_v,
            m.slots,
            m.trusted,
            self.plane,
            k.stride(0),
            v.stride(0),
            channels,
            width,
            256,
        )
        q = q.view(batch, 2 * width, layer.tp_q_head_num, layer.qk_head_dim).transpose(
            1, 2
        )
        k = k.view(batch, 2, width, layer.tp_k_head_num, layer.qk_head_dim)
        v = v.view_as(k)
        sq = q[:, :, width:]
        sk, sv = (tensor[:, 1].transpose(1, 2) for tensor in (k, v))
        shared = self.attend_spec(
            q if self.optimized else sq,
            cache_k,
            cache_v,
            self.ends,
            sk,
            sv,
            self.mask,
            self.plane,
        )
        routed = self.routing is not None and layer.layer_id < len(self.routing.pools)
        if self.optimized:
            if not routed:
                return shared.transpose(1, 2).view(batch * 2 * width, -1)
            exact, approx = shared.split(width, dim=2)
            exact = exact.transpose(1, 2)
        else:
            exact = exact_trusted(
                q[:, :, :width].transpose(1, 2),
                k[:, 0],
                v[:, 0],
                cache_k[self.shift :],
                cache_v[self.shift :],
                self.request_map,
                m.request_rows,
                self.kv_pairs,
                self.qptr,
                layer.scaling,
            )
            approx = shared
        if routed:
            approx = self.routing.apply(
                approx, self, layer.layer_id, sq, k, v, cache_k, cache_v
            )
        return torch.cat((exact, approx.transpose(1, 2)), 1).view(batch * 2 * width, -1)
