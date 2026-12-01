"""BF16 paged MQ1/4/5 with graph-safe device lengths and FP32 tail merge.

SGLang page-size-one req_to_token indexes logical slots; depth_map translates
these to physical recurrent slots. Rejected tails never enter the main pool.
"""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.lcs_v2 import paged_mq_bf16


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
        self.partial = torch.empty(
            (batch, rows, heads, self.splits, dim), device=device, dtype=torch.float32
        )
        self.lse = torch.empty(
            (batch, rows, heads, self.splits), device=device, dtype=torch.float32
        )

    def __call__(
        self, q, k, v, table, rows, depth_map, lengths, vk, vv, sk, sv, mask, out
    ):
        return paged_mq_bf16(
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
            self.partial,
            self.lse,
            self.splits,
        )


@triton.jit
def _commit_verified_tail(
    KPtrs,
    VPtrs,
    VK,
    VV,
    Slots,
    Counts,
    Offsets,
    DepthMap,
    Table,
    Rows,
    Lengths,
    B: tl.constexpr,
    LAYERS: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    MAP_S: tl.constexpr,
    REQ_S: tl.constexpr,
    BLOCK: tl.constexpr,
):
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


def commit_verified_tail(
    k_ptrs, v_ptrs, vk, vv, slots, counts, depth_map, table, rows, lengths
):
    """Publish accepted rows after all four target loops; lengths are old values.

    Use the first sum(counts) reserved slots, compacted by request. This leaves
    one contiguous reservation suffix to release, even though the slot IDs and
    their physical pages can be noncontiguous. Lengths advance after this op.
    """
    repeats, layers, b, width, h, d = vk.shape
    assert repeats == width == 4
    offsets = counts.cumsum(0) - counts
    _commit_verified_tail[(b * 4, repeats * layers, triton.cdiv(h * d, 256))](
        k_ptrs,
        v_ptrs,
        vk,
        vv,
        slots,
        counts,
        offsets,
        depth_map,
        table,
        rows,
        lengths,
        b,
        layers,
        h,
        d,
        depth_map.stride(0),
        table.stride(0),
        256,
    )
