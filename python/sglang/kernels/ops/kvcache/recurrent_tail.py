"""Commit accepted BF16 recurrent tails into paged KV storage."""

import triton
import triton.language as tl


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
    WIDTH: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    MAP_S: tl.constexpr,
    REQ_S: tl.constexpr,
    BLOCK: tl.constexpr,
):
    owner, plane, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    b, row = owner // WIDTH, owner % WIDTH
    ut, layer = plane // LAYERS, plane % LAYERS
    if row < tl.load(Counts + b):
        logical = tl.load(Slots + tl.load(Offsets + b) + row).to(tl.int64)
        physical = tl.load(DepthMap + ut * MAP_S + logical).to(tl.int64)
        x = tile * BLOCK + tl.arange(0, BLOCK)
        source = ((plane * B + b) * WIDTH + row) * H * D + x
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
    """Publish accepted rows after every target stage; lengths are old values.

    Use the first sum(counts) reserved slots, compacted by request. This leaves
    one contiguous reservation suffix to release, even though the slot IDs and
    their physical pages can be noncontiguous. Lengths advance after this op.
    """
    repeats, layers, b, width, h, d = vk.shape
    assert width in (4, 8) and repeats == depth_map.shape[0]
    offsets = counts.cumsum(0) - counts
    _commit_verified_tail[(b * width, repeats * layers, triton.cdiv(h * d, 256))](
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
        width,
        h,
        d,
        depth_map.stride(0),
        table.stride(0),
        256,
    )
