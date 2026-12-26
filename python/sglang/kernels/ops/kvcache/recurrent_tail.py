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
    BankIDs,
    BANKED: tl.constexpr,
    STORE_B: tl.constexpr,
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
        stored = tl.load(BankIDs + b).to(tl.int64) if BANKED else b
        source = ((plane * STORE_B + stored) * WIDTH + row) * H * D + x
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
    k_ptrs, v_ptrs, vk, vv, slots, counts, depth_map, table, rows, lengths, bank_ids=None
):
    """Publish accepted rows after every target stage; lengths are old values.

    Use the first sum(counts) reserved slots, compacted by request. This leaves
    one contiguous reservation suffix to release, even though the slot IDs and
    their physical pages can be noncontiguous. Lengths advance after this op.
    """
    repeats, layers, stored_rows, width, h, d = vk.shape
    b = len(counts)
    assert width in (4, 7, 8) and repeats == depth_map.shape[0]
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
        bank_ids,
        bank_ids is not None,
        stored_rows,
        b,
        layers,
        width,
        h,
        d,
        depth_map.stride(0),
        table.stride(0),
        256,
    )


@triton.jit
def _private_tail_indices(Table, Owners, DepthMap, Depths, Lengths, TailSlots,
                          TailMask, Indptr, Indices, B: tl.constexpr,
                          ROWS: tl.constexpr, TAIL: tl.constexpr, TAIL_BLOCK: tl.constexpr,
                          TABLE_S: tl.constexpr, MAP_S: tl.constexpr,
                          SPEC_LOOPS: tl.constexpr, BLOCK: tl.constexpr):
    query, tile = tl.program_id(0), tl.program_id(1)
    owner_index, row = query // ROWS, query % ROWS
    owner = tl.load(Owners + owner_index).to(tl.int64)
    depth = tl.load(Depths + query).to(tl.int64)
    prefix = tl.where(owner != 0, tl.load(Lengths + owner_index), 0)
    start = tl.load(Indptr + query).to(tl.int64)
    offsets = tile * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(Table + owner * TABLE_S + offsets,
                      (offsets < prefix) & (offsets < TABLE_S), 0).to(tl.int64)
    physical = tl.load(DepthMap + depth * MAP_S + logical)
    tl.store(Indices + start + offsets, physical, offsets < prefix)
    if tile == 0:
        tail = tl.arange(0, TAIL_BLOCK)
        visible = (tl.load(TailMask + query * TAIL + tail, tail < TAIL, 0) != 0) & (owner != 0)
        compact = tl.cumsum(visible.to(tl.int32)) - 1
        slots = tl.load(TailSlots + owner_index * TAIL + tail, tail < TAIL, 0).to(tl.int64)
        slot_depth = tl.where(tail < (TAIL // 2), depth, depth % SPEC_LOOPS) if MAP_S else 0
        mapped = tl.load(DepthMap + slot_depth * MAP_S + slots, visible, 0)
        tl.store(Indices + start + prefix + compact, mapped, visible)
        if prefix + tl.sum(visible.to(tl.int32), 0) == 0:
            tl.store(Indices + start, 0)


def private_tail_indices(table, owners, depth_map, depths, lengths, tail_slots,
                         tail_mask, indptr, indices, spec_loops=4):
    """Build causal views; all tails must be allocator-owned private slots."""
    batch, rows, tail = tail_mask.shape
    assert tail in (8, 14, 16) and depths.shape == (batch, rows)
    _private_tail_indices[(batch * rows, triton.cdiv(table.shape[1], 256))](
        table, owners, depth_map, depths, lengths, tail_slots, tail_mask,
        indptr, indices, batch, rows, tail, triton.next_power_of_2(tail), table.stride(0),
        depth_map.stride(0) if depth_map.shape[0] > 1 else 0, spec_loops, 256,
    )


@triton.jit
def _publish_private_tail(Table, Owners, Lengths, Slots, Counts,
                           WIDTH: tl.constexpr, BLOCK: tl.constexpr,
                           SLOT_S: tl.constexpr, TABLE_S: tl.constexpr):
    batch = tl.program_id(0)
    # Triton vector length is padded; the source row stride need not be.
    column = tl.arange(0, BLOCK)
    owner = tl.load(Owners + batch).to(tl.int64)
    length = tl.load(Lengths + batch)
    count = tl.load(Counts + batch)
    logical = tl.load(Slots + batch * SLOT_S + column, column < WIDTH, 0)
    tl.store(Table + owner * TABLE_S + length + column, logical,
             (owner != 0) & (column < WIDTH) & (column < count))


def publish_private_tail(table, owners, lengths, slots, counts):
    """Publish already-materialized target KV; rejected slots remain private.

    The caller retains ownership until publication and releases rejected slots
    afterward. No KV copy, host synchronization or allocator mutation occurs.
    """
    width = slots.shape[1]
    assert width in (4, 7, 8) and slots.stride(1) == 1
    _publish_private_tail[(len(owners),)](
        table, owners, lengths, slots, counts, width, triton.next_power_of_2(width),
        slots.stride(0), table.stride(0)
    )


@triton.jit
def _store_bank_tail(K, V, VK, VV, SK, SV, Owners, Phases,
                     KB: tl.constexpr, KQ: tl.constexpr, VB: tl.constexpr, VQ: tl.constexpr,
                     STAGE_S: tl.constexpr, OWNER_S: tl.constexpr, SPEC_OWNER_S: tl.constexpr,
                     WIDTH: tl.constexpr, HD: tl.constexpr, DUMMY: tl.constexpr, BLOCK: tl.constexpr):
    batch, row, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    owner = tl.load(Owners + batch).to(tl.int64)
    phase = tl.load(Phases + batch).to(tl.int64)
    offset = tile * BLOCK + tl.arange(0, BLOCK)
    valid = (offset < HD) & (owner != DUMMY)
    k = tl.load(K + batch * KB + row * KQ + offset, valid, 0)
    v = tl.load(V + batch * VB + row * VQ + offset, valid, 0)
    if row < WIDTH:
        target = phase * STAGE_S + owner * OWNER_S + row * HD + offset
        tl.store(VK + target, k, valid)
        tl.store(VV + target, v, valid)
    else:
        target = owner * SPEC_OWNER_S + tl.maximum(phase - 1, 0) * HD + offset
        tl.store(SK + target, k, valid)
        tl.store(SV + target, v, valid)


def store_bank_tail(k, v, vk, vv, sk, sv, owners, phases, dummy):
    width, heads, dim = vk.shape[-3:]
    _store_bank_tail[(len(owners), k.shape[1], triton.cdiv(heads * dim, 256))](
        k, v, vk, vv, sk, sv, owners, phases, *k.stride()[:2], *v.stride()[:2],
        vk.stride(0), vk.stride(1), sk.stride(0), width, heads * dim, dummy, 256)


@triton.jit
def _store_hybrid_context(K, V, CK, CV, Locations, Valid,
                           ROW: tl.constexpr, KS: tl.constexpr, VS: tl.constexpr,
                           BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offset = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = tl.load(Valid + row) & (offset < ROW)
    location = tl.load(Locations + row).to(tl.int64)
    key = tl.load(K + row * KS + offset, valid, 0)
    value = tl.load(V + row * VS + offset, valid, 0)
    tl.store(CK + location * ROW + offset, key, valid)
    tl.store(CV + location * ROW + offset, value, valid)


def store_hybrid_context(key, value, context_key, context_value, locations, valid):
    width = key.shape[1] * key.shape[2]
    _store_hybrid_context[(len(locations), triton.cdiv(width, 256))](
        key, value, context_key, context_value, locations, valid,
        width, key.stride(0), value.stride(0), 256)
