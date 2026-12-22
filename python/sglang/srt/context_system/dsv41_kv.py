"""Paged V4.1 Context operations. All locations are local to one TP rank."""

import torch


def init_visibility(pool, table):
    # A backend may be created per graph stream. The slot table belongs to the
    # pool so all graphs see the same storage, including on slot reuse.
    # Check on the worker as well as the tokenizer process (which can have
    # CUDA hidden). Never enable masks on backends bypassing these page tables.
    pool.dsv4_akv_supported = (
        (not table.is_cuda or torch.cuda.get_device_capability(table.device)[0] == 9)
        and getattr(pool, "request_window", None) is None
        and getattr(pool, "unified_kv_pool", None) is None
        and not getattr(pool, "uniform_fp8", False)
    )
    pool.dsv4_akv_slots = set()
    pool.dsv4_akv_reads = {}
    pool.dsv4_akv_enabled = False
    pool.dsv4_akv_active = table.new_zeros(len(table), dtype=torch.bool)
    pool.dsv4_akv_visible = torch.ones_like(table, dtype=torch.bool)
    pool.dsv4_akv_raw_offset = table.new_zeros(len(table), dtype=torch.long)


def reset_slot(pool, slot):
    if slot in getattr(pool, "dsv4_akv_slots", ()):
        pool.dsv4_akv_reads.pop(slot, None)
        pool.dsv4_akv_slots.remove(slot)
        pool.dsv4_akv_active[slot] = False
        pool.dsv4_akv_raw_offset[slot] = 0


def record_index_reads(pool, ratio, raw_indices):
    """Union compressed positions selected by all layers. Last slot is a sink."""
    for rows, selected in pool.dsv4_akv_reads.values():
        flags = selected[ratio - 1]
        size = flags.numel() - 1
        indices = raw_indices[rows].long()
        indices.masked_fill_((indices < 0) | (indices >= size), size)
        flags.scatter_(0, indices.flatten(), True)


def mask_swa(pool, pages, rows, positions):
    # BuildCausalSwaPageIndices orders slots newest first. Keep the native
    # lengths and holes: backfilling from outside this window changes attention.
    pos = positions[:, None] - torch.arange(pages.shape[1], device=pages.device)
    visible = pool.dsv4_akv_visible[
        rows[:, None], pos.clamp(0, pool.dsv4_akv_visible.shape[1] - 1)
    ]
    pages.masked_fill_(pool.dsv4_akv_active[rows, None] & ~visible, -1)


def clear_half_group(pool, slot, length):
    if length % 2:
        for owner in pool.sources_by_ratio.get(2, ()):
            state = pool.get_attention_compress_states(owner)
            i = slot * state.ring_size + (length - 1) % state.ring_size
            state.kv_score_buffer[i].clear()


def _move_pending(pool, slot, old_end, end):
    if end % 2:
        for owner in pool.sources_by_ratio.get(2, ()):
            state = pool.get_attention_compress_states(owner)
            ring = state.ring_size
            src = slot * ring + (old_end - 1) % ring
            dst = slot * ring + (end - 1) % ring
            if src != dst:
                state.kv_score_buffer[dst] = state.kv_score_buffer[src].clone()


def _read(buf, slots, page_size, layout):
    from sglang.kernels.ops.attention.dsv4.dequant_k_cache import (
        dequantize_k_cache_paged,
        dequantize_k_cache_paged_ref,
    )

    if not buf.is_cuda and layout.name == "V4":
        return dequantize_k_cache_paged_ref(buf, slots, page_size).reshape(-1, 512)
    return dequantize_k_cache_paged(
        buf, slots.contiguous(), page_size, layout=layout
    ).reshape(-1, 512)


def _delta(pool, layer, src, dst):
    freqs = pool.dsv4_akv_freqs[layer]
    return (freqs[dst] * freqs[src].conj()).contiguous()


class WindowArchive:
    """Only rows that a subsequent event will bring into the causal window.

    A pin protects FULL but not every SWA ancestor. Snapshot matched sources
    before admission can evict that ancestor, and fresh rows before publication.
    """

    def __init__(self, raw_ids):
        self.raw = raw_ids
        self.layers = {}

    def save(self, pool, row, positions, start, end):
        ids = self.raw
        which = torch.where((ids >= start) & (ids < end))[0]
        if not len(which):
            return
        src = positions[ids[which]].long().to(row.device)
        slots = pool.translate_loc_from_full_to_swa(row[src])
        at = which.to(row.device)
        # Checkpoint ratios can include NextN layers without target SWA buffers.
        # Use the same absolute layer range as the pool's stage allocation.
        for layer in range(pool._stage_start, pool._stage_end):
            values = _read(
                pool.get_swa_key_buffer_radix(layer),
                slots,
                pool.swa_page_size,
                pool.get_swa_key_layout(),
            )
            if layer not in self.layers:
                self.layers[layer] = values.new_empty((len(ids), values.shape[1]))
            self.layers[layer][at] = values

    def restore(self, pool, new_row, old, new, live, first):
        from sglang.kernels.ops.attention.dsv4.torch_quant import ceil_pow2
        from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

        ids = self.raw[self.raw < len(live)]
        ids = ids[live[ids]]
        if not len(ids):
            return
        src, dst = old[ids], new[ids]
        at = torch.searchsorted(self.raw, ids)
        moved = src != dst
        window = dst >= max(first, len(new_row) - 128)
        src_pos, dst_pos, rotate, save, pos = [
            t.long().to(new_row.device)
            for t in (src[moved], dst[moved], at[moved], at[window], dst[window])
        ]
        loc = pool.translate_loc_from_full_to_swa(new_row[pos])
        for layer, values in self.layers.items():
            if len(rotate):
                # The reference rounds the rotated tail to FP8 even when
                # the V4 storage format itself uses BF16 for RoPE.
                tail = rope_tail(
                    values[rotate, -64:].float(),
                    _delta(pool, layer, src_pos, dst_pos),
                    64,
                ).unflatten(-1, (-1, 32))
                scale = ceil_pow2(
                    tail.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448
                )
                quant = (tail / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
                values[rotate, -64:] = (
                    (quant.float() * scale).flatten(-2).to(values.dtype)
                )
            if len(save):
                pool.set_swa_key_buffer_radix_fused(layer, loc, values[save])


class _FP4IndexLayout:
    # Same two-plane format as copy_packed_tokens, with 128 E2M1 values
    # and four UE8M0 scales per row.
    data_bytes = 64
    scale_bytes = 4


def _copy_unchanged(pool, owner, old, new, count, ratio):
    """Copy unchanged groups byte-for-byte, including an unaligned seam."""
    if count <= 0:
        return
    from sglang.srt.mem_cache.dsv41_request_window import copy_packed_tokens

    # The indexer subdivides one FULL page into 64/128-slot pages, whereas
    # compressed attention stores 256 // ratio slots in a single page.
    buffers = (
        (
            pool.get_extra_key_buffer(owner).view(torch.uint8),
            pool.get_extra_key_page_size(owner),
            pool.get_extra_key_layout(owner),
        ),
        (
            pool.get_index_k_with_scale_buffer(owner),
            pool.get_index_k_page_size(ratio),
            _FP4IndexLayout,
        ),
    )
    stop = count // ratio
    for storage, page, layout in buffers:
        aligned = stop // page * page
        if aligned:
            src = old[: aligned * ratio : page * ratio].long() // (page * ratio)
            dst = new[: aligned * ratio : page * ratio].long() // (page * ratio)
            # Bound transient memory even for a million-token shared prefix.
            for x, y in zip(src.split(64), dst.split(64)):
                storage[y] = storage[x]
        if aligned < stop:
            src = old[aligned * ratio : stop * ratio : ratio].long() // ratio
            dst = new[aligned * ratio : stop * ratio : ratio].long() // ratio
            copy_packed_tokens(
                storage, storage, src, dst, page_size=page, layout=layout
            )


def reposition_kv(pool, slot, old_row, new_row, old, new, live, archive, first):
    """Populate distinct destination pages from the immutable pre-event row.

    old/new are CPU raw -> position maps. A mixed pair has exactly one
    compressed entry, anchored at the even position even if only the odd
    member survived. Incomplete pairs have no compressed entry yet.
    """
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4, rope_tail

    end = len(new_row)
    _move_pending(pool, slot, len(old_row), end)
    archive.restore(pool, new_row, old, new, live, first)
    moved = live & (old != new)
    for ratio in (2, 1):
        src, dst = old[moved] // ratio, new[moved] // ratio
        valid = dst < end // ratio
        src, dst = src[valid], dst[valid]
        if ratio == 2:
            src, dst = src.unique_consecutive(), dst.unique_consecutive()
        seam = int(dst[0]) * ratio if len(dst) else end
        owners = pool.sources_by_ratio.get(ratio, ())
        for owner in owners:
            _copy_unchanged(
                pool, owner, old_row[first:], new_row[first:], seam - first, ratio
            )
        for a, b in zip(src.split(2048), dst.split(2048)):
            if not len(a):
                continue
            x, y = (t.long().to(new_row.device) * ratio for t in (a, b))
            before, after = old_row[x].long() // ratio, new_row[y].long() // ratio
            for owner in owners:
                delta = _delta(pool, owner, x, y)
                layout = pool.get_extra_key_layout(owner)
                k = _read(
                    pool.get_extra_key_buffer(owner),
                    before,
                    pool.get_extra_key_page_size(owner),
                    layout,
                )
                if layout.name == "V41_FP4":
                    pool.set_extra_key_buffer_fused(owner, after, k, freqs_cis=delta)
                else:
                    k = _rope_fq4(k, delta, 64, compressed_kv=True)
                    pool.set_extra_key_buffer_fused(owner, after, k)
                index = pool.get_low_ratio_index_k_dequant(owner, before)
                pool.set_index_k_fp4(owner, after, rope_tail(index, delta, 64))
