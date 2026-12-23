"""Paged V4.1 Context operations. All locations are local to one TP rank."""

import torch


def init_visibility(pool, table, model_type="deepseek_v41"):
    # A backend may be created per graph stream. The slot table belongs to the
    # pool so all graphs see the same storage, including on slot reuse.
    # Check on the worker as well as the tokenizer process (which can have
    # CUDA hidden). Never enable masks on backends bypassing these page tables.
    pool.dsv4_akv_supported = (
        getattr(pool, "request_window", None) is None
        and getattr(pool, "unified_kv_pool", None) is None
        and not getattr(pool, "uniform_fp8", False)
    )
    if pool.dsv4_akv_supported and table.is_cuda:
        from sglang.srt.runtime_context import get_exec

        # Incremental rotation still needs the SM90 paged AKV masks.
        if get_exec().features.disable_dsv41_birth_tails:
            pool.dsv4_akv_supported = (
                torch.cuda.get_device_capability(table.device)[0] == 9
            )
        else:
            pool.dsv4_akv_supported = pool.init_birth_tails(model_type)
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


def _planes(storage, page, layout):
    """Views of paged payload and scales, excluding any page-stride padding."""
    split = page * layout.data_bytes
    data = storage[:, :split].unflatten(1, (page, layout.data_bytes))
    scales = storage[:, split : split + page * layout.scale_bytes]
    return data, scales.unflatten(1, (page, layout.scale_bytes))


def _delta(pool, layer, src, dst):
    freqs = pool.dsv4_akv_freqs[layer]
    return (freqs[dst] * freqs[src].conj()).contiguous()


class WindowArchive:
    """Only rows that a subsequent event will bring into the causal window.

    A pin protects FULL but not every SWA ancestor. Snapshot matched sources
    before admission can evict that ancestor, and fresh rows before publication.
    """

    def __init__(self, raw_ids, birth_positions):
        self.raw = raw_ids
        self.birth = birth_positions[raw_ids]
        self.layers = {}

    def save(self, pool, row, positions, start, end):
        which = torch.where((self.raw >= start) & (self.raw < end))[0]
        if not len(which) or pool._stage_start == pool._stage_end:
            return
        src = positions[self.raw[which]]
        at = which.to(row.device)
        slots = pool.translate_loc_from_full_to_swa(
            row[src.long().to(row.device)]
        ).long()
        page = pool.swa_page_size
        layout = pool.get_swa_key_layout()
        if pool.birth_swa_rope_tail:
            assert layout.name == "V4"
            relocated = torch.where(src != self.birth[which])[0].to(row.device)
            p, i = slots // page, slots % page
        # NextN entries in compression_ratios do not own target SWA storage.
        for layer in range(pool._stage_start, pool._stage_end):
            storage = pool.get_swa_key_buffer_radix(layer)
            if pool.birth_swa_rope_tail:
                # Preserve the original BF16 tail even on a relocated Radix hit.
                data, scales = _planes(storage.view(torch.uint8), page, layout)
                values = torch.cat((data[p, i], scales[p, i]), dim=1)
                if relocated.numel():
                    birth = pool.birth_swa_rope_tail[layer][slots[relocated]]
                    values[relocated, 448:576] = birth.view(torch.uint8)
            else:
                values = _read(storage, slots, page, layout)
            if layer not in self.layers:
                self.layers[layer] = values.new_empty((len(self.raw), values.shape[1]))
            self.layers[layer][at] = values

    def _restore_incremental(self, pool, new_row, old, new, live, first):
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

    def restore(self, pool, new_row, old, new, live, first):
        if not pool.birth_swa_rope_tail:
            # Advance even rows outside this window: a later rewind may need them.
            return self._restore_incremental(pool, new_row, old, new, live, first)

        from sglang.srt.layers.attention.dsv4.dsv41_sparse import rope_tail

        ids = self.raw[self.raw < len(live)]
        ids = ids[live[ids] & (new[ids] >= max(first, len(new_row) - 128))]
        if not len(ids):
            return
        at = torch.searchsorted(self.raw, ids)
        birth, dst = self.birth[at], new[ids]
        moved = torch.where(birth != dst)[0]
        save, pos, rotate, src_pos, dst_pos = [
            t.long().to(new_row.device)
            for t in (at, dst, moved, birth[moved], dst[moved])
        ]
        slots = pool.translate_loc_from_full_to_swa(new_row[pos]).long()
        page = pool.swa_page_size
        p, i = slots // page, slots % page
        for layer, values in self.layers.items():
            storage = pool.get_swa_key_buffer_radix(layer).view(torch.uint8)
            data, scales = _planes(storage, page, pool.get_swa_key_layout())
            # Advanced indexing gives private scratch. Never rotate the archive
            # itself, even when several jumps reuse the very same saved rows.
            packed = values[save]
            tail = packed[:, 448:576].view(torch.bfloat16)
            pool.birth_swa_rope_tail[layer][slots] = tail
            if rotate.numel():
                tail[rotate] = rope_tail(
                    tail[rotate].float(), _delta(pool, layer, src_pos, dst_pos), 64
                ).to(torch.bfloat16)
            data[p, i] = packed[:, :576]
            scales[p, i] = packed[:, 576:]


class _FP4IndexLayout:
    # Same two-plane format as copy_packed_tokens, with 128 E2M1 values
    # and four UE8M0 scales per row.
    data_bytes = 64
    scale_bytes = 4


def _packed_buffers(pool, owner, ratio):
    # The indexer subdivides one FULL page into 64/128-slot pages, whereas
    # compressed attention stores 256 // ratio slots in a single page.
    return (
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


def _copy_unchanged(pool, owner, old, new, count, ratio):
    """Copy unchanged groups byte-for-byte, including an unaligned seam."""
    if count <= 0:
        return
    from sglang.srt.mem_cache.dsv41_request_window import copy_packed_tokens

    stop = count // ratio
    for storage, page, layout in _packed_buffers(pool, owner, ratio):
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

    if not pool.birth_kv_rope_tail:
        return
    for i in range(0, stop, 2048):
        rows = slice(i * ratio, min(i + 2048, stop) * ratio, ratio)
        pool.copy_birth_tails(
            owner, old[rows].long() // ratio, new[rows].long() // ratio
        )


def _store_kv_tail(buffer, slots, birth, freqs):
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4

    storage, page, layout = buffer
    p, i = slots // page, slots % page
    data, scales = _planes(storage, page, layout)
    tail = (
        birth
        if layout.name == "V41_FP4"
        else _rope_fq4(birth, freqs, 64, compressed_kv=True)
    )
    if layout.name == "V4":
        data[p, i, 448:576] = tail.view(torch.uint8)
        return

    # The native V41 packers operate on 512 features. All scale groups
    # divide 64, so padding the unused head cannot affect a tail group.
    from sglang.kernels.ops.attention.dsv4 import fused_store_cache

    n = slots.numel()
    scratch = storage.new_empty(((n + page - 1) // page, storage.size(1)))
    loc = torch.arange(n, device=slots.device)
    fused_store_cache(
        torch.nn.functional.pad(tail, (448, 0)),
        scratch,
        loc,
        page_size=page,
        type="flashmla",
        layout=layout,
        freqs_cis=freqs if layout.name == "V41_FP4" else None,
    )
    packed, sf = _planes(scratch, page, layout)
    for dst, src in ((data, packed), (scales, sf)):
        start = dst.size(-1) * 7 // 8
        dst[p, i, start:] = src[loc // page, loc % page, start:]


def _store_index_tail(buffer, slots, birth, freqs):
    from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
        quantize_fp4_indexer_tensor,
    )
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4

    storage, page, layout = buffer
    data, scales = _planes(storage, page, layout)
    p, i = slots // page, slots % page
    tail = _rope_fq4(birth, freqs, 64)
    packed, sf = quantize_fp4_indexer_tensor(
        torch.nn.functional.pad(tail, (64, 0)), rne=True
    )
    data[p, i, 32:] = packed.view(torch.uint8)[:, 32:]
    scales[p, i, 2:] = sf.view(torch.uint8).view(-1, 4)[:, 2:]


def _reposition_incremental(pool, owner, before, after, x, y):
    from sglang.srt.layers.attention.dsv4.dsv41_sparse import _rope_fq4, rope_tail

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


def reposition_kv(pool, slot, old_row, new_row, old, new, live, archive, first):
    """Populate distinct destination pages from the immutable pre-event row.

    old/new are CPU raw -> position maps. A mixed pair has exactly one
    compressed entry, anchored at the even position even if only the odd
    member survived. Incomplete pairs have no compressed entry yet.
    """
    from sglang.srt.mem_cache.dsv41_request_window import copy_packed_tokens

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
                if not pool.birth_kv_rope_tail:
                    _reposition_incremental(pool, owner, before, after, x, y)
                    continue
                buffers = _packed_buffers(pool, owner, ratio)
                for storage, page, layout in buffers:
                    copy_packed_tokens(
                        storage, storage, before, after, page_size=page, layout=layout
                    )
                kv, index = pool.copy_birth_tails(owner, before, after)
                freqs = pool.dsv4_akv_freqs[owner][y]
                _store_kv_tail(buffers[0], after, kv, freqs)
                _store_index_tail(buffers[1], after, index, freqs)
