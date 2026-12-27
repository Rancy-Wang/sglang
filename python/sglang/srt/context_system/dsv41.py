"""V4.1 paged execution of ContextProgram. Raw indices never address KV."""

from array import array
from dataclasses import replace
from hashlib import sha256

import torch

from .dsv41_kv import WindowArchive, clear_half_group, reposition_kv, reset_slot
from .ir import ContextKeyData
from .occurrence import ContextPrefillCompletion
from .staged import StagePlan
from .usage import ContextUsage

PAGE = 256
WINDOW = 128


def _floor(length):
    return length // PAGE * PAGE


def _cow_payload_bytes(pool, archive, new, live, moved, first, end):
    """Packed destination payload per rank, excluding page slack and scratch.

    Mirror reposition_kv: byte-copy up to the first moved group (including
    holes), write each moved complete group once, restore only live SWA rows.
    All indices here are CPU metadata.
    """
    # Each restored SWA row writes one BF16 birth tail. Complete compressed
    # groups write two, including groups in the unchanged COW prefix.
    tail_bytes = 64 * torch.bfloat16.itemsize
    full = swa = 0
    for ratio in (2, 1):
        owners = pool.sources_by_ratio.get(ratio, ())
        if not owners:
            continue
        groups = moved
        if ratio == 2:
            groups = (moved[moved < end // 2 * 2] // 2).unique_consecutive()
        seam = int(groups[0]) if len(groups) else end // ratio
        count = seam - first // ratio + len(groups)
        index_bytes = pool._indexer_pool(ratio).get_bytes_per_token()
        full += count * sum(
            pool.get_extra_key_bytes_per_token(owner) + index_bytes + 2 * tail_bytes
            for owner in owners
        )
    if archive.layers:
        ids = archive.raw[archive.raw < len(live)]
        restored = live[ids] & (new[ids] >= max(first, end - WINDOW))
        swa = (
            int(restored.sum())
            * len(archive.layers)
            * (pool.get_swa_key_bytes_per_token() + tail_bytes)
        )
    return full, swa


def _move(layout, positions, stage):
    lo, hi = layout.transition_offsets[stage - 1 : stage + 1].tolist()
    positions[layout.transition_raw_tokens[lo:hi].long()] = (
        layout.transition_new_positions[lo:hi]
    )


def _logical_length(layout, raw):
    return (
        int(layout.birth_positions[raw])
        if raw < len(layout.positions)
        else layout.next_position
    )


def window_recovery_sources(program, starts):
    """Last jump needing each raw row. A match skips all earlier jumps."""
    layout = program.layout
    positions = layout.birth_positions.clone()
    last = torch.zeros_like(positions)
    for stage, raw in enumerate(starts[1:], 1):
        _move(layout, positions, stage)
        end = _logical_length(layout, raw)
        last[:raw][
            (program.visible_until[:raw] > raw) & (positions[:raw] >= end - WINDOW)
        ] = stage
    return last


def missing_swa_page(tree, match, required):
    """Return the first unsafe logical page, including tombstoned ancestors."""
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    if not len(required):
        return None
    core = tree.tree_core
    node = core.node_by_id(match.last_device_node)
    end = len(match.device_indices)
    missing = None
    while node is not core.root_node:
        start = end - len(node.key)
        if node.component_data[ComponentType.SWA].value is None:
            absent = required[(required >= start) & (required < end)]
            if len(absent):
                missing = _floor(int(absent.min()))
        node, end = node.parent, start
    return missing


class _ReadReceipt(ContextPrefillCompletion):
    """Project selected compressed rows back to their initial raw contributors."""

    selected = None

    def track(self, state, pool, raw):
        n = state.matched_raw
        if not n or not self.initial_match:
            return
        self.live = torch.where(state.program.visible_until[:n] > raw)[0]
        self.pos = state.positions[self.live].long()
        # A completed pair never changes partners. A hole in a surviving
        # pair still contributes to ratio 2 unless cleared before compression.
        partner = self.live + 1 - 2 * (self.pos % 2)
        valid = (partner >= 0) & (partner < n)
        p = partner[valid]
        cleared = (state.program.visible_until[p] == p + 1) & (
            state.program.layout.birth_positions[p] % 2 == 0
        )
        self.pair_rows = torch.where(valid)[0][~cleared]
        self.partners = p[~cleared]
        self.repositioned_cached[self.partners] = self.repositioned_cached[
            self.live[self.pair_rows]
        ]
        self.selected = tuple(
            pool.dsv4_akv_visible.new_zeros((n + ratio - 1) // ratio + 1)
            for ratio in (1, 2)
        )

    def complete(self, allocator):
        if not self.completed and self.selected is not None:
            one, two = (flags.cpu() for flags in self.selected)
            pairs = two[self.pos // 2]
            self.read_cached[self.live] = one[self.pos] | pairs
            self.read_cached[self.partners] |= pairs[self.pair_rows]
            self.selected = None
        super().complete(allocator)


class DSV41Context:
    """One request, one logical row, immutable pre-event Radix identities."""

    def __init__(self, program, raw_ids, salt):
        self.program = program
        self.raw_ids = array("q", raw_ids)
        self.base_salt = salt
        self.plan = StagePlan.from_program(program)
        layout = program.layout
        self.repos = torch.where(layout.records[:, 0] == 2)[0].tolist()
        self.starts = [0] + [int(layout.records[i, 1]) + 1 for i in self.repos]
        self.recovery = window_recovery_sources(program, self.starts)
        self.archive = WindowArchive(
            torch.where(self.recovery > 0)[0], layout.birth_positions
        )
        self.stage = 0
        self.raw_offset = 0
        self.matched_raw = 0
        self.compacted = 0
        self.salt = salt
        self._stage_salts = None
        self.initialized = False
        self.pending = False

    def _stage_salt(self, stage):
        """Hash the ordered pre-jump records once, including each jump itself.

        Birth positions keep each prefix independent of future events. Only
        the immutable salts survive the scan, never the temporary records.
        """
        if not stage:
            return self.base_salt
        if self._stage_salts is None:
            layout = self.program.layout
            history = layout.records[: self.repos[-1] + 1].clone(
                memory_format=torch.contiguous_format
            )
            end = self.starts[-1]
            history[layout.token_to_key[:end], 2] = layout.birth_positions[:end]
            records = memoryview(history.numpy()).cast("B")
            row_bytes = history.stride(0) * history.element_size()
            digest = sha256()
            salts = [self.base_salt]
            begin = 0
            for jump in self.repos:
                stop = (jump + 1) * row_bytes
                digest.update(records[begin:stop])
                salts.append(
                    ("dsv41-paired-v1", self.base_salt, digest.copy().hexdigest())
                )
                begin = stop
            self._stage_salts = salts
        return self._stage_salts[stage]

    def _select(self, req, stage, positions):
        """Materialize a key only for a stage we actually probe or execute."""
        layout = self.program.layout
        start = self.starts[stage]
        self.stage = stage
        self.positions = positions
        self.compacted = _logical_length(layout, start)
        self.raw_offset = start - self.compacted
        self.salt = self._stage_salt(stage)
        begin = 0
        prefix = torch.zeros((self.compacted, 3), dtype=torch.int32)
        if stage:
            begin = self.repos[stage - 1] + 1
            live = self.program.visible_until[:start] > start
            prefix[positions[:start][live].long(), 1] = layout.records[
                layout.token_to_key[:start][live], 1
            ]
        stop = self.repos[stage] if stage < len(self.repos) else len(layout.records)
        records = torch.cat((prefix, layout.records[begin:stop]))
        token_to_key = torch.where(records[:, 0] == 0)[0]
        logical = torch.arange(len(token_to_key), dtype=torch.int32)
        records[token_to_key, 2] = logical
        req.context_key_data = ContextKeyData.from_layout(
            replace(
                layout, records=records, token_to_key=token_to_key, positions=logical
            )
        )
        if stage:
            self.ids = array("q", prefix[:, 1].tolist())
            self.ids.frombytes(memoryview(self.raw_ids)[start:].cast("B"))
        else:
            self.ids = self.raw_ids[:]
        req.full_untruncated_fill_ids = self.ids
        self.initialized = True

    def can_publish(self, length):
        return _floor(length) >= self.compacted

    def match(self, req, tree):
        from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams

        layout = self.program.layout
        evicted = unmaterialized = unpublishable = rejected_raw = 0
        has_salt = getattr(tree, "has_cache_salt", None)
        positions = None
        position_stage = 0
        last_stage = 0 if req.context_force_miss else len(self.repos)
        for stage in range(last_stage, -1, -1):
            # Leave one query before the next jump. Its completion owns the
            # transition, including an event on an exact page boundary.
            stop = (
                self.starts[stage + 1] if stage < len(self.repos) else self.plan.length
            )
            start = self.starts[stage]
            compacted = _logical_length(layout, start)
            limit = _floor(max(0, stop - start + compacted - 1))
            if req.context_force_miss:
                limit = 0
            elif stage and (not limit or limit < compacted):
                unpublishable += 1
                continue
            elif (
                stage
                and callable(has_salt)
                and has_salt(getattr(req, "extra_key", None), self._stage_salt(stage))
                is False
            ):
                continue

            # The first possible hit determines how far to replay. Roll back
            # *all* intervening jumps between sparse probes, even skipped ones.
            if positions is None or not stage:
                positions = layout.birth_positions.clone()
                for step in range(1, stage + 1):
                    _move(layout, positions, step)
            else:
                for step in range(position_stage, stage, -1):
                    lo, hi = layout.transition_offsets[step - 1 : step + 1].tolist()
                    positions[layout.transition_raw_tokens[lo:hi].long()] = (
                        layout.transition_old_positions[lo:hi]
                    )
            position_stage = stage
            self._select(req, stage, positions)
            while limit >= compacted and (limit or not stage):
                key = req.make_prefix_key(self.ids, limit=limit)
                result = tree.match_prefix(MatchPrefixParams(key=key, req=req))
                length = len(result.device_indices)
                if stage and (not length or length < self.compacted):
                    if length:
                        unpublishable += 1
                    break
                raw = self.raw_offset + length
                # Rows outside the reconstructed window were never written in
                # this salt, even when they share the first live SWA page.
                sources = torch.where(self.recovery > stage)[0]
                future = sources[sources < raw]
                needed = positions[future]
                if len(needed) and int(needed.min()) < self.compacted - WINDOW:
                    unmaterialized += 1
                    rejected_raw = max(rejected_raw, raw)
                    break
                missing = missing_swa_page(tree, result, needed)
                if missing is not None:
                    evicted += 1
                    rejected_raw = max(rejected_raw, raw)
                    limit = missing
                    continue
                self.archive = WindowArchive(sources, layout.birth_positions)
                self.matched_raw = raw
                req.prefix_indices = result.device_indices
                req.last_node = result.last_device_node
                req.last_host_node = result.last_host_node
                req.best_match_node = result.best_match_node
                req.host_hit_length = req.swa_host_hit_length = 0
                req.swa_branching_seqlen = None
                req.kv.cache_protected_len = length
                req.num_matched_prefix_tokens = raw
                if req.context_usage is None or not req.context_usage.recomputing:
                    expiry = self.program.visible_until[:raw]
                    req.context_usage = ContextUsage(
                        torch.ones_like(expiry, dtype=torch.bool),
                        expiry <= self.plan.length,
                    )
                    # Count rejected probes by reason, but never charge the
                    # same lost raw prefix twice across retries/stages.
                    req.context_usage.dsv41 = {
                        "raw_matched_tokens": raw,
                        "logical_matched_tokens": length,
                        "swa_recovery_miss_tokens": max(0, rejected_raw - raw),
                        "swa_page_evicted": evicted,
                        "swa_row_not_materialized": unmaterialized,
                        "salt_prefix_not_publishable": unpublishable,
                        "cow_full_bytes": 0,
                        "cow_swa_bytes": 0,
                    }
                self.matched_positions = positions[:raw].clone()
                return result
        raise RuntimeError("V4.1 failed to match even the empty prefix")

    def on_pin(self, req, tree):
        if self.matched_raw:
            self.archive.save(
                tree.token_to_kv_pool_allocator.get_kvcache(),
                req.prefix_indices,
                self.positions,
                0,
                self.matched_raw,
            )

    def cow_reserve(self, end, *, private=False):
        """FULL and SWA destinations coexist with the old row at a jump."""
        raw = end + self.raw_offset
        if self.stage < len(self.repos) and raw == self.starts[self.stage + 1]:
            logical = _logical_length(self.program.layout, raw)
            full = _floor(logical + PAGE - 1)
            # A private row may retain a contiguous SWA prefix. The normal
            # publication path allocates only pages spanning the new window.
            return full, full if private else full - _floor(max(0, logical - WINDOW))
        return 0, 0

    def next_end(self, start, length):
        raw = start + self.raw_offset
        return (
            self.plan.next_end(raw, min(raw + length, self.plan.length))
            - self.raw_offset
        )

    def _visibility(self, pool, slot, raw):
        length = raw - self.raw_offset
        visible = pool.dsv4_akv_visible[slot]
        if not 0 <= length <= len(visible):
            raise ValueError("V4.1 logical position outside the request row")
        live = self.program.visible_until[:raw] > raw
        mask = torch.zeros(length, dtype=torch.bool)
        mask[self.positions[:raw][live].long()] = True
        visible.fill_(True)
        visible[:length].copy_(mask, non_blocking=True)
        pool.dsv4_akv_active[slot] = True
        pool.dsv4_akv_raw_offset[slot] = self.raw_offset
        pool.dsv4_akv_slots.add(slot)
        if length % 2 and not mask[-1]:
            clear_half_group(pool, slot, length)

    def prepare(self, req, pool, offset=0):
        self.pending = True
        raw = req.extend_range.start + self.raw_offset
        if not req.context_prefill_started:
            self._visibility(pool, req.kv.req_pool_idx, raw)
            req.context_prefill_started = True
        receipt = _ReadReceipt(
            torch.empty(0, dtype=torch.long),
            req.context_usage,
            torch.zeros(self.matched_raw, dtype=torch.bool),
            self.positions[: self.matched_raw] != self.matched_positions,
            req.extend_range.length,
        )
        receipt.track(self, pool, raw)
        if receipt.selected is not None:
            pool.dsv4_akv_reads[req.kv.req_pool_idx] = (
                slice(offset, offset + req.extend_range.length),
                receipt.selected,
            )
        return receipt

    def finish(self, req, tree):
        """Called on the scheduler stream ordered after this chunk's KV writes."""
        self.pending = False
        pool = tree.token_to_kv_pool_allocator.get_kvcache()
        slot = req.kv.req_pool_idx
        pool.dsv4_akv_reads.pop(slot, None)
        row = tree.req_to_token_pool.req_to_token[slot]
        raw = req.extend_range.end + self.raw_offset
        self.archive.save(
            pool, row, self.positions, req.extend_range.start + self.raw_offset, raw
        )
        if self.stage < len(self.repos) and raw == self.starts[self.stage + 1]:
            # Keep every publishable stage for future turns. Below the salt's
            # minimum, UnifiedRadixCache only clones the private prefix, which
            # a successful jump immediately replaces. Defer that clone to failure.
            publish = not req.skip_radix_cache_insert
            can_publish = self.can_publish(req.extend_range.end)
            if publish and can_publish:
                tree.cache_unfinished_req(req, chunked=True)
            if not self._reposition(req, tree, row, raw):
                if publish and not can_publish:
                    tree.cache_unfinished_req(req, chunked=True)
                return False
        if raw in self.plan.boundaries:
            self._visibility(pool, slot, raw)
        if raw == self.plan.length:
            self.archive.layers.clear()
        return True

    def _reposition(self, req, tree, row, raw):
        from sglang.srt.mem_cache.base_prefix_cache import EvictParams
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        layout = self.program.layout
        kv = req.kv
        old_end = raw - self.raw_offset
        end = _logical_length(layout, raw)
        new = self.positions.clone()
        _move(layout, new, self.stage + 1)
        live = self.program.visible_until[:raw] > raw
        moved = new[:raw][live & (new[:raw] != self.positions[:raw])]
        first = _floor(int(moved.min()) if len(moved) else end)
        # A borrowed page cannot be transferred to a different salt: that
        # would let two independent tree leaves free the same physical page.
        dead = _floor(max(0, end - WINDOW))
        previous_dead = kv.get_evicted_seqlen(ComponentType.SWA)
        if kv.cache_protected_len:
            first = 0
        elif previous_dead > dead:
            # The new window reaches into an already evicted private page.
            first = min(first, dead)
        swa_start = max(first, dead)
        if first:
            dead = min(previous_dead, first)
            # Preserve a contiguous SWA suffix. The prefix below first is
            # already allocated and remains owned by this request.
            swa_start = first
        count = end - first
        allocator = tree.token_to_kv_pool_allocator
        pool = allocator.get_kvcache()
        if count:
            full, swa = _floor(count + PAGE - 1), _floor(end - swa_start + PAGE - 1)
            shortage = EvictParams(
                num_tokens=max(0, full - allocator.full_available_size()),
                swa_num_tokens=max(0, swa - allocator.swa_available_size()),
            )
            if shortage.num_tokens or shortage.swa_num_tokens:
                tree.evict_for_alloc(shortage)
            zero, size = torch.tensor([0]), torch.tensor([count])
            loc = allocator.alloc_extend_swa_tail(
                zero.to(row.device),
                zero,
                size.to(row.device),
                size,
                row.new_full((1,), -1, dtype=torch.long),
                count,
                end - swa_start,
            )
            if loc is None:
                return False
            dest = torch.cat((row[:first], loc))
        else:
            dest = row[:first]
        reposition_kv(
            pool,
            kv.req_pool_idx,
            row[:old_end],
            dest,
            self.positions[:raw],
            new[:raw],
            live,
            self.archive,
            first,
        )
        stats = req.context_usage.dsv41
        if stats is not None:
            full_bytes, swa_bytes = _cow_payload_bytes(
                pool, self.archive, new, live, moved, first, end
            )
            stats["cow_full_bytes"] += full_bytes
            stats["cow_swa_bytes"] += swa_bytes
        private = max(first, kv.cache_protected_len)
        if private < old_end:
            tree.free_kv_row(kv, [(private, old_end)])
        tree.unpin(req)
        req.last_node = tree.root_node_handle(req.extra_key)
        req.lock_receipt = tree.inc_lock_ref(req.last_node).to_dec_params()
        req.swa_prefix_lock_released = False
        kv.cache_protected_len = kv.swa_evict_floor = 0
        kv.set_evicted_seqlen(ComponentType.SWA, dead)
        kv.kv_allocated_len = kv.kv_committed_len = end
        row[first:end] = dest[first:]
        req.prefix_indices = dest.long().clone()
        self._select(req, self.stage + 1, new)
        req.set_extend_range(0, end)
        return True

    def release(self, pool, slot):
        reset_slot(pool, slot)
        self.archive.layers.clear()
        self.initialized = False
