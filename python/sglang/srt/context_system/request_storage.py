"""Per-request raw index storage, independent of model positions and KV size.

Only overflowing Context requests allocate a side row. Native graph-visible
request tables never resize; the side row has its final decode capacity at
admission and contains page IDs, not extra model KV.
"""

import torch


def context_publish_length(req, length, *, preserve_state_boundary=False):
    """Largest prefix whose absent terminal rows have an on-path Drop proof.

    A Drop at raw boundary b belongs to token b, so a b-token key does not
    contain it yet. Deferred active copies never authorize holes. Vectorized
    prefix maxima also handle an earlier hole whose proof lies past a later
    unpublishable row, without repeatedly rescanning a shrinking prefix.
    """
    state = getattr(req, "context_state", None)
    if state is None:
        return length
    import numpy as np

    rows = state.terminal_rows.numpy()[:length]
    missing = rows < 0
    if not missing.any():
        return length
    program = req.context_recompute_program or req.context_program
    proof_end = np.where(
        program.layout.keep_mask.numpy()[:len(rows)],
        length + 1,
        program.visible_until.numpy()[:len(rows)].astype(np.int64) + 1,
    )
    required = np.maximum.accumulate(np.where(missing, proof_end, 0))
    if required[-1] <= length:
        return length
    if preserve_state_boundary:
        # A recurrent state describes exactly `length` processed tokens. A
        # shorter Full-only publication would mislabel that state. Defer this
        # cache publication; the request keeps its live state and keeps going.
        return 0
    valid = np.flatnonzero(required <= np.arange(1, len(rows) + 1))
    return int(valid[-1] + 1) if len(valid) else 0


def needs_context_source_lease(req):
    """Keep a Retry branch only for nonterminal reads or unadopted cached gaps."""
    state = req.context_state
    canonical = state.canonical_rows
    present = canonical >= 0
    if bool((~state.owned[canonical[present]] & (
        canonical[present] != state.terminal_rows[present]
    )).any()):
        return True
    recovery = req.context_recovery_plan
    return recovery is not None and bool(
        recovery.reusable_prefix[len(canonical):].any()
    )


class _DropProgress:
    """Pending query demand for one immutable program and exact source match.

    Between expiration boundaries the live count can only increase. Keep the
    count immediately before each boundary and at the last query. Neither
    borrowed slots nor resident gaps contribute a new allocation.
    """

    def __init__(self, program, key):
        import numpy as np

        self.program = program
        self.key = key
        _, intervals = key
        self.start, self.limit = intervals[0]
        n = len(program.visible_until)
        pending = np.zeros(n, dtype=np.bool_)
        for a, b in intervals:
            pending[a:b] = True
        expiry = program.visible_until.numpy()
        deaths = np.bincount(np.minimum(expiry[pending], n), minlength=n + 1)
        self.ends = np.append(np.flatnonzero(deaths[:n]), n)
        self.pending = pending
        self.live = (pending.cumsum() - deaths[:-1].cumsum())[self.ends - 1]
        self.peaks = {}

    def reserve(self, end, output):
        import numpy as np

        if isinstance(end, (int, np.integer)):
            if not self.start < end <= self.limit:
                raise ValueError(
                    "Drop admission must stay within the first repair interval"
                )
            queries = slice(self.start, end)
        else:
            window = end
            end = window.raw_end
            queries = window.raw_query_indices
            if (
                window.matched_length != self.key[0]
                or window.raw_start != self.start
                or window.query_count != np.count_nonzero(self.pending[self.start:end])
                or not np.all(self.pending[queries])
            ):
                raise ValueError("Packed admission must cover consecutive pending holes")
        if end == self.ends[-1]:
            return end - self.start + output
        if end not in self.peaks:
            # Every selected birth persists through this forward. At
            # stop-1 the live curve already includes those still visible.
            # Add back only births whose expiry is strictly before stop.
            expiry = self.program.visible_until.numpy()[queries]
            bins = self.ends.searchsorted(expiry)
            expired = np.bincount(bins, minlength=len(self.ends) + 1)
            charged = self.live.copy()
            charged[1:] += expired[: len(charged) - 1].cumsum()
            first = self.ends.searchsorted(end, side="right")
            if len(self.peaks) >= 32:
                self.peaks.clear()
            self.peaks[end] = int(charged[first:].max()), int(charged[-1])
        peak, last = self.peaks[end]
        return max(peak, last + output)


def has_exact_drop_source(req, *, continuation=False):
    """Prove Drop-only ownership against the original, untruncated match."""
    import numpy as np

    program = req.context_program
    recovery = req.context_recovery_plan
    if (
        recovery is None
        or req.context_prefill_started != continuation
        or (req.context_state is not None) != continuation
        or req.context_staged
        or req.context_recompute_program is not None
        or (not continuation and req.context_source_lease is not None)
        or req.context_transfer_progress is not None
        or req.output_ids
        or req.retracted_stain
    ):
        return False
    layout = program.layout
    n = len(layout.positions)
    matched = recovery.matched_length
    start = recovery.start
    if (
        layout.cache_policy
        or not layout.drop_insert_offsets.numel()
        or layout.insert_spans.numel()
        or layout.logical_order.numel()
        or layout.logical_ranks.numel()
        or layout.transition_offsets.numel() != 1
        or int(layout.transition_offsets[0]) != 0
        or layout.transition_raw_tokens.numel()
        or layout.transition_old_positions.numel()
        or layout.transition_new_positions.numel()
        or layout.effective_repositions.numel()
        or np.any(layout.birth_stages.numpy())
        or not torch.equal(layout.positions, layout.birth_positions)
        or len(req.full_untruncated_fill_ids) != n
        or n * (1 + layout.drop_insert_offsets.numel()) > np.iinfo(np.int32).max
        or (not continuation and start != len(req.prefix_indices))
        or req.context_exact_prefix_len != matched
    ):
        return False

    # The prefix on Req may already be truncated to the first hole. Validate
    # the selected source including future gaps, even on a demand cache hit.
    source = req.context_recovery_source
    if source is not None:
        _, positions, resident, exact = source
        if exact != matched or positions is None or resident is None:
            return False
        # plan_context_prefill reads the truncated view, whereas the future
        # demand uses the full source. Both must describe the same match.
        if (
            req.context_source_positions is None
            or req.context_resident is None
            or not torch.equal(req.context_source_positions, positions[:start])
            or not torch.equal(req.context_resident, resident[:start])
        ):
            return False
    else:
        if start != matched:
            return False
        positions, resident = req.context_source_positions, req.context_resident
    if positions is not None and not torch.equal(positions, layout.positions[:matched]):
        return False
    return resident is None or (
        len(resident) == matched
        and not np.any(
            ~resident.numpy()[:start] & (program.visible_until.numpy()[:start] > start)
        )
    )


def exact_drop_progress(req):
    """Prove zero extra pages for a fresh Drop admission, or fall back."""
    if not has_exact_drop_source(req):
        return None
    program = req.context_program
    recovery = req.context_recovery_plan
    matched = recovery.matched_length
    # Equal source positions and an exact match are mandatory above. The
    # remaining demand depends only on the program and pending raw intervals.
    key = (matched, recovery.intervals)
    cached = getattr(req, "_context_drop_progress", None)
    if cached is None or cached.program is not program or cached.key != key:
        cached = req._context_drop_progress = _DropProgress(program, key)
    return cached


def prefill_progress_reserve(req, query_end, *, drop=None):
    """Reserve singleton progress through future repair stages and final decode.

    Existing owners are already excluded from allocator availability. Future
    birth KV survives while future queries read it; target versions are prepared
    at every chunk and transferred to Radix before Drop makes them evictable.
    Cache the CPU stage demand once per match, with no device page inspection.
    """
    # After admission, the scheduler owns one chunked-prefill continuation.
    # Its current canonical/target owners are already excluded from allocator
    # availability, and later Drops retire them. Adding the original future
    # peak on every chunk counts these owners as if they survived forever.
    # Continuations use the exact next-forward union in _fit_context_admission;
    # running decoders have their complete remaining output budget reserved
    # there, so they can finish while the continuation waits for shared space.
    if getattr(req, "context_prefill_started", False):
        return 0

    import numpy as np

    program = req.context_recompute_program or req.context_program
    n = len(program.layout.positions)
    output = max(0, req.sampling_params.max_new_tokens - len(req.output_ids)) + 1
    if drop is not None:
        return drop.reserve(query_end, output)
    window, plan = req.context_window_plan
    start = int(window.segment_query_starts[0])
    kept = plan.terminal_occurrences.numpy()
    births = window.birth_occurrences.numpy()[start:query_end]
    retained_birth = kept[start:query_end] == births
    if query_end < n:
        retained_birth |= program.visible_until.numpy()[start:query_end] > query_end
    terminal_ids = np.zeros(window.occurrence_count, dtype=np.bool_)
    terminal_ids[kept[kept >= 0]] = True
    persistent = int(retained_birth.sum()) + int(
        terminal_ids[plan.allocated_occurrences.numpy()].sum()
    )
    if query_end == n:
        return persistent + output
    recovery = req.context_recovery_plan
    cached = getattr(req, "_context_progress_demand", None)
    if cached is None or cached[0] is not program or cached[1] is not recovery:
        from .occurrence import compile_occurrence_window

        start = recovery.start if recovery is not None else len(req.prefix_indices)
        pending = np.zeros(n, dtype=np.bool_)
        for a, b in recovery.intervals if recovery is not None else ((start, n),):
            pending[a:b] = True
        canonical = program.layout.birth_positions.numpy().copy()
        source = getattr(req, "context_recovery_source", None)
        positions = source[1] if source is not None else req.context_source_positions
        if positions is not None:
            reused = ~pending[: len(positions)]
            canonical[: len(positions)][reused] = positions.numpy()[reused]
        window = compile_occurrence_window(
            program.layout, program.visible_until, program.layout.positions,
            query_start=start, query_end=n,
        )
        raw = window.occurrence_raw_tokens.numpy()
        pos = window.occurrence_positions.numpy()
        keys = window.segment_key_occurrences.numpy()
        offsets = window.segment_key_offsets.numpy()
        copies = np.zeros(n, dtype=np.int64)
        for a, b, x, y in zip(
            window.segment_query_starts.numpy(), window.segment_query_ends.numpy(),
            offsets[:-1], offsets[1:], strict=True,
        ):
            selected = keys[x:y]
            # Reads at a target position use the retained target itself. Only
            # a third, intermediate position needs another transient version.
            copies[a:b] = np.count_nonzero(
                (pos[selected] != canonical[raw[selected]])
                & (pos[selected] != program.layout.positions.numpy()[raw[selected]])
            )
        terminal = (
            (program.layout.positions.numpy() != canonical)
            | (
                (np.arange(n) < (len(positions) if positions is not None else start))
                & (np.arange(n) >= req.context_exact_prefix_len)
                & ~pending
            )
        )
        last = keys[offsets[-2] : offsets[-1]]
        final_intermediate = int(np.count_nonzero(
            (pos[last] != canonical[raw[last]])
            & (pos[last] != program.layout.positions.numpy()[raw[last]])
        ))
        cached = req._context_progress_demand = (
            program, recovery, pending, copies, terminal, final_intermediate,
            window.terminal_ready_after.numpy(),
        )
    _, _, pending, copies, terminal, final_intermediate, terminal_ready = cached
    future = pending.copy()
    future[:query_end] = False
    expiry = np.minimum(program.visible_until.numpy(), n)
    # Once a token reaches its last position transition, canonical reads alias
    # its target owner. Do not reserve an obsolete birth version until Drop.
    birth_expiry = np.where(
        terminal, np.minimum(expiry, np.maximum(np.arange(n) + 1, terminal_ready)),
        expiry,
    )
    live = np.cumsum(future, dtype=np.int64) - np.bincount(
        birth_expiry[future], minlength=n + 1,
    ).cumsum()[:n]
    # New target versions coexist with birth/read versions until their Drop.
    # Already published dropped targets are eviction candidates, not private
    # lifetime reservations. The current forward's exact union is charged by
    # admission separately; do not reserve the entire historical cache forever.
    future_terminal = terminal & future
    terminal_live = np.cumsum(future_terminal, dtype=np.int64) - np.bincount(
        expiry[future_terminal], minlength=n + 1,
    ).cumsum()[:n]
    demand = live + copies + terminal_live
    # Final-position reads alias target versions rather than adding a third copy.
    demand[-1] = max(
        live[-1] + terminal_live[-1] + final_intermediate, live[-1],
    )
    # This request decodes only after prefill has released historical versions.
    # Reserve both phases, not the sum of two peaks that cannot coexist.
    return persistent + max(int(demand[query_end:].max()), int(demand[-1]) + output)


def handle_prefill_capacity_pressure(req, capacity, needed, tree_cache=None):
    """Distinguish self-pinned requests from transient pool pressure.

    Called only after the smallest permitted forward failed, without other
    reservations. Full-pool Context cache rows have one owner per resident raw
    token. Inspect CPU residency, never copy physical page IDs back from CUDA.
    Never discard a successful prefix match to retry from the root. Requests
    whose own required owners cannot fit fail explicitly; external pressure
    waits for the other owners to finish.
    """
    if req.context_prefill_started:
        state = req.context_state
        source_lease = getattr(req, "context_source_lease", None)
        live_count = (
            state.live_slot_count
            if state is not None and hasattr(state, "live_slot_count")
            else (len(state.slots) if state is not None else 0)
        )
        if state is not None and (
            live_count + needed >= capacity or source_lease is not None
        ):
            # Rows are CPU ownership IDs, not GPU page numbers. Count aliases
            # once and exclude holes in a borrowed recovery gap. This is a
            # lower bound on this request's leases; other requests cannot make
            # these live canonical/terminal owners evictable.
            rows = torch.cat((state.canonical_rows, state.terminal_rows))
            pinned = len(rows[rows >= 0].unique())
            if source_lease is not None and tree_cache is not None:
                # A Retry source can keep pages outside the current state alive.
                # Count branch identities, not CUDA slot values, and only here
                # after the minimum forward has failed admission.
                pinned = max(
                    pinned,
                    tree_cache.context_leased_page_count(req)
                    + int(state.owned.count_nonzero()),
                )
            if pinned + needed >= capacity:
                req.context_admission_error = (
                    f"Context prefill retains {pinned} KV tokens and needs "
                    f"{needed} more reserved tokens, but the KV pool holds {capacity}"
                )
        return
    source = req.context_recovery_source
    slots, resident = (
        (source[0], source[2])
        if source is not None
        else (req.prefix_indices, req.context_resident)
    )
    pinned = len(slots) if resident is None else int(resident.count_nonzero())
    if tree_cache is not None and getattr(req, "_context_admission_receipt", None) is not None:
        pinned = tree_cache.context_leased_page_count(req)
    # Admission uses strict '<' for its total reservation, including its guard.
    if needed < capacity - pinned:
        return
    req.context_admission_error = (
        f"Context prefill retains {pinned} required cached KV tokens and needs "
        f"{needed} reserved KV tokens, but the KV pool holds {capacity}"
    )


def prefill_capacity_error(req, capacity):
    """Reject impossible query read sets after matching, before acquiring KV.

    Final active length alone misses cold queries preceding a large Drop. Hot
    requests may skip those queries, so only recovery intervals count. This is
    a lower bound, not an allocation estimate (COW copies are charged separately).
    """
    if error := getattr(req, "context_admission_error", None):
        return error
    program = req.context_recompute_program or req.context_program
    if getattr(program, "paired_positions", False):
        if program.peak_logical > capacity:
            return "V4.1 logical prefix exceeds the available KV capacity"
        return None
    if program is None or len(program.visible_until) <= capacity:
        return None
    intervals = req.context_recovery_plan.intervals
    cached = getattr(req, "_context_prefill_capacity", None)
    if cached is None or cached[0] is not program or cached[1] != intervals:
        import numpy as np

        n = len(program.visible_until)
        # Visibility metadata guarantees expiry > birth raw index. Therefore
        # every expired key was already born by the query being counted.
        expired = np.bincount(
            np.minimum(program.visible_until.numpy(), n), minlength=n + 1
        ).cumsum()
        live = np.arange(1, n + 1) - expired[:n]
        peak = max(int(live[start:end].max()) for start, end in intervals)
        cached = req._context_prefill_capacity = (program, intervals, peak)
    if cached[2] > capacity:
        return (
            f"Context prefill needs at least {cached[2]} simultaneous KV tokens "
            f"for its uncached queries, but the KV pool holds {capacity}"
        )
    return None


def request_row(pool, index):
    rows = getattr(pool, "_context_rows", None)
    if rows and index in rows:
        return rows[index]
    return pool.req_to_token[index]


def prepare_request_row(pool, req):
    if getattr(req, "dsv41", None) is not None:
        return
    if getattr(req, "context_program", None) is None:
        return
    # Native overlap may allocate a discarded decode step past the final token.
    capacity = len(req.origin_input_ids) + req.sampling_params.max_new_tokens + 4
    if capacity <= pool.req_to_token.shape[1]:
        return
    rows = getattr(pool, "_context_rows", None)
    if rows is None:
        rows = pool._context_rows = {}
    index = req.kv.req_pool_idx
    if index in rows:
        if len(rows[index]) < capacity:
            raise RuntimeError("Context raw row cannot grow while a request is live")
        return
    row = torch.full((capacity,), -1, dtype=torch.int32, device=pool.device)
    rows[index] = row
    if getattr(pool, "_context_row_pointers", None) is None:
        table = pool.req_to_token
        pool._context_row_pointers = (
            torch.arange(table.shape[0], dtype=torch.int64, device=pool.device)
            * table.stride(0)
            * table.element_size()
            + table.data_ptr()
        )
    pool._context_row_pointers[index] = row.data_ptr()


def release_request_row(pool, index):
    rows = getattr(pool, "_context_rows", None)
    if rows and index in rows:
        del rows[index]
        pool._context_row_pointers[index] = pool.req_to_token[index].data_ptr()


def row_pointers(pool):
    return pool._context_row_pointers if getattr(pool, "_context_rows", None) else None


def write_recovery_slots(pool, index, window, source_slots, births):
    """Adopt the gap section once, then scatter only newly allocated pages."""
    if len(births) != window.query_count or len(source_slots) != window.matched_length:
        raise ValueError("Recovery slots must cover the admitted queries and match")
    section = slice(window.raw_start, window.raw_end)
    write_request_slots(pool, (index, section), source_slots[section])
    columns = torch.from_numpy(window.raw_query_indices.copy()).to(
        births.device, non_blocking=True
    )
    write_request_slots(pool, (index, columns), births.to(request_row(pool, index).dtype))


def write_request_slots(pool, indices, values):
    rows = getattr(pool, "_context_rows", None)
    if not rows:
        pool.req_to_token[indices] = values
        return
    row, columns = indices
    if isinstance(row, int):
        request_row(pool, row)[columns] = values
    elif pool.req_to_token.is_cuda:
        import triton

        from sglang.kernels.ops.memory.context_rows import write_row_slots

        write_row_slots[(1,)](
            pool._context_row_pointers,
            row,
            columns,
            values,
            row.numel(),
            triton.next_power_of_2(row.numel()),
        )
    else:
        for index, column, value in zip(row.tolist(), columns.tolist(), values):
            request_row(pool, index)[column] = value


def validate_positions(program, limit):
    """Match mini's occurrence admission, including intermediate RoPE positions."""
    layout = program.layout
    if getattr(program, "paired_positions", False):
        peak, final = program.peak_logical, program.final_logical
        overflow = (
            f"The logical prompt exceeds the model's maximum context length of {limit} "
            f"tokens (peak_logical={peak}, final_logical={final})."
        )
        if peak > limit or final >= limit:
            raise ValueError(overflow)
        if program.final_logical < 1:
            raise ValueError("V4.1 requires a nonempty final logical prefix")
        for positions in (layout.transition_old_positions, layout.transition_new_positions):
            if len(positions) and (int(positions.min()) < 0 or int(positions.max()) >= limit):
                raise ValueError(f"{overflow} V4.1 transition position is out of range.")
        return program.final_logical
    for positions in (
        layout.birth_positions,
        layout.transition_old_positions,
        layout.transition_new_positions,
        layout.positions,
    ):
        if len(positions) and (
            int(positions.min()) < 0 or int(positions.max()) >= limit
        ):
            raise ValueError(
                "An occurrence execution position exceeds the model/RoPE limit"
            )
    active = int(layout.keep_mask.count_nonzero())
    # Insert preserves the ordinary append cursor until an effective R. A long
    # inserted span may therefore overlap later append/decode positions. The
    # per-occurrence RoPE bound above still applies to every retained token.
    if not active or layout.next_position < 0 or (
        not len(getattr(layout, "insert_spans", ()))
        and layout.next_position <= int(layout.positions[layout.keep_mask].max())
    ):
        raise ValueError("Context next position must cover a nonempty active prompt")
    if layout.next_position >= limit:
        raise ValueError("Context has no room for an output token")
    return active
