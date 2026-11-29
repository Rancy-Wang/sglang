"""Page-size-one Context handoff over the native P-to-D KV transport.

Raw request coordinates stay intact, while transport and physical allocation
contain only final active versions. No decode output KV is sent back to P.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import torch
from sglang.srt.context_system.request_storage import request_row
from sglang.srt.context_system.occurrence import ContextDecodeLayout, OccurrenceState
from sglang.srt.context_system.usage import ContextUsage, ContextUsageSnapshot


CONTEXT_TRANSFER_VERSION = 3  # execution-ordered final survivors


@dataclass(frozen=True)
class ContextTransferPlan:
    decode: ContextDecodeLayout
    signature: tuple[int, int]
    program: object
    raw_indices: np.ndarray
    logical_indices: np.ndarray
    device_indices: torch.Tensor
    positions: np.ndarray
    ready_after: np.ndarray

    @classmethod
    def build(cls, program, device):
        layout = program.layout
        digest = hashlib.blake2b(digest_size=8)
        digest.update(bytes([layout.cache_policy]))
        digest.update(layout.next_position.to_bytes(4, "little"))
        # Transport identity includes the program and final view. It does not
        # change the Radix key or put final positions in Insert records.
        for value in (layout.records, layout.keep_mask, program.visible_until,
                      layout.logical_order, layout.positions):
            digest.update(value.numpy().tobytes())
        signature = tuple(int(x) for x in np.frombuffer(digest.digest(), dtype="<i4"))
        decode = ContextDecodeLayout.from_layout(layout, device)
        raw = np.flatnonzero(layout.keep_mask.numpy()).astype(np.int32)
        inverse = np.empty(len(layout.positions), dtype=np.int32)
        inverse[decode.raw_indices] = np.arange(len(raw), dtype=np.int32)
        # One O(N + transitions) compilation; chunks never sort KV or rescan
        # already submitted pages. Equal final positions still need the last R.
        ready = np.arange(1, len(layout.positions) + 1, dtype=np.int32)
        offsets = layout.transition_offsets.numpy()
        bounds = np.searchsorted(layout.birth_stages.numpy(), np.arange(len(offsets)))
        changed = layout.transition_raw_tokens.numpy()
        for stage in range(1, len(offsets)):
            ids = changed[offsets[stage - 1]:offsets[stage]]
            ready[ids] = np.maximum(ready[ids], bounds[stage])
        return cls(decode, signature, program, raw, inverse[raw],
                   torch.from_numpy(raw).to(device=device, non_blocking=True),
                   layout.positions.numpy()[raw], np.maximum.accumulate(ready[raw]))

    @property
    def active_count(self):
        return len(self.raw_indices)

    def swa_start(self, window):
        return int(np.searchsorted(self.decode.positions, self.decode.next_position - window))

    def slots(self, req, pool, *, window=None):
        if window is not None:
            # Retained for native state-tail callers; Context PD requires the
            # shared Full/SWA pool and uses execution order for the full payload.
            indices = self.decode.device_indices[self.swa_start(window):self.active_count]
        else:
            indices = self.device_indices
        return request_row(pool, req.kv.req_pool_idx)[indices]

    def full_chunk(self, cursor, completed_end, *, last_chunk, terminal_rows=None,
                   owned=None, positions=None):
        """Return a contiguous interval of the final send vector, not raw depth.

        Hold one page until the terminal metadata is ready. Borrowed pages may
        stream early under a tree lease; private pages wait for inflight retirement.
        """
        if not 0 <= cursor <= self.active_count:
            raise ValueError("Context send cursor is outside the final KV vector")
        end = int(np.searchsorted(self.raw_indices, completed_end))
        if last_chunk and end != self.active_count:
            raise ValueError("Context final transfer precedes completed prefill")
        if not last_chunk:
            end = min(end, int(np.searchsorted(self.ready_after, completed_end, side="right")),
                      max(0, self.active_count - 1))
        end = max(cursor, end)
        if not last_chunk and cursor < end and terminal_rows is not None:
            first = int(self.raw_indices[cursor])
            row = int(terminal_rows[first]) if first < len(terminal_rows) else -1
            if row < 0 or (owned is not None and bool(owned[row])):
                return cursor, cursor, cursor
        raw = self.raw_indices[cursor:end]
        ready = self.ready_after[cursor:end] <= completed_end
        if terminal_rows is not None:
            present = raw < len(terminal_rows)
            rows = np.full(len(raw), -1, dtype=np.int64)
            rows[present] = terminal_rows.numpy()[raw[present]]
            ready &= rows >= 0
            if not last_chunk and owned is not None:
                ready[ready] &= ~owned.numpy()[rows[ready]]
        if positions is not None:
            present = raw < len(positions)
            ready &= present
            ready[present] &= positions.numpy()[raw[present]] == self.positions[cursor:end][present]
        missing = np.flatnonzero(~ready)
        if len(missing):
            if last_chunk:
                raise ValueError("Context final transfer has missing terminal KV or unfinished versions")
            end = cursor + int(missing[0])
        return cursor, end, end

    def header(self):
        return (CONTEXT_TRANSFER_VERSION, self.active_count, self.decode.next_position, *self.signature)


@dataclass
class ContextTransferProgress:
    plan: ContextTransferPlan
    completed_end: int = 0
    completed_state: object = None
    cursor: int = 0
    leases: dict = field(default_factory=dict)
    published_states: dict = field(default_factory=dict)

    def complete(self, end, state):
        # Publication can run before an overlapped receipt is consumed. Follow
        # its replacement owners instead of retaining freed private slot IDs.
        while id(state) in self.published_states:
            state = self.published_states.pop(id(state))
        if end >= self.completed_end:
            self.completed_end = end
            self.completed_state = state

    def rebind(self, old, new):
        if self.completed_state is old:
            self.completed_state = new
        else:
            self.published_states[id(old)] = new

    def pin(self, tree, req):
        # Early sends use immutable cache owners. Keep their branch leases even
        # if later publication moves the request's normal lease to another path.
        for node in (req.last_node, req.context_source_lease[0] if req.context_source_lease else None):
            if node is not None and node not in self.leases:
                self.leases[node] = tree.inc_lock_ref(node).to_dec_params()

    def release(self, tree):
        for node, receipt in self.leases.items():
            tree.dec_lock_ref(node, receipt)
        self.leases.clear()


def transfer_plan(req, device):
    program = req.context_recompute_program or req.context_program
    current = getattr(req, "context_transfer_plan", None)
    if current is None or current.program is not program:
        progress = getattr(req, "context_transfer_progress", None)
        if progress is not None and (progress.cursor or progress.leases):
            raise ValueError("Context program changed during an active KV transfer")
        current = ContextTransferPlan.build(program, device)
        req.context_transfer_plan = current
        req.context_transfer_progress = ContextTransferProgress(current)
    return current


def validate_staged_handoff(req, plan, *, window=None):
    """Validate CPU state after the final forward's completion fence.

    The caller retains the native inflight lease until transport retirement.
    Full row presence alone is insufficient: an earlier stage can have the
    same rows but a different position version, including a zero-query tail.
    """
    state = req.context_state
    n = plan.decode.prompt_length
    if state is None or len(state.terminal_rows) != n or len(state.canonical_rows) != n:
        raise ValueError("Context staged handoff requires completed prefill")
    raw = plan.decode.raw_indices
    rows = state.terminal_rows.numpy()[raw]
    if np.any(rows < 0):
        raise ValueError("Context staged handoff has missing final KV")
    if not np.array_equal(state.canonical_positions.numpy()[raw], plan.decode.positions):
        raise ValueError("Context staged handoff has unfinished position transitions")


def prepare_decode_transfer_plan(req, device, raw_length):
    base = len(req.origin_input_ids)
    if raw_length > base and (
        req.context_recompute_program is None
        or len(req.context_recompute_program.layout.positions) != raw_length
    ):
        req.context_recompute_program = req.context_program.with_generated(
            req.output_ids[: raw_length - base]
        )
    return transfer_plan(req, device)


def request_active_slots(req, pool, raw_end, *, window=None):
    """Rare offload/load paths must never send Full holes to a pool copy."""
    view = req.context_decode_layout
    if view is None:
        view = ContextDecodeLayout.from_layout(
            req.context_program.layout, pool.req_to_token.device
        )
    start = 0
    generated_start = view.prompt_length
    if window is not None:
        lower = view.next_position + raw_end - view.prompt_length - window
        start = int(np.searchsorted(view.positions, lower))
        generated_start += max(0, lower - view.next_position)
    prefix = request_row(pool, req.kv.req_pool_idx)[
        view.device_indices[start : len(view.raw_indices)]
    ]
    return torch.cat(
        (prefix, request_row(pool, req.kv.req_pool_idx)[generated_start:raw_end])
    )


def request_active_lengths(req, raw_end, window):
    """Admission reads immutable CPU metadata, without rebuilding generated IR."""
    view = req.context_decode_layout
    generated = max(0, raw_end - view.prompt_length)
    full = len(view.raw_indices) + generated
    lower = view.next_position + generated - window
    start = int(np.searchsorted(view.positions, lower))
    return full, len(view.raw_indices) - start + min(generated, window)


def select_missing_transfer(source, destination, reusable):
    """Filter one peer's chunk without mutating shared source chunk offsets."""
    if source.shape != destination.shape or reusable.shape != source.shape:
        raise ValueError("Context transfer bitmap and page coordinates disagree")
    if reusable.dtype != np.bool_:
        raise ValueError("Context transfer reuse bitmap must be boolean")
    missing = ~reusable
    return source[missing], destination[missing]


@dataclass(frozen=True)
class ContextDecodeReuse:
    """Same Radix Retry match as P, projected onto final active versions.

    Missing active pages are fetched from P independently of later resident
    pages. A changed key suffix always gets private pages, even at unchanged
    positions, so two Radix branches never acquire the same physical owner.
    """

    source_slots: torch.Tensor
    reusable: np.ndarray
    borrowed: np.ndarray
    copy_indices: np.ndarray
    position_pairs: torch.Tensor

    @classmethod
    def build(cls, req, plan, *, window=None):
        raw = plan.decode.raw_indices
        matched = len(req.prefix_indices)
        reusable = raw < matched
        resident = req.context_resident
        if resident is not None:
            reusable[reusable] &= resident.numpy()[raw[reusable]]
        if window is not None:
            raise ValueError("Context PD requires --disable-hybrid-swa-memory")
        source = req.context_source_positions
        if source is None:
            source = torch.arange(matched, dtype=torch.int32)
        borrowed = reusable.copy()
        indices = np.flatnonzero(reusable)
        old = source.numpy()[raw[indices]]
        new = plan.decode.positions[indices]
        copy = (old != new) | (raw[indices] >= req.context_exact_prefix_len)
        borrowed[indices[copy]] = False
        return cls(
            req.prefix_indices,
            reusable,
            borrowed,
            indices[copy],
            torch.from_numpy(np.stack((old[copy], new[copy]), axis=1).astype(np.int32)),
        )

    @property
    def allocation_count(self):
        return len(self.borrowed) - int(self.borrowed.sum())


def allocate_context_destination(req, allocator, pool, *, window=None):
    """Allocate compact Full/SWA owners, then scatter once into the raw table."""
    plan = transfer_plan(req, allocator.device)
    count = plan.active_count
    reuse = getattr(req, "context_decode_reuse", None)
    allocation_count = count if reuse is None else reuse.allocation_count
    if window is not None:
        raise ValueError("Context PD requires --disable-hybrid-swa-memory")
    allocated = allocator.alloc(allocation_count)
    slots = allocated
    if slots is None:
        raise RuntimeError(
            "Context PD destination allocation exceeds admitted capacity"
        )
    owned = torch.ones(count, dtype=torch.bool)
    if reuse is not None:
        owned = torch.from_numpy(~reuse.borrowed)
        private_raw = plan.decode.raw_indices[~reuse.borrowed]
        if len(private_raw):
            # A received or rotated page is private even below a matched raw
            # boundary. Only insertion can adopt or free these destinations.
            req.context_exact_prefix_len = min(
                req.context_exact_prefix_len, int(private_raw.min())
            )
        slots = torch.empty(count, dtype=torch.int64, device=allocator.device)
        slots[owned.to(device=allocator.device)] = allocated
        borrowed = torch.from_numpy(np.flatnonzero(reuse.borrowed)).to(allocator.device)
        raw = plan.decode.device_indices[borrowed].to(torch.int64)
        slots[borrowed] = reuse.source_slots[raw]
    rows = torch.full((plan.decode.prompt_length,), -1, dtype=torch.int64)
    rows[torch.from_numpy(plan.decode.raw_indices.astype(np.int64))] = torch.arange(
        count
    )
    program = req.context_recompute_program or req.context_program
    req.context_state = OccurrenceState(
        slots,
        owned,
        rows,
        rows.clone(),
        program.layout.positions,
        min(req.context_exact_prefix_len, plan.decode.prompt_length) if reuse is not None else 0,
    )
    req.context_decode_layout = plan.decode
    # D owns the final layout; it must not inherit P's execution frontier.
    req.context_stage_plan = None
    req.context_prefill_started = True
    req.context_cache_published = reuse is None
    terminal = req.context_state.terminal_slots()
    pool.write((req.kv.req_pool_idx, slice(0, len(terminal))), terminal)
    req.kv.kv_allocated_len = len(terminal)
    return slots


def materialize_decode_reuse(req, model_runner):
    """COW uses the existing all-layer RoPE kernel, before metadata publication."""
    reuse = getattr(req, "context_decode_reuse", None)
    if reuse is None or not len(reuse.copy_indices):
        return
    from sglang.srt.layers.attention.context_backend import ContextModelBinding

    binding = getattr(model_runner, "context_model_binding", None)
    if binding is None:
        binding = ContextModelBinding(
            model_runner.model, model_runner.token_to_kv_pool,
            model_runner.kv_index_translator, page_size=1,
        )
        model_runner.context_model_binding = binding
    device = req.context_state.slots.device
    indices = torch.from_numpy(reuse.copy_indices).to(device)
    raw = req.context_decode_layout.device_indices[indices].to(torch.int64)
    binding.reposition_existing(
        reuse.source_slots[raw].to(torch.int32),
        req.context_state.slots[indices].to(torch.int32),
        reuse.position_pairs.to(device),
    )


def write_context_metadata(req, row):
    """Use the nine spare int32 cells in native cached_tokens metadata."""
    if req.context_program is None:
        row[7:16] = 0
        return
    plan = transfer_plan(req, req.context_state.slots.device)
    usage = req.context_usage.snapshot()
    values = (
        *plan.header(),
        usage.cached_tokens,
        usage.repos_tokens,
        usage.drop_skipped_tokens,
        usage.actual_prefill_tokens,
    )
    if any(not -(1 << 31) <= x < (1 << 31) for x in values):
        raise ValueError("Context PD metadata exceeds int32 transport range")
    row[7:16] = torch.tensor(values, dtype=row.dtype, device=row.device)


def commit_context_metadata(req, row, device):
    values = tuple(int(x) for x in row[7:16].tolist())
    if req.context_program is None:
        if any(values):
            raise ValueError("Unexpected Context PD metadata for an ordinary request")
        return
    plan = transfer_plan(req, device)
    if values[:5] != plan.header() or any(x < 0 for x in values[5:]):
        raise ValueError("Context PD event/position identity or usage mismatch")
    snapshot = ContextUsageSnapshot(*values[5:], actual_decode_tokens=0)
    if req.context_usage is not None and getattr(
        req, "pd_rebootstrap_in_progress", False
    ):
        before = req.context_usage.snapshot()
        snapshot = ContextUsageSnapshot(
            before.cached_tokens,
            before.repos_tokens,
            before.drop_skipped_tokens,
            before.actual_prefill_tokens + snapshot.actual_prefill_tokens,
            before.actual_decode_tokens,
        )
    req.context_usage = ContextUsage.from_snapshot(snapshot)
