# MIT License
#
# Copyright (c) 2026 sgl-project
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import pairwise
from threading import Lock
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .ir import ContextLayout
    from .recovery import RecoveryWindow


def logical_prefix(layout, expiry, boundary, *, query=None):
    """Born, live keys in logical order; query also excludes its logical suffix."""
    if layout.logical_order.numel():
        limit = len(expiry) if query is None else int(layout.logical_ranks[query])
        candidates = layout.logical_order.numpy()[:limit]
        return candidates[(candidates < boundary) & (expiry[candidates] > boundary)]
    raw = np.arange(boundary, dtype=np.int32)
    return raw[expiry[:boundary] > boundary]


@dataclass(frozen=True)
class ContextDecodeLayout:
    """Immutable final prompt view; generated KV stays in the native raw row."""

    raw_indices: np.ndarray
    positions: np.ndarray
    device_indices: torch.Tensor
    device_positions: torch.Tensor
    prompt_length: int
    next_position: int
    positions_monotone: bool
    sorted_positions: np.ndarray
    sorted_raw_suffix_min: np.ndarray
    device_window_index: torch.Tensor

    @classmethod
    def from_layout(cls, layout: ContextLayout, device) -> ContextDecodeLayout:
        order = getattr(layout, "logical_order", None)
        permuted = order is not None and order.numel() != 0
        if permuted:
            order = layout.logical_order.numpy()
            raw = order[layout.keep_mask.numpy()[order]].copy()
        else:
            raw = np.flatnonzero(layout.keep_mask.numpy()).astype(np.int32)
        positions = layout.positions.numpy()[raw].copy()
        if not permuted and np.any(np.diff(positions.astype(np.int64)) <= 0):
            raise ValueError("Active decode positions must be strictly increasing")
        # The contiguous-tail window fast path also assumes future decode
        # positions follow this prefix. Dropping an Insert's original suffix
        # can leave a sorted prompt whose positions exceed the append cursor.
        monotone = (not np.any(positions[1:] <= positions[:-1])
                    and (not len(positions) or positions[-1] < layout.next_position))
        # Build once. Decode window counts and safe raw release floors then
        # cost O(log N), even when Insert leaves overlapping position ranges.
        order_by_position = np.arange(len(raw)) if monotone else np.argsort(positions)
        sorted_positions = positions[order_by_position]
        sorted_raw = raw[order_by_position]
        suffix_min = np.minimum.accumulate(sorted_raw[::-1])[::-1].copy()
        packed = torch.from_numpy(np.concatenate((raw, positions))).to(
            device=device, non_blocking=True
        )
        # An empty active prompt still needs a non-null registry marker.
        if packed.numel() == 0:
            packed = torch.zeros(1, dtype=torch.int32, device=device)
        # Only nonmonotone windows need a run index; decode reads O(W) slots
        # from qualifying runs, without scanning all historical prompt tokens.
        if monotone:
            window_index = torch.empty(0, dtype=torch.int32, device=device)
        else:
            from sglang.srt.context_system.window import LogicalSWAWindowIndex

            window_index = torch.from_numpy(LogicalSWAWindowIndex(positions).packed).to(
                device=device, non_blocking=True
            )
        return cls(
            raw,
            positions,
            packed[: len(raw)] if len(raw) else packed,
            packed[len(raw) :] if len(raw) else packed,
            len(layout.positions),
            layout.next_position,
            bool(monotone),
            sorted_positions,
            suffix_min,
            window_index,
        )

    def swa_raw_floor(self, computed_raw: int, window: int) -> int:
        """First possibly read raw slot at the last completed query position.

        This conservative floor also protects an overlapped previous decode.
        Before final prefill, stage-specific occurrences own their own lifetime.
        """
        if computed_raw < self.prompt_length:
            return 0
        generated = computed_raw - self.prompt_length
        lower = self.next_position + generated - 1 - window
        start = int(np.searchsorted(self.sorted_positions, lower))
        if start < len(self.raw_indices):
            return int(self.sorted_raw_suffix_min[start])
        return self.prompt_length + max(0, lower - self.next_position)


@dataclass(frozen=True)
class OccurrenceWindow:
    """Lazy attention/KV plan for one post-match raw query window.

    Every ``(raw token, RoPE position)`` pair owns a distinct occurrence.  The
    scheduler later assigns one page from the ordinary KV page allocator to
    each required occurrence; K and V share a slot. The initial supported page size is one token; allocations remain under
    the native allocator ownership contract.
    """

    occurrence_raw_tokens: torch.Tensor
    occurrence_positions: torch.Tensor
    birth_occurrences: torch.Tensor
    terminal_occurrences: torch.Tensor
    segment_query_starts: torch.Tensor
    segment_query_ends: torch.Tensor
    segment_key_offsets: torch.Tensor
    segment_key_occurrences: torch.Tensor
    terminal_ready_after: torch.Tensor
    recovery_window: RecoveryWindow | None = None

    @property
    def occurrence_count(self) -> int:
        return len(self.occurrence_raw_tokens)

    @property
    def segment_count(self) -> int:
        return len(self.segment_query_starts)


def compile_occurrence_window(
    layout: ContextLayout,
    full_token_visible_until: torch.Tensor,
    terminal_positions: torch.Tensor,
    *,
    query_start: int,
    query_end: int,
    staged: bool = False,
    recovery_window: RecoveryWindow | None = None,
) -> OccurrenceWindow:
    """Compile the same ordered plan using request-local native CPU arrays.

    All inputs are read-only views. Working arrays belong to this invocation;
    there is no mutable global scratch or trusted-validation flag. In particular
    the final materialization still covers *all* raw tokens, including dropped
    tokens needed by the final-position Radix cache.
    """
    tensors = (
        layout.birth_positions,
        layout.birth_stages,
        layout.transition_offsets,
        layout.transition_raw_tokens,
        layout.transition_old_positions,
        layout.transition_new_positions,
        full_token_visible_until,
        terminal_positions,
    )
    if any(
        t.device.type != "cpu" or t.dtype != torch.int32 or t.ndim != 1 for t in tensors
    ):
        raise ValueError(
            "Compact occurrence inputs must be one-dimensional CPU int32 tensors."
        )
    birth, stages, offsets, changed_raw, old, new, expiry, terminal = (
        t.numpy() for t in tensors
    )
    n = len(birth)
    if n < 1 or len(stages) != n:
        raise ValueError(
            "Compact occurrence birth metadata must cover a nonempty prompt."
        )
    if len(expiry) != n or len(terminal) != n:
        raise ValueError(
            "Occurrence visibility and terminal positions must cover the prompt."
        )
    if not 0 <= query_start < query_end <= n:
        raise ValueError("Occurrence query window is outside the raw prompt.")
    if len(offsets) < 1:
        raise ValueError("Occurrence transition offsets require an initial zero.")
    if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(
            "Occurrence transition offsets must start at zero and be monotonic."
        )
    if not offsets[-1] == len(changed_raw) == len(old) == len(new):
        raise ValueError(
            "Occurrence transition offsets do not cover the transition arrays."
        )
    if np.any(birth < 0) or np.any(new < 0):
        raise ValueError("Occurrence positions must be non-negative.")
    stage_count = len(offsets) - 1
    if np.any(stages < 0) or np.any(stages > stage_count):
        raise ValueError("Occurrence birth stages are outside the Reposition program.")
    if np.any(stages[1:] < stages[:-1]):
        raise ValueError("Occurrence birth stages must preserve raw-token order.")
    raw = np.arange(n, dtype=np.int32)
    if np.any(expiry <= raw):
        raise ValueError("A token cannot become invisible before it has been computed.")
    if recovery_window is not None and (
        staged
        or stage_count
        or layout.cache_policy
        or layout.insert_spans.numel()
        or layout.logical_order.numel()
        or recovery_window.raw_start != query_start
        or recovery_window.raw_end != query_end
        or recovery_window.matched_length >= n
    ):
        raise ValueError("Packed recovery requires a historical Drop-only window")
    bounds = np.searchsorted(stages, np.arange(stage_count + 2))
    current_ids = raw.copy()
    current_pos = birth.copy()
    terminal_ready_after = raw.copy()
    materialized_pos = birth.copy()
    raw_parts, pos_parts = [raw], [birth]
    next_id = n
    starts, ends, keys, key_offsets = [], [], [], [0]

    def materialize(indices):
        nonlocal next_id
        stale = indices[materialized_pos[indices] != current_pos[indices]]
        count = len(stale)
        if not count:
            return
        if next_id + count > np.iinfo(np.int32).max:
            raise ValueError("Occurrence IDs exceed int32 capacity.")
        raw_parts.append(stale)
        pos_parts.append(current_pos[stale])
        current_ids[stale] = np.arange(next_id, next_id + count, dtype=np.int32)
        materialized_pos[stale] = current_pos[stale]
        next_id += count

    covered = query_start
    insert_cuts = (layout.insert_spans.reshape(-1, 3)[:, :2].reshape(-1).numpy()
                   if layout.insert_spans.numel() else np.empty(0, dtype=np.int32))
    order_cuts = (np.flatnonzero(np.diff(layout.logical_ranks.numpy()) != 1) + 1
                  if layout.logical_ranks.numel() else np.empty(0, dtype=np.int32))
    position_cuts = (np.flatnonzero(np.diff(birth) != 1) + 1
                     if layout.cache_policy else np.empty(0, dtype=np.int32))
    for stage in range(stage_count + 1):
        # An intermediate staged forward must not pre-materialize future RoPE
        # versions. At the final query, also consume trailing zero-query events.
        if staged and query_end < n and bounds[stage] >= query_end:
            break
        if stage:
            begin, end = int(offsets[stage - 1]), int(offsets[stage])
            ids = changed_raw[begin:end]
            if np.any(ids < 0) or np.any(ids >= n):
                raise ValueError(
                    "Reposition transition references an invalid raw token."
                )
            if np.any(ids[1:] <= ids[:-1]) and len(np.unique(ids)) != len(ids):
                raise ValueError(
                    "One Reposition stage cannot transition a raw token twice."
                )
            if not np.array_equal(current_pos[ids], old[begin:end]):
                raise ValueError(
                    "Reposition transition old positions do not match current state."
                )
            current_pos[ids] = new[begin:end]
            terminal_ready_after[ids] = bounds[stage]
        local_start = max(query_start, int(bounds[stage]))
        local_end = min(query_end, int(bounds[stage + 1]))
        if local_start >= local_end:
            continue
        if local_start != covered:
            raise RuntimeError(
                "Occurrence stages do not cover the requested query window."
            )
        values = expiry[:local_end]
        cuts = np.unique([
            local_start,
            *np.unique(values[(values > local_start) & (values < local_end)]),
            *insert_cuts[(insert_cuts > local_start) & (insert_cuts < local_end)],
            *order_cuts[(order_cuts > local_start) & (order_cuts < local_end)],
            *position_cuts[(position_cuts > local_start) & (position_cuts < local_end)],
            local_end,
        ])
        if recovery_window is None:
            segments = pairwise(cuts)
        else:
            # Keep Drop boundaries inside each hole, including those caused by
            # earlier births. A gap contributes keys but never any queries.
            segments = (
                (start, end)
                for a, b in recovery_window.spans
                for start, end in pairwise(
                    (a, *cuts[cuts.searchsorted(a, "right") : cuts.searchsorted(b)], b)
                )
            )
        for start, end in segments:
            if recovery_window is None:
                active = logical_prefix(layout, expiry, start, query=start)
                materialize(active)
                prefix = current_ids[active]
            else:
                # Drop has one occurrence per raw token. Reuse the raw vector
                # and avoid a COW materialization scan over each shared prefix.
                prefix = raw[:start][expiry[:start] > start]
            selected = np.concatenate((prefix, raw[start:end]))
            if not len(selected) or selected[-1] != end - 1:
                raise RuntimeError(
                    "Occurrence segment does not end at its final query token."
                )
            starts.append(start)
            ends.append(end)
            keys.append(selected)
            key_offsets.append(key_offsets[-1] + len(selected))
        covered = local_end
    if covered != query_end:
        raise RuntimeError("Occurrence stages do not cover the requested query window.")
    if (not staged or query_end == n) and not np.array_equal(current_pos, terminal):
        raise ValueError(
            "Compact occurrence transitions disagree with terminal Radix positions."
        )
    materialize(raw)
    if key_offsets[-1] > np.iinfo(np.int32).max:
        raise ValueError("Occurrence segment offsets exceed int32 capacity.")
    all_raw = np.concatenate(raw_parts)
    if not np.array_equal(all_raw[current_ids], raw):
        raise RuntimeError("Terminal occurrences do not cover the raw stream in order.")
    return OccurrenceWindow(
        occurrence_raw_tokens=torch.from_numpy(all_raw),
        occurrence_positions=torch.from_numpy(np.concatenate(pos_parts)),
        birth_occurrences=torch.from_numpy(raw),
        terminal_occurrences=torch.from_numpy(current_ids),
        segment_query_starts=torch.from_numpy(np.asarray(starts, dtype=np.int32)),
        segment_query_ends=torch.from_numpy(np.asarray(ends, dtype=np.int32)),
        segment_key_offsets=torch.from_numpy(np.asarray(key_offsets, dtype=np.int32)),
        segment_key_occurrences=torch.from_numpy(np.concatenate(keys)),
        terminal_ready_after=torch.from_numpy(terminal_ready_after),
        recovery_window=recovery_window,
    )


@dataclass(frozen=True)
class OccurrenceMaterialization:
    """CPU ownership decision, made before asking the native allocator for KV.

    Source rows address canonical slots first, then existing terminal slots.
    A negative source row denotes a fresh allocation. Query birth slots have
    already been reserved by native admission and occupy canonical source rows.
    Unused occurrences stay unbound; no physical page is allocated for them.
    """

    source_rows: torch.Tensor
    allocated_occurrences: torch.Tensor
    copy_occurrences: torch.Tensor
    copy_source_rows: torch.Tensor
    copy_position_pairs: torch.Tensor
    terminal_occurrences: torch.Tensor
    read_cached: torch.Tensor
    repositioned_cached: torch.Tensor

    @property
    def extra_page_count(self) -> int:
        return len(self.allocated_occurrences)

    def bind(self, canonical_slots, terminal_slots, allocated_slots):
        """Bind device indices without copying them back to the scheduler CPU."""
        n = len(self.read_cached)
        if (
            canonical_slots.ndim != 1
            or terminal_slots.ndim != 1
            or allocated_slots.ndim != 1
            or any(
                value.dtype not in (torch.int32, torch.int64)
                for value in (canonical_slots, terminal_slots, allocated_slots)
            )
            or canonical_slots.dtype != terminal_slots.dtype
            or canonical_slots.dtype != allocated_slots.dtype
            or len(canonical_slots) != n
            or len(terminal_slots) != n
            or len(allocated_slots) != self.extra_page_count
            or canonical_slots.device != terminal_slots.device
            or canonical_slots.device != allocated_slots.device
        ):
            raise ValueError("Occurrence slot buffers do not match the ownership plan")
        # CPU-only index preparation; one transfer covers reuse, fresh slots and
        # copy metadata. In particular, no CUDA nonzero/item is used here.
        rows = self.source_rows.numpy()
        reused = np.flatnonzero(rows >= 0)
        fields = (
            reused,
            rows[reused],
            self.allocated_occurrences.numpy(),
            self.copy_occurrences.numpy(),
            self.copy_source_rows.numpy(),
            self.copy_position_pairs.numpy().reshape(-1),
        )
        offsets = np.r_[0, np.cumsum([len(field) for field in fields])]
        packed = torch.from_numpy(np.concatenate(fields).astype(np.int64, copy=False))
        packed = packed.to(canonical_slots.device, non_blocking=True)
        reuse_ids, reuse_rows, fresh_ids, copy_ids, copy_rows, pairs = (
            packed[a:b] for a, b in pairwise(offsets)
        )
        sources = torch.cat((canonical_slots, terminal_slots))
        slots = canonical_slots.new_full((len(rows),), -1)
        slots[reuse_ids] = sources[reuse_rows]
        slots[fresh_ids] = allocated_slots
        return (
            slots,
            sources[copy_rows].to(torch.int32),
            slots[copy_ids].to(torch.int32),
            pairs.reshape(-1, 2).to(torch.int32),
        )


def plan_occurrence_materialization(
    window: OccurrenceWindow,
    canonical_positions: torch.Tensor,
    canonical_present: torch.Tensor,
    canonical_owned: torch.Tensor,
    terminal_present: torch.Tensor,
    terminal_keep: torch.Tensor,
    *,
    query_start: int,
    query_end: int,
    exact_prefix_len: int,
    stored_terminal_positions: torch.Tensor | None = None,
    recovery_resident: torch.Tensor | None = None,
) -> OccurrenceMaterialization:
    """Select minimum occurrence allocations under explicit native ownership.

    Canonical metadata covers the prefix before this forward. A retained terminal
    slot already belongs to the target version. A borrowed Retry source after the
    *selected source's* exact prefix must be copied before target publication,
    even at the same position (a bit-copy, not another RoPE round trip).

    ``terminal_keep`` is a raw-token mask supplied by the cache policy. Holes may
    remain holes only when neither this forward's read set nor publication needs
    them. Missing required sources are returned as an error for recovery planning;
    they must never be bound to the padded slot 0.
    """
    n = len(window.birth_occurrences)
    if not 0 <= exact_prefix_len <= query_start < query_end <= n:
        raise ValueError("Invalid occurrence ownership/query boundaries")
    for value, size, dtype in (
        (canonical_positions, query_start, torch.int32),
        (canonical_present, query_start, torch.bool),
        (canonical_owned, query_start, torch.bool),
        (terminal_present, query_start, torch.bool),
        (terminal_keep, query_end, torch.bool),
    ):
        if value.device.type != "cpu" or value.dtype != dtype or value.shape != (size,):
            raise ValueError("Occurrence ownership must use aligned CPU metadata")
    if (
        int(window.segment_query_starts[0]) != query_start
        or int(window.segment_query_ends[-1]) != query_end
    ):
        raise ValueError("Occurrence ownership does not cover the planned queries")
    raw = window.occurrence_raw_tokens.numpy()
    position = window.occurrence_positions.numpy()
    birth = window.birth_occurrences.numpy()
    terminal = window.terminal_occurrences.numpy()
    count = len(raw)
    present = np.zeros(n, dtype=np.bool_)
    present[:query_start] = canonical_present.numpy()
    present[query_start:query_end] = True
    owned = np.zeros(n, dtype=np.bool_)
    owned[:query_start] = canonical_owned.numpy()
    owned[query_start:query_end] = True
    packed = window.recovery_window
    if packed is not None:
        if recovery_resident is None:
            raise ValueError("Packed recovery requires exact gap residency")
        section = slice(query_start, query_end)
        present[section] = recovery_resident.numpy()[section]
        present[packed.raw_query_indices] = True
        owned[section] = False
        owned[packed.raw_query_indices] = True
        terminal_keep = terminal_keep.clone()
        terminal_keep[section] &= torch.from_numpy(present[section])
        # The matched branch owns all reused gap pages, even after the first
        # hole. No bit-copy or RoPE transition is needed on that branch.
        exact_prefix_len = query_end
    canonical_pos = position[birth].copy()
    canonical_pos[:query_start] = canonical_positions.numpy()
    terminal_live = np.zeros(n, dtype=np.bool_)
    terminal_live[:query_start] = terminal_present.numpy()
    terminal_pos = position[terminal]
    if stored_terminal_positions is not None:
        if (
            stored_terminal_positions.device.type != "cpu"
            or stored_terminal_positions.dtype != torch.int32
            or stored_terminal_positions.shape != (query_start,)
        ):
            raise ValueError("Stored staged positions must cover the source prefix")
        terminal_pos = terminal_pos.copy()
        terminal_pos[:query_start] = stored_terminal_positions.numpy()

    read = np.zeros(count, dtype=np.bool_)
    read[window.segment_key_occurrences.numpy()] = True
    required = read.copy()
    if packed is None:
        required[birth[query_start:query_end]] = True
    else:
        required[birth[packed.raw_query_indices]] = True
    publish_raw = np.flatnonzero(terminal_keep.numpy())
    publish_ids = terminal[publish_raw]
    required[publish_ids] = True
    ids = np.flatnonzero(required)
    selected_raw = raw[ids]
    selected_pos = position[ids]
    terminal_match = terminal_live[selected_raw] & (
        terminal_pos[selected_raw] == selected_pos
    )
    canonical_match = present[selected_raw] & (
        canonical_pos[selected_raw] == selected_pos
    )
    # A page cannot become owned by two unrelated native Radix branches. Same
    # position does not imply same ownership; exact prefix pages remain borrowed.
    publishing = np.zeros(count, dtype=np.bool_)
    publishing[publish_ids] = True
    force_own = (
        publishing[ids]
        & (selected_raw >= exact_prefix_len)
        & ~owned[selected_raw]
        & ~terminal_match
    )
    reuse = terminal_match | (canonical_match & ~force_own)
    sources = np.where(terminal_match, n + selected_raw, selected_raw)
    rows = np.full(count, -1, dtype=np.int64)
    rows[ids[reuse]] = sources[reuse]
    allocated = ids[~reuse]
    copied_raw = raw[allocated]
    # Prefer the canonical source, keeping each copy independent of other copies
    # in this layer. Newly computed queries use their native birth write slots.
    copy_from_terminal = ~present[copied_raw] & terminal_live[copied_raw]
    missing = ~present[copied_raw] & ~terminal_live[copied_raw]
    if np.any(missing):
        raise ValueError(
            "Occurrence recovery required for raw tokens "
            + repr(np.unique(copied_raw[missing]).tolist())
        )
    copy_rows = np.where(copy_from_terminal, n + copied_raw, copied_raw)
    old = np.where(
        copy_from_terminal, terminal_pos[copied_raw], canonical_pos[copied_raw]
    )
    pairs = np.column_stack((old, position[allocated])).astype(np.int32)
    retained = np.full(query_end, -1, dtype=np.int32)
    retained[publish_raw] = publish_ids
    read_cached = np.zeros(n, dtype=np.bool_)
    read_raw = raw[np.flatnonzero(read)]
    if packed is None:
        read_cached[read_raw[read_raw < query_start]] = True
    else:
        read_cached[read_raw] = True
        read_cached[packed.raw_query_indices] = False
    rotated_cached = np.zeros(n, dtype=np.bool_)
    changed_reads = (
        read[ids]
        & (selected_pos != canonical_pos[selected_raw])
        & (selected_raw < query_start)
    )
    rotated_cached[selected_raw[changed_reads]] = True
    return OccurrenceMaterialization(
        torch.from_numpy(rows),
        torch.from_numpy(allocated),
        torch.from_numpy(allocated.copy()),
        torch.from_numpy(copy_rows),
        torch.from_numpy(pairs),
        torch.from_numpy(retained),
        torch.from_numpy(read_cached),
        torch.from_numpy(rotated_cached),
    )


class _PackedIndexStaging:
    """One lazy pinned ring per process for CPU int64 gather indices.

    The scheduler's current stream already carries its WAR dependencies.
    Record completion there, after enqueueing H2D. Never block on a busy
    region or overwrite it, even when the next caller uses another stream.
    """

    def __init__(self, capacity_bytes=16 << 20):
        self.capacity = capacity_bytes // 8
        self.buffer = None
        self.pending = deque()
        self.lock = Lock()

    def copy(self, packed, device):
        count = packed.numel()
        if (
            device.type != "cuda"
            or packed.dtype != torch.int64
            or not 0 < count <= self.capacity
        ):
            return packed.to(device, non_blocking=True)
        with self.lock:
            while self.pending and self.pending[0][2].query():
                self.pending.popleft()
            # Absolute offsets distinguish a full ring from an empty one.
            # Bound event metadata independently of payload size.
            if not self.capacity or len(self.pending) >= 32:
                return packed.to(device, non_blocking=True)
            start = self.pending[-1][1] if self.pending else 0
            offset = start % self.capacity
            if offset + count > self.capacity:
                start += self.capacity - offset
                offset = 0
            if self.pending and start + count > self.pending[0][0] + self.capacity:
                return packed.to(device, non_blocking=True)
            if self.buffer is None:
                try:
                    self.buffer = torch.empty(
                        self.capacity, dtype=torch.int64, device="cpu", pin_memory=True
                    )
                except RuntimeError:
                    # A constrained host may not permit page locking. Avoid
                    # retrying that allocation on every scheduler iteration.
                    self.capacity = 0
                    return packed.to(device, non_blocking=True)
            host = self.buffer[offset : offset + count]
            host.copy_(packed)
            done = torch.cuda.Event()
            try:
                result = host.to(device, non_blocking=True)
                done.record(torch.cuda.current_stream(device))
            except Exception:
                # A partially submitted transfer has no reliable reuse fence.
                self.capacity = 0
                raise
            self.pending.append((start, start + count, done))
            return result


_PACKED_INDICES = _PackedIndexStaging()


@dataclass(frozen=True)
class OccurrenceState:
    """Request-local page ownership between prefill forwards.

    CPU rows identify entries in ``slots``, never physical page numbers. This
    permits alias tracking and retirement without a device-to-host page read.
    Borrowed rows remain protected by the caller's Radix source leases. Each
    successor replaces its predecessor as owner; forward snapshots only retain
    tensor references and do not independently own allocator pages.
    """

    slots: torch.Tensor
    owned: torch.Tensor
    canonical_rows: torch.Tensor
    terminal_rows: torch.Tensor
    canonical_positions: torch.Tensor
    exact_prefix_len: int

    @classmethod
    def from_match(
        cls, slots, positions, *, exact_prefix_len, resident=None
    ):
        if (
            slots.ndim != 1
            or slots.dtype not in (torch.int32, torch.int64)
            or positions.device.type != "cpu"
            or positions.dtype != torch.int32
            or positions.shape != slots.shape
            or not 0 <= exact_prefix_len <= len(slots)
        ):
            raise ValueError("Invalid Context match ownership metadata")
        if resident is not None and (
            resident.device.type != "cpu"
            or resident.dtype != torch.bool
            or resident.shape != slots.shape
        ):
            raise ValueError("Context residency must be an aligned CPU bool vector")
        rows = torch.arange(len(slots), dtype=torch.int64)
        if resident is not None:
            rows[~resident] = -1
        return cls(
            slots,
            torch.zeros(len(slots), dtype=torch.bool),
            rows,
            torch.full((len(slots),), -1, dtype=torch.int64),
            positions.clone(),
            exact_prefix_len,
        )

    def reuse_match_gap(
        self,
        matched_slots,
        matched_positions,
        resident,
        end,
        *,
        exact_prefix_len,
    ):
        """Advance over a resident gap between recovery query intervals.

        The original matched path must remain leased. Gap slots are borrowed
        canonical sources, not target-version pages: the next forward makes
        any required COW/RoPE copies before cache publication. This operation
        allocates metadata only and never retires or allocates a physical page.
        """
        start = len(self.canonical_rows)
        if (
            not start <= end <= len(matched_slots)
            or matched_positions.device.type != "cpu"
            or matched_positions.dtype != torch.int32
            or resident.device.type != "cpu"
            or resident.dtype != torch.bool
            or matched_positions.shape != matched_slots.shape
            or resident.shape != matched_slots.shape
            or matched_slots.ndim != 1
            or matched_slots.dtype != self.slots.dtype
            or matched_slots.device != self.slots.device
            or not self.exact_prefix_len <= exact_prefix_len <= len(matched_slots)
        ):
            raise ValueError("Invalid matched gap ownership metadata")
        if end == start:
            return self
        count = end - start
        rows = torch.arange(len(self.slots), len(self.slots) + count, dtype=torch.int64)
        rows[~resident[start:end]] = -1
        return OccurrenceState(
            torch.cat((self.slots, matched_slots[start:end])),
            torch.cat((self.owned, torch.zeros(count, dtype=torch.bool))),
            torch.cat((self.canonical_rows, rows)),
            torch.cat(
                (self.terminal_rows, torch.full((count,), -1, dtype=torch.int64))
            ),
            torch.cat((self.canonical_positions, matched_positions[start:end])),
            min(end, exact_prefix_len),
        )

    def prefill_terminal_keep(
        self, layout, query_end, visible_until=None, *, recovery_window=None
    ):
        """Cache every computed token, independently of attention visibility.

        An already evicted source stays absent: publishing a later chunk must
        not reconstruct dropped history just to fill a cache hole. New queries
        always have a birth KV and receive a target-position cache version in
        this forward, including queries that a later Drop makes invisible.
        """
        start = len(self.canonical_rows)
        keep = torch.ones(query_end, dtype=torch.bool)
        keep[:start] = (self.canonical_rows >= 0) | (self.terminal_rows >= 0)
        if visible_until is not None:
            # These borrowed tokens were already published by an earlier
            # request/chunk. Leave their cache owners on that branch instead
            # of copying unread dropped history into every new position key.
            # Private rows still need publication; every new query is kept.
            private = torch.zeros(start, dtype=torch.bool)
            for rows in (self.canonical_rows, self.terminal_rows):
                present = rows >= 0
                private[present] |= self.owned[rows[present]]
            boundary = start if recovery_window is None else recovery_window.spans[-1][0]
            keep[:start] &= (visible_until[:start] > boundary) | private
            if recovery_window is not None:
                # Match sequential adoption at the last hole. Earlier repaired
                # births are still private, even if a Drop has since fired.
                keep[start:boundary] = visible_until[start:boundary] > boundary
                keep.numpy()[recovery_window.raw_query_indices] = True
        return keep

    def plan(self, window, terminal_keep, *, staged=False, recovery_source=None):
        start = len(self.canonical_rows)
        resident = None
        if window.recovery_window is not None:
            if recovery_source is None:
                raise ValueError("Missing packed recovery source")
            slots, positions, resident, exact = recovery_source
            if (
                staged
                or exact != window.recovery_window.matched_length
                or len(slots) != exact
                or resident.device.type != "cpu"
                or resident.dtype != torch.bool
                or resident.shape != (exact,)
                or not torch.equal(positions, window.occurrence_positions[:exact])
            ):
                raise ValueError("Packed recovery requires an exact source match")
        canonical = self.canonical_rows.numpy()
        present = canonical >= 0
        owned = np.zeros(start, dtype=np.bool_)
        owned[present] = self.owned.numpy()[canonical[present]]
        return plan_occurrence_materialization(
            window,
            self.canonical_positions,
            torch.from_numpy(present),
            torch.from_numpy(owned),
            self.terminal_rows >= 0,
            terminal_keep,
            query_start=start,
            query_end=int(window.segment_query_ends[-1]),
            exact_prefix_len=self.exact_prefix_len,
            stored_terminal_positions=self.canonical_positions if staged else None,
            recovery_resident=resident,
        )

    def advance(
        self, window, plan, query_slots, extra_slots, visible_until, *, recovery_slots=None
    ):
        """Bind one admitted forward and return its successor plus retirement.

        ``query_slots`` were allocated by native extend admission; extra slots
        must also have been charged before dispatch. No allocator operation is
        performed here. Retired pages remain live until this forward completes,
        even when the successor is prepared on an overlapping scheduler stream.
        """
        n = len(window.birth_occurrences)
        start, end = len(self.canonical_rows), len(plan.terminal_occurrences)
        recovery = getattr(window, "recovery_window", None)
        query_count = end - start if recovery is None else recovery.query_count
        if (
            query_slots.ndim != 1
            or extra_slots.ndim != 1
            or len(query_slots) != query_count
            or len(extra_slots) != plan.extra_page_count
            or query_slots.dtype != self.slots.dtype
            or extra_slots.dtype != self.slots.dtype
            or (len(self.slots) and query_slots.device != self.slots.device)
            or extra_slots.device != query_slots.device
            or visible_until.device.type != "cpu"
            or visible_until.dtype != torch.int32
            or visible_until.shape != (n,)
        ):
            raise ValueError("Context admission does not cover the selected window")
        old_count = len(self.slots)
        old_slots = self.slots if old_count else query_slots[:0]
        exact = self.exact_prefix_len
        section = query_slots
        if recovery is not None:
            # The raw row already contains all borrowed gaps and scattered
            # births. Snapshot its indices before the next overlap write.
            if (
                recovery_slots is None
                or recovery_slots.shape != (end - start,)
                or recovery_slots.device != query_slots.device
                or recovery_slots.dtype not in (torch.int32, torch.int64)
                or plan.extra_page_count
            ):
                raise ValueError("Invalid packed recovery slot section")
            section = recovery_slots.to(dtype=self.slots.dtype)
            exact = recovery.spans[-1][0]
        all_slots = torch.cat((old_slots, section, extra_slots))
        all_owned = np.r_[
            self.owned.numpy(), np.ones(len(section) + len(extra_slots), dtype=bool)
        ]
        if recovery is not None:
            all_owned[old_count:] = False
            all_owned[old_count + recovery.raw_query_indices - start] = True
        canonical = np.full(n, -1, dtype=np.int64)
        canonical[:start] = self.canonical_rows.numpy()
        canonical[start:end] = np.arange(old_count, old_count + len(section))
        if recovery is not None:
            absent = plan.source_rows.numpy()[start:end] < 0
            canonical[start:end][absent] = -1
        terminal = np.full(n, -1, dtype=np.int64)
        terminal[:start] = self.terminal_rows.numpy()
        source_rows = np.r_[canonical, terminal]
        rows = plan.source_rows.numpy()
        occurrences = np.full(len(rows), -1, dtype=np.int64)
        reuse = rows >= 0
        occurrences[reuse] = source_rows[rows[reuse]]
        if np.any(occurrences[reuse] < 0):
            raise ValueError("Context ownership plan references a missing source")
        fresh = np.arange(old_count + len(section), len(all_slots))
        occurrences[plan.allocated_occurrences.numpy()] = fresh
        copy_rows = source_rows[plan.copy_source_rows.numpy()]
        if np.any(copy_rows < 0):
            raise ValueError("Context copy references a missing canonical source")
        selected_terminal = plan.terminal_occurrences.numpy()
        terminal = np.full(end, -1, dtype=np.int64)
        kept = selected_terminal >= 0
        terminal[kept] = occurrences[selected_terminal[kept]]
        canonical = canonical[:end]
        positions = window.occurrence_positions[window.birth_occurrences[:end]].clone()
        positions[:start] = self.canonical_positions
        same_position = (
            positions.numpy()
            == window.occurrence_positions[window.terminal_occurrences[:end]].numpy()
        )
        # Once the final transition for this token has passed, every future
        # query reads its target version. Keep the birth source only while a
        # future historical stage/copy needs it. This forward still owns its
        # immutable occurrence reads until its completion receipt retires them.
        use_terminal = kept & (
            same_position | (window.terminal_ready_after.numpy()[:end] <= end)
        )
        canonical = np.where(use_terminal, terminal, canonical)
        positions[torch.from_numpy(use_terminal)] = window.occurrence_positions[
            window.terminal_occurrences[:end][torch.from_numpy(use_terminal)]
        ]
        # Drops are monotonic. A source that no later prefill query can read is
        # no longer needed. Decode reads terminal positions, not birth versions.
        future_read = visible_until.numpy()[:end] > end
        if end == n:
            future_read[:] = False
        canonical = np.where(future_read, canonical, -1)
        live = np.zeros(len(all_slots), dtype=bool)
        live[canonical[canonical >= 0]] = True
        live[terminal[terminal >= 0]] = True
        retained = np.flatnonzero(live)
        retired = np.flatnonzero(all_owned & ~live)
        remap = np.full(len(all_slots), -1, dtype=np.int64)
        remap[retained] = np.arange(len(retained))
        next_canonical = np.full(end, -1, dtype=np.int64)
        next_terminal = np.full(end, -1, dtype=np.int64)
        next_canonical[canonical >= 0] = remap[canonical[canonical >= 0]]
        next_terminal[kept] = remap[terminal[kept]]
        # Pack all gathers once. Index preparation and alias decisions stay CPU.
        fields = (
            np.maximum(occurrences, 0),
            copy_rows,
            occurrences[plan.copy_occurrences.numpy()],
            retained,
            retired,
            plan.copy_position_pairs.numpy().reshape(-1),
        )
        offsets = np.r_[0, np.cumsum([len(field) for field in fields])]
        packed = torch.from_numpy(np.concatenate(fields).astype(np.int64, copy=False))
        packed = _PACKED_INDICES.copy(packed, query_slots.device)
        occ, src, dst, keep, release, pairs = (
            packed[a:b] for a, b in pairwise(offsets)
        )
        successor = OccurrenceState(
            all_slots[keep],
            torch.from_numpy(all_owned[retained]),
            torch.from_numpy(next_canonical),
            torch.from_numpy(next_terminal),
            positions,
            exact,
        )
        return OccurrenceAdvance(
            successor,
            all_slots[occ],
            all_slots[src].to(torch.int32),
            all_slots[dst].to(torch.int32),
            pairs.reshape(-1, 2).to(torch.int32),
            all_slots[release],
        )

    def terminal_slots(self):
        """Raw-order final-position table; holes keep the explicit -1 sentinel."""
        rows = self.terminal_rows.numpy()
        present = np.flatnonzero(rows >= 0)
        packed = _PACKED_INDICES.copy(
            torch.from_numpy(np.r_[present, rows[present]]), self.slots.device
        )
        ids, source = packed[: len(present)], packed[len(present) :]
        result = self.slots.new_full((len(rows),), -1)
        result[ids] = self.slots[source]
        return result

    def publish(self, matched_terminal_slots, *, cache_len=None):
        """Transfer terminal ownership after native Radix insert and rematch.

        Native insert may free duplicate input slots. Canonical aliases must be
        rebound to the resulting cache slots at the same time. Nonterminal birth
        sources keep their independent request ownership. The caller must hold
        the new Radix lease before releasing any previous source lease.
        """
        rows = self.terminal_rows.numpy()
        if (
            matched_terminal_slots.shape != rows.shape
            or matched_terminal_slots.dtype != self.slots.dtype
            or matched_terminal_slots.device != self.slots.device
        ):
            raise ValueError("Context publication must cover the raw terminal table")
        if cache_len is None:
            cache_len = len(rows)
        if not 0 <= cache_len <= len(rows):
            raise ValueError("Context cache publication length exceeds the raw table")
        present = np.flatnonzero(rows[:cache_len] >= 0)
        target = rows[present]
        if len(np.unique(target)) != len(target):
            raise ValueError("Distinct raw tokens cannot publish the same KV owner")
        packed = _PACKED_INDICES.copy(
            torch.from_numpy(np.r_[target, present]), self.slots.device
        )
        dst, src = packed[: len(target)], packed[len(target) :]
        slots = self.slots.clone()
        slots[dst] = matched_terminal_slots[src]
        owned = self.owned.clone()
        owned[target] = False
        return OccurrenceState(
            slots,
            owned,
            self.canonical_rows,
            self.terminal_rows,
            self.canonical_positions,
            self.exact_prefix_len,
        )

    def drop_borrowed_raw(self, dropped):
        """Forget proven-unused cache owners before their Full pages can evict.

        Private versions remain owned until the normal completion receipt frees
        them. The surviving raw coordinates never shift when a page disappears.
        Unreferenced borrowed slot entries remain inert until the next advance()
        compacts self.slots in its existing fused gather, avoiding any CUDA
        host-to-device copy or gather launch during cache publication.
        """
        if (
            dropped.device.type != "cpu"
            or dropped.dtype != torch.bool
            or dropped.shape != self.terminal_rows.shape
        ):
            raise ValueError("Context Drop ownership mask must cover the raw state")
        canonical = self.canonical_rows.numpy().copy()
        terminal = self.terminal_rows.numpy().copy()
        changed = False
        for rows in (canonical, terminal):
            candidates = np.flatnonzero(dropped.numpy() & (rows >= 0))
            candidates = candidates[~self.owned.numpy()[rows[candidates]]]
            if len(candidates):
                rows[candidates] = -1
                changed = True
        if not changed:
            return self
        return OccurrenceState(
            self.slots,
            self.owned,
            torch.from_numpy(canonical),
            torch.from_numpy(terminal),
            self.canonical_positions,
            self.exact_prefix_len,
        )

    @property
    def live_slot_count(self) -> int:
        """CPU count of distinct live slot rows (owned or referenced)."""
        live = self.owned.numpy().copy()
        canonical = self.canonical_rows.numpy()
        terminal = self.terminal_rows.numpy()
        live[canonical[canonical >= 0]] = True
        live[terminal[terminal >= 0]] = True
        return int(live.sum())


    def private_slots(self):
        """Request pages only; borrowed Radix pages are released through leases."""
        rows = torch.from_numpy(np.flatnonzero(self.owned.numpy())).to(
            self.slots.device, non_blocking=True
        )
        return self.slots[rows]


    def nonterminal_private_slots(self):
        """Private sources outside the raw table handled by native cache release."""
        selected = self.owned.numpy().copy()
        rows = self.terminal_rows.numpy()
        selected[rows[rows >= 0]] = False
        indices = torch.from_numpy(np.flatnonzero(selected)).to(
            self.slots.device, non_blocking=True
        )
        return self.slots[indices]


@dataclass(frozen=True)
class OccurrenceAdvance:
    state: OccurrenceState
    occurrence_slots: torch.Tensor
    copy_source_slots: torch.Tensor
    copy_destination_slots: torch.Tensor
    copy_position_pairs: torch.Tensor
    # Caller releases exactly once, after the forward's native completion event.
    retired_slots: torch.Tensor


def free_context_slots(allocator, slots):
    """Release completed private pages, including all Full and SWA layers."""
    allocator.free(slots)


@dataclass
class ContextPrefillCompletion:
    """Result-batch receipt; consume after its native GPU completion event."""

    retired_slots: torch.Tensor
    usage: object
    read_cached: torch.Tensor
    repositioned_cached: torch.Tensor
    query_count: int
    completed: bool = False
    transfer_progress: object = None
    transfer_end: int = 0
    transfer_state: object = None

    def __post_init__(self):
        # Retraction may be prepared before this overlapped result is consumed.
        self.initial_match = not self.usage.recomputing

    def complete(self, allocator):
        # Copies of ScheduleBatch share the same receipt. Duplicate notification
        # must neither free pages twice nor count the same queries twice.
        if self.completed:
            return
        self.usage.record_prefill(
            self.read_cached,
            self.repositioned_cached,
            self.query_count,
            initial_match=self.initial_match,
        )
        free_context_slots(allocator, self.retired_slots)
        if self.transfer_progress is not None:
            self.transfer_progress.complete(self.transfer_end, self.transfer_state)
        self.completed = True


@dataclass
class ContextDecodeCompletion:
    usage: object
    completed: bool = False

    def complete(self, allocator):
        if not self.completed:
            self.usage.record_decode()
            self.completed = True
