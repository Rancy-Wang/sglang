"""Ragged native-attention metadata for Context System occurrence windows.

Subsequences partition the query tensor; they never split a model forward.
Their prefixes may read KV written by earlier queries in this same forward,
after the layer's birth KV store and required copy-on-write RoPE operations.
Plans, including optional packed masks, belong to one bound forward only.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING

from sglang.srt.context_system.request_storage import request_row

import numpy as np
import torch

if TYPE_CHECKING:
    from sglang.srt.context_system.occurrence import OccurrenceWindow


@dataclass(frozen=True)
class ContextSequence:
    occurrence_count: int
    query_lengths: tuple[int, ...]
    prefix_offsets: np.ndarray
    prefix_occurrences: np.ndarray
    query_positions: np.ndarray
    prefix_positions: np.ndarray
    # Raw token numbers do not distinguish versions after a COW reposition.
    birth_occurrences: np.ndarray | None = None

    @classmethod
    def from_window(cls, window: OccurrenceWindow) -> ContextSequence:
        """Convert one validated request window, retaining original query order."""
        starts = window.segment_query_starts.numpy()
        ends = window.segment_query_ends.numpy()
        if len(starts) == 0 or np.any(ends <= starts):
            raise ValueError("Context attention needs nonempty query segments")
        if np.any(ends[:-1] > starts[1:]):
            raise ValueError(
                "Context attention query segments must be ordered and disjoint"
            )
        raw = window.occurrence_raw_tokens.numpy()
        positions = window.occurrence_positions.numpy()
        birth = window.birth_occurrences.numpy()
        queries = (
            birth[starts[0] : ends[-1]]
            if np.array_equal(ends[:-1], starts[1:])
            else np.concatenate([birth[s:e] for s, e in zip(starts, ends)])
        )
        keys = window.segment_key_occurrences.numpy()
        key_offsets = window.segment_key_offsets.numpy()
        prefixes, offsets = [], [0]
        for start, end, a, b in zip(starts, ends, key_offsets[:-1], key_offsets[1:]):
            selected = keys[a:b]
            count = int(end - start)
            if len(selected) < count or not np.array_equal(
                selected[-count:], birth[start:end]
            ):
                raise ValueError("Context segment must end in its ordered birth KV")
            prefix = selected[:-count]
            if np.any(raw[prefix] >= start):
                raise ValueError("Context prefix cannot read an uncomputed query")
            prefixes.append(prefix)
            offsets.append(offsets[-1] + len(prefix))
        prefix = np.concatenate(prefixes).astype(np.int64, copy=False)
        return cls(
            len(raw),
            tuple(int(n) for n in ends - starts),
            np.asarray(offsets, dtype=np.int64),
            prefix,
            positions[queries].astype(np.int64),
            positions[prefix].astype(np.int64),
            queries.astype(np.int64, copy=False),
        )

    @classmethod
    def ordinary(cls, prefix_length: int, query_length: int) -> ContextSequence:
        """An ordinary request in a mixed batch needs no Context IR compilation.

        The caller supplies its native ordered prefix slots followed by query
        write slots in the batch occurrence binding. Pure ordinary batches
        bypass this module entirely.
        """
        if prefix_length < 0 or query_length < 1:
            raise ValueError("Invalid ordinary prefix/query lengths")
        prefix = np.arange(prefix_length, dtype=np.int64)
        return cls(
            prefix_length + query_length,
            (query_length,),
            np.asarray([0, prefix_length], dtype=np.int64),
            prefix,
            np.arange(prefix_length, prefix_length + query_length, dtype=np.int64),
            prefix,
        )


@dataclass(frozen=True)
class ContextAttentionPlan:
    # One packed transfer for all segment metadata, prepared once per forward.
    packed: torch.Tensor
    field_ranges: tuple[tuple[int, int], ...]
    query_lengths: tuple[int, ...]
    occurrence_count: int
    request_segment_indptr: tuple[int, ...]
    request_occurrence_indptr: tuple[int, ...]
    birth_occurrences: np.ndarray

    @classmethod
    def merge(cls, sequences: Sequence[ContextSequence]) -> ContextAttentionPlan:
        if not sequences:
            raise ValueError("Context attention batch cannot be empty")
        q_lengths, kv_lengths, occurrences, q_pos, kv_pos = [], [], [], [], []
        requests, bases, births = [0], [0], []
        base = 0
        for seq in sequences:
            q_lengths.extend(seq.query_lengths)
            kv_lengths.append(np.diff(seq.prefix_offsets))
            occurrences.append(seq.prefix_occurrences + base)
            q_pos.append(seq.query_positions)
            kv_pos.append(seq.prefix_positions)
            count = len(seq.query_positions)
            birth = seq.birth_occurrences
            if birth is None:
                # Ordinary rows have their birth slots at the end of the row.
                if len(seq.query_lengths) != 1:
                    raise ValueError(
                        "Segmented Context needs explicit birth occurrences"
                    )
                birth = np.arange(seq.occurrence_count - count, seq.occurrence_count)
            if len(birth) != count or count != sum(seq.query_lengths):
                raise ValueError("Context births must cover all queries")
            births.append(birth + base)
            base += seq.occurrence_count
            requests.append(len(q_lengths))
            bases.append(base)
        fields = (
            np.r_[0, np.cumsum(q_lengths, dtype=np.int64)],
            np.r_[0, np.cumsum(np.concatenate(kv_lengths), dtype=np.int64)],
            np.concatenate(occurrences),
            np.concatenate(q_pos),
            np.concatenate(kv_pos),
        )
        # Triton specializes pointer alignment. Unpadded variable-length fields
        # otherwise produce eight alignment combinations for the three dynamic
        # attention pointers, with repeated JIT stalls during long trajectories.
        # Keep every int64 field 16-byte aligned within the single transfer;
        # ranges exclude padding so attention sees exactly the original values.
        offsets = np.r_[0, np.cumsum([(len(field) + 1) // 2 * 2 for field in fields])]
        packed = np.empty(int(offsets[-1]), dtype=np.int64)
        ranges = tuple(
            (int(start), int(start) + len(field))
            for start, field in zip(offsets, fields)
        )
        for field, (start, end), padded_end in zip(fields, ranges, offsets[1:]):
            packed[start:end] = field
            packed[end:padded_end] = 0
        return cls(
            torch.from_numpy(packed),
            ranges,
            tuple(q_lengths),
            base,
            tuple(requests),
            tuple(bases),
            np.concatenate(births),
        )

    def bind(
        self, occurrence_slots: torch.Tensor, attention_mode: str = "legacy"
    ) -> ContextAttentionMetadata:
        """Bind *physical* slots after native full/SWA index translation.

        Unused occurrences may have no allocation. Every referenced occurrence
        must own a live slot: the scheduler validates that on its CPU residency
        map before dispatch, rather than reading device indices back here.
        Full and SWA pools bind separately to their own native physical slots.
        The resulting metadata and pool ownership must live through GPU use.
        """
        if (
            occurrence_slots.ndim != 1
            or occurrence_slots.numel() != self.occurrence_count
            or occurrence_slots.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError("Physical slot binding must cover all batch occurrences")
        device = occurrence_slots.device
        if attention_mode == "legacy":
            packed = self.packed.to(device=device, non_blocking=True)
            qo, kv, occurrences, q_positions, kv_positions = (
                packed[a:b] for a, b in self.field_ranges
            )
            indices = occurrence_slots.index_select(0, occurrences)
        else:
            # Only positions are consumed before attention. Never upload the
            # expanded prefix list for interval, mask or shared-prefix plans.
            resolve_attention_mode(attention_mode, -1)
            a, b = self.field_ranges[3]
            q_positions = self.packed[a:b].to(device=device, non_blocking=True)
            qo = kv = kv_positions = indices = None
        return ContextAttentionMetadata(
            qo,
            kv,
            indices,
            q_positions,
            kv_positions,
            self.query_lengths,
            sum(self.query_lengths),
            max(self.query_lengths),
            tuple(self.packed[a:b].numpy() for a, b in self.field_ranges),
            request_segment_indptr=self.request_segment_indptr,
            request_occurrence_indptr=self.request_occurrence_indptr,
            birth_occurrences=self.birth_occurrences,
            occurrence_slots=occurrence_slots,
            attention_mode=attention_mode,
        )


@dataclass(frozen=True)
class ContextAttentionMetadata:
    qo_indptr: torch.Tensor | None
    kv_indptr: torch.Tensor | None
    kv_indices: torch.Tensor | None
    query_positions: torch.Tensor
    kv_positions: torch.Tensor | None
    query_lengths: tuple[int, ...]
    query_count: int
    max_query_length: int
    cpu_fields: tuple
    request_segment_indptr: tuple[int, ...]
    request_occurrence_indptr: tuple[int, ...]
    birth_occurrences: np.ndarray
    occurrence_slots: torch.Tensor
    attention_mode: str = "legacy"
    native_plans: dict = field(default_factory=dict, compare=False, repr=False)

    def extend_fields(self):
        """Materialize original segment metadata only for native Triton extend."""
        if self.kv_indices is not None:
            return self.qo_indptr, self.kv_indptr, self.kv_indices, self.kv_positions
        key = ("triton-extend", -1)
        if key not in self.native_plans:
            qo, kv, occurrences, _, pos = self.cpu_fields
            arrays = (qo, kv, occurrences, pos)
            data = torch.from_numpy(np.concatenate(arrays)).to(
                self.occurrence_slots.device, non_blocking=True
            )
            qo, kv, ids, pos = data.split(list(map(len, arrays)))
            self.native_plans[key] = (
                qo,
                kv,
                self.occurrence_slots.index_select(0, ids),
                pos,
            )
        return self.native_plans[key]

    def use_native_extend(self, window):
        return self.attention_mode == "legacy" or (
            (window is None or window < 0)
            and resolve_attention_mode(self.attention_mode, window) == "paged-segment"
        )

    def mode_plan(self, window=-1, birth_slots=None):
        """One lazy plan per mode/window, shared by every layer of this forward."""
        window = -1 if window is None else window
        mode = resolve_attention_mode(self.attention_mode, window)
        key = (mode, window)
        plan = self.native_plans.get(key)
        if plan is None:
            if window >= 0:
                # The logical window is position based, including the last-W
                # tie break for overlapping positions. Never use a rank mask
                # on a union of positions from different segments.
                qo, kv, _, _, slots, _, _ = self.native_plan(birth_slots, window)
                plan = ContextStages(PagedStage(qo, kv, slots.int(), causal=True))
            else:
                plan = build_context_stages(self, mode)
            self.native_plans[key] = plan
        return plan

    def native_plan(self, birth_slots, window=-1):
        """Reuse occurrence segments with native ragged attention interfaces.

        Contiguous SWA segments use the library's window. Position gaps split
        only those segments into singleton queries with their visible KV;
        storage is O(queries * window), never a full-history dense mask.
        The plan and physical gather are built once per pool/window/forward.
        """
        window = window if window is not None else -1
        if window in self.native_plans:
            return self.native_plans[window]
        qo, kv, _, qpos, kpos = self.cpu_fields
        q_lengths, k_lengths, gathers = [], [], []
        prefix_count = len(kpos)
        for a, b, x, y in zip(qo[:-1], qo[1:], kv[:-1], kv[1:]):
            positions = np.r_[kpos[x:y], qpos[a:b]]
            indices = np.r_[np.arange(x, y), prefix_count + np.arange(a, b)]
            if window == 0:
                # Triton's native zero window means "disabled". Give every
                # row only its own birth, also when positions overlap.
                gathers.append(prefix_count + np.arange(a, b))
                q_lengths.extend([1] * (b - a))
                k_lengths.extend([1] * (b - a))
            elif window > 0 and np.any(np.diff(positions) != 1):
                from sglang.srt.context_system.window import LogicalSWAWindowIndex

                if np.any(np.diff(qpos[a:b]) != 1):
                    # A nonconsecutive birth run cannot use a library's
                    # rank-based sliding window, even within the same run.
                    for i, pos in enumerate(qpos[a:b]):
                        seen = int(y - x) + i + 1
                        keep = np.flatnonzero(positions[:seen] >= pos - window)
                        selected = indices[keep[-(window + 1) :]]
                        gathers.append(selected)
                        q_lengths.append(1)
                        k_lengths.append(len(selected))
                    continue
                index = LogicalSWAWindowIndex(kpos[x:y])
                for offset, kept in index.prefix_reads(int(qpos[a]), b-a, window+1):
                    query = a + offset
                    selected = np.r_[x + kept, prefix_count + np.arange(a, query+1)]
                    gathers.append(selected)
                    q_lengths.append(1)
                    k_lengths.append(len(selected))
                # Once this run has W query tokens the old prefix cannot enter
                # its last-W window. Keep the rest as one native ragged segment.
                tail = min(b, a + window)
                if tail < b:
                    first = max(a, tail-window)
                    gathers.append(prefix_count + np.arange(first, b))
                    q_lengths.append(b-tail)
                    k_lengths.append(b-first)
            else:
                start = np.searchsorted(positions, qpos[a] - window) if window >= 0 else 0
                gathers.append(indices[start:])
                q_lengths.append(b - a)
                k_lengths.append(len(indices) - start)
        cpu_qo = torch.tensor(np.r_[0, np.cumsum(q_lengths)], dtype=torch.int32)
        cpu_kv = torch.tensor(np.r_[0, np.cumsum(k_lengths)], dtype=torch.int32)
        device = birth_slots.device
        cpu_gather = np.concatenate(gathers)
        self.native_plans[("gather", window)] = cpu_gather
        prefix_slots = self.kv_indices
        if prefix_slots is None:
            # SWA compaction selected only a subset of occurrence reads.
            # Map that subset directly, with births in the layer's own pool.
            prefix_slots = self.occurrence_slots
            source = np.r_[
                self.cpu_fields[2], len(prefix_slots) + np.arange(self.query_count)
            ]
            cpu_gather = source[cpu_gather]
        gather = torch.from_numpy(cpu_gather).to(device, non_blocking=True)
        slots = torch.cat((prefix_slots, birth_slots)).index_select(0, gather)
        result = (cpu_qo, cpu_kv, cpu_qo.to(device, non_blocking=True),
                  cpu_kv.to(device, non_blocking=True), slots,
                  int(max(q_lengths)), int(max(k_lengths)))
        self.native_plans[window] = result
        return result

    def forward(self, kernel, q, k, v, output, k_pool, v_pool, *, birth_slots=None, **kwargs):
        """One native extend launch, after this layer's KV writes and COW."""
        if kwargs.get("page_size", 1) != 1:
            raise ValueError("Context attention requires page_size=1")
        if self.query_count != q.shape[0]:
            raise ValueError("Context query metadata does not cover model output")
        window = kwargs.get("sliding_window_size", -1)
        if window is not None and window >= 0:
            qo, kv, _, qpos, kpos = self.cpu_fields
            overlapping = self.native_plans.get(("overlap", window))
            if overlapping is None:
                overlapping = any(np.any(np.diff(np.r_[kpos[x:y], qpos[a:b]]) <= 0)
                                  for a, b, x, y in zip(qo[:-1], qo[1:], kv[:-1], kv[1:]))
                self.native_plans[("overlap", window)] = overlapping
            if overlapping:
                if birth_slots is None:
                    raise ValueError("Overlapping SWA requires physical birth slots")
                key = ("triton", window)
                metadata = self.native_plans.get(key)
                if metadata is None:
                    cqo, ckv, dqo, _, slots, max_q, _ = self.native_plan(birth_slots, window)
                    cq, ck = cqo.numpy(), ckv.numpy()
                    lengths = np.diff(ck) - np.diff(cq)
                    selected = np.concatenate([np.arange(x, x+n) for x, n in zip(ck[:-1], lengths)])
                    gather = self.native_plans[("gather", window)][selected]
                    all_positions = np.r_[kpos, qpos]
                    ptr = torch.from_numpy(np.r_[0, np.cumsum(lengths)]).to(q.device, non_blocking=True)
                    ids = torch.from_numpy(selected).to(q.device, non_blocking=True)
                    pos = torch.from_numpy(all_positions[gather]).to(q.device, non_blocking=True)
                    metadata = (dqo, ptr, slots.index_select(0, ids), pos, max_q,
                                tuple(int(n) for n in np.diff(cq)))
                    self.native_plans[key] = metadata
                dqo, ptr, slots, pos, max_q, lengths = metadata
                kernel(q, k, v, output, k_pool, v_pool, dqo, ptr, slots,
                       None, True, None, max_q, 1.0, 1.0,
                       context_q_positions=self.query_positions,
                       context_kv_positions=pos, extend_seq_lens_cpu=lengths, **kwargs)
                return output
        qo, kv, indices, positions = self.extend_fields()
        kernel(
            q,
            k,
            v,
            output,
            k_pool,
            v_pool,
            qo,
            kv,
            indices,
            None,
            True,
            None,
            self.max_query_length,
            1.0,
            1.0,
            context_q_positions=self.query_positions,
            context_kv_positions=positions,
            extend_seq_lens_cpu=self.query_lengths,
            **kwargs,
        )
        return output


# No winner has been selected on the target hardware yet.
AUTO_ATTENTION_MODE = "paged-segment"
MIN_SHARED_KEYS = 64
# Avoid a second attention launch and merge for marginal bandwidth savings.
MIN_SAVED_FRACTION = 0.125
LN2 = 0.6931471805599453
# FA3/Triton fallback calls reuse scratch across forwards on the same device.
# The wrappers and their request-specific plans stay local to each forward.
_FLASHINFER_WORKSPACES: dict[torch.device, torch.Tensor] = {}


def resolve_attention_mode(mode, window):
    from sglang.srt.context_system.capabilities import CONTEXT_ATTENTION_MODES

    if mode not in CONTEXT_ATTENTION_MODES:
        raise ValueError(f"Unknown Context attention mode: {mode!r}")
    if mode == "legacy":
        return mode
    if window is not None and window >= 0:
        return "paged-segment"
    return AUTO_ATTENTION_MODE if mode == "auto" else mode


@dataclass
class PagedStage:
    """CPU CSR lengths and native page-one physical indices on the pool device."""

    qo: torch.Tensor
    kv: torch.Tensor
    slots: torch.Tensor
    causal: bool
    mask: torch.Tensor | None = None
    mask_indptr: torch.Tensor | None = None  # CPU, bytes (not bits)
    query_rows: torch.Tensor | None = None  # only for mixed cascade batches
    cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.q_lengths = tuple(np.diff(self.qo.numpy()).tolist())
        self.k_lengths = tuple(np.diff(self.kv.numpy()).tolist())
        self.max_q = max(self.q_lengths)
        self.max_k = max(self.k_lengths)


@dataclass(frozen=True)
class ContextStages:
    main: PagedStage | None = None
    shared: PagedStage | None = None
    interval: object | None = None


def _indptr(lengths):
    ptr = np.empty(len(lengths) + 1, dtype=np.int64)
    ptr[0] = 0
    np.cumsum(lengths, out=ptr[1:])
    if ptr[-1] > np.iinfo(np.int32).max:
        raise ValueError("Context CSR exceeds int32 capacity")
    return torch.from_numpy(ptr.astype(np.int32))


def _common_prefix(prefixes, count, nq, *, masked):
    # IDs are local to one request. Each occurrence appears at most once in
    # a segment. Count by occurrence, never by raw position or physical page.
    # A2 trades a second launch for fewer page reads. B1+ explicitly
    # removes all invariant columns from its per-query mask.
    minimum = 1 if masked else MIN_SHARED_KEYS
    if len(prefixes) < 2 or min(map(len, prefixes)) < minimum:
        return None
    hits = np.zeros(count, dtype=np.int32)
    for prefix in prefixes:
        hits[prefix] += 1
    common = hits == len(prefixes)
    n = int(common.sum())
    saved = n * (len(prefixes) - 1)
    if n < minimum or (
        not masked and saved < MIN_SAVED_FRACTION * (sum(map(len, prefixes)) + nq)
    ):
        return None
    return common


def _visibility_intervals(count, segments):
    """Collapse adjacent lifetimes and keep every disjoint reappearance.

    Only the most recent interval of each occurrence can still grow. The
    previous one is emitted when a gap is found. No Q x K allocation.
    """
    start = np.zeros(count, dtype=np.int32)
    end = np.full(count, -1, dtype=np.int32)
    records = []
    for a, b, prefix, birth in segments:
        previous = end[prefix]
        split = prefix[(previous >= 0) & (previous != a)]
        if len(split):
            records.append((split, start[split], end[split]))
        start[prefix[previous != a]] = a
        end[prefix] = b
        start[birth] = np.arange(a, b, dtype=np.int32)
        end[birth] = b
    live = np.flatnonzero(end >= 0)
    records.append((live, start[live], end[live]))
    if len(records) == 1:
        return records[0]
    return tuple(np.concatenate(parts) for parts in zip(*records))


def _mask_layout(count, segments):
    """Assign first-seen columns, then encode visibility once per segment.

    A row is its segment bitmap AND a column cutoff at its own birth. All
    older keys (including reappearing keys) precede the current births.
    """
    columns = np.full(count, -1, dtype=np.int32)
    union = []
    width = 0
    for _, _, prefix, birth in segments:
        new = np.concatenate((prefix[columns[prefix] < 0], birth))
        columns[new] = np.arange(width, width + len(new), dtype=np.int32)
        width += len(new)
        union.append(new)
    stride = (width + 7) // 8
    rows = np.empty((segments[-1][1], 2), dtype=np.int32)
    patterns = np.empty((len(segments), stride), dtype=np.uint8)
    visible = np.zeros(width, dtype=np.bool_)
    for i, (a, b, prefix, birth) in enumerate(segments):
        visible.fill(False)
        visible[columns[prefix]] = True
        visible[columns[birth]] = True
        patterns[i] = np.packbits(visible, bitorder="little")
        rows[a:b, 0] = i * stride
        rows[a:b, 1] = columns[birth]
    return np.concatenate(union), rows, patterns.reshape(-1)


def _stage(metadata, lengths, keys, *, causal, rows=None, masks=None):
    device = metadata.occurrence_slots.device
    qo = _indptr(lengths)
    kv = _indptr(list(map(len, keys)))
    ids = torch.from_numpy(np.concatenate(keys)).to(device, non_blocking=True)
    slots = metadata.occurrence_slots.index_select(0, ids).int()
    stage = PagedStage(qo, kv, slots, causal)
    if rows and sum(lengths) != metadata.query_count:
        stage.query_rows = torch.from_numpy(np.concatenate(rows)).to(
            device, non_blocking=True
        )
    if masks:
        from sglang.kernels.ops.attention.context_interval_attention import (
            pack_context_masks,
        )

        stage.mask_indptr = _indptr(
            [(n * k + 7) // 8 for n, k in zip(lengths, stage.k_lengths)]
        )
        stage.mask = pack_context_masks(
            masks, qo, stage.k_lengths, stage.mask_indptr, device
        )
    return stage


def build_context_stages(metadata, mode):
    """Plan the shared and residual paged calls once, independently per request."""
    qo, kv, occurrences, _, _ = metadata.cpu_fields
    births = metadata.birth_occurrences
    requests = metadata.request_segment_indptr
    masked = mode in ("packed-mask", "cascade-mask")
    cascade = mode in ("cascade-segment", "cascade-mask")
    lengths, keys, masks, intervals = [], [], [], []
    shared_lengths, shared_keys, shared_rows = [], [], []
    for i, (first, last) in enumerate(pairwise(requests)):
        base, limit = metadata.request_occurrence_indptr[i : i + 2]
        count = limit - base
        left, right = int(qo[first]), int(qo[last])
        nq = right - left
        if mode == "interval":
            # Stream segment views. Auxiliary storage scales with the number
            # of occurrences and extra disjoint runs, not sum(prefix lengths).
            segments = (
                (
                    int(qo[j]) - left,
                    int(qo[j + 1]) - left,
                    occurrences[kv[j] : kv[j + 1]] - base,
                    births[qo[j] : qo[j + 1]] - base,
                )
                for j in range(first, last)
            )
            ids, start, end = _visibility_intervals(count, segments)
            intervals.append((nq, base + ids, start, end))
            continue
        if not masked and not cascade:
            for j in range(first, last):
                a, b = qo[j : j + 2]
                lengths.append(int(b - a))
                keys.append(
                    np.concatenate((occurrences[kv[j] : kv[j + 1]], births[a:b]))
                )
            continue
        prefixes = [occurrences[kv[j] : kv[j + 1]] - base for j in range(first, last)]
        common = _common_prefix(prefixes, count, nq, masked=masked) if cascade else None
        if common is not None:
            shared_lengths.append(nq)
            shared_keys.append(base + prefixes[0][common[prefixes[0]]])
            shared_rows.append(np.arange(left, right, dtype=np.int64))
        segments = []
        for j, prefix in enumerate(prefixes, first):
            a, b = int(qo[j]), int(qo[j + 1])
            if common is not None:
                prefix = prefix[~common[prefix]]
            if masked:
                segments.append((a - left, b - left, prefix, births[a:b] - base))
            else:
                lengths.append(b - a)
                keys.append(np.concatenate((prefix + base, births[a:b])))
        if masked:
            ids, rows, patterns = _mask_layout(count, segments)
            lengths.append(nq)
            keys.append(base + ids)
            masks.append((rows, patterns))
    if intervals:
        from sglang.kernels.ops.attention.context_interval_attention import IntervalPlan

        return ContextStages(
            interval=IntervalPlan.build(intervals, metadata.occurrence_slots)
        )
    shared = None
    if shared_lengths:
        shared = _stage(
            metadata, shared_lengths, shared_keys, causal=False, rows=shared_rows
        )
    return ContextStages(
        _stage(metadata, lengths, keys, causal=not masked, masks=masks), shared
    )


def merge_context_states(first, first_lse, second, second_lse):
    """Merge normalized states in FP32 using natural-log normalizers [Q,H]."""
    a, b = first_lse.float(), second_lse.float()
    total = torch.logaddexp(a, b)
    origin = torch.where(total == -torch.inf, 0.0, total)
    # An empty kernel row may contain undefined output. Zero it before the
    # multiply so a zero weight cannot propagate a NaN from the dead branch.
    x = torch.where((a == -torch.inf).unsqueeze(-1), 0.0, first.float())
    y = torch.where((b == -torch.inf).unsqueeze(-1), 0.0, second.float())
    output = x * (a - origin).exp().unsqueeze(-1) + y * (b - origin).exp().unsqueeze(-1)
    return output, total


def _flashinfer_stage(stage, q, k, v, *, workspace, scale, cap, window, need_lse):
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    key = ("flashinfer", q.shape[1:], k.shape[1:], q.dtype, k.dtype, scale, cap, window)
    wrapper = stage.cache.get(key)
    if wrapper is None:
        wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
        wrapper.plan(
            stage.qo,
            stage.kv,
            stage.slots,
            torch.ones_like(stage.kv[1:]),
            q.shape[1],
            k.shape[1],
            q.shape[2],
            1,
            causal=stage.causal,
            window_left=window,
            packed_custom_mask=stage.mask,
            logits_soft_cap=cap,
            sm_scale=scale,
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
        )
        if stage.mask is not None:
            # flashinfer-python 0.6.18 prefill.py computes BIT indptr, then
            # converts it only for unpacked custom_mask via segment_packbits.
            # variants.cuh indexes a uint8_t* by BYTE offset. Install the
            # equivalent per-request byte indptr for prepacked input too.
            ptr = getattr(wrapper, "_mask_indptr_buf", None)
            if (
                not isinstance(ptr, torch.Tensor)
                or ptr.shape != stage.mask_indptr.shape
                or ptr.dtype != torch.int32
            ):
                raise RuntimeError("Unsupported FlashInfer packed mask indptr contract")
            ptr.copy_(stage.mask_indptr, non_blocking=True)
        stage.cache[key] = wrapper
    result = wrapper.run(q, (k.unsqueeze(1), v.unsqueeze(1)), return_lse=need_lse)
    if need_lse:
        out, lse = result
        return out, lse.float() * LN2
    return result, None


def execute_context_stages(
    stages,
    q,
    k_pool,
    v_pool,
    *,
    sm_scale,
    logit_cap=0.0,
    sinks=None,
    window=-1,
    paged=None,
    workspace=None,
    return_lse=False,
):
    """Execute a bound plan after the caller's birth KV writes and COW.

    A paged adapter returns (output, natural-log LSE) or None for the FA2
    CSR fallback. Packed masks always use FA2. Only the shared call may
    operate on a compact subset of query rows.
    """
    cap = logit_cap or 0.0
    if stages.interval is not None:
        from sglang.kernels.ops.attention.context_interval_attention import (
            context_interval_attention_fwd,
        )

        return context_interval_attention_fwd(
            q,
            k_pool,
            v_pool,
            stages.interval,
            sm_scale=sm_scale,
            logit_cap=cap,
            sinks=sinks,
            return_lse=return_lse,
        )
    need_lse = stages.shared is not None or sinks is not None or return_lse
    window = -1 if window is None else window

    options = {"scale": sm_scale, "cap": cap, "window": window, "need_lse": need_lse}

    def run(stage, query):
        if paged is not None and stage.mask is None:
            result = paged(stage, query, k_pool, v_pool, **options)
            if result is not None:
                return result
        nonlocal workspace
        if workspace is None:
            device = q.device
            workspace = _FLASHINFER_WORKSPACES.get(device)
            if workspace is None:
                workspace = torch.empty(128 << 20, device=device, dtype=torch.uint8)
                _FLASHINFER_WORKSPACES[device] = workspace
        return _flashinfer_stage(
            stage, query, k_pool, v_pool, workspace=workspace, **options
        )

    if stages.shared is not None:
        rows = stages.shared.query_rows
        first, lse1 = run(stages.shared, q if rows is None else q.index_select(0, rows))
    out, lse = run(stages.main, q)
    if stages.shared is not None:
        if rows is None:
            out, lse = merge_context_states(first, lse1, out, lse)
        else:
            merged, combined = merge_context_states(
                first, lse1, out.index_select(0, rows), lse.index_select(0, rows)
            )
            out = out.float().index_copy_(0, rows, merged)
            lse.index_copy_(0, rows, combined)
    if sinks is not None:
        # A sink is one extra zero-value key for the entire query. Applying
        # it inside either branch would change the normalization after merge.
        sink = sinks.float().reshape(1, -1)
        safe = torch.where(lse == -torch.inf, 0.0, lse)
        weight = torch.where(lse == -torch.inf, 0.0, torch.sigmoid(safe - sink))
        out = out.float() * weight.unsqueeze(-1)
        if return_lse:
            lse = torch.logaddexp(lse, sink)
    out = out.to(q.dtype)
    return (out, lse) if return_lse else out


def flash_attention_with_sink(kernel, *args, sinks=None, **kwargs):
    """FA3's Ampere kernels accept but ignore sinks; normalize using native LSE.

    Keep the attention computation in the selected native kernel. FA4 has its
    own sink support, and requests without sinks take the unchanged call.
    """
    if sinks is None or kwargs.get("ver", 3) != 3:
        return kernel(*args, sinks=sinks, **kwargs)
    return_lse = kwargs.pop("return_softmax_lse", False)
    output, lse, *rest = kernel(
        *args, sinks=None, return_softmax_lse=True, **kwargs
    )
    # FA uses natural-log LSE, with heads before the query dimension.
    logits = lse.transpose(-1, -2)
    output.mul_(torch.sigmoid(logits - sinks.float()).unsqueeze(-1))
    if return_lse:
        lse = torch.logaddexp(logits, sinks.float()).transpose(-1, -2)
        return output, lse, *rest
    return output


def prepare_native_context(q, k, v, layer, batch, pool, translator, save_kv_cache):
    """Write birth KV and finish COW before the selected native library reads it."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    context = batch.context_attention
    if k is None or v is None or layer.k_scale is not None or layer.v_scale is not None:
        raise ValueError("Context requires unquantized query KV")
    if layer.is_cross_attention or batch.spec_info is not None:
        raise ValueError("Context requires native causal MHA/GQA")
    metadata = context.for_layer(layer)
    count = metadata.query_count
    locations = batch.out_cache_loc[:count]
    swa_slots = translator.sliding_window_write_loc_for(locations)
    if save_kv_cache:
        pool.set_kv_buffer(layer, KVWriteLoc(locations, swa_slots), k[:count], v[:count])
    copy = context.layer_copies.get(layer.layer_id)
    if copy is not None:
        copy.apply()
    slots = locations
    if layer.sliding_window_size is not None and layer.sliding_window_size >= 0:
        if swa_slots is not None:
            slots = swa_slots
    if metadata.attention_mode == "legacy":
        plan = metadata.native_plan(slots, layer.sliding_window_size)
    else:
        plan = metadata.mode_plan(layer.sliding_window_size, slots)
    k_pool, v_pool = pool.get_kv_buffer(layer.layer_id)
    return metadata, plan, q[:count].view(-1, layer.tp_q_head_num, layer.head_dim), k_pool, v_pool


@dataclass(frozen=True)
class ContextLayerCopy:
    """One native layer's fresh destinations, bound before model execution.

    Cached-source copies may be done for all layers before the forward. Copies
    whose source is a query in this forward must wait for that layer's KV store.
    Sources always refer to the resident/birth version, never another copy in
    this launch. Destination page ownership is held by the forward lifecycle.
    """

    k_data_ptrs: torch.Tensor
    v_data_ptrs: torch.Tensor
    k_layout: torch.Tensor
    v_layout: torch.Tensor
    source_slots: torch.Tensor
    destination_slots: torch.Tensor
    position_pairs: torch.Tensor
    cos_sin_cache: torch.Tensor
    is_neox_style: bool
    rotary_dim: int | None = None

    def apply(self):
        from sglang.kernels.ops.attention.context_reposition import reposition_kv_layers

        if len(self.k_data_ptrs) != 1 or len(self.v_data_ptrs) != 1:
            raise ValueError("Per-layer birth copies must address exactly one layer")
        reposition_kv_layers(
            self.k_data_ptrs,
            self.v_data_ptrs,
            self.k_layout,
            self.v_layout,
            self.source_slots,
            self.destination_slots,
            self.position_pairs,
            self.cos_sin_cache,
            is_neox_style=self.is_neox_style,
            rotary_dim=self.rotary_dim,
        )


@dataclass(frozen=True)
class ContextForwardMetadata:
    full: ContextAttentionMetadata
    sliding_window: ContextAttentionMetadata | None
    # Native global layer IDs; the bindings already select each pool's local
    # pointer-table slice. No model traversal or device allocation per layer.
    layer_copies: dict[int, ContextLayerCopy]

    def for_layer(self, layer) -> ContextAttentionMetadata:
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            if self.sliding_window is None:
                raise ValueError("Context SWA metadata was not bound")
            return self.sliding_window
        return self.full


@dataclass(frozen=True)
class ContextPoolLayer:
    layer_id: int
    sliding_window: bool
    k_ptr: torch.Tensor
    v_ptr: torch.Tensor
    k_buffer: torch.Tensor
    v_buffer: torch.Tensor
    cos_sin_cache: torch.Tensor
    is_neox_style: bool
    rotary_dim: int


class ContextModelBinding:
    """Engine-lifetime native pool/RoPE bindings, built before Context dispatch.

    Uses the model's existing rotary modules, including YaRN scaling and style.
    Global layer IDs go through the native pool's mapping (including SWA), never
    through an assumption about alternating layers or local TP head counts.
    """

    def __init__(self, model, pool, translator, *, page_size: int):
        if page_size != 1:
            raise ValueError("Context model binding requires page_size=1")
        layers = []
        for module in model.modules():
            attn = getattr(module, "attn", None)
            rotary = getattr(module, "rotary_emb", None)
            if attn is None or rotary is None or not hasattr(attn, "layer_id"):
                continue
            layer_id = attn.layer_id
            k, v = pool.get_kv_buffer(layer_id)
            rope = getattr(rotary, "cos_sin_cache", None)
            rotary_dim = getattr(rotary, "rotary_dim", k.shape[-1])
            if (
                k.ndim != 3
                or v.shape != k.shape
                or k.dtype not in (torch.float16, torch.bfloat16)
                or v.dtype != k.dtype
                or rope is None
                or rope.ndim != 2
                or type(rotary_dim) is not int
                or not 0 < rotary_dim <= k.shape[-1]
                or rotary_dim % 2
                or rope.shape[1] != rotary_dim
                or k.device != v.device
                or k.device != rope.device
                or k.stride(-1) != 1
                or v.stride(-1) != 1
            ):
                raise ValueError("Context needs native NHD KV and valid native rotary_dim")
            layers.append(
                ContextPoolLayer(
                    layer_id,
                    attn.sliding_window_size is not None
                    and attn.sliding_window_size > -1,
                    torch.tensor([k.data_ptr()], dtype=torch.uint64, device=k.device),
                    torch.tensor([v.data_ptr()], dtype=torch.uint64, device=v.device),
                    k,
                    v,
                    rope,
                    rotary.is_neox_style,
                    rotary_dim,
                )
            )
        if not layers or len({layer.layer_id for layer in layers}) != len(layers):
            raise ValueError("Context model must expose unique native attention layers")
        self.layers = tuple(layers)
        self.translator = translator
        self.has_swa = any(layer.sliding_window for layer in layers)
        self._existing_copy_groups = None

    def reposition_existing(self, source, destination, positions):
        """Completed D-cache versions have no per-layer birth dependency.

        Group compatible native pools/RoPE tables once, then copy all their
        layers together. Shared Full/SWA storage preserves mini's semantics.
        """
        from sglang.kernels.ops.attention.context_reposition import reposition_kv_layers

        if self._existing_copy_groups is None:
            groups = {}
            for layer in self.layers:
                key = (
                    layer.sliding_window, layer.k_buffer.shape, layer.k_buffer.stride(),
                    layer.v_buffer.stride(), layer.k_buffer.dtype,
                    layer.cos_sin_cache.data_ptr(), layer.is_neox_style,
                    layer.rotary_dim,
                )
                groups.setdefault(key, []).append(layer)
            self._existing_copy_groups = tuple(
                (items[0], torch.cat([x.k_ptr for x in items]),
                 torch.cat([x.v_ptr for x in items]))
                for items in groups.values()
            )
        source = self.translator.translate_full_attn_ids(source).to(torch.int32)
        destination = self.translator.translate_full_attn_ids(destination).to(torch.int32)
        for layer, k_ptrs, v_ptrs in self._existing_copy_groups:
            reposition_kv_layers(
                k_ptrs, v_ptrs, layer.k_buffer, layer.v_buffer,
                source, destination, positions, layer.cos_sin_cache,
                is_neox_style=layer.is_neox_style,
                rotary_dim=layer.rotary_dim,
            )

    def bind(
        self, inputs: ContextPrefillInput, attention_mode: str = "legacy"
    ) -> ContextForwardMetadata:
        # Translate shared virtual IDs once for every layer.
        # Unused -1 entries are padding only;
        # admission must have proved every referenced source is resident.
        full_slots = self.translator.translate_full_attn_ids(
            inputs.occurrence_slots.clamp(min=0)
        )
        copy_source = self.translator.translate_full_attn_ids(inputs.copy_sources)
        copy_destination = self.translator.translate_full_attn_ids(
            inputs.copy_destinations
        )
        full = inputs.attention_plan.bind(full_slots, attention_mode)
        # Shared pages use one physical token ID for every layer. The SWA
        # layer still applies its logical position window to this binding.
        swa = full if self.has_swa else None
        copies = {}
        if len(inputs.copy_sources):
            copy_source = copy_source.to(torch.int32)
            copy_destination = copy_destination.to(torch.int32)
            for layer in self.layers:
                copies[layer.layer_id] = ContextLayerCopy(
                    layer.k_ptr,
                    layer.v_ptr,
                    layer.k_buffer,
                    layer.v_buffer,
                    copy_source,
                    copy_destination,
                    inputs.copy_positions,
                    layer.cos_sin_cache,
                    layer.is_neox_style,
                    rotary_dim=layer.rotary_dim,
                )
        return ContextForwardMetadata(full, swa, copies)


@dataclass(frozen=True)
class ContextPrefillInput:
    """Immutable forward snapshot; all pages remain leased through completion."""

    attention_plan: ContextAttentionPlan
    occurrence_slots: torch.Tensor
    copy_sources: torch.Tensor
    copy_destinations: torch.Tensor
    copy_positions: torch.Tensor
    model_binding: ContextModelBinding | None

    @classmethod
    def from_prepared_batch(cls, batch, *, decode: bool):
        """Wrap native rows when an ordinary prefill mixes with Context decode."""
        sequences, slots = [], []
        for i, (req, raw_len) in enumerate(
            zip(batch.reqs, batch.seq_lens_cpu.tolist())
        ):
            query_len = 1 if decode else batch.extend_lens[i]
            raw_row = request_row(batch.req_to_token_pool, req.kv.req_pool_idx)[:raw_len]
            if req.context_program is None:
                sequences.append(
                    ContextSequence.ordinary(raw_len - query_len, query_len)
                )
                slots.append(raw_row)
                continue
            if not decode:
                raise ValueError(
                    "Context prefill must use its admitted occurrence plan"
                )
            view = req.context_decode_layout
            if view is None:
                from sglang.srt.context_system.occurrence import ContextDecodeLayout

                view = ContextDecodeLayout.from_layout(
                    req.context_program.layout, raw_row.device
                )
                req.context_decode_layout = view
            generated = raw_len - view.prompt_length
            if generated < 1:
                raise ValueError(
                    "Mixed Context decode requires its native allocated query"
                )
            raw = np.concatenate(
                (view.raw_indices, np.arange(view.prompt_length, raw_len))
            )
            positions = np.concatenate(
                (
                    view.positions,
                    np.arange(view.next_position, view.next_position + generated),
                )
            )
            n = len(raw)
            sequences.append(
                ContextSequence(
                    n,
                    (1,),
                    np.asarray([0, n - 1], dtype=np.int64),
                    np.arange(n - 1, dtype=np.int64),
                    positions[-1:],
                    positions[:-1],
                )
            )
            indices = torch.from_numpy(raw).to(raw_row.device, non_blocking=True)
            slots.append(raw_row[indices])
        empty = batch.out_cache_loc[:0].to(torch.int32)
        return cls(
            ContextAttentionPlan.merge(sequences),
            torch.cat(slots),
            empty,
            empty,
            empty.reshape(0, 2),
            None,
        )

    @classmethod
    def concatenate(cls, inputs):
        sequences = []
        for item in inputs:
            plan = item.attention_plan
            fields = [
                plan.packed[a:b].numpy()
                for a, b in plan.field_ranges
            ]
            qo, offsets, occurrences, query_positions, prefix_positions = fields
            # An input can itself be a mixed batch. Keep its request boundary
            # and undo the previous batch offset before merging again.
            for i, (a, b) in enumerate(
                zip(plan.request_segment_indptr, plan.request_segment_indptr[1:])
            ):
                base, limit = plan.request_occurrence_indptr[i : i + 2]
                x, y = offsets[a], offsets[b]
                queries = slice(qo[a], qo[b])
                sequences.append(
                    ContextSequence(
                        limit - base,
                        plan.query_lengths[a:b],
                        offsets[a : b + 1] - x,
                        occurrences[x:y] - base,
                        query_positions[queries],
                        prefix_positions[x:y],
                        plan.birth_occurrences[queries] - base,
                    )
                )
        return cls(
            ContextAttentionPlan.merge(sequences),
            torch.cat([item.occurrence_slots for item in inputs]),
            torch.cat([item.copy_sources for item in inputs]),
            torch.cat([item.copy_destinations for item in inputs]),
            torch.cat([item.copy_positions for item in inputs]),
            None,
        )

    def bind(self, model_runner=None) -> ContextForwardMetadata:
        if (
            self.copy_sources.ndim != 1
            or self.copy_destinations.shape != self.copy_sources.shape
            or self.copy_positions.shape != (len(self.copy_sources), 2)
            or any(
                value.dtype != torch.int32
                for value in (
                    self.copy_sources,
                    self.copy_destinations,
                    self.copy_positions,
                )
            )
        ):
            raise ValueError("Context copies require aligned int32 metadata")
        binding = self.model_binding
        if binding is None:
            if model_runner is None:
                raise ValueError("Context prefill needs a native model binding")
            binding = getattr(model_runner, "context_model_binding", None)
            if binding is None:
                binding = ContextModelBinding(
                    model_runner.model,
                    model_runner.token_to_kv_pool,
                    model_runner.kv_index_translator,
                    page_size=1,
                )
                model_runner.context_model_binding = binding
        if model_runner is None:
            return binding.bind(self)
        # Only ContextPrefillInput.bind gets here. Decode and native batches
        # never allocate a plan or read the attention mode.
        from sglang.srt.runtime_context import get_schedule

        return binding.bind(self, get_schedule().context_attention_mode)


class ContextDecodeRegistry:
    """Capture-stable request-slot registry, allocated on first Context decode.

    The raw request table retains native allocation/cache ownership. Only read
    indices are compacted. Pool translation is fused with that existing gather;
    no historical KV is copied and no per-layer Context work is added to decode.
    """

    def __init__(self, translator, pool, request_pool=None):
        if translator.page_size != 1 or translator.defer_read_translate:
            raise ValueError("Context decode requires page_size=1 without DCP")
        self.translator = translator
        self.pool = pool
        self.request_pool = request_pool
        self.rows = torch.zeros(
            (translator.req_to_token.shape[0], 8),
            dtype=torch.int64,
            device=translator.req_to_token.device,
        )

    def bind_batch(self, reqs, raw_lengths, row_ids):
        from sglang.srt.context_system.occurrence import ContextDecodeLayout

        entries, lengths, positions, refs = [], [], [], []
        self.batch_layouts = []
        self._window_lengths = {}
        for req, raw_length in zip(reqs, raw_lengths):
            raw_length = int(raw_length)
            if req.context_program is None:
                entries.append((0, 0, 0, 0, 0, 0, 0, 0))
                lengths.append(raw_length)
                positions.append(raw_length - 1)
                self.batch_layouts.append((None, raw_length))
                continue
            layout = req.context_decode_layout
            if layout is None:
                layout = ContextDecodeLayout.from_layout(
                    req.context_program.layout, row_ids.device
                )
                req.context_decode_layout = layout
            generated = raw_length - layout.prompt_length
            if generated < 1:
                raise ValueError("Context decode requires a computed output query")
            count = len(layout.raw_indices)
            row_pointer = 0
            if self.request_pool is not None:
                raw_row = request_row(self.request_pool, req.kv.req_pool_idx)
                row_pointer = raw_row.data_ptr()
                if raw_row.is_cuda:
                    raw_row.record_stream(torch.cuda.current_stream(raw_row.device))
                refs.append(raw_row)
            entries.append(
                (
                    layout.device_indices.data_ptr(),
                    layout.device_positions.data_ptr(),
                    layout.prompt_length,
                    count,
                    layout.next_position,
                    row_pointer,
                    int(not layout.positions_monotone),
                    layout.device_window_index.data_ptr(),
                )
            )
            lengths.append(count + generated)
            positions.append(layout.next_position + generated - 1)
            refs.append(layout)
            self.batch_layouts.append((layout, generated))
        packed = torch.tensor(
            [(*entry, n, p) for entry, n, p in zip(entries, lengths, positions)],
            dtype=torch.int64,
        ).to(row_ids.device, non_blocking=True)
        self.rows[row_ids] = packed[:, :8]
        self.full_length_sum = sum(lengths)
        self.full_length_max = max(lengths, default=0)
        self.nonmonotone = any(
            layout is not None and not layout.positions_monotone
            for layout, _ in self.batch_layouts
        )
        return (
            torch.tensor(lengths, dtype=torch.int64),
            packed[:, 8].to(torch.int32),
            packed[:, 9],
            tuple(refs),
        )

    def window_lengths_cpu(self, window, batch_size, *, native_capacity=None):
        native_capacity = window + 1 if native_capacity is None else native_capacity
        key = (window, batch_size, native_capacity)
        cached = self._window_lengths.get(key)
        if cached is not None:
            return cached
        lengths = []
        for layout, generated in self.batch_layouts:
            if layout is None:
                lengths.append(min(generated, native_capacity))
            else:
                lower = layout.next_position + generated - 1 - window
                lengths.append(
                    min(window + 1, len(layout.positions)
                        - int(np.searchsorted(layout.sorted_positions, lower))
                        + min(generated, window + 1))
                )
        # Native decode graph padding uses seq_len=1; its outputs are discarded.
        result = torch.tensor(
            lengths + [1] * (batch_size - len(lengths)), dtype=torch.int64
        )
        self._window_lengths[key] = result
        return result

    def fits_graph(self, batch_size, full_capacity, *, window=None,
                   window_capacity=None, table=False, native_capacity=None):
        """Check fixed captured storage without reading any device metadata.

        All SWA rows, including overlapping positions, fit the native W bound.
        Smaller captured buffers use the cached O(batch * log(prompt)) count.
        Capacities are packed entries, or columns per row when table=True.
        """
        full = (self.full_length_max if table else
                self.full_length_sum + batch_size - len(self.batch_layouts))
        if full > full_capacity:
            return False
        if window_capacity is None:
            return True
        bound = window + 1 if table else batch_size * (window + 1)
        if bound <= window_capacity:
            return True
        lengths = self.window_lengths_cpu(window, batch_size, native_capacity=native_capacity)
        required = int(lengths.max()) if table else int(lengths.sum())
        return required <= window_capacity

    def fill(self, row_ids, lengths, indptr, output, *, starts=None, swa=False, window=-1, full_lengths=None):
        from sglang.kernels.ops.attention.context_page_table import (
            context_decode_indices,
        )

        translator = self.translator
        mapping, multiplier = None, 1
        if translator.is_translating:
            mapping = translator._swa_v2p_table if swa else translator._full_v2p_table
            multiplier = (
                translator._swa_page_multiplier
                if swa
                else translator._full_page_multiplier
            )
        elif swa:
            mapping = getattr(self.pool, "full_to_swa_index_mapping", None)
        context_decode_indices[(len(lengths),)](
            self.rows,
            translator.req_to_token,
            row_ids,
            lengths,
            indptr,
            output,
            starts,
            mapping,
            full_lengths,
            ROW_STRIDE=translator.req_to_token.stride(0),
            TRANSLATE=mapping is not None,
            MULTIPLIER=multiplier,
            HAS_START=starts is not None,
            WINDOW=window,
        )

    def fill_table(self, row_ids, seq_lens, output, *, window=None):
        """Fill an existing page-one native decode table without raw-row copies."""
        lengths, starts = seq_lens, None
        if window is not None:
            from sglang.kernels.ops.attention.context_page_table import context_window_lengths
            lengths = torch.empty_like(seq_lens)
            context_window_lengths[(len(seq_lens),)](self.rows, row_ids, seq_lens, lengths, window)
            starts = seq_lens - lengths
        indptr = torch.arange(len(seq_lens) + 1, device=seq_lens.device, dtype=torch.int32) * output.stride(0)
        self.fill(row_ids, lengths, indptr, output.view(-1), starts=starts, swa=window is not None,
                  window=window if window is not None else -1, full_lengths=seq_lens)
        return lengths

    def fill_window(self, row_ids, seq_lens, indptr, window, output, *, native_capacity=None):
        from sglang.kernels.ops.attention.context_page_table import (
            context_window_lengths,
        )

        bs = len(seq_lens)
        lengths = torch.empty_like(seq_lens)
        context_window_lengths[(bs,)](
            self.rows, row_ids, seq_lens, lengths, window,
            NATIVE_CAPACITY=-1 if native_capacity is None else native_capacity,
        )
        indptr = indptr[: bs + 1]
        indptr[1:] = lengths.cumsum(0)
        starts = seq_lens - lengths
        self.fill(row_ids, lengths, indptr, output, starts=starts, swa=True,
                  window=window, full_lengths=seq_lens)
        return indptr, output, lengths, starts
