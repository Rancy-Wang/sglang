"""Actual historical read-dependency closure, checked against a simple graph."""
import importlib
import random

import pytest
import torch
from test_insert_ir import all_reads, program

pytest_plugins = ("test_rules", "test_context_attention_plan")


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("repos", [False, True])
def test_random_holes_against_read_graph(context_modules, nested, repos):
    p = program(context_modules, nested=nested, repos=repos, width=3)
    module = importlib.import_module(context_modules[2].__package__ + ".recovery")
    rows = all_reads(context_modules, p)
    n = len(p.input_ids)
    rng = random.Random(20261103)
    for _ in range(100):
        matched = rng.randrange(n)
        resident = torch.tensor([rng.random() < .7 for _ in range(matched)], dtype=torch.bool)

        planned = set(range(matched, n))
        full = set()
        for q in range(n-1, -1, -1):
            if q < matched and (q in full and not resident[q]):
                planned.add(q)
            if q in planned:
                for raw, pos in rows[q][:-1]:
                    full.add(raw)
        result = module.plan_recovery(
            resident, p.visible_until, n, layout=p.layout)
        actual = {i for a,b in result.intervals for i in range(a,b)}
        assert actual == planned
        required = {i for i in (full | planned) if i < matched}
        assert set(result.required_prefix.nonzero().flatten().tolist()) == required
        assert result.matched_length == matched
        expected_reusable = resident & ~torch.tensor(
            [i in planned for i in range(matched)], dtype=torch.bool
        )
        assert torch.equal(result.reusable_prefix, expected_reusable)


def test_warm_summary_never_recomputes_retained_suffix(context_modules):
    p = program(context_modules)
    module = importlib.import_module(context_modules[2].__package__ + ".recovery")
    resident = torch.tensor([True, False, False, False, False, False, True, True, True])
    result = module.plan_recovery(resident, p.visible_until, len(p.input_ids), layout=p.layout)
    assert result.intervals == ((9,11),)
    assert result.required_prefix.nonzero().flatten().tolist() == [0,6,7,8]


@pytest.mark.parametrize("duplicate_only", [False, True])
def test_decode_capacity_uses_logical_position_counts(context_modules, attention_plan, duplicate_only, monkeypatch):
    import sys
    from types import SimpleNamespace
    occ = importlib.import_module(context_modules[2].__package__ + ".occurrence")
    monkeypatch.setitem(sys.modules, "sglang.srt.context_system.occurrence", occ)
    positions = ([0] + list(range(1, 513)) * 2 if not duplicate_only else [0] + [512] * 1024)
    layout = SimpleNamespace(keep_mask=torch.ones(1025, dtype=torch.bool),
                             positions=torch.tensor(positions, dtype=torch.int32),
                             logical_order=torch.arange(1025, dtype=torch.int32), next_position=513)
    view = occ.ContextDecodeLayout.from_layout(layout, "cpu")
    assert not view.positions_monotone
    table = torch.zeros((5, 2048), dtype=torch.int32)
    registry = attention_plan.ContextDecodeRegistry(SimpleNamespace(
        page_size=1, defer_read_translate=False, req_to_token=table), SimpleNamespace())
    req = SimpleNamespace(context_program=object(), context_decode_layout=view)
    registry.bind_batch([req]*4, [1026]*4, torch.arange(4))
    expected = 129
    assert registry.window_lengths_cpu(128, 4).tolist() == [expected]*4
    assert registry.fits_graph(4, 8192, window=128, window_capacity=516)
    assert registry.fits_graph(4, 8192, window=128, window_capacity=4*expected)
    assert not registry.fits_graph(4, 4096)
    assert registry.fits_graph(4, 2048, window=128, window_capacity=129, table=True)
    assert not registry.fits_graph(4, 2048, window=128, window_capacity=128, table=True)
    # A regular repositioned summary retains the constant-time graph path.
    layout.positions = torch.arange(1025, dtype=torch.int32)
    layout.next_position = 1025
    req.context_decode_layout = occ.ContextDecodeLayout.from_layout(layout, "cpu")
    registry.bind_batch([req], [1026], torch.tensor([0]))
    assert registry.fits_graph(4, 8192, window=128, window_capacity=516)
    assert registry._window_lengths == {}  # No per-query search in the usual case.
    assert registry.window_lengths_cpu(128, 4).tolist() == [129, 1, 1, 1]


def test_post_reposition_shared_hole_keeps_correct_versions(context_modules):
    p = program(context_modules, nested=True, repos=True, width=7)
    module = importlib.import_module(context_modules[2].__package__ + '.recovery')
    n = len(p.input_ids)
    matched = n - 1
    resident = p.layout.keep_mask[:matched].clone()
    resident[-1] = False
    rewind = resident & (p.layout.positions[:matched] != p.layout.birth_positions[:matched])
    assert rewind.any()
    result = module.plan_recovery(
        resident, p.visible_until, n, rewind, layout=p.layout,
    )
    # Both the missing query and its successor are after the final R. Every
    # cached Full prefix already has the exact positions these queries need.
    assert result.intervals == ((matched-1, n),)


def test_rotated_source_versions_follow_selected_queries(context_modules):
    p = program(context_modules, nested=True, repos=True, width=4)
    module = importlib.import_module(context_modules[2].__package__ + '.recovery')
    rows = all_reads(context_modules, p)
    n = len(p.input_ids)
    matched = n - 1
    resident = p.layout.keep_mask[:matched].clone()
    stored = p.layout.positions[:matched]
    rewind = resident & (stored != p.layout.birth_positions[:matched])
    rng = random.Random(81103)
    for _ in range(50):
        present = resident & torch.tensor([rng.random() > .15 for _ in range(matched)])
        planned, full = set(range(matched, n)), {}
        for q in range(n-1, -1, -1):
            if q < matched:
                versions = full.get(q, set())
                if versions and (not present[q] or (rewind[q] and any(pos != stored[q] for pos in versions))):
                    planned.add(q)
            if q in planned:
                for raw, pos in rows[q][:-1]:
                    full.setdefault(raw, set()).add(pos)
        result = module.plan_recovery(
            present, p.visible_until, n, rewind, layout=p.layout, source_positions=stored,
        )
        assert {q for a, b in result.intervals for q in range(a, b)} == planned


def test_retrigger_rotates_future_versions_without_rewinding_retained_suffix(context_modules):
    p = program(context_modules, repos=True, width=7)
    module = importlib.import_module(context_modules[2].__package__ + '.recovery')
    matched, n = 63, len(p.input_ids)
    stored = p.layout.birth_positions[:matched].clone()
    stored[21:28] = torch.arange(7, 14, dtype=torch.int32)  # source's first R
    resident = torch.ones(matched, dtype=torch.bool)
    resident[7:21] = False  # the source has completed D(1,2), R, and A(4..8)
    resident[-1] = False  # only the final old-assistant token requires repair
    rewind = resident & (stored != p.layout.birth_positions[:matched])
    for incompatible in (None, stored != p.layout.positions[:matched]):
        result = module.plan_recovery(
            resident, p.visible_until, n, rewind, incompatible,
            layout=p.layout, source_positions=stored,
        )
        assert result.intervals == ((matched-1, n),)
        assert result.reusable_prefix[42:62].all()


def test_window_index_matches_independent_filter_and_tail(context_modules):
    module = importlib.import_module(context_modules[2].__package__ + ".window")
    rng = random.Random(61103)
    for _ in range(300):
        positions = [rng.randrange(40) for _ in range(rng.randrange(200))]
        index = module.LogicalSWAWindowIndex(positions)
        for capacity in (0, 1, 3, 17, 129):
            lower = rng.randrange(-5, 45)
            expected = [i for i, position in enumerate(positions) if position >= lower]
            expected = expected[-capacity:] if capacity else []
            assert index.tail(lower, capacity).tolist() == expected


def test_window_candidate_can_reenter_after_later_keys_expire(context_modules):
    module = importlib.import_module(context_modules[2].__package__ + ".window")
    index = module.LogicalSWAWindowIndex([3, 1, 1])
    # W=3, first query@3 selects B,C,Q; next query@4 selects A,Q,Q.
    rows = list(index.prefix_reads(3, 20, 3))
    assert [(i, row.tolist()) for i, row in rows] == [(0, [1, 2]), (1, [0])]


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("repos", [False, True])
def test_reverse_reader_intervals_are_future(context_modules, nested, repos, monkeypatch):
    from types import SimpleNamespace

    module = importlib.import_module(context_modules[2].__package__ + ".recovery")
    for width in (1, 3, 5):
        p = program(context_modules, nested=nested, repos=repos, width=width)
        n = len(p.input_ids)
        view = module._insert_window(p.layout, p.visible_until)
        raw = view.occurrence_raw_tokens.numpy()
        keys = view.segment_key_occurrences.numpy()
        offsets = view.segment_key_offsets.numpy()
        for a, b, x, y in zip(
            view.segment_query_starts.numpy(),
            view.segment_query_ends.numpy(),
            offsets[:-1],
            offsets[1:],
        ):
            a, b = int(a), int(b)
            assert 0 <= a < b <= n
            for occ_id in keys[x : y - (b - a)]:
                source = int(raw[occ_id])
                assert 0 <= source < a < b <= n
            for source in range(a, b):
                if source + 1 < b:
                    assert 0 <= source < source + 1 < b <= n

    if nested and repos:
        p = program(context_modules, nested=True, repos=True, width=1)
        n = len(p.input_ids)
        matched = n - 1
        resident = torch.zeros(matched, dtype=torch.bool)
        real_window = module._insert_window(p.layout, p.visible_until)
        bad_keys = real_window.segment_key_occurrences.clone()
        target_seg = next(
            idx
            for idx in range(len(real_window.segment_query_starts))
            if (
                int(real_window.segment_key_offsets[idx + 1])
                - int(real_window.segment_key_offsets[idx])
            )
            > (
                int(real_window.segment_query_ends[idx])
                - int(real_window.segment_query_starts[idx])
            )
        )
        a_seg = int(real_window.segment_query_starts[target_seg])
        x_seg = int(real_window.segment_key_offsets[target_seg])
        # Inject an occurrence whose raw token equals segment query start a_seg.
        bad_occ = int(
            (real_window.occurrence_raw_tokens == a_seg).nonzero().flatten()[0]
        )
        bad_keys[x_seg] = bad_occ
        broken = SimpleNamespace(
            occurrence_raw_tokens=real_window.occurrence_raw_tokens,
            occurrence_positions=real_window.occurrence_positions,
            segment_key_occurrences=bad_keys,
            segment_key_offsets=real_window.segment_key_offsets,
            segment_query_starts=real_window.segment_query_starts,
            segment_query_ends=real_window.segment_query_ends,
        )
        monkeypatch.setattr(module, "_insert_window", lambda *args, **kwargs: broken)
        with pytest.raises(RuntimeError, match="strictly after its source"):
            module._plan_insert_recovery(resident, p.visible_until, p.layout, None, None, None)


def _oracle_insert_recovery(rows, matched, n, resident, rewind, incompatible, stored_positions):
    planned = set(range(matched, n))
    needed_sources = set()
    hist_versions = {}
    for q in range(n - 1, -1, -1):
        if q < matched and q in needed_sources:
            versions = hist_versions.get(q, set())
            version_mismatch = (bool(rewind[q]) or bool(incompatible[q])) and any(
                pos != int(stored_positions[q]) for pos in versions
            )
            if not bool(resident[q]) or version_mismatch:
                planned.add(q)
        if q in planned:
            for raw_tok, pos in rows[q][:-1]:
                needed_sources.add(raw_tok)
                if q < matched:
                    hist_versions.setdefault(raw_tok, set()).add(pos)
    intervals = []
    start = None
    for idx in range(n):
        if idx in planned:
            if start is None:
                start = idx
        elif start is not None:
            intervals.append((start, idx))
            start = None
    if start is not None:
        intervals.append((start, n))
    required = {i for i in needed_sources if i < matched}
    reusable = [bool(resident[i]) and i not in planned for i in range(matched)]
    return tuple(intervals), required, reusable


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("repos", [False, True])
def test_recovery_closure_matches_independent_oracle(context_modules, nested, repos):
    p = program(context_modules, nested=nested, repos=repos, width=4)
    module = importlib.import_module(context_modules[2].__package__ + ".recovery")
    rows = all_reads(context_modules, p)
    n = len(p.input_ids)
    rng = random.Random(20261203 + (1 if nested else 0) + (2 if repos else 0))

    cases = [0, 1, 2, n // 2, n - 2, n - 1]
    cases.extend(rng.randrange(n) for _ in range(40))
    for step, matched in enumerate(cases):
        if matched == 0:
            resident = torch.zeros(0, dtype=torch.bool)
            result = module._plan_insert_recovery(resident, p.visible_until, p.layout, None, None, None)
            assert result.intervals == ((0, n),)
            assert result.matched_length == 0
            assert result.required_prefix.numel() == 0
            assert result.reusable_prefix.numel() == 0
            continue

        resident = torch.tensor(
            [rng.random() < 0.65 for _ in range(matched)], dtype=torch.bool
        )
        rewind = torch.tensor(
            [rng.random() < 0.3 for _ in range(matched)], dtype=torch.bool
        )
        incompatible = torch.tensor(
            [rng.random() < 0.25 for _ in range(matched)], dtype=torch.bool
        )
        mode = step % 4
        if mode == 0:
            source_positions = None
            stored = p.layout.positions[:matched]
        elif mode == 1:
            source_positions = p.layout.birth_positions[:matched].clone()
            stored = source_positions
        elif mode == 2:
            source_positions = p.layout.positions[:matched].clone()
            stored = source_positions
        else:
            source_positions = torch.where(
                torch.tensor([rng.random() < 0.5 for _ in range(matched)], dtype=torch.bool),
                p.layout.birth_positions[:matched],
                p.layout.positions[:matched],
            )
            stored = source_positions

        expected_intervals, expected_req, expected_reusable = _oracle_insert_recovery(
            rows, matched, n, resident, rewind, incompatible, stored
        )
        result = module._plan_insert_recovery(
            resident,
            p.visible_until,
            p.layout,
            rewind,
            incompatible,
            source_positions,
        )
        assert result.intervals == expected_intervals
        assert result.matched_length == matched
        assert set(result.required_prefix.nonzero().flatten().tolist()) == expected_req
        assert result.reusable_prefix.tolist() == expected_reusable
