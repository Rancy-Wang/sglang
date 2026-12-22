"""Raw-history overflow: request ownership, model-position bounds and GPU IO."""

from types import SimpleNamespace

import pytest
import torch
from test_ir import ROOT, load_file

storage = load_file(
    "context_raw_storage", ROOT / "python/sglang/srt/context_system/request_storage.py"
)


@pytest.mark.parametrize("length, expected", [(4, 1), (5, 1), (6, 6), (8, 6)])
def test_publication_waits_for_on_path_drop_and_deferred_active_copy(length, expected):
    # Hole 1 needs token 5's Drop; hole 3 needs token 4's Drop. Cutting at
    # hole 3 must not leave hole 1 unproven. Hole 6 is a deferred active copy.
    req = SimpleNamespace(
        context_state=SimpleNamespace(terminal_rows=torch.tensor([0, -1, 1, -1, 2, 3, -1, 4])),
        context_recompute_program=None,
        context_program=SimpleNamespace(
            layout=SimpleNamespace(keep_mask=torch.tensor([1, 0, 1, 0, 1, 1, 1, 1], dtype=torch.bool)),
            visible_until=torch.tensor([9, 5, 9, 4, 9, 9, 9, 9]),
        ),
    )
    assert storage.context_publish_length(req, length) == expected


def test_retry_self_pin_reports_capacity_without_discarding_match(compiler):
    from test_ir import args
    from test_occurrence_ownership import expiry_for

    occurrence = load_file(
        "context_pressure_occurrence",
        ROOT / "python/sglang/srt/context_system/occurrence.py",
    )
    n, start, capacity = 100, 99, 180
    drops = {40: [(0, 20)]}
    # Reposition after the matched prefix: source KV is at the same birth
    # positions, so recovery does not replace this valid Retry by recomputation.
    layout = compiler(*args(list(range(n)), drops, [98]))
    expiry = expiry_for(n, drops)

    def demand(begin, exact):
        window = occurrence.compile_occurrence_window(
            layout, expiry, layout.positions, query_start=begin, query_end=n
        )
        plan = occurrence.plan_occurrence_materialization(
            window, torch.arange(begin, dtype=torch.int32),
            torch.ones(begin, dtype=torch.bool), torch.zeros(begin, dtype=torch.bool),
            torch.zeros(begin, dtype=torch.bool), torch.ones(n, dtype=torch.bool),
            query_start=begin, query_end=n, exact_prefix_len=exact,
        )
        return n - begin + plan.extra_page_count + 4 + 1

    req = SimpleNamespace(
        context_prefill_started=False, context_recovery_source=None,
        prefix_indices=torch.arange(start), context_resident=None,
        context_force_miss=False, context_admission_error=None,
    )
    needed = demand(start, 20)
    assert needed == 85 and needed >= capacity - start
    # The same available pages with a larger physical pool can be explained by
    # other live requests; do not throw away a reusable match in that case.
    storage.handle_prefill_capacity_pressure(req, 256, needed)
    assert not req.context_force_miss and req.context_admission_error is None
    storage.handle_prefill_capacity_pressure(req, capacity, needed)
    assert not req.context_force_miss
    assert "retains 99 required cached" in req.context_admission_error
    req.context_admission_error = None
    # Cold full prefill also exceeds this pool, but native chunking plus
    # Drop-aware release makes progress with the same occurrence semantics.
    state = occurrence.OccurrenceState.from_match(
        torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
        exact_prefix_len=0,
    )
    peaks = []
    for begin, end in ((0, 64), (64, n)):
        window = occurrence.compile_occurrence_window(
            layout, expiry, layout.positions, query_start=begin, query_end=end
        )
        keep = torch.ones(end, dtype=torch.bool)
        keep[:begin] = (state.canonical_rows >= 0) | (state.terminal_rows >= 0)
        plan = state.plan(window, keep)
        peaks.append(state.live_slot_count + end - begin + plan.extra_page_count)
        advance = state.advance(
            window, plan, torch.arange(1000 + begin, 1000 + end),
            torch.arange(2000 + begin, 2000 + begin + plan.extra_page_count), expiry,
        )
        state = advance.state
        state = state.publish(state.terminal_slots())
        state = state.drop_borrowed_raw(expiry[:end] <= end)
    assert peaks == [108, 159] and max(peaks) + 4 + 1 < capacity
    cold_needed = 1 + 4 + 1
    req.prefix_indices = req.prefix_indices[:0]
    storage.handle_prefill_capacity_pressure(req, capacity, cold_needed)
    assert req.context_admission_error is None
    storage.handle_prefill_capacity_pressure(req, cold_needed, cold_needed)
    assert "retains 0 required cached" in storage.prefill_capacity_error(req, cold_needed)


pytest_plugins = ("test_ir",)


def test_future_reservation_with_incremental_terminal_publication(compiler, monkeypatch):
    import sys
    import types
    from test_ir import args
    from test_occurrence_ownership import expiry_for

    package = types.ModuleType("context_capacity_test")
    package.__path__ = [str(ROOT / "python/sglang/srt/context_system")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    capacity = load_file(
        "context_capacity_test.request_storage",
        ROOT / "python/sglang/srt/context_system/request_storage.py",
    )
    from context_capacity_test.occurrence import OccurrenceState, compile_occurrence_window

    n, pool = 128, 160
    drops = {24: [(4, 12)], 56: [(16, 36)]}
    layout = compiler(*args(list(range(n)), drops, [23, 55]))
    expiry = expiry_for(n, drops)
    req = SimpleNamespace(
        context_program=SimpleNamespace(layout=layout, visible_until=expiry),
        context_recompute_program=None, context_recovery_plan=None,
        context_recovery_source=None, context_source_positions=None,
        context_exact_prefix_len=0, prefix_indices=[], output_ids=[],
        sampling_params=SimpleNamespace(max_new_tokens=4),
    )
    state = OccurrenceState.from_match(
        torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
        exact_prefix_len=0,
    )
    start, serial = 0, 1
    while start < n:
        length = min(64, n - start)
        while length:
            end = start + length
            window = compile_occurrence_window(
                layout, expiry, layout.positions, query_start=start, query_end=end,
            )
            plan = state.plan(window, state.prefill_terminal_keep(layout, end))
            req.context_window_plan = window, plan
            progress = capacity.prefill_progress_reserve(req, end)
            current = length + plan.extra_page_count
            if state.live_slot_count + max(current, progress) + 1 < pool:
                break
            length //= 2
        assert length, "An admitted request must retain singleton forward progress"
        if start == 0:
            assert current < progress  # This chunk alone understates admission.
        step = state.advance(
            window, plan, torch.arange(serial, serial + length),
            torch.arange(serial + length, serial + current), expiry,
        )
        assert not set(step.retired_slots.tolist()) & set(step.state.slots.tolist())
        # Commit all new KV before releasing request references to Drop candidates.
        assert (step.state.terminal_rows[start:end] >= 0).all()
        state = step.state.publish(step.state.terminal_slots())
        state = state.drop_borrowed_raw(expiry[:end] < end)
        start, serial = end, serial + current
    assert torch.equal(state.terminal_rows >= 0, layout.keep_mask)


def test_prefill_and_decode_peaks_do_not_coexist(compiler, monkeypatch):
    import sys
    import types
    from test_ir import args
    from test_occurrence_ownership import expiry_for
    package = types.ModuleType("context_phase_capacity_test")
    package.__path__ = [str(ROOT / "python/sglang/srt/context_system")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    capacity = load_file(
        "context_phase_capacity_test.request_storage",
        ROOT / "python/sglang/srt/context_system/request_storage.py",
    )
    from context_phase_capacity_test.occurrence import OccurrenceState, compile_occurrence_window
    drops = {96: [(0, 80)]}
    layout = compiler(*args(list(range(128)), drops, []))
    expiry = expiry_for(128, drops)
    state = OccurrenceState.from_match(torch.empty(0,dtype=torch.int64),
                                      torch.empty(0,dtype=torch.int32),exact_prefix_len=0)
    window = compile_occurrence_window(layout,expiry,layout.positions,query_start=0,query_end=1)
    plan = state.plan(window,state.prefill_terminal_keep(layout,1,expiry))
    req = SimpleNamespace(context_program=SimpleNamespace(layout=layout,visible_until=expiry),
                          context_recompute_program=None,context_recovery_plan=None,
                          context_recovery_source=None,context_source_positions=None,
                          context_exact_prefix_len=0,prefix_indices=[],output_ids=[],
                          context_window_plan=(window,plan),
                          sampling_params=SimpleNamespace(max_new_tokens=4))
    small = capacity.prefill_progress_reserve(req,1)
    req.sampling_params.max_new_tokens = 40
    assert capacity.prefill_progress_reserve(req,1) == small == 96
    req.sampling_params.max_new_tokens = 80
    assert capacity.prefill_progress_reserve(req,1) == 130


def test_source_lease_releases_only_after_last_borrowed_read_and_gap():
    state = SimpleNamespace(
        canonical_rows=torch.tensor([0, 1]), terminal_rows=torch.tensor([-1, 1]),
        owned=torch.tensor([False, False]),
    )
    req = SimpleNamespace(context_state=state, context_recovery_plan=None)
    assert storage.needs_context_source_lease(req)
    state.owned[0] = True  # Recomputed birth no longer borrows the old branch.
    assert not storage.needs_context_source_lease(req)
    req.context_recovery_plan = SimpleNamespace(
        reusable_prefix=torch.tensor([False, False, True]),
    )
    assert storage.needs_context_source_lease(req)
    req.context_recovery_plan.reusable_prefix[2] = False
    assert not storage.needs_context_source_lease(req)


def test_continuation_capacity_includes_future_terminal_copies(compiler):
    from test_ir import args
    from test_occurrence_ownership import expiry_for

    occurrence = load_file(
        "context_continuation_occurrence",
        ROOT / "python/sglang/srt/context_system/occurrence.py",
    )
    n, capacity = 100, 110
    drops = {80: [(0, 40)]}
    layout = compiler(*args(list(range(n)), drops, [98]))
    expiry = expiry_for(n, drops)
    state = occurrence.OccurrenceState.from_match(
        torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32),
        exact_prefix_len=0,
    )
    start, serial = 0, 1
    while start < n:
        length = min(32, n - start)
        while length:
            end = start + length
            window = occurrence.compile_occurrence_window(
                layout, expiry, layout.positions, query_start=start, query_end=end
            )
            keep = torch.ones(end, dtype=torch.bool)
            keep[:start] = (state.canonical_rows >= 0) | (state.terminal_rows >= 0)
            plan = state.plan(window, keep)
            needed = length + plan.extra_page_count + 1 + int(end == n)
            if state.live_slot_count + needed < capacity:
                break
            length //= 2
        if not length:
            break
        query = torch.arange(serial, serial + length)
        serial += length
        extra = torch.arange(serial, serial + plan.extra_page_count)
        serial += len(extra)
        state = state.advance(window, plan, query, extra, expiry).state
        state = state.publish(state.terminal_slots())
        state = state.drop_borrowed_raw(expiry[:end] <= end)
        start = end

    assert (start, state.live_slot_count, needed) == (74, 108, 3)
    req = SimpleNamespace(
        context_prefill_started=True, context_state=state,
        context_admission_error=None,
    )
    storage.handle_prefill_capacity_pressure(req, 256, needed)
    assert req.context_admission_error is None  # other live requests can finish
    storage.handle_prefill_capacity_pressure(req, capacity, needed)
    assert "retains 108" in storage.prefill_capacity_error(req, capacity)


def test_prefill_capacity_uses_actual_queries_and_invalidates_on_retry():
    # Drop 0:7 before q8: final active=3, but cold q7 must read eight keys.
    program = SimpleNamespace(
        visible_until=torch.tensor([8] * 7 + [100] * 3, dtype=torch.int32)
    )
    req = SimpleNamespace(
        context_program=program,
        context_recompute_program=None,
        context_recovery_plan=SimpleNamespace(intervals=((0, 10),)),
    )
    assert "at least 8" in storage.prefill_capacity_error(req, 6)
    assert storage.prefill_capacity_error(req, 8) is None
    # Same request can get a better cache match while waiting. Do not reject
    # historical queries which will never run, including gaps between repairs.
    req.context_recovery_plan.intervals = ((1, 2), (8, 10))
    assert storage.prefill_capacity_error(req, 3) is None
    assert "at least 3" in storage.prefill_capacity_error(req, 2)
    # A new recompute program after retraction must invalidate the old peak.
    req.context_recompute_program = SimpleNamespace(
        visible_until=torch.full((10,), 100, dtype=torch.int32)
    )
    assert "at least 10" in storage.prefill_capacity_error(req, 6)


def pool_and_request(device="cpu"):
    pool = SimpleNamespace(
        req_to_token=torch.zeros((3, 16), dtype=torch.int32, device=device),
        device=device,
    )
    req = SimpleNamespace(
        context_program=object(),
        origin_input_ids=list(range(40)),
        sampling_params=SimpleNamespace(max_new_tokens=8),
        kv=SimpleNamespace(req_pool_idx=1),
    )
    return pool, req


def test_overflow_ownership_decode_reserve_and_slot_reuse():
    pool, req = pool_and_request()
    original = pool.req_to_token.data_ptr()
    storage.prepare_request_row(pool, req)
    row = storage.request_row(pool, 1)
    assert len(row) == 52 and pool.req_to_token.data_ptr() == original
    storage.prepare_request_row(pool, req)
    assert storage.request_row(pool, 1) is row
    storage.write_request_slots(pool, (1, slice(35, 40)), torch.arange(5))
    storage.write_request_slots(
        pool, (torch.tensor([1, 2]), torch.tensor([40, 3])), torch.tensor([55, 66])
    )
    assert row[35:41].tolist() == [0, 1, 2, 3, 4, 55]
    assert pool.req_to_token[2, 3] == 66
    assert pool.req_to_token[1].count_nonzero() == 0
    storage.release_request_row(pool, 1)
    assert storage.row_pointers(pool) is None
    assert storage.request_row(pool, 1).data_ptr() == pool.req_to_token[1].data_ptr()
    req.context_program = None
    storage.prepare_request_row(pool, req)
    assert not pool._context_rows


def test_positions_validate_intermediate_rope_not_raw_history():
    # Raw length 40, every real materialization below model limit 24.
    layout = SimpleNamespace(
        birth_positions=torch.arange(40) % 20,
        transition_old_positions=torch.tensor([19]),
        transition_new_positions=torch.tensor([3]),
        positions=torch.arange(40) % 20,
        keep_mask=torch.arange(40) >= 20,
        next_position=20,
    )
    program = SimpleNamespace(layout=layout)
    assert storage.validate_positions(program, 24) == 20
    layout.transition_old_positions[0] = 24
    with pytest.raises(ValueError, match="execution position"):
        storage.validate_positions(program, 24)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_overflow_fused_prefix_decode_scatter_and_graph_gather():
    from sglang.kernels.ops.memory.common import write_req_to_token_pool_triton
    from sglang.srt.layers.attention.context_backend import ContextDecodeRegistry
    from test_context_decode import layout

    pool, req = pool_and_request("cuda")
    storage.prepare_request_row(pool, req)
    prefix = torch.arange(100, 130, dtype=torch.int64, device="cuda")
    out = torch.arange(130, 140, dtype=torch.int64, device="cuda")
    rows = torch.tensor([1], device="cuda")
    pointers = torch.tensor([prefix.data_ptr()], dtype=torch.uint64, device="cuda")
    lens = [torch.tensor([v], device="cuda") for v in (30, 40, 10)]
    write_req_to_token_pool_triton[(1,)](
        pool.req_to_token, rows, pointers, *lens, out, 16, storage.row_pointers(pool)
    )
    storage.write_request_slots(
        pool,
        (rows, torch.tensor([40], device="cuda")),
        torch.tensor([140], dtype=torch.int32, device="cuda"),
    )
    torch.testing.assert_close(
        storage.request_row(pool, 1)[:41],
        torch.arange(100, 141, device="cuda", dtype=torch.int32),
    )
    view, program = layout([0, 31, 39], [0, 1, 2], 40, 3, "cuda")
    req.context_program = SimpleNamespace(layout=program)
    req.context_decode_layout = view
    translator = SimpleNamespace(
        page_size=1,
        defer_read_translate=False,
        req_to_token=pool.req_to_token,
        is_translating=False,
    )
    registry = ContextDecodeRegistry(translator, SimpleNamespace(), pool)
    _, lengths, _, refs = registry.bind_batch([req], [41], rows)
    indptr = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    output = torch.empty(4, device="cuda", dtype=torch.int64)
    registry.fill(rows, lengths, indptr, output)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        registry.fill(rows, lengths, indptr, output)
    graph.replay()
    assert output.tolist() == [100, 131, 139, 140]
    assert pool.req_to_token[1].count_nonzero() == 0
    # Reuse the same slot for native input without stale pointer reads.
    storage.release_request_row(pool, 1)
    pool.req_to_token[1, :4] = torch.tensor([7, 8, 9, 10], device="cuda")
    req.context_program = None
    registry.bind_batch([req], [4], rows)
    graph.replay()
    assert output.tolist() == [7, 8, 9, 10]


@pytest.mark.parametrize("decode", [False, True])
def test_native_pool_lazily_routes_overflow_and_restores_reused_rows(decode):
    import sys
    from array import array
    from unittest.mock import patch

    if sys.platform != "linux":
        pytest.skip("native SRT runtime requires Linux")
    from sglang.srt.disaggregation import decode as decode_module
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache import memory_pool
    from sglang.srt.sampling.sampling_params import SamplingParams

    module = decode_module if decode else memory_pool
    cls = module.DecodeReqToTokenPool if decode else module.ReqToTokenPool
    pool = cls(size=2, max_context_len=16, device="cpu", enable_memory_saver=False,
               **({"pre_alloc_size": 1} if decode else {}))
    req = Req("ordinary", "", array("q", [1, 2, 3]), SamplingParams(max_new_tokens=4))
    original = pool.req_to_token.data_ptr()
    with (
        patch.object(module, "prepare_request_row", side_effect=AssertionError("ordinary prepare")),
        patch.object(module, "write_request_slots", side_effect=AssertionError("ordinary scatter")),
        patch.object(module, "release_request_row", side_effect=AssertionError("ordinary release")),
    ):
        index = pool.alloc([req])[0]
        pool.write((index, slice(0, 3)), torch.tensor([7, 8, 9]))
        assert storage.request_row(pool, index)[:3].tolist() == [7, 8, 9]
        pool.free(req)
        pool.clear()
    assert pool._context_rows is None and storage.row_pointers(pool) is None

    req.context_program = object()
    req.origin_input_ids = array("q", range(40))
    index = pool.alloc([req])[0]
    pool.write((index, slice(35, 38)), torch.tensor([11, 12, 13]))
    assert storage.request_row(pool, index)[35:38].tolist() == [11, 12, 13]
    assert pool.req_to_token.data_ptr() == original
    pool.clear()
    assert not pool._context_rows and storage.row_pointers(pool) is None
    assert pool._context_row_pointers[index].item() == pool.req_to_token[index].data_ptr()
    req.kv.req_pool_idx = None
    req.context_program = None
    reused = pool.alloc([req])[0]
    pool.write((reused, 0), 77)
    assert storage.request_row(pool, reused)[0] == 77
    pool.free(req)


def test_exact_drop_progress_matches_all_candidate_windows(compiler, monkeypatch):
    """Exercise the unoptimized ownership and reserve code as a numeric oracle."""
    import random
    import sys
    import types
    from dataclasses import replace

    from test_ir import args
    from test_occurrence_ownership import expiry_for

    package = types.ModuleType("drop_differential")
    package.__path__ = [str(ROOT / "python/sglang/srt/context_system")]
    monkeypatch.setitem(sys.modules, package.__name__, package)
    from drop_differential import occurrence, recovery, request_storage as capacity

    rng = random.Random(20261219)
    sparse = 0
    for case in range(1000):
        n = rng.randint(4, 32)
        drops = {}
        for boundary in sorted(rng.sample(range(1, n + 1), rng.randint(1, min(8, n)))):
            a = rng.randrange(boundary)
            drops[boundary] = [(a, rng.randint(a + 1, boundary))]
        layout = compiler(*args(list(range(n)), drops, []))
        expiry = expiry_for(n, drops)
        matched = 0 if case % 4 == 0 else rng.randrange(n)
        resident = torch.tensor(
            [rng.random() > 0.35 for _ in range(matched)], dtype=torch.bool
        )
        rec = recovery.plan_recovery(resident, expiry, n)
        sparse += len(rec.intervals) > 1
        start, limit = rec.intervals[0]
        slots = torch.arange(matched, dtype=torch.int64) + 1
        slots[~resident] = -1
        positions = layout.positions[:matched]
        req = SimpleNamespace(
            context_program=SimpleNamespace(layout=layout, visible_until=expiry),
            context_prefill_started=False, context_state=None, context_staged=False,
            context_recompute_program=None, context_source_lease=None,
            context_transfer_progress=None, retracted_stain=False,
            context_recovery_plan=rec, context_exact_prefix_len=matched,
            context_recovery_source=(slots, positions, resident, matched)
            if start < matched else None,
            context_source_positions=positions[:start], context_resident=resident[:start],
            prefix_indices=slots[:start], full_untruncated_fill_ids=range(n),
            output_ids=[], sampling_params=SimpleNamespace(max_new_tokens=rng.randint(1, 64)),
            _context_drop_progress=None,
        )
        demand = capacity.exact_drop_progress(req)
        assert demand is not None
        if case == 0:
            for field, value in (
                ("context_staged", True), ("context_prefill_started", True),
                ("context_source_lease", object()), ("context_transfer_progress", object()),
                ("context_state", object()), ("context_recompute_program", object()),
                ("retracted_stain", True), ("output_ids", [1]),
            ):
                with monkeypatch.context() as patch:
                    patch.setattr(req, field, value)
                    assert capacity.exact_drop_progress(req) is None
            with monkeypatch.context() as patch:
                patch.setattr(req, "context_program", SimpleNamespace(
                    layout=replace(layout, cache_policy=2), visible_until=expiry,
                ))
                assert capacity.exact_drop_progress(req) is None
        req.context_recovery_plan = replace(rec)
        assert capacity.exact_drop_progress(req) is demand
        state = occurrence.OccurrenceState.from_match(
            slots[:start], positions[:start], exact_prefix_len=start,
            resident=resident[:start],
        )
        expected, actual = [], []
        for end in range(start + 1, limit + 1):
            window = occurrence.compile_occurrence_window(
                layout, expiry, layout.positions, query_start=start, query_end=end,
            )
            plan = state.plan(window, state.prefill_terminal_keep(layout, end, expiry))
            assert plan.extra_page_count == 0
            req.context_window_plan = window, plan
            expected.append(capacity.prefill_progress_reserve(req, end))
            req.context_window_plan = None
            actual.append(capacity.prefill_progress_reserve(req, end, drop=demand))
        assert actual == expected == sorted(expected), (case, drops, rec.intervals)

        # Compare full/guard, selected length and future debit including exact
        # equality at the strict total and inclusive current capacity limits.
        output = req.sampling_params.max_new_tokens
        total = rng.choice(expected) + rng.choice((0, 1, 2))
        current = rng.randint(1, limit - start + 2)

        def select(values, prune):
            length = len(values)
            if prune and (values[0] + 1 >= total or current < 2):
                length = 1
            while length:
                decode = output if start + length == n else 0
                full = max(length + decode, values[length - 1]) + 1
                if full < total and length + 1 <= current:
                    return length, full, full - length - decode - 1
                length //= 2
            return 0, full, 0

        assert select(actual, True) == select(expected, False)
        req.sampling_params.max_new_tokens += 100
        future_final = sum(
            int(expiry[i]) >= n
            for a, b in rec.intervals[1:] for i in range(a, b)
        )
        assert demand.reserve(limit, output + 101) == limit - start + future_final + output + 101
        if matched:
            req.context_exact_prefix_len -= 1
            assert capacity.exact_drop_progress(req) is None
            req.context_exact_prefix_len = matched
            if start < matched:
                req.context_recovery_source = (slots, positions + 1, resident, matched)
            else:
                req.context_source_positions = positions + 1
            assert capacity.exact_drop_progress(req) is None
    assert sparse > 100


def test_recovery_runs_match_token_scan():
    import numpy as np

    recovery = load_file(
        "context_run_recovery", ROOT / "python/sglang/srt/context_system/recovery.py"
    )
    rng = np.random.default_rng(20261222)
    for trial in range(2000):
        n = int(rng.integers(1, 257))
        m = int(rng.integers(n))
        present, rewind, incompatible = rng.random((3, m)) < 0.5
        expiry = rng.integers(np.arange(n) + 1, n + 2, dtype=np.int32)
        # Repeated runs, equality at the suffix boundary, crossing lifetimes,
        # and rewind-only suffix demand alongside isolated repair seeds.
        if trial % 2:
            for start in range(0, m, 13):
                stop = min(m, start + 13)
                expiry[start:stop] = rng.choice([stop, m, n, 2**31 - 1])
        if trial % 5 == 0:
            present[:] = True
            incompatible[:] = False
            if m and trial % 10:
                present[m // 2] = False
                expiry[m // 2] = n
        elif trial % 7 == 0:
            present[:] = False

        # Original per-token reverse closure, including strict expiry and the
        # historical-only rewind gate. Compute the read mask independently.
        needed = np.arange(n) >= m
        earliest = m
        required = np.zeros(m, dtype=bool)
        for raw in range(m - 1, -1, -1):
            required[raw] = expiry[raw] > earliest
            if required[raw] and (
                not present[raw] or incompatible[raw] or (earliest < m and rewind[raw])
            ):
                needed[raw] = True
                earliest = raw
        intervals = []
        for i, flag in enumerate(needed):
            if flag:
                if not i or not needed[i - 1]:
                    intervals.append((i, i + 1))
                else:
                    intervals[-1] = (intervals[-1][0], i + 1)
        plan = recovery.plan_recovery(
            torch.from_numpy(present),
            torch.from_numpy(expiry),
            n,
            torch.from_numpy(rewind),
            torch.from_numpy(incompatible),
        )
        assert plan.matched_length == m and plan.intervals == tuple(intervals), trial
        assert torch.equal(plan.required_prefix, torch.from_numpy(required)), trial
        assert torch.equal(
            plan.reusable_prefix, torch.from_numpy(present & ~needed[:m])
        ), trial


@pytest.mark.parametrize(
    "policy, insert, mismatch, rewind, calls",
    [
        (0, False, False, False, 1),
        (0, True, False, False, 2),
        (0, False, True, False, 2),
        (0, False, False, True, 2),
        (1, False, False, False, 2),
        (2, False, False, False, 1),
        (2, False, True, False, 2),
    ],
)
def test_recovery_skips_only_proven_redundant_pass(
    monkeypatch, policy, insert, mismatch, rewind, calls
):
    from sglang.srt.context_system import recovery
    from sglang.srt.managers.schedule_batch import Req

    positions = torch.arange(4, dtype=torch.int32)
    layout = SimpleNamespace(
        positions=positions + int(mismatch),
        birth_positions=positions + int(rewind),
        insert_spans=torch.empty((int(insert), 2)),
        cache_policy=policy,
    )
    req = SimpleNamespace(
        context_program=SimpleNamespace(
            layout=layout, visible_until=torch.full((4,), 5)
        ),
        context_recompute_program=None,
        prefix_indices=torch.arange(3),
        context_source_positions=positions[:3],
        context_resident=torch.tensor([True, False, True]),
        context_usage=object(),
        context_exact_prefix_len=3,
        kv=SimpleNamespace(cache_protected_len=3),
    )
    seen = []

    def plan(*args, **kwargs):
        seen.append(args)
        return SimpleNamespace(start=1, intervals=((1, 4),))

    monkeypatch.setattr(recovery, "plan_recovery", plan)
    Req.prepare_context_recovery(req)
    assert len(seen) == calls
    assert req.prefix_indices.tolist() == [0]
    if calls == 2:
        assert bool(seen[1][4].any()) == mismatch


def test_advance_bitmap_matches_sorted_unique(compiler):
    import numpy as np
    from test_ir import args, cases
    from test_occurrence_ownership import expiry_for

    module = load_file(
        "context_bitmap", ROOT / "python/sglang/srt/context_system/occurrence.py"
    )
    rng = np.random.default_rng(943)
    for tokens, drops, reposition in cases():
        n = len(tokens)
        end = int(rng.integers(1, n + 1))
        layout = compiler(*args(tokens, drops, reposition))
        expiry = expiry_for(n, drops)
        window = module.compile_occurrence_window(
            layout, expiry, layout.positions, query_start=0, query_end=end
        )
        state = module.OccurrenceState.from_match(
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int32),
            exact_prefix_len=0,
        )
        keep = torch.from_numpy(rng.random(end) < 0.7)
        plan = state.plan(window, keep)
        count = end + plan.extra_page_count
        slots = torch.from_numpy(rng.permutation(count) + 1000)
        advance = state.advance(window, plan, slots[:end], slots[end:], expiry)

        # Bind virtual slot numbers to recover the original pre-compaction rows.
        occ, src, dst, pairs = plan.bind(
            torch.arange(n), torch.full((n,), -1), torch.arange(end, count)
        )
        terminal = torch.full((end,), -1)
        terminal[keep] = occ[plan.terminal_occurrences[keep]]
        canonical = torch.arange(end)
        ready = (layout.birth_positions[:end] == layout.positions[:end]) | (
            window.terminal_ready_after[:end] <= end
        )
        canonical[ready & keep] = terminal[ready & keep]
        canonical[(expiry[:end] <= end) | (end == n)] = -1
        retained = np.unique(np.r_[canonical[canonical >= 0], terminal[terminal >= 0]])
        retired = np.setdiff1d(np.arange(count), retained)
        assert torch.equal(advance.state.slots, slots[retained])
        assert torch.equal(advance.retired_slots, slots[retired])
        assert torch.equal(advance.copy_source_slots, slots[src].int())
        assert torch.equal(advance.copy_destination_slots, slots[dst].int())
        assert torch.equal(advance.copy_position_pairs, pairs)
        remap = torch.full((count + 1,), -1)
        remap[retained] = torch.arange(len(retained))
        assert torch.equal(advance.state.canonical_rows, remap[canonical])
        assert torch.equal(advance.state.terminal_rows, remap[terminal])
        table = advance.state.terminal_slots()
        assert torch.equal(table[keep], slots[terminal[keep]])
        assert (table[~keep] == -1).all()
        published = advance.state.publish(table + 100)
        assert torch.equal(published.terminal_slots()[keep], table[keep] + 100)
        assert torch.equal(advance.state.terminal_slots(), table)


def test_index_staging_cpu_fallback_wrap_and_event_reuse(monkeypatch):
    module = load_file(
        "context_index_staging", ROOT / "python/sglang/srt/context_system/occurrence.py"
    )
    pool = module._PackedIndexStaging(capacity_bytes=8 * 8)
    assert module._PACKED_INDICES.capacity * 8 == 16 << 20
    packed = torch.arange(8)
    assert pool.copy(packed, packed.device) is packed and pool.buffer is None
    events, transfers, allocations = [], [], []
    device = torch.device("cuda", 0)
    stream = object()

    class Event:
        ready = False

        def query(self):
            return self.ready

        def record(self, current):
            assert current is stream and len(transfers) > len(events)
            events.append(self)

    def allocate(count, **kwargs):
        assert kwargs == {"dtype": torch.int64, "device": "cpu", "pin_memory": True}
        allocations.append(count)
        return torch.empty(count, dtype=torch.int64)

    def transfer(tensor, target, *, non_blocking):
        assert target == device and non_blocking
        transfers.append(tensor)  # Hold the DMA source until its event completes.
        return tensor.clone()

    cuda = SimpleNamespace(Event=Event, current_stream=lambda target: stream)
    fake = SimpleNamespace(empty=allocate, int64=torch.int64, cuda=cuda)
    monkeypatch.setattr(module, "torch", fake)
    monkeypatch.setattr(torch.Tensor, "to", transfer)
    pool.copy(packed[:0], device)
    pool.copy(torch.arange(9), device)
    fractional = torch.tensor([0.5, 1.25])
    copied = pool.copy(fractional, device)
    assert transfers[-1] is fractional and copied.dtype == fractional.dtype
    assert torch.equal(copied, fractional)
    assert not allocations and not events
    pool.copy(packed[:4], device)
    first = transfers[-1]
    pool.copy(packed[4:7], device)
    second = transfers[-1]
    pool.copy(packed[:3], device)  # Busy, no space to wrap.
    assert transfers[-1].data_ptr() == packed.data_ptr()
    assert len(events) == 2 and torch.equal(first, packed[:4])
    events[0].ready = True
    pool.copy(packed[4:], device)
    assert transfers[-1].data_ptr() == first.data_ptr()
    assert torch.equal(second, packed[4:7])
    events[-1].ready = True  # A later completion cannot overtake the oldest.
    pool.copy(packed, device)
    assert len(events) == 3 and torch.equal(second, packed[4:7])
    events[1].ready = True
    assert torch.equal(pool.copy(packed, device), packed)
    assert allocations == [8] and len(events) == 4

    many = module._PackedIndexStaging(capacity_bytes=64 * 8)
    small = packed[:1]
    for _ in range(33):
        many.copy(small, device)
    assert len(many.pending) == 32 and transfers[-1] is small
    events[4].ready = True
    many.copy(small, device)
    assert len(many.pending) == 32 and transfers[-1] is not small

    def denied(*args, **kwargs):
        allocations.append("denied")
        raise RuntimeError("no locked memory")

    fake.empty = denied
    unavailable = module._PackedIndexStaging()
    for _ in range(2):
        assert torch.equal(unavailable.copy(packed, device), packed)
        assert transfers[-1] is packed
    assert allocations == [8, 64, "denied"]
