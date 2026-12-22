"""One-step historical Drop repair, using CPU metadata and real raw slot rows."""

import sys
from array import array
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from sglang.kernels.ops.attention.context_interval_attention import (
    context_interval_attention_ref,
)
from sglang.srt.context_system.occurrence import (
    OccurrenceState,
    compile_occurrence_window,
)
from sglang.srt.context_system.recovery import RecoveryWindow, plan_recovery
from sglang.srt.context_system.request_storage import (
    _DropProgress,
    context_publish_length,
    prepare_request_row,
    request_row,
    write_recovery_slots,
)
from sglang.srt.layers.attention import context_backend as ctx
from test_context_attention_modes import PagedFA2, oracle, visibility
from test_ir import args
from test_occurrence_ownership import expiry_for

pytest_plugins = ("test_ir",)


def test_window_contract_and_suffix_boundary():
    rec = plan_recovery(
        torch.tensor([True, False, False, True, False, True, False, False]),
        torch.full((10,), 11, dtype=torch.int32),
        10,
    )
    assert rec.intervals[-1] == (6, 10)
    history = RecoveryWindow(rec.historical_spans(1, 100), rec.matched_length)
    assert history.spans == ((1, 3), (4, 5), (6, 8))
    assert history.packed_offsets == (0, 2, 3, 5)
    assert (history.raw_start, history.raw_end, history.query_count) == (1, 8, 5)
    assert history.raw_query_indices.tolist() == [1, 2, 4, 6, 7]
    assert rec.historical_spans(2, 3) == ((2, 3), (4, 5), (6, 7))
    assert rec.historical_spans(8, 9) == ()
    assert rec.next_interval(history.raw_end) == (8, 10)
    with pytest.raises(FrozenInstanceError):
        history.spans = ()
    with pytest.raises(ValueError):
        history.raw_query_indices[0] = 9
    for bad in ((), ((-1, 1),), ((2, 2),), ((1, 5), (4, 6)), ((8, 9),)):
        with pytest.raises(ValueError):
            RecoveryWindow(bad, 8)


def make_history(compiler, count, seed, *, large_gap=False):
    rng = np.random.default_rng(seed)
    spans = []
    cursor = 80
    for i in range(count):
        cursor += 2048 if large_gap and i == 1 else int(rng.integers(2, 9))
        end = cursor + int(rng.integers(2, 6))
        spans.append((cursor, end))
        cursor = end
    matched = cursor + int(rng.integers(0, 3))
    n = matched + 9
    # One absent, already dead row. Cross and nest Drops, including inside a
    # later hole after its first query has read an earlier repaired token.
    drops = {11: [(0, 2)], spans[0][0] + 1: [(14, 24)]}
    for i, (a, b) in enumerate(spans[1:], 1):
        prev = spans[i - 1][0]
        drops[a + 1] = [(16, 26), (prev - 1, prev + 1)]
        if i % 3 == 0:
            drops[b] = [(prev - 2, a)]
    layout = compiler(*args(list(range(n)), drops, []))
    expiry = expiry_for(n, drops)
    resident = torch.ones(matched, dtype=torch.bool)
    resident[0] = False
    for a, b in spans:
        resident[a:b] = False
    slots = torch.randperm(matched, generator=torch.Generator().manual_seed(seed)) + 1
    slots[~resident] = -1
    source = (slots, layout.positions[:matched], resident, matched)
    rec = plan_recovery(resident, expiry, n)
    assert rec.historical_spans(rec.start, n) == tuple(spans)
    return layout, expiry, source, rec, RecoveryWindow(tuple(spans), matched)


def initial_state(source, start):
    slots, positions, resident, _ = source
    return OccurrenceState.from_match(
        slots[:start],
        positions[:start],
        exact_prefix_len=start,
        resident=resident[:start],
    )


def run_step(
    state, layout, expiry, source, births, end, history=None, *, row_dtype=torch.int32
):
    start = len(state.canonical_rows)
    window = compile_occurrence_window(
        layout,
        expiry,
        layout.positions,
        query_start=start,
        query_end=end,
        recovery_window=history,
    )
    keep = state.prefill_terminal_keep(layout, end, expiry, recovery_window=history)
    plan = state.plan(window, keep, recovery_source=source)
    assert plan.extra_page_count == 0
    section = None
    if history is not None:
        # Force overflow. The native table must stay intact, including other rows.
        pool = NS(
            device="cpu", req_to_token=torch.full((2, 16), 123, dtype=torch.int32)
        )
        req = NS(
            context_program=layout,
            kv=NS(req_pool_idx=1),
            origin_input_ids=expiry,
            sampling_params=NS(max_new_tokens=2),
        )
        prepare_request_row(pool, req)
        write_recovery_slots(pool, 1, history, source[0], births)
        row = request_row(pool, 1)
        section = row[start:end].to(row_dtype)
        assert (pool.req_to_token == 123).all()
        assert (row[:start] == -1).all() and (row[end:] == -1).all()
        expected = source[0].clone()
        for (a, b), offset in zip(history.spans, history.packed_offsets):
            expected[a:b] = births[offset : offset + b - a]
        assert torch.equal(section, expected[start:end])
    step = state.advance(
        window, plan, births, births[:0], expiry, recovery_slots=section
    )
    return step, window, plan


@pytest.mark.parametrize(
    "slot_dtype,row_dtype", [(torch.int32, torch.int64), (torch.int64, torch.int32)]
)
def test_recovery_slot_dtype_survives_next_chunk(compiler, slot_dtype, row_dtype):
    layout, expiry, source, _, history = make_history(compiler, 5, 42)
    slots, positions, resident, matched = source
    source = (slots.to(slot_dtype), positions, resident, matched)
    state = initial_state(source, history.raw_start)
    births = torch.arange(history.query_count, dtype=slot_dtype) + matched + 1
    step, _, _ = run_step(
        state,
        layout,
        expiry,
        source,
        births,
        history.raw_end,
        history,
        row_dtype=row_dtype,
    )
    assert step.state.slots.dtype == step.occurrence_slots.dtype == slot_dtype
    assert torch.equal(step.state.private_slots(), births)
    state = step.state.reuse_match_gap(*source[:3], matched, exact_prefix_len=matched)
    tail = torch.arange(len(expiry) - matched, dtype=slot_dtype) + int(births[-1]) + 1
    final, _, _ = run_step(state, layout, expiry, source, tail, len(expiry))
    assert final.state.slots.dtype == slot_dtype
    assert torch.equal(final.state.terminal_slots()[matched:], tail)


def attention(window, step, q, k, v, sinks, mode):
    sequence = ctx.ContextSequence.from_window(window)
    merged = ctx.ContextAttentionPlan.merge([sequence])
    meta = merged.bind(step.occurrence_slots, mode)
    assert meta.query_count == len(q) == len(sequence.query_positions)
    stages = meta.mode_plan()
    opts = {"sm_scale": 0.25, "logit_cap": 1.7, "sinks": sinks}
    if mode == "interval":
        return context_interval_attention_ref(q, k, v, stages.interval, **opts)
    return ctx.execute_context_stages(stages, q, k, v, workspace=torch.empty(0), **opts)


@pytest.mark.parametrize("count", [2, 5, 16, 64])
def test_packed_matches_serial_and_dense(compiler, count, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "flashinfer", NS(BatchPrefillWithPagedKVCacheWrapper=PagedFA2)
    )
    for seed in range(3):
        layout, expiry, source, rec, history = make_history(
            compiler, count, 19499 + seed, large_gap=count == 5 and seed == 1
        )
        slots, positions, resident, matched = source
        start, end = history.raw_start, history.raw_end
        queries = torch.from_numpy(history.raw_query_indices.copy())
        births = torch.arange(history.query_count) + matched + 1
        state = initial_state(source, start)
        packed, window, plan = run_step(
            state, layout, expiry, source, births, end, history
        )
        seq = ctx.ContextSequence.from_window(window)
        assert seq.birth_occurrences.tolist() == queries.tolist()
        assert seq.query_positions.tolist() == layout.birth_positions[queries].tolist()
        assert not plan.read_cached[queries].any()
        rows = [(torch.arange(i + 1)[expiry[: i + 1] > i]).tolist() for i in queries]
        assert visibility([seq]) == rows
        physical = slots.clone()
        physical[queries] = births
        assert all((physical[row] > 0).all() for row in rows)
        serial = []
        retired = []
        cached = torch.zeros_like(plan.read_cached)
        for (a, b), offset in zip(history.spans, history.packed_offsets):
            state = state.reuse_match_gap(
                slots, positions, resident, a, exact_prefix_len=matched
            )
            block = slice(offset, offset + b - a)
            step, single, binding = run_step(
                state, layout, expiry, source, births[block], b
            )
            serial.append((single, step, block))
            retired.extend(step.retired_slots.tolist())
            cached |= binding.read_cached
            state = step.state
        assert torch.equal(cached[:matched] & resident, plan.read_cached[:matched])
        assert sorted(retired) == sorted(packed.retired_slots.tolist())
        assert (
            len(packed.state.canonical_rows) == len(packed.state.terminal_rows) == end
        )
        for field in (
            "slots",
            "owned",
            "canonical_rows",
            "terminal_rows",
            "canonical_positions",
        ):
            assert torch.equal(getattr(state, field), getattr(packed.state, field)), (
                field
            )
        assert state.exact_prefix_len == packed.state.exact_prefix_len
        assert torch.equal(packed.state.private_slots(), births)
        assert packed.state.terminal_slots()[0] == -1
        assert rec.next_interval(end)[0] == matched
        generator = torch.Generator().manual_seed(19499 + count)
        q = torch.randn(len(queries), 4, 16, generator=generator)
        k, v = [
            torch.randn(len(slots) + len(q) + 1, 2, 16, generator=generator)
            for _ in range(2)
        ]
        sinks = torch.randn(4, generator=generator)
        gold, _ = oracle(
            q, k, v, [physical[r].tolist() for r in rows], 0.25, 1.7, sinks
        )
        for mode in (
            "paged-segment",
            "cascade-segment",
            "packed-mask",
            "cascade-mask",
            "interval",
        ):
            out = attention(window, packed, q, k, v, sinks, mode)
            reference = torch.cat(
                [attention(w, s, q[part], k, v, sinks, mode) for w, s, part in serial]
            )
            for expected in (reference, gold):
                assert torch.isfinite(out).all() and (out - expected).abs().max() < 1e-5


def test_packed_reserve_matches_token_lifetimes(compiler):
    layout, expiry, _, rec, history = make_history(compiler, 16, 22)
    progress = _DropProgress(
        NS(visible_until=expiry), (rec.matched_length, rec.intervals)
    )
    pending = [i for a, b in rec.intervals for i in range(a, b)]
    n = len(layout.positions)
    for size in range(1, history.query_count + 1):
        window = RecoveryWindow(
            rec.historical_spans(rec.start, size), rec.matched_length
        )
        for output in (0, 7, 64):
            demand = [
                size + sum(j <= i < expiry[j].item() for j in pending[size:])
                for i in range(window.raw_end, n)
            ]
            assert progress.reserve(window, output) == max(
                max(demand), demand[-1] + output
            )
    with pytest.raises(ValueError):
        progress.reserve(RecoveryWindow(history.spans[1:], rec.matched_length), 0)


def test_unproven_gap_and_invalid_source(compiler):
    layout, expiry, source, _, history = make_history(compiler, 5, 42)
    state = initial_state(source, history.raw_start)
    births = torch.arange(history.query_count) + history.matched_length + 1
    bad = (*source[:3], source[3] - 1)
    with pytest.raises(ValueError, match="exact source"):
        run_step(state, layout, expiry, bad, births, history.raw_end, history)
    step, window, _ = run_step(
        state, layout, expiry, source, births, history.raw_end, history
    )
    overlap = window.segment_query_starts.clone()
    overlap[1] = overlap[0]
    with pytest.raises(ValueError, match="ordered"):
        ctx.ContextSequence.from_window(replace(window, segment_query_starts=overlap))
    req = NS(
        context_state=step.state,
        context_recompute_program=None,
        context_program=NS(layout=layout, visible_until=expiry),
    )
    # The first hole is an absent dropped key. At the event boundary the
    # key does not contain the Drop yet. One more raw token supplies its proof.
    assert context_publish_length(req, 11) == 0
    assert context_publish_length(req, 12) == 12
    assert context_publish_length(req, history.raw_end) == history.raw_end
    # An intermediate gap can only become a Radix hole once its proof is
    # included. Withhold it past the last repaired query and inspect the cut.
    gap = history.spans[0][1]
    terminal = step.state.terminal_rows.clone()
    terminal[gap] = -1
    req.context_state = replace(step.state, terminal_rows=terminal)
    mask = layout.keep_mask.clone()
    mask[gap] = False
    req.context_program.layout = replace(layout, keep_mask=mask)
    req.context_program.visible_until = expiry.clone()
    req.context_program.visible_until[gap] = history.raw_end
    assert context_publish_length(req, history.raw_end) <= gap
    req.context_program.visible_until[gap] = history.raw_end - 1
    assert context_publish_length(req, history.raw_end) == history.raw_end


@pytest.fixture
def runtime(compiler, monkeypatch):
    from sglang.srt.context_system.planner import ContextProgram
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache import allocation
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import ServerArgs

    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            device="cpu",
            page_size=1,
            context_attention_mode="interval",
        ),
        role="scheduler",
    )
    monkeypatch.setattr(allocation, "support_triton", lambda _: False)
    rows = ReqToTokenPool(
        size=3, max_context_len=16, device="cpu", enable_memory_saver=False
    )
    allocator = TokenToKVPoolAllocator(128, torch.bfloat16, "cpu", None, False)
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=rows,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_components=(ComponentType.FULL,),
            tree_core_backend="python",
        )
    )
    # Real eviction on a longer branch proves all five holes. Match only
    # through raw 40, before the Drop that justified their eviction.
    holes = [(8, 11), (16, 18), (23, 27), (33, 36), (38, 40)]
    drops = {7: [(0, 2)], 44: holes}
    original = compiler(*args(list(range(60)), drops, []))
    key = RadixKey.from_context(original)
    cache.insert(InsertParams(key=key, value=allocator.alloc(60)))
    hit = cache.match_prefix(MatchPrefixParams(key=key, need_context_metadata=True))
    lease = cache.inc_lock_ref(hit.last_device_node)
    cache.configure_context_drop_lock(hit.last_device_node, lease, original.keep_mask)
    cache.evict(EvictParams(num_tokens=128))
    cache.dec_lock_ref(hit.last_device_node, lease.to_dec_params())
    tokens = list(range(40)) + list(range(100, 112))
    layout = compiler(*args(tokens, {7: [(0, 2)]}, []))
    program = ContextProgram(layout, expiry_for(len(tokens), {7: [(0, 2)]}))
    req = Req(
        "multi",
        "",
        array("q", tokens),
        SamplingParams(max_new_tokens=2),
        context_program=program.to_wire(),
    )
    req.init_next_round_input(cache)
    assert req.context_exact_prefix_len == 40
    assert req.context_recovery_plan.historical_spans(8, 100) == tuple(holes)
    try:
        yield req, cache, allocator, rows
    finally:
        reset_context()


def adder_for(cache, allocator, chunk):
    from sglang.srt.managers.schedule_policy import PrefillAdder

    return PrefillAdder(
        page_size=1,
        tree_cache=cache,
        token_to_kv_pool_allocator=allocator,
        running_batch=None,
        new_token_ratio=1,
        rem_input_tokens=4096,
        rem_chunk_tokens=chunk,
    )


def prepare_batch(req, cache, allocator, rows, *, chunked=True):
    from sglang.srt.managers.schedule_batch import ScheduleBatch

    batch = ScheduleBatch.init_new(
        [req],
        rows,
        allocator,
        cache,
        NS(vocab_size=256, is_encoder_decoder=False),
        enable_overlap=True,
        spec_algorithm=None,
        chunked_req=req if chunked else None,
    )
    batch.prepare_for_extend()
    return batch


def check_released(cache, allocator, rows):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from test_drop_eviction import assert_allocator

    assert rows.available_size() == 3 and not rows._context_rows
    assert cache.protected_size() == 0
    assert_allocator(cache, allocator, len(cache.all_values_flatten()))
    assert cache.evictable_size() == len(cache.all_values_flatten())
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)
    assert sorted(allocator.get_all_free_pages().tolist()) == list(range(1, 129))


@pytest.mark.parametrize(
    "exit_path", ["complete", "abort", "retract", "before_publish"]
)
def test_native_chunk_lifecycle(runtime, exit_path):
    from sglang.srt.mem_cache.common import release_kv_cache

    req, cache, allocator, rows = runtime
    seen = []
    for index in range(6):
        adder = adder_for(
            cache, allocator, 7 if exit_path != "before_publish" else None
        )
        if index == 0:
            adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
            assert adder.new_chunked_req is req
            chunked = True
        else:
            req.init_next_round_input(None)
            chunked = adder.add_chunked_req(req) is req
        assert adder.can_run_list == [req]
        window, plan = req.context_window_plan
        raw = ctx.ContextSequence.from_window(window).birth_occurrences.tolist()
        seen.extend(raw)
        end = raw[-1] + 1
        if index == 0:
            assert window.recovery_window is not None
            assert len(raw) == (14 if exit_path == "before_publish" else 7)
        assert plan.extra_page_count == 0
        available = allocator.available_size()
        batch = prepare_batch(req, cache, allocator, rows, chunked=chunked)
        assert batch.prefill_input_ids_cpu.tolist() == [
            req.origin_input_ids[i] for i in raw
        ]
        assert batch.extend_num_tokens == len(batch.out_cache_loc) == len(raw)
        assert batch.prefix_lens == [end - len(raw)]
        assert batch.seq_lens.tolist() == [end] and batch.extend_lens == [len(raw)]
        assert req.kv.kv_committed_len == req.kv.kv_allocated_len == end
        assert len(req.context_state.canonical_rows) == end
        assert len(req.get_fill_ids()) == end
        assert available - allocator.available_size() == len(raw)
        row = request_row(rows, req.kv.req_pool_idx)
        assert torch.equal(row[raw], batch.out_cache_loc)
        (done,) = batch.context_completions
        done.complete(allocator)
        done.complete(allocator)
        if exit_path == "before_publish":
            release_kv_cache(req, cache, is_insert=False)
            break
        if not chunked:
            assert seen == [
                8,
                9,
                10,
                16,
                17,
                23,
                24,
                25,
                26,
                33,
                34,
                35,
                38,
                39,
                *range(40, 52),
            ]
            assert req.context_usage.snapshot().actual_prefill_tokens == len(seen)
            release_kv_cache(req, cache, is_insert=True)
            break
        cache.cache_unfinished_req(req, chunked=True)
        assert len(req.prefix_indices) == end
        assert req.kv.cache_protected_len == context_publish_length(req, end)
        if exit_path in ("abort", "retract"):
            release_kv_cache(req, cache, is_insert=exit_path == "retract")
            if exit_path == "retract":
                req.reset_for_retract()
                assert req.context_recovery_plan is None
            break
    else:
        pytest.fail("Packed continuation did not finish")
    assert req.context_source_lease is None and req.context_state is None
    check_released(cache, allocator, rows)


def test_runtime_gate_and_legacy_uses_one_hole(runtime, monkeypatch):
    from sglang.srt.managers import schedule_policy as policy
    from sglang.srt.mem_cache.common import release_kv_cache

    req, cache, allocator, rows = runtime
    adder = adder_for(cache, allocator, None)
    schedule = NS(context_attention_mode="auto")
    monkeypatch.setattr(policy, "get_schedule", lambda: schedule)
    for mode in (
        "paged-segment",
        "cascade-segment",
        "packed-mask",
        "cascade-mask",
        "interval",
        "auto",
    ):
        schedule.context_attention_mode = mode
        assert adder._historical_window(req, 8).query_count == 14
    for owner, name, replacement in (
        (req, "context_exact_prefix_len", 39),  # Retry on a different branch
        (req, "context_staged", True),
        (req, "dsv41", object()),
        (req, "context_recompute_program", req.context_program),
        (req, "context_transfer_progress", object()),
        (req, "retracted_stain", True),
        (req, "disagg_kv_sender", object()),
        (adder, "page_size", 256),
        (adder, "is_hybrid_swa", True),
        (adder, "is_hybrid_ssm_cache", True),
        (adder, "_mamba_slot_cost", 1),
        (adder, "dllm_config", object()),
        (policy, "get_spec", lambda: NS(speculative_algorithm="EAGLE")),
        (policy, "get_disagg", lambda: NS(disaggregation_mode="prefill")),
        (schedule, "context_attention_mode", "unknown"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, replacement)
            assert adder._historical_window(req, 8) is None, name
    for change in (
        {"transition_offsets": torch.tensor([0, 1])},
        {"effective_repositions": torch.tensor([12])},
        {"insert_spans": torch.tensor([[0, 1, 2]])},
        {"cache_policy": 1},
    ):
        with monkeypatch.context() as patch:
            layout = replace(req.context_program.layout, **change)
            patch.setattr(req, "context_program", NS(layout=layout))
            assert adder._historical_window(req, 8) is None
    schedule.context_attention_mode = "legacy"
    adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
    assert req.context_window_plan[0].recovery_window is None
    assert req.extend_range.start == 8 and req.extend_range.end == 11
    batch = prepare_batch(req, cache, allocator, rows)
    assert batch.prefill_input_ids_cpu.tolist() == [8, 9, 10]
    batch.context_completions[0].complete(allocator)
    release_kv_cache(req, cache, is_insert=False)
    check_released(cache, allocator, rows)


@pytest.mark.parametrize(
    "start,packed", [(0, False), (39, False), (40, True), (-1, True)]
)
def test_historical_prompt_logprob_gate(runtime, start, packed):
    from sglang.srt.mem_cache.common import release_kv_cache

    req, cache, allocator, rows = runtime
    # Exercise admission with a match already selected through raw 40.
    req.return_logprob = True
    req.logprob_start_len = start
    adder = adder_for(cache, allocator, None)
    adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
    assert (req.context_window_plan[0].recovery_window is not None) == packed
    batch = prepare_batch(req, cache, allocator, rows)
    assert batch.extend_lens == [14 if packed else 3]
    ids = batch.extend_input_logprob_token_ids
    assert len(ids) == batch.extend_num_tokens - batch.extend_logprob_start_lens[0]
    assert ids.tolist() == ([9, 10, 11] if start == 0 else [])
    batch.context_completions[0].complete(allocator)
    release_kv_cache(req, cache, is_insert=False)
    check_released(cache, allocator, rows)


def first_chunk_under_pressure(runtime, current, expected):
    req, cache, allocator, rows = runtime
    adder = adder_for(cache, allocator, None)
    # Measure after pinning, when the matched branch is no longer evictable.
    with adder._lock_node(req.last_node, req):
        adder.memory_budget.current_offset = adder.cur_rem_tokens - current
    adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
    assert req.extend_range.length == expected
    assert (req.context_window_plan[0].recovery_window is not None) == (expected > 3)
    first = prepare_batch(req, cache, allocator, rows)
    first.context_completions[0].complete(allocator)
    cache.cache_unfinished_req(req, chunked=True)
    receipt = req.lock_receipt
    cache.cache_unfinished_req(req, chunked=True)
    assert req.lock_receipt is receipt
    req.init_next_round_input(None)


@pytest.mark.parametrize("current,expected", [(13, 12), (14, 13)])
def test_single_remaining_hole_extends_through_match(runtime, current, expected):
    from sglang.srt.mem_cache.common import release_kv_cache

    first_chunk_under_pressure(runtime, current, expected)
    req, cache, allocator, rows = runtime
    start = len(req.prefix_indices)
    assert start == 38 + (expected - 12)
    assert req.context_recovery_plan.next_interval(start) == (start, 52)
    second = adder_for(cache, allocator, None)
    assert second._historical_window(req, start) is None
    assert second.add_chunked_req(req) is None
    assert req.context_window_plan[0].recovery_window is None
    assert (req.extend_range.start, req.extend_range.end) == (start, 52)
    tail = prepare_batch(req, cache, allocator, rows, chunked=False)
    assert tail.prefill_input_ids_cpu.tolist() == list(req.origin_input_ids[start:])
    tail.context_completions[0].complete(allocator)
    release_kv_cache(req, cache)
    check_released(cache, allocator, rows)


@pytest.mark.parametrize("current,expected", [(10, 9), (5, 4), (4, 3), (2, 1)])
def test_shrink_and_resume(runtime, current, expected):
    from sglang.srt.mem_cache.common import release_kv_cache

    first_chunk_under_pressure(runtime, current, expected)
    req, cache, allocator, rows = runtime
    second = adder_for(cache, allocator, None)
    assert second.add_chunked_req(req) is req
    assert req.extend_range.length == 14 - expected
    assert req.extend_range.end == 40
    batch = prepare_batch(req, cache, allocator, rows)
    batch.context_completions[0].complete(allocator)
    cache.cache_unfinished_req(req, chunked=True)
    req.init_next_round_input(None)
    assert adder_for(cache, allocator, None).add_chunked_req(req) is None
    assert req.context_window_plan[0].recovery_window is None
    assert req.extend_range.start == 40 and req.extend_range.length == 12
    tail = prepare_batch(req, cache, allocator, rows, chunked=False)
    assert tail.prefill_input_ids_cpu.tolist() == list(range(100, 112))
    tail.context_completions[0].complete(allocator)
    release_kv_cache(req, cache)
    check_released(cache, allocator, rows)


def test_ordinary_and_packed_requests_share_only_query_budget(runtime):
    from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.sampling.sampling_params import SamplingParams

    req, cache, allocator, rows = runtime
    plain = Req(
        "plain", "", array("q", [212, 214, 215]), SamplingParams(max_new_tokens=1)
    )
    plain.init_next_round_input(cache)
    adder = adder_for(cache, allocator, 12)
    for candidate in (plain, req):
        adder.add_one_req(candidate, has_chunked_req=False, truncation_align_size=None)
    assert adder.can_run_list == [plain, req]
    assert adder.rem_chunk_tokens == 0
    batch = ScheduleBatch.init_new(
        [plain, req],
        rows,
        allocator,
        cache,
        NS(vocab_size=256, is_encoder_decoder=False),
        enable_overlap=False,
        spec_algorithm=None,
        chunked_req=req,
    )
    batch.prepare_for_extend()
    assert batch.extend_lens == [3, 9]
    assert batch.prefill_input_ids_cpu.tolist() == [
        212,
        214,
        215,
        8,
        9,
        10,
        16,
        17,
        23,
        24,
        25,
        26,
    ]
    assert torch.equal(
        rows.req_to_token[plain.kv.req_pool_idx, :3], batch.out_cache_loc[:3]
    )
    context = batch.context_prefill_input
    meta = context.attention_plan.bind(context.occurrence_slots, "interval")
    assert meta.query_positions.tolist() == [0, 1, 2, 8, 9, 10, 16, 17, 23, 24, 25, 26]
    batch.context_completions[0].complete(allocator)
    release_kv_cache(req, cache, is_insert=False)
    release_kv_cache(plain, cache)
    check_released(cache, allocator, rows)


@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize("failure", ["shape", "row", "binding", "metadata"])
def test_failure_unwinds_only_new_slots_and_original_leases(
    runtime, monkeypatch, continuation, failure
):
    req, cache, allocator, rows = runtime
    adder = adder_for(cache, allocator, 7)
    adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
    if continuation:
        first = prepare_batch(req, cache, allocator, rows)
        first.context_completions[0].complete(allocator)
        cache.cache_unfinished_req(req, chunked=True)
        req.init_next_round_input(None)
        assert adder_for(cache, allocator, 7).add_chunked_req(req) is req
    assert req.context_window_plan[0].recovery_window is not None

    def fail(*args, **kwargs):
        raise RuntimeError("injected packed failure")

    if failure == "shape":
        req.set_extend_range(req.extend_range.start, req.extend_range.end + 1)
    elif failure == "row":
        monkeypatch.setattr(rows, "alloc_aux_to_lengths", fail)
    elif failure == "binding":
        monkeypatch.setattr(OccurrenceState, "advance", fail)
    else:
        monkeypatch.setattr(ctx.ContextAttentionPlan, "merge", fail)
    message = (
        "changed after admission" if failure == "shape" else "injected packed failure"
    )
    with pytest.raises(RuntimeError, match=message):
        prepare_batch(req, cache, allocator, rows)
    assert req.context_state is None and req.context_source_lease is None
    check_released(cache, allocator, rows)


def test_busy_chunk_slot_keeps_match_unmaterialized(runtime):
    from sglang.srt.managers.schedule_policy import AddReqResult

    req, cache, allocator, rows = runtime
    adder = adder_for(cache, allocator, None)
    before = allocator.available_size()
    assert (
        adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None)
        == AddReqResult.OTHER
    )
    assert not adder.can_run_list and adder.new_chunked_req is None
    assert req.context_state is req.context_window_plan is None
    assert req._context_admission_receipt is None
    assert allocator.available_size() == before
    check_released(cache, allocator, rows)
