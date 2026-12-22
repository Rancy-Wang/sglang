"""Drop lease, persistent candidates and real native allocator pressure tests."""

import sys
from array import array
from types import SimpleNamespace

import pytest
import torch
from test_ir import ROOT, args, load_file

pytest_plugins = ("test_ir", "test_cache_policy_ir")


@pytest.mark.skipif(sys.platform != "linux", reason="native SRT runtime")
@pytest.mark.parametrize("disabled", [False, True])
def test_drop_aware_eviction_cli_and_runtime_default(disabled):
    import argparse

    from sglang.srt.runtime_context import get_memory, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    argv = ["--model-path", "dummy", "--page-size", "1"]
    if disabled:
        argv.append("--disable-drop-aware-eviction")
    parsed = ServerArgs.from_cli_args(parser.parse_args(argv))
    assert parsed.disable_drop_aware_eviction is disabled
    assert "--context-drop-aware-eviction" not in parser._option_string_actions
    reset_context()
    try:
        publish(parsed, role="scheduler")
        assert get_memory().disable_drop_aware_eviction is disabled
    finally:
        reset_context()


def test_candidate_drop_priority_and_bounded_stale_entries():
    module = load_file(
        "context_drop_eviction", ROOT / "python/sglang/srt/context_system/recovery.py"
    )
    candidates = module.DropEvictionCandidates()
    leaf, internal = SimpleNamespace(id=1), SimpleNamespace(id=2)
    candidates.update(internal, 1, 10000)
    for time in range(1000):
        candidates.update(leaf, 0, time)
    assert sum(map(len, candidates.heaps)) <= 2 * len(candidates.entries) + 64
    assert candidates.pop() == (1, internal)
    assert candidates.pop() == (0, leaf)
    assert candidates.pop() is None


def test_history_candidate_competes_by_recency_without_losing_legacy_priority():
    module = load_file(
        "context_history_eviction", ROOT / "python/sglang/srt/context_system/recovery.py"
    )
    candidates = module.DropEvictionCandidates()
    leaf, history, legacy = [SimpleNamespace(id=i) for i in range(3)]
    candidates.update(leaf, 0, 10)
    for stamp in range(1000):
        candidates.update(history, 2, stamp)
    candidates.update(legacy, 1, 10000)
    assert sum(map(len, candidates.heaps)) <= 2*len(candidates.entries)+64
    assert candidates.pop() == (1, legacy)
    assert candidates.pop() == (0, leaf)
    assert candidates.pop() == (2, history)
    candidates.update(history, 2, 0)
    candidates.update(leaf, 0, 1)
    assert candidates.pop() == (2, history)
    assert candidates.pop() == (0, leaf)
    assert candidates.pop() is None
    candidates.update(leaf, 0, 0)
    candidates.update(leaf, None)
    assert candidates.pop() is None


def test_history_native_pressure_reclaims_cold_leaf_before_hot_drop(
    policy_modules, native_cache
):
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from test_cache_policy_ir import compile_policy

    cache, allocator = native_cache
    # Fill the entire real allocator. The ordinary leaf is older than B history.
    cold = RadixKey(array("q", range(1000, 1116)))
    cold_slots = allocator.alloc(116)
    cache.insert(InsertParams(key=cold, value=cold_slots))
    p = compile_policy(policy_modules, "message_drop_without_repos", list(range(12)), {6: [(1, 4)]})
    key = RadixKey.from_context(p.layout)
    slots = allocator.alloc(12)
    cache.insert(InsertParams(key=key, value=slots))
    hit = cache.match_prefix(MatchPrefixParams(key=key, need_context_metadata=True))
    lease = cache.inc_lock_ref(hit.last_device_node)
    required = p.layout.keep_mask
    cache.configure_context_drop_lock(hit.last_device_node, lease, required)
    assert allocator.alloc(1) is None
    cache.evict(EvictParams(num_tokens=1))
    retained = cache.match_prefix(MatchPrefixParams(key=key, need_context_metadata=True))
    assert bool(retained.context_resident.all())
    assert torch.equal(retained.device_indices, slots)
    # History remains reclaimable if pressure exhausts the cold candidates.
    cache.evict(EvictParams(num_tokens=128))
    remaining = cache.match_prefix(MatchPrefixParams(key=key, need_context_metadata=True))
    assert torch.equal(remaining.context_resident, required)
    assert_allocator(cache, allocator, int(required.sum()))
    cache.dec_lock_ref(hit.last_device_node, lease.to_dec_params())
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)


@pytest.fixture(params=["full"])
def native_cache(request):
    if sys.platform != "linux":
        pytest.skip("native SRT runtime requires Linux")
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    components = (ComponentType.FULL,)
    allocator = TokenToKVPoolAllocator(
        size=128, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False
    )
    cache = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=None,
            token_to_kv_pool_allocator=allocator,
            page_size=1,
            tree_components=components,
            sliding_window_size=None,
        )
    )
    return cache, allocator


def assert_allocator(cache, allocator, used):
    full = getattr(allocator, "full_attn_allocator", allocator)
    assert full.available_size() == 128 - used
    assert len(torch.unique(full.get_all_free_pages())) == 128 - used
    if hasattr(allocator, "swa_attn_allocator"):
        swa = allocator.swa_attn_allocator
        assert len(torch.unique(swa.get_all_free_pages())) == swa.available_size()
        if used == 0:
            assert swa.available_size() == 128
            assert not allocator.full_to_swa_index_mapping[:-1].any()
    cached = cache.all_values_flatten()
    assert len(cached) == used
    assert len(torch.unique(cached)) == used
    assert bool(torch.all(cached > 0))
    walk = cache.tree_core.walk_for_kv_canary(False, False)
    assert sorted(walk.slot_indices.tolist()) == sorted(cached.tolist())
    cache.tree_core.sanity_check([], [])


def test_shared_private_pages_below_source_match_release_once(native_cache):
    from sglang.srt.context_system.occurrence import ContextPrefillCompletion, OccurrenceState
    from sglang.srt.context_system.usage import ContextUsage

    cache, allocator = native_cache
    slots = allocator.alloc(24)
    allocator.free(slots[8:9])
    rows = torch.arange(20)
    rows[8] = -1
    owned = torch.ones(20, dtype=torch.bool)
    owned[:3] = False  # borrowed source pages must survive this request
    state = OccurrenceState(slots[:20], owned, rows.clone(), rows.clone(),
                            torch.arange(20, dtype=torch.int32), 20)
    cache.req_to_token_pool = SimpleNamespace(req_to_token=slots[None, :])
    req = SimpleNamespace(context_state=state,
                         kv=SimpleNamespace(req_pool_idx=0, cache_protected_len=20, swa_evicted_seqlen=0))
    # The source match protects 0:20, but actual COW ownership frees 3:20.
    cache._free_context_kv_row(req, [(0, 7), (7, 20)])
    assert allocator.available_size() == 121
    assert len(torch.unique(allocator.get_all_free_pages())) == 121
    usage = ContextUsage(torch.empty(0, dtype=torch.bool), torch.empty(0, dtype=torch.bool))
    receipt = ContextPrefillCompletion(slots[20:], usage,
        torch.empty(0, dtype=torch.bool), torch.empty(0, dtype=torch.bool), 4)
    receipt.complete(allocator)
    receipt.complete(allocator)
    assert allocator.available_size() == 125
    assert usage.snapshot().actual_prefill_tokens == 4
    allocator.free(slots[:3])
    assert_allocator(cache, allocator, 0)


@pytest.mark.parametrize("native_cache", ["full"], indirect=True)
def test_retry_source_capacity_counts_shared_edges_and_drop_receipts(
    compiler, native_cache
):
    from sglang.srt.context_system.request_storage import (
        handle_prefill_capacity_pressure,
    )
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    source = RadixKey.from_context(
        compiler(*args(list(range(70)), {32: [(0, 16)], 60: [(16, 24)]}, [49, 69]))
    )
    target = RadixKey.from_context(
        compiler(*args(list(range(50)), {32: [(0, 16)]}, [49]))
    )
    cache.insert(InsertParams(key=source, value=allocator.alloc(70)))
    source_hit = cache.match_prefix(MatchPrefixParams(key=source, context_retry=True))
    source_receipt = cache.inc_lock_ref(source_hit.last_device_node).to_dec_params()
    cache.insert(InsertParams(key=target, value=allocator.alloc(50)))
    target_hit = cache.match_prefix(MatchPrefixParams(key=target, context_retry=True))
    target_receipt = cache.inc_lock_ref(target_hit.last_device_node).to_dec_params()
    # Both branches share 24 raw owners. Counting their lengths independently
    # would incorrectly count those pages twice; the state omits source pages.
    assert allocator.available_size() == 32
    private = allocator.alloc(30)
    state = SimpleNamespace(
        slots=private, owned=torch.ones(30, dtype=torch.bool),
        canonical_rows=torch.arange(30), terminal_rows=torch.arange(30),
    )
    req = SimpleNamespace(
        context_prefill_started=True, context_state=state,
        context_source_lease=(source_hit.last_device_node, source_receipt),
        last_node=target_hit.last_device_node, lock_receipt=target_receipt,
        context_admission_error=None,
    )
    assert cache.context_leased_page_count(req) == 96
    cache.evict(EvictParams(num_tokens=128))
    assert allocator.available_size() == 2
    handle_prefill_capacity_pressure(req, 128, 3, cache)
    assert "retains 126 KV tokens" in req.context_admission_error

    # Another request can be responsible for the missing free space. Give it
    # the first 16 pages, then convert this request's two refs to path-only refs.
    other_hit = cache.match_prefix(MatchPrefixParams(key=source[:16], context_retry=True))
    other_receipt = cache.inc_lock_ref(other_hit.last_device_node).to_dec_params()
    for hit, receipt, length in (
        (source_hit, source_receipt, 70), (target_hit, target_receipt, 50)
    ):
        required = torch.ones(length, dtype=torch.bool)
        required[:16] = False
        cache.configure_context_drop_lock(hit.last_device_node, receipt, required)
    assert cache.context_leased_page_count(req) == 80
    req.context_admission_error = None
    handle_prefill_capacity_pressure(req, 128, 3, cache)
    assert req.context_admission_error is None
    cache.evict(EvictParams(num_tokens=128))
    assert allocator.available_size() == 2  # external reader can eventually finish
    cache.dec_lock_ref(other_hit.last_device_node, other_receipt)
    cache.evict(EvictParams(num_tokens=16))
    assert allocator.available_size() == 18
    assert cache.context_leased_page_count(req) == 80  # evicted holes do not count
    cache.dec_lock_ref(target_hit.last_device_node, target_receipt)
    cache.dec_lock_ref(source_hit.last_device_node, source_receipt)
    allocator.free(private)
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)


def test_shared_reader_drop_first_hole_refill_and_split(compiler, native_cache):
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    key = RadixKey.from_context(compiler(*args(list(range(12)), {6: [(1, 4)]}, [])))
    slots = allocator.alloc(12)
    cache.insert(InsertParams(key=key, value=slots))
    matched = cache.match_prefix(MatchPrefixParams(key=key, context_retry=True))
    lease = cache.inc_lock_ref(matched.last_device_node)
    # Another reader still needs the same physical pages, despite this Drop.
    ordinary = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(4)))))
    reader = cache.inc_lock_ref(ordinary.last_device_node)
    required = torch.ones(12, dtype=torch.bool)
    required[1:4] = False
    cache.configure_context_drop_lock(matched.last_device_node, lease, required)
    assert lease.context_skip_ranges == ((1, 4),)
    assert_allocator(cache, allocator, 12)
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 12)
    cache.dec_lock_ref(ordinary.last_device_node, reader.to_dec_params())
    # Drop pages must be reclaimed while the ordinary leaf is still resident.
    cache.insert(
        InsertParams(key=RadixKey(array("q", [90, 91, 92])), value=allocator.alloc(3))
    )
    cache.evict(EvictParams(num_tokens=3))
    assert_allocator(cache, allocator, 12)
    holed = cache.match_prefix(MatchPrefixParams(key=key, context_retry=True))
    assert holed.context_resident.tolist() == required.tolist()
    assert holed.device_indices[1:4].tolist() == [-1, -1, -1]
    assert torch.equal(holed.device_indices[4:], slots[4:])
    assert len(cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", [90, 91, 92])))
    ).device_indices) == 3
    cache.evict(EvictParams(num_tokens=3))
    assert_allocator(cache, allocator, 9)
    assert (
        len(
            cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", range(12))))
            ).device_indices
        )
        == 1
    )
    # Split a leased hole after acquiring the receipt; release must follow the
    # inherited raw intervals, not stale node IDs for every edge.
    partial = cache.match_prefix(MatchPrefixParams(key=key[:3], context_retry=True))
    if hasattr(allocator, "swa_attn_allocator"):
        # No Delta has been matched yet. Missing SWA inside its last window
        # must retain the native safety cap instead of returning a usable hit.
        assert partial.context_resident.tolist() == [True]
    else:
        assert partial.context_resident.tolist() == [True, False, False]
    assert_allocator(cache, allocator, 9)
    # Fresh computation fills only missing pages; duplicate resident pages are
    # released once by native insert, and the preserved suffix remains shared.
    fresh = allocator.alloc(12)
    cache.insert(InsertParams(key=key, value=fresh))
    restored = cache.match_prefix(MatchPrefixParams(key=key, context_retry=True))
    assert restored.context_resident.all()
    assert restored.device_indices[1:4].tolist() == fresh[1:4].tolist()
    assert torch.equal(restored.device_indices[4:], slots[4:])
    assert_allocator(cache, allocator, 12)
    cache.dec_lock_ref(matched.last_device_node, lease.to_dec_params())
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)
    assert len(cache.tree_core._node_arena) == 1


def test_unmatched_future_delta_cannot_release_pages(compiler, native_cache):
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    key = RadixKey.from_context(compiler(*args(list(range(12)), {6: [(0, 4)]}, [])))
    cache.insert(InsertParams(key=key, value=allocator.alloc(12)))
    matched = cache.match_prefix(MatchPrefixParams(key=key[:6], context_retry=True))
    lease = cache.inc_lock_ref(matched.last_device_node)
    cache.configure_context_drop_lock(
        matched.last_device_node, lease, torch.zeros(6, dtype=torch.bool)
    )
    assert lease.context_skip_ranges == ()
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 6)
    cache.dec_lock_ref(matched.last_device_node, lease.to_dec_params())
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)


def test_exhausted_pool_reclaims_all_drop_pages_before_any_leaf(
    compiler, native_cache, monkeypatch
):
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    leases, dropped, protected = [], set(), set()
    required = torch.ones(12, dtype=torch.bool)
    required[1:4] = False
    for offset in (0, 100):
        key = RadixKey.from_context(
            compiler(*args(list(range(offset, offset + 12)), {6: [(1, 4)]}, []))
        )
        slots = allocator.alloc(12)
        cache.insert(InsertParams(key=key, value=slots))
        hit = cache.match_prefix(MatchPrefixParams(key=key, context_retry=True))
        lease = cache.inc_lock_ref(hit.last_device_node)
        cache.configure_context_drop_lock(hit.last_device_node, lease, required)
        leases.append((key, hit.last_device_node, lease, slots.clone()))
        dropped.update(slots[~required].tolist())
        protected.update(slots[required].tolist())
    cold = RadixKey(array("q", range(1000, 1104)))
    cold_slots = allocator.alloc(104)
    cache.insert(InsertParams(key=cold, value=cold_slots))
    assert_allocator(cache, allocator, 128)
    assert allocator.alloc(1) is None

    tree = cache.tree_core
    events = []
    evict_drop, evict_leaf = tree.evict_context_pages, tree.evict_device_leaf

    def observe_drop(node, *arguments):
        events.append(("drop", node.full_page_count))
        return evict_drop(node, *arguments)

    def observe_leaf(node_id, *arguments, **kwargs):
        # An independent physical-count check at the ordinary-leaf boundary.
        assert sum(n for kind, n in events if kind == "drop") == 6
        events.append(("leaf", tree.node_by_id(node_id).full_page_count))
        return evict_leaf(node_id, *arguments, **kwargs)

    monkeypatch.setattr(tree, "evict_context_pages", observe_drop)
    monkeypatch.setattr(tree, "evict_device_leaf", observe_leaf)
    cache.evict(EvictParams(num_tokens=110))
    assert [kind for kind, _ in events[:2]] == ["drop", "drop"]
    # SWA may split the cold path at its window boundary.
    assert events[2:] and all(kind == "leaf" for kind, _ in events[2:])
    assert sum(n for kind, n in events if kind == "leaf") == 104
    assert_allocator(cache, allocator, 18)
    reused = allocator.alloc(110)
    assert reused is not None and len(torch.unique(reused)) == 110
    assert bool((reused > 0).all())
    assert set(reused.tolist()) == dropped | set(cold_slots.tolist())
    assert not set(reused.tolist()) & protected
    for key, node_id, lease, slots in leases:
        hit = cache.match_prefix(MatchPrefixParams(key=key, context_retry=True))
        assert hit.context_resident.tolist() == required.tolist()
        assert hit.device_indices[~required].tolist() == [-1, -1, -1]
        assert torch.equal(hit.device_indices[required], slots[required])
        assert bool((hit.device_indices[required] > 0).all())
        cache.dec_lock_ref(node_id, lease.to_dec_params())
    monkeypatch.setattr(tree, "evict_device_leaf", evict_leaf)
    allocator.free(reused)
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)
    assert len(tree._node_arena) == 1


def test_drop_leaf_priority_and_empty_path_pruning(native_cache):
    from sglang.srt.context_system.recovery import DropEvictionCandidates
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    cold = RadixKey(array("q", [90]))
    cache.insert(InsertParams(key=cold, value=allocator.alloc(1)))
    key = RadixKey(array("q", [10, 11]))
    cache.insert(InsertParams(key=key, value=allocator.alloc(2)))
    # Split a parent so removing the Drop leaf must expose it for later eviction.
    cache.match_prefix(MatchPrefixParams(key=key[:1]))
    leaf_id = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
    tree = cache.tree_core
    tree.context_eviction_candidates = DropEvictionCandidates()
    # Unit-test selection/lifecycle after an already-proven edge becomes a leaf.
    leaf = tree.node_by_id(leaf_id)
    leaf.context_drop_eligible = True
    for node in tuple(tree.evictable_device_leaves):
        tree._update_context_candidate(node)
    cache.evict(EvictParams(num_tokens=1))
    assert leaf_id not in tree._node_arena
    assert len(cache.match_prefix(MatchPrefixParams(key=cold)).device_indices) == 1
    assert len(cache.match_prefix(MatchPrefixParams(key=key)).device_indices) == 1
    assert_allocator(cache, allocator, 2)
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)
    assert len(tree._node_arena) == 1


@pytest.mark.parametrize("existing", [False, True])
def test_sparse_insert_preserves_holes_and_reclaims_only_allocated_pages(
    compiler, native_cache, existing
):
    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    tokens = list(range(12))
    if existing:
        original = RadixKey.from_context(compiler(*args(tokens, {6: [(1, 4)]}, [])))
        cache.insert(InsertParams(key=original, value=allocator.alloc(12)))
        tokens[8] = 999
    key = RadixKey.from_context(compiler(*args(tokens, {6: [(1, 4)]}, [])))
    resident = torch.ones(12, dtype=torch.bool)
    resident[1:4] = False
    values = torch.full((12,), -1, dtype=torch.int64)
    values[resident] = allocator.alloc(9)
    result = cache.insert(
        InsertParams(
            key=key, value=values, context_resident=resident, track_adopted_ranges=True
        )
    )
    assert result.prefix_len == (8 if existing else 0)
    assert_allocator(cache, allocator, 16 if existing else 9)
    matched = cache.match_prefix(MatchPrefixParams(key=key, context_retry=True))
    assert matched.context_resident.tolist() == (
        [True] * 12 if existing else resident.tolist()
    )
    assert matched.device_indices[8:].tolist() == values[8:].tolist()
    cache.evict(EvictParams(num_tokens=128))
    assert_allocator(cache, allocator, 0)
    assert len(cache.tree_core._node_arena) == 1


def test_sparse_insert_rejects_unproven_hole_before_mutation(compiler, native_cache):
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = native_cache
    key = RadixKey.from_context(compiler(*args(list(range(12)), {6: [(1, 4)]}, [])))
    resident = torch.ones(12, dtype=torch.bool)
    resident[5] = False
    with pytest.raises(ValueError, match="no Drop proof"):
        cache.insert(
            InsertParams(
                key=key, value=torch.full((12,), -1), context_resident=resident
            )
        )
    assert len(cache.tree_core._node_arena) == 1
    assert_allocator(cache, allocator, 0)


@pytest.mark.parametrize("source_cache", [False, True])
@pytest.mark.parametrize("drop_aware", [False, True])
def test_shared_req_recovery_publication_and_pressure(
    compiler, native_cache, source_cache, drop_aware
):
    from array import array

    from sglang.srt.context_system.occurrence import free_context_slots
    from sglang.srt.context_system.planner import ContextProgram
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import PrefillAdder
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import ServerArgs
    from test_occurrence_ownership import expiry_for

    cache, allocator = native_cache
    reset_context()
    publish(
        ServerArgs(
            model_path="dummy", page_size=1, disable_drop_aware_eviction=not drop_aware
        ),
        role="scheduler",
    )
    try:
        tokens = list(range(48))
        drops, repos = {32: [(8, 16)]}, [31, 47]
        layout = compiler(*args(tokens, drops, repos))
        program = ContextProgram(layout, expiry_for(48, drops))
        if source_cache:
            source_tokens = tokens.copy()
            source_tokens[24] = 999
            source = compiler(*args(source_tokens, drops, repos))
            full = program.visible_until > 48
            slots = torch.full((48,), -1, dtype=torch.int64)
            slots[full] = allocator.alloc(int(full.sum()))
            cache.insert(
                InsertParams(
                    key=RadixKey.from_context(source),
                    value=slots,
                    context_resident=full,
                )
            )
        req = Req(
            "swa",
            "",
            array("q", tokens),
            SamplingParams(max_new_tokens=1),
            context_program=program.to_wire(),
        )
        pool = ReqToTokenPool(2, 64, "cpu", False)
        cache.req_to_token_pool = pool
        pool.alloc([req])
        req.init_next_round_input(cache)
        if source_cache:
            assert req.context_recovery_plan.matched_length == 24
            # Queries 24:32 precede the new Drop and need the evicted 8:16 pages.
            assert req.context_recovery_plan.intervals == ((8, 16), (24, 48))
        PrefillAdder._req_inc_lock_ref(SimpleNamespace(tree_cache=cache), req)
        for start, end in req.context_recovery_plan.intervals:
            for cursor in range(start, end, 7):
                req.advance_context_recovery_gap()
                req.commit_context_recovery_gap()
                stop = min(cursor + 7, end)
                extra = req.plan_context_prefill(stop)
                window, plan = req.context_window_plan
                advance = req.context_state.advance(
                    window,
                    plan,
                    allocator.alloc(stop - cursor),
                    allocator.alloc(extra),
                    program.visible_until,
                )
                req.context_state = advance.state
                req.set_extend_range(cursor, stop)
                req.kv.kv_committed_len = stop
                free_context_slots(
                    allocator, advance.retired_slots
                )
                cache.cache_unfinished_req(req, chunked=stop < 48)
                # Full/shared pages read by future chunks remain leased.
                cache.evict(EvictParams(num_tokens=128 if drop_aware else 0))
                state = req.context_state
                assert len(torch.unique(allocator.get_all_free_pages())) == allocator.available_size()
                cache.sanity_check()
                if drop_aware and req.kv.cache_protected_len > 32:
                    assert req.lock_receipt.context_skip_ranges
                    assert torch.all(state.terminal_rows[8:16] < 0)
                if not drop_aware:
                    assert req.lock_receipt.context_skip_ranges == ()
        if drop_aware:
            assert req.kv.cache_protected_len == 48
            assert req.lock_receipt.context_skip_ranges
        cache.cache_finished_req(req, kv_len_to_handle=48)
        assert req.context_source_lease is None
        pool.free(req)
        cache.evict(EvictParams(num_tokens=128, swa_num_tokens=128))
        assert_allocator(cache, allocator, 0)
    finally:
        reset_context()


@pytest.mark.skipif(sys.platform != "linux", reason="native SRT runtime")
@pytest.mark.parametrize("threshold", [0, 512])
def test_priority_threshold_cli_round_trip(threshold):
    import argparse

    from sglang.srt.runtime_context import get_memory, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    argv = ["--model-path", "dummy", "--device", "cpu", "--page-size", "1"]
    if threshold:
        argv += ["--drop-aware-priority-min-tokens", str(threshold)]
    parsed = ServerArgs.from_cli_args(parser.parse_args(argv))
    reset_context()
    try:
        publish(parsed, role="scheduler")
        assert get_memory().drop_aware_priority_min_tokens == threshold
    finally:
        reset_context()


@pytest.mark.skipif(sys.platform != "linux", reason="native SRT runtime")
@pytest.mark.parametrize("threshold,width,split,kind", [
    (0, 511, False, 1), (512, 511, False, 2), (512, 512, False, 1),
    (512, 513, False, 1), (512, 513, True, 2),
])
def test_internal_priority_preserves_readers_and_final_reclaim(
    compiler, threshold, width, split, kind
):
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    n, cold = width + 4, 16
    allocator = TokenToKVPoolAllocator(
        size=n + cold, dtype=torch.bfloat16, device="cpu", kvcache=None, need_sort=False
    )
    cache = UnifiedRadixCache(CacheInitParams(
        disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=allocator,
        tree_components=(ComponentType.FULL,), page_size=1,
        drop_aware_priority_min_tokens=threshold,
    ))
    leaf = RadixKey(array("q", range(2000, 2000 + cold)))
    cache.insert(InsertParams(key=leaf, value=allocator.alloc(cold)))
    layout = compiler(*args(list(range(n)), {width + 2: [(1, width + 1)]}, []))
    key = RadixKey.from_context(layout)
    slots = allocator.alloc(n)
    cache.insert(InsertParams(key=key, value=slots))
    hit = cache.match_prefix(MatchPrefixParams(key=key, need_context_metadata=True))
    lease = cache.inc_lock_ref(hit.last_device_node)
    reader = cache.inc_lock_ref(hit.last_device_node)
    cache.configure_context_drop_lock(hit.last_device_node, lease, layout.keep_mask)
    assert lease.context_skip_ranges == ((1, width + 1),)
    candidates = cache.tree_core.context_eviction_candidates
    assert all(k == 0 for k, _ in candidates.entries.values())
    assert cache.full_evictable_size() == cold
    cache.dec_lock_ref(hit.last_device_node, reader.to_dec_params())
    if split:
        cache.match_prefix(MatchPrefixParams(key=key[:512], need_context_metadata=True))
    actual = [k for k, _ in candidates.entries.values() if k]
    assert actual == [kind] * (2 if split else 1)
    assert cache.full_evictable_size() == cold + width
    cache.evict(EvictParams(num_tokens=1))
    assert allocator.available_size() == (cold if kind == 2 else width)
    # With the ordinary leaf gone, a demoted edge must still be reclaimable.
    cache.evict(EvictParams(num_tokens=n + cold))
    remaining = cache.match_prefix(MatchPrefixParams(key=key, need_context_metadata=True))
    assert torch.equal(remaining.context_resident, layout.keep_mask)
    assert torch.equal(remaining.device_indices[layout.keep_mask], slots[layout.keep_mask])
    assert allocator.available_size() == cold + width
    cache.dec_lock_ref(hit.last_device_node, lease.to_dec_params())
    cache.evict(EvictParams(num_tokens=n + cold))
    assert allocator.available_size() == n + cold
    assert len(allocator.get_all_free_pages().unique()) == n + cold
    cache.tree_core.sanity_check([], [])


@pytest.fixture
def cpu_drop_cache(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "test/registered/unit/mem_cache"))
    import test_unified_radix_cache_unittest as native
    from sglang.srt.runtime_context import reset_context

    monkeypatch.setattr(native, "get_device", lambda: "cpu")
    try:
        cache, allocator, _ = native.build_fixture(
            native.CacheConfig(kv_size=128, num_layers=1, full_attention_layer_ids=(0,))
        )
        yield cache, allocator
    finally:
        reset_context()


def test_lock_sweep_against_raw_oracle(compiler, cpu_drop_cache):
    import random

    from sglang.srt.mem_cache.base_prefix_cache import (
        EvictParams,
        InsertParams,
        MatchPrefixParams,
    )
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    rng = random.Random(20261222)
    cache, allocator = cpu_drop_cache
    tree = cache.tree_core
    for trial in range(64):
        n = rng.randrange(25, 81)
        drops = {n - 1: [(0, n // 3), (n // 2, n - 1)]}
        key = RadixKey.from_context(compiler(*args(list(range(n)), drops, [])))
        cache.insert(InsertParams(key=key, value=allocator.alloc(n)))
        cuts = {0, n, *rng.sample(range(1, n), rng.randrange(10))}
        for cut in sorted(cuts - {0, n}):
            cache.match_prefix(MatchPrefixParams(key=key[:cut], context_retry=True))
        anchor = cache.match_prefix(MatchPrefixParams(key=key)).last_device_node
        lease = cache.inc_lock_ref(anchor)
        reader = cache.inc_lock_ref(anchor) if trial % 2 else None
        required = torch.ones(n, dtype=torch.bool)
        for step in range(4):
            if step == 1 and reader:
                cache.dec_lock_ref(anchor, reader.to_dec_params())
                reader = None
            if step != 2:  # Repeat an identical receipt before coalescing runs.
                required &= torch.tensor(
                    [rng.random() > 0.4 and step < 3 for _ in range(n)]
                )
            skip = [
                not required[i] and any(a <= i < b for a, b in drops[n - 1])
                for i in range(n)
            ]
            spans = []
            for raw, skipped in enumerate(skip):
                if skipped:
                    if not raw or not skip[raw - 1]:
                        spans.append((raw, raw + 1))
                    else:
                        spans[-1] = (spans[-1][0], raw + 1)
            cuts.update(p for span in spans for p in span)
            cache.configure_context_drop_lock(anchor, lease, required)
            assert lease.context_skip_ranges == tuple(spans)
            free = sum(skip) if reader is None else 0
            assert (cache.protected_size(), cache.evictable_size()) == (n - free, free)
            cursor, node = n, tree.node_by_id(anchor)
            actual_cuts = {n}
            while node is not tree.root_node:
                start = cursor - len(node.key)
                actual_cuts.add(start)
                skipped = any(a <= start and cursor <= b for a, b in spans)
                assert node.context_path_ref == int(skipped)
                assert node.context_drop_eligible == skipped
                assert node.component_data[ComponentType.FULL].lock_ref == (
                    int(not skipped) + int(reader is not None)
                )
                if skipped and not reader:
                    assert tree.context_eviction_candidates.entries[node.id][0] == 1
                cursor, node = start, node.parent
            assert actual_cuts == cuts
        with pytest.raises(ValueError, match="cannot reacquire"):
            cache.configure_context_drop_lock(anchor, lease, torch.ones_like(required))
        cache.dec_lock_ref(anchor, lease.to_dec_params())
        cache.evict(EvictParams(num_tokens=128))
        assert allocator.available_size() == 128
        assert len(torch.unique(allocator.get_all_free_pages())) == 128


def test_insert_cursor_sparse_tail_and_exact_split(
    compiler, cpu_drop_cache, monkeypatch
):
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = cpu_drop_cache
    layout = compiler(*args(list(range(32)), {26: [(0, 25)]}, []))
    key = RadixKey.from_context(layout)
    old = allocator.alloc(12)
    cache.insert(InsertParams(key=key[:12], value=old))
    resident = torch.ones(32, dtype=torch.bool)
    resident[2:5] = resident[16:20] = False
    owned = resident.clone()
    owned[6:9] = False
    slots = torch.full((32,), -1)
    slots[owned] = allocator.alloc(int(owned.sum()))
    slots[6:9] = old[6:9]
    slices, matches = [], []
    getitem, match = RadixKey.__getitem__, RadixKey.match_at

    def record_slice(self, index):
        if self is key:
            slices.append(index.indices(len(self))[:2])
        return getitem(self, index)

    def record_match(self, other, offset, *args, **kwargs):
        if not kwargs.get("context_retry"):
            matches.append(offset)
        return match(self, other, offset, *args, **kwargs)

    monkeypatch.setattr(RadixKey, "__getitem__", record_slice)
    monkeypatch.setattr(RadixKey, "match_at", record_match)
    result = cache.insert(
        InsertParams(
            key=key, value=slots, context_resident=resident, context_owned=owned
        )
    )
    assert result.prefix_len == 12
    assert slices == [(12, 16), (16, 20), (20, 32)]
    assert matches == [0, 2, 5, 6, 9]
    assert allocator.available_size() == 128 - 28
    for end in (29, 29, 32):
        matches.clear()
        hit = cache.match_prefix(MatchPrefixParams(key=key[:end], context_retry=True))
        assert matches == [0, 2, 5, 6, 9, 12, 16, 20] + ([29] if end == 32 else [])
        assert not hit.context_retry and hit.context_exact_prefix_len == end
        assert torch.equal(hit.device_indices, torch.cat((old, slots[12:end])))
        assert torch.equal(hit.context_source_positions, layout.positions[:end])
        assert hit.context_source_positions.dtype == torch.int32
        assert torch.equal(hit.context_resident, hit.device_indices >= 0)
    key.context.append_tokens(array("q", [42]), next_position=32)


def test_longer_retry_and_equal_length_exact_preference(compiler, cpu_drop_cache):
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator = cpu_drop_cache
    tokens = list(range(48))
    drops = {12: [(0, 6)], 36: [(6, 9)]}
    source = RadixKey.from_context(compiler(*args(tokens, drops, [17, 43])))
    target = RadixKey.from_context(compiler(*args(tokens[:36], {12: drops[12]}, [17])))
    slots = allocator.alloc(48)
    cache.insert(InsertParams(key=source, value=slots))
    hit = cache.match_prefix(MatchPrefixParams(key=target, context_retry=True))
    assert hit.context_retry and hit.context_exact_prefix_len == source.match(target)
    assert torch.equal(hit.device_indices, slots[:36])
    assert hit.context_source_positions.tolist() == list(source.context.positions[:36])
    exact = allocator.alloc(36)
    result = cache.insert(InsertParams(key=target, value=exact))
    hit = cache.match_prefix(MatchPrefixParams(key=target, context_retry=True))
    assert not hit.context_retry and hit.context_exact_prefix_len == 36
    assert torch.equal(
        hit.device_indices[result.prefix_len :], exact[result.prefix_len :]
    )
