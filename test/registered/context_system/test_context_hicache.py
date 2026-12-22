"""CPU HiCache integration. DMA mutates KV only at the completion event."""

from array import array
from types import SimpleNamespace as NS

import pytest
import torch
from sglang.srt.context_system.capabilities import validate_context_config
from test_ir import args
from test_occurrence_ownership import expiry_for

pytest_plugins = ("test_ir",)


def config(**changes):
    values = {
        "enable_hierarchical_cache": True,
        "page_size": 1,
        "device": "cpu",
        "disaggregation_mode": "null",
        "pp_size": 1,
        "dcp_size": 1,
        "attn_cp_size": 1,
        "kv_cache_dtype": "auto",
        "attention_backend": "fa3",
        "prefill_attention_backend": None,
        "decode_attention_backend": None,
        "speculative_algorithm": None,
        "dllm_algorithm": None,
        "enable_deterministic_inference": False,
        "radix_cache_backend": None,
    }
    values.update(changes)
    return NS(**values)


def model(arch="Qwen3MoeForCausalLM", **changes):
    return NS(
        hf_config=NS(architectures=[arch]),
        is_multimodal=False,
        dtype=torch.bfloat16,
        **changes,
    )


POLICIES = ["write_back", "write_through", "write_through_selective"]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "io,layout",
    [
        ("kernel", "layer_first"),
        ("kernel", "page_first"),
        ("direct", "layer_first"),
        ("direct", "page_first_direct"),
    ],
)
def test_dram_gate(policy, io, layout, monkeypatch):
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
    validate_context_config(
        config(
            hicache_write_policy=policy,
            hicache_io_backend=io,
            hicache_mem_layout=layout,
        ),
        model(),
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"page_size": 16},
        {"hicache_storage_backend": "file"},
        {"enable_storage": True},
        {"hicache_host_memory_mode": "buffer_only"},
        {"hicache_write_policy": "other"},
        {"hicache_io_backend": "kernel_ascend"},
        {"hicache_mem_layout": "page_head"},
        {"hicache_io_backend": "direct", "hicache_mem_layout": "page_first"},
        {"enable_session_radix_cache": True},
        {"enable_hisparse": True},
        {"enable_deterministic_inference": True},
        {"enable_external_cache_linker": True},
        {"enable_unified_cache_external_linker": True},
        {"kv_events_config": "{}"},
        {"enable_kv_cache_events": True},
        {"speculative_algorithm": "EAGLE"},
        {"dllm_algorithm": "LowConfidence"},
        {"disaggregation_mode": "prefill"},
        {"disaggregation_mode": "decode"},
        {"disable_radix_cache": True},
    ],
)
def test_reject_unsupported(changes, monkeypatch):
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
    with pytest.raises(ValueError):
        validate_context_config(config(**changes), model())


def test_reject_hybrid_and_paged(monkeypatch):
    monkeypatch.setenv("SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND", "python")
    for cfg in (
        model(is_hybrid_swa=True),
        model(is_mamba=True),
        model(is_linear_attention=True),
        model("Qwen3_5ForCausalLM"),
    ):
        with pytest.raises(ValueError):
            validate_context_config(config(), cfg)
    mixed = model()
    mixed.hf_config.layer_types = ["full_attention", "linear_attention"]
    with pytest.raises(ValueError, match="FULL-only"):
        validate_context_config(config(), mixed)
    ds = model("DeepseekV4ForCausalLM")
    ds.hf_config.model_type = "deepseek_v41"
    with pytest.raises(ValueError, match="HiCache"):
        validate_context_config(config(page_size=256, attention_backend="dsv4"), ds)


class Host:
    size_per_token = 16
    shared_allocation_domain = None
    layout = "layer_first"

    def __init__(self, size):
        from sglang.srt.mem_cache.hicache_storage import PoolName

        self.anchor_entry = NS(
            name=PoolName.KV,
            host_pool=self,
            host_evict_fn=None,
            layer_mapper=None,
            packed_draft_device_pools=(),
        )
        self.entry_map = {PoolName.KV: self.anchor_entry}
        self.kv = torch.full((size, 2), -777, dtype=torch.int64)
        self.free_ids = set(range(size))

    def available_size(self):
        return len(self.free_ids)

    def free(self, ids, **kwargs):
        values = ids.tolist()
        assert len(set(values)) == len(values)
        assert all(0 <= i < len(self.kv) and i not in self.free_ids for i in values)
        self.free_ids.update(values)
        self.kv[ids] = -777
        return len(values)

    def resolve_host_transfers(self, extra, **kwargs):
        assert not extra

    def alloc(self, n, *, reclaim=None):
        if n > len(self.free_ids):
            return None
        ids = sorted(self.free_ids)[:n]
        self.free_ids.difference_update(ids)
        return torch.tensor(ids, dtype=torch.int64)


class Engine:
    """A queued copy cannot read a recycled source or write a recycled destination."""

    def __init__(self, host, allocator):
        self.host = host
        self.allocator = allocator
        self.device = torch.full((129, 2), -999, dtype=torch.int64)
        self.loads = []
        self.writes = []
        self.on_write = self.on_load = None
        self.fences = []
        self.host_to_device_stream = NS(wait_stream=self.fences.append)
        self.write_fences = []
        self.device_to_host_stream = NS(wait_stream=self.write_fences.append)

    def transfer(self, transfers, load):
        (t,) = transfers
        h, d = t.host_indices, t.device_indices
        assert bool((d > 0).all()) and len(h) == len(d)
        assert len(set(h.tolist())) == len(h)
        source, dest, src, dst = (
            (self.host.kv, self.device, h, d)
            if load
            else (self.device, self.host.kv, d, h)
        )
        expected = source[src].clone()

        def complete():
            callback = self.on_load if load else self.on_write
            if callback:
                callback()
            assert not self.host.free_ids.intersection(h.tolist())
            assert not set(self.allocator.get_all_free_pages().tolist()).intersection(
                d.tolist()
            )
            assert torch.equal(expected, source[src])
            dest[dst] = source[src]
            (self.loads if load else self.writes).append(expected[:, 0].tolist())

        return NS(
            start_event=None,
            finish_event=NS(synchronize=complete),
            timing_enabled=False,
        )

    def submit_device_to_host(self, transfers):
        return self.transfer(transfers, False)

    def submit_host_to_device(self, transfers, **kwargs):
        return self.transfer(transfers, True)


@pytest.fixture
def build(monkeypatch, compiler):
    from sglang.srt.mem_cache import allocation
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs

    class Controller(HybridCacheController):
        def __init__(self, allocator, host, policy):
            self.mem_pool_device_allocator = allocator
            self.mem_pool_host = host
            self.l2_transfer_engine = Engine(host, allocator)
            self.mem_pool_device = self.l2_transfer_engine.device
            host.anchor_entry.device_pool = self.mem_pool_device
            self.device = "cpu"
            self.write_policy = policy
            self.enable_storage = False
            self.load_fence_stream = object()
            self.transfer_layer_id_max = 1
            self.io_backend = "kernel"
            self.write_queue, self.ack_write_queue = [], []
            self.load_queue, self.ack_load_queue = [], []

    def make(policy="write_back", *, size=128, disabled=False):
        reset_context()
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                page_size=1,
                context_attention_mode="interval",
                disable_drop_aware_eviction=disabled,
            ),
            role="scheduler",
        )
        monkeypatch.setattr(allocation, "support_triton", lambda _: False)
        rows = ReqToTokenPool(
            size=3, max_context_len=40, device="cpu", enable_memory_saver=False
        )
        allocator = TokenToKVPoolAllocator(128, torch.bfloat16, "cpu", None, False)
        full = ComponentType.FULL
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=rows,
                token_to_kv_pool_allocator=allocator,
                page_size=1,
                tree_components=(full,),
                tree_core_backend="python",
            )
        )
        host = Host(size)
        controller = Controller(allocator, host, policy)
        cache.cache_controller = controller
        cache.components[full]._full_kv_pool_host = host
        cache.host_pool_group = host
        cache.is_write_back = policy == "write_back"
        cache.write_through_threshold = 1 if policy == "write_through" else 2
        cache.load_back_threshold = 256  # Context reloads must work even for one row.
        cache.tree_core.set_hicache_enabled()
        return NS(
            cache=cache,
            rows=rows,
            core=cache.tree_core,
            alloc=allocator,
            host=host,
            io=controller.l2_transfer_engine,
            ctrl=controller,
            full=full,
            compiler=compiler,
        )

    try:
        yield make
    finally:
        reset_context()


def insert(rt, key):
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams

    ids = rt.alloc.alloc(len(key))
    raw = torch.arange(len(key))
    rt.io.device[ids] = torch.stack([raw, 1000 + raw], dim=1)
    rt.cache.insert(InsertParams(key=key, value=ids))


def match(rt, key, **kw):
    from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams

    return rt.cache.match_prefix(
        MatchPrefixParams(key=key, need_context_metadata=True, **kw)
    )


def evict(rt, n):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    return rt.cache.evict(EvictParams(num_tokens=n)).num_tokens_evicted


def request(rt, tokens, drops, repositions=()):
    from sglang.srt.context_system.planner import ContextProgram
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    layout = rt.compiler(*args(tokens, drops, list(repositions)))
    program = ContextProgram(layout, expiry_for(len(tokens), drops))
    req = Req(
        "hc",
        "",
        array("q", tokens),
        SamplingParams(max_new_tokens=2),
        context_program=program.to_wire(),
    )
    req.init_next_round_input(rt.cache)
    return req


def reload(rt, req, quota=None):
    from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

    return rt.cache.init_load_back(
        InitLoadBackParams(
            best_match_node=req.best_match_node,
            host_hit_length=req.host_hit_length,
            mem_quota=quota,
            req=req,
        )
    )


def check(rt, protected=0):
    rt.core.sanity_check([], [])
    live = rt.cache.all_values_flatten().tolist()
    free = rt.alloc.get_all_free_pages().tolist()
    assert sorted(live + free) == list(range(1, 129))
    assert rt.cache.protected_size() == protected
    assert rt.cache.evictable_size() + protected == len(live)
    reserved = []
    for node in rt.core._collect_all_nodes():
        cd = node.component_data[rt.full]
        if node is rt.core.root_node:
            continue
        assert cd.host_lock_ref == 0 and node.context_load_generation is None
        assert (
            node.write_through_pending_id is None and node.load_back_pending_id is None
        )
        if cd.host_value is not None:
            reserved.extend(cd.host_value.tolist())
            assert len(cd.host_value) == len(node.key)
        if node.context_hole:
            assert (cd.value == -1).all()
    assert sorted(reserved + list(rt.host.free_ids)) == list(range(len(rt.host.kv)))
    assert not rt.cache.ongoing_load_back and not rt.cache.ongoing_write_through


def drain(rt):
    check(rt)
    evict(rt, 128)
    rt.cache.evict_host(10000)
    check(rt)
    assert rt.alloc.available_size() == 128
    assert rt.host.available_size() == len(rt.host.kv)
    assert not rt.core.root_node.children


def structured(rt, n, drops, repositions=()):
    from sglang.srt.mem_cache.radix_cache import RadixKey

    layout = rt.compiler(*args(list(range(n)), drops, list(repositions)))
    return RadixKey.from_context(layout), layout


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("prefix", [0, 6])
def test_stage1_exact_host_tail_and_publication(build, policy, prefix):
    rt = build(policy, disabled=True)
    drops = {9: [(1, 4)]}
    key, layout = structured(rt, 22, drops, [14])
    insert(rt, key)
    if policy == "write_through_selective":
        insert(rt, key)
    rt.cache.writing_check(write_back=True)
    if prefix:
        match(rt, key[:prefix])
    assert evict(rt, 1) == 22 - prefix
    hit = match(rt, key, context_retry=True)
    assert len(hit.device_indices) == prefix
    assert hit.last_device_node != hit.best_match_node == hit.last_host_node
    assert hit.host_hit_length == 22 - prefix and hit.context_exact_prefix_len == 22
    assert not hit.context_retry
    assert torch.equal(hit.context_source_positions, layout.positions)
    assert hit.context_resident.tolist() == [True] * prefix + [False] * (22 - prefix)
    published = match(rt, key, context_cache_publication=True)
    assert len(published.device_indices) == prefix and not published.host_hit_length
    check(rt)
    req = request(rt, list(range(24)), drops, [14])
    assert req.needs_host_load_back() and req.context_host_demand.sum() == 22 - prefix
    rt.io.device[rt.alloc.get_all_free_pages()] = -99
    indices, anchor = reload(rt, req)
    assert anchor == req.last_node == hit.best_match_node
    assert indices.tolist() == req.prefix_indices[prefix:].tolist()
    assert req.context_resident.all() and not req.needs_host_load_back()
    assert req.context_recovery_plan.intervals == ((22, 24),)
    assert req.materialized_host_hit_len() == 22 - prefix
    assert rt.io.loads == [list(range(prefix, 22))]
    # No edge may retain the allocator's full free-list storage.
    restored = rt.core.node_by_id(anchor).component_data[rt.full].value
    assert (
        restored.untyped_storage().nbytes() == (22 - prefix) * restored.element_size()
    )
    assert rt.io.fences == [rt.ctrl.load_fence_stream]
    assert torch.equal(req.context_source_positions, layout.positions)
    assert rt.io.device[req.prefix_indices].tolist() == [
        [i, 1000 + i] for i in range(22)
    ]
    drain(rt)


def test_retry_does_not_take_compatible_host_branch(build):
    rt = build(disabled=True)
    drops = {12: [(0, 6)], 36: [(6, 9)]}
    src, _ = structured(rt, 48, drops, [17, 43])
    target, _ = structured(rt, 36, {12: drops[12]}, [17])
    insert(rt, src)
    assert match(rt, target, context_retry=True).context_retry
    assert evict(rt, 128) == 48
    hit = match(rt, target, context_retry=True)
    assert not hit.context_retry
    assert len(hit.device_indices) == 0
    assert hit.host_hit_length == src.match(target) < 36
    assert not rt.io.loads
    drain(rt)


DROPS = {7: [(0, 2)], 44: [(8, 11), (16, 18)]}
HOLES = [0, 1, 8, 9, 10, 16, 17]


def holes(rt, *, during_write=False):
    key, layout = structured(rt, 56, DROPS)
    insert(rt, key)
    if not during_write:
        rt.cache.writing_check(write_back=True)
    anchor = match(rt, key).last_device_node
    lease = rt.cache.inc_lock_ref(anchor).to_dec_params()
    rt.cache.configure_context_drop_lock(anchor, lease, layout.keep_mask)
    assert lease.context_skip_ranges == ((0, 2), (8, 11), (16, 18))
    if during_write:
        assert evict(rt, 128) == 0
        assert len(rt.cache.ongoing_write_through[anchor].publish_node_ids) == 6
        rt.cache.writing_check(write_back=True)
    assert evict(rt, 128) == 7
    assert rt.alloc.available_size() == 128 - 49
    return anchor, lease, key


def branch(rt):
    return request(rt, list(range(40)) + [80, 81, 82, 83], {7: DROPS[7]})


@pytest.mark.parametrize("policy", POLICIES)
def test_two_live_holes_one_dead_and_scheduled_forward(build, policy):
    from sglang.srt.mem_cache.common import release_kv_cache
    from test_context_multihole_recovery import adder_for, prepare_batch

    rt = build(policy)
    anchor, lease, key = holes(rt, during_write=policy == "write_through")
    if policy == "write_through":
        assert rt.io.writes == [list(range(56))]
    else:
        assert sorted(i for row in rt.io.writes for i in row) == HOLES
    hit = match(rt, key)
    assert torch.where(~hit.context_resident)[0].tolist() == HOLES
    assert len(rt.core.evictable_host_holes) == 3
    check(rt, 49)
    rt.cache.dec_lock_ref(anchor, lease)
    req = branch(rt)
    assert req.needs_host_load_back()
    assert req.context_host_demand.nonzero().flatten().tolist() == HOLES[2:]
    assert req.context_usage is None
    adder = adder_for(rt.cache, rt.alloc, None)
    adder.add_one_req(req, False, None)
    assert adder.can_run_list == [req]
    assert rt.io.loads == [HOLES[2:]]
    assert req.context_recovery_plan.intervals == ((40, 44),)
    assert req.context_resident.tolist() == [False] * 2 + [True] * 38
    assert req.prefix_indices[:2].tolist() == [-1, -1]
    assert rt.io.device[req.prefix_indices[2:], 0].tolist() == list(range(2, 40))
    assert req.host_loaded_length == 5 and not req.needs_host_load_back()
    assert len(rt.core.evictable_host_holes) == 1
    batch = prepare_batch(req, rt.cache, rt.alloc, rt.rows, chunked=False)
    assert batch.prefill_input_ids_cpu.tolist() == [80, 81, 82, 83]
    batch.context_completions[0].complete(rt.alloc)
    release_kv_cache(req, rt.cache, is_insert=False)
    drain(rt)


def test_host_reclaim_does_not_remove_leased_path_and_m3_recomputes(build):
    from sglang.srt.mem_cache.common import release_kv_cache
    from test_context_multihole_recovery import adder_for, prepare_batch

    rt = build()
    anchor, lease, key = holes(rt)
    before = set(rt.core.evictable_host_holes)
    assert rt.cache.evict_host(128) == 7
    assert not rt.core.evictable_host_holes
    assert all(
        n.context_path_ref == 1 and n.context_hole and not n.backuped for n in before
    )
    assert match(rt, key).best_match_node == anchor
    check(rt, 49)
    rt.cache.dec_lock_ref(anchor, lease)
    req = branch(rt)
    assert not req.needs_host_load_back()
    adder = adder_for(rt.cache, rt.alloc, None)
    adder.add_one_req(req, False, None)
    assert req.context_window_plan[0].recovery_window.spans == ((8, 11), (16, 18))
    batch = prepare_batch(req, rt.cache, rt.alloc, rt.rows)
    assert batch.prefill_input_ids_cpu.tolist() == HOLES[2:]
    batch.context_completions[0].complete(rt.alloc)
    release_kv_cache(req, rt.cache, is_insert=False)
    assert not rt.io.loads
    drain(rt)


def test_cold_backup_without_space_keeps_logical_hole(build):
    rt = build(size=0)
    anchor, lease, _key = holes(rt)
    check(rt, 49)
    assert not rt.io.writes
    assert not rt.core.evictable_host_holes
    rt.cache.dec_lock_ref(anchor, lease)
    req = branch(rt)
    assert req.context_recovery_plan.intervals == ((8, 11), (16, 18), (40, 44))
    drain(rt)


def test_split_host_hole_and_pending_reload(build):
    rt = build()
    anchor, lease, key = holes(rt)
    mid = match(rt, key[:9])
    left = rt.core.node_by_id(mid.best_match_node)
    right = next(iter(left.children.values()))
    assert left.context_hole and right.context_hole
    for n, raw in ((left, [8]), (right, [9, 10])):
        assert n.context_path_ref == 1 and n.context_drop_eligible
        assert rt.io.host.kv[n.component_data[rt.full].host_value, 0].tolist() == raw
    req = branch(rt)

    def split():
        assert right.context_load_generation is not None
        assert right.context_hole
        assert rt.cache.evict_host(100) == 2  # only the dead hole is unpinned
        part = match(rt, key[:10])
        new = rt.core.node_by_id(part.best_match_node)
        assert new.context_load_generation is right.context_load_generation
        for n in (new, right):
            cd = n.component_data[rt.full]
            assert (
                cd.host_lock_ref == 1 and cd.lock_ref == 1 and n.context_path_ref == 1
            )
            assert n.context_hole and len(cd.host_value) == 1 and cd.value.item() == -1

    rt.io.on_load = split
    reload(rt, req)
    assert rt.io.loads == [HOLES[2:]]
    assert rt.io.device[req.prefix_indices[2:], 0].tolist() == list(range(2, 40))
    rt.cache.dec_lock_ref(anchor, lease)
    drain(rt)


@pytest.mark.parametrize("fail", ["quota", "allocation", "submit"])
def test_failed_h2d_releases_and_replans(build, fail, monkeypatch):
    rt = build()
    anchor, lease, _key = holes(rt)
    rt.cache.dec_lock_ref(anchor, lease)
    req = branch(rt)
    before = rt.alloc.available_size()
    with monkeypatch.context() as patch:
        if fail == "allocation":
            patch.setattr(rt.ctrl, "load", lambda **kw: None)
        if fail == "submit":

            def crash():
                raise RuntimeError("injected completion failure")

            rt.io.on_load = crash
            with pytest.raises(RuntimeError, match="injected"):
                reload(rt, req)
        else:
            reload(rt, req, quota=0 if fail == "quota" else None)
            assert not req.needs_host_load_back()
            assert req.context_recovery_plan.intervals == ((8, 11), (16, 18), (40, 44))
    assert rt.alloc.available_size() == before
    assert not rt.io.loads
    check(rt)
    drain(rt)


def test_native_tail_still_uses_layer_queue(build):
    from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    rt = build()
    rt.cache.load_back_threshold = 1
    key = RadixKey(array("q", range(8)))
    insert(rt, key)
    assert evict(rt, 1) == 8
    hit = match(rt, key)
    assert hit.host_hit_length == 8
    req = NS(
        rid="plain",
        kv=NS(mamba_pool_idx=None),
        last_node=hit.last_device_node,
        swa_host_hit_length=0,
        mamba_host_hit_length=0,
    )
    slots, anchor = rt.cache.init_load_back(
        InitLoadBackParams(
            best_match_node=hit.best_match_node, host_hit_length=8, req=req
        )
    )
    assert len(slots) == 8 and anchor == hit.best_match_node
    assert len(rt.ctrl.load_queue) == 1 and not rt.io.loads
    op = rt.ctrl.load_queue.pop()
    ack = rt.io.submit_host_to_device(
        rt.ctrl._l2_transfers(op.host_indices, op.device_indices)
    )
    ack.node_ids = op.node_ids
    rt.ctrl.ack_load_queue.append(ack)
    rt.cache.loading_check(finish_count=1)
    assert rt.io.loads == [list(range(8))]
    drain(rt)


@pytest.mark.parametrize(
    "field",
    [
        "enable_storage",
        "is_host_memory_buffer_only",
        "enable_session_radix_cache",
        "enable_external_cache_linker",
        "is_eagle",
        "component_types",
        "page_size",
    ],
)
def test_tree_gate_precedes_any_split(build, monkeypatch, field):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    rt = build()
    key, _ = structured(rt, 22, {9: [(1, 4)]})
    insert(rt, key)
    before = set(rt.core._collect_all_nodes())
    values = {"component_types": (rt.full, ComponentType.MAMBA), "page_size": 256}
    with monkeypatch.context() as patch:
        patch.setattr(rt.core, field, values.get(field, True))
        with pytest.raises(ValueError):
            match(rt, key[:13])
    assert set(rt.core._collect_all_nodes()) == before
    drain(rt)


@pytest.mark.parametrize("policy", POLICIES)
def test_only_proven_dead_rows_skipped_on_fully_cold_tail(build, policy):
    rt = build(policy)
    drops = {9: [(1, 4)]}
    key, _ = structured(rt, 22, drops)
    insert(rt, key)
    if policy == "write_through_selective":
        insert(rt, key)
    rt.cache.writing_check(write_back=True)
    assert evict(rt, 1) == 22
    # At expiry == matched the new Delta is outside the matched key.
    req = request(rt, list(range(26)), {**drops, 22: [(12, 16)]})
    assert req.context_host_demand.nonzero().flatten().tolist() == [0, *range(4, 22)]
    reload(rt, req)
    assert rt.io.loads == [[0, *range(4, 22)]]
    assert req.prefix_indices[1:4].tolist() == [-1] * 3
    assert rt.io.device[req.prefix_indices[12:16], 0].tolist() == [12, 13, 14, 15]
    assert req.context_recovery_plan.intervals == ((22, 26),)
    assert len(rt.core.evictable_host_holes) == 1
    assert req.host_loaded_length == 19
    drain(rt)


def test_one_transfer_mixes_interior_and_tail_but_keeps_ordinary_queue(build):
    rt = build()
    anchor, lease, _ = holes(rt)
    rt.cache.dec_lock_ref(anchor, lease)
    assert evict(rt, 1) == 38
    req = branch(rt)
    assert len(req.prefix_indices) == 18
    assert req.host_hit_length == 5 + 22
    other = object()
    rt.ctrl.load_queue.append(other)
    tail, _ = reload(rt, req)
    assert rt.ctrl.load_queue.pop() is other
    assert not rt.ctrl.load_queue and not rt.ctrl.ack_load_queue
    assert len(tail) == 22
    assert rt.io.loads == [[*HOLES[2:], *range(18, 40)]]
    assert req.context_recovery_plan.intervals == ((40, 44),)
    assert rt.io.device[req.prefix_indices[2:], 0].tolist() == list(range(2, 40))
    drain(rt)


def test_all_host_holes_dead_no_transfer(build):
    rt = build()
    anchor, lease, _ = holes(rt)
    rt.cache.dec_lock_ref(anchor, lease)
    req = request(rt, list(range(58)), DROPS)
    assert not req.needs_host_load_back() and req.context_host_demand is None
    assert req.context_recovery_plan.intervals == ((56, 58),)
    assert req.context_resident.nonzero().numel() == 49
    assert not rt.io.loads
    drain(rt)


@pytest.mark.parametrize("fail", [False, True])
def test_cold_backup_split_before_completion(build, fail):
    rt = build()
    key, layout = structured(rt, 32, {20: [(2, 8)]})
    insert(rt, key)
    anchor = match(rt, key).last_device_node
    lease = rt.cache.inc_lock_ref(anchor).to_dec_params()
    rt.cache.configure_context_drop_lock(anchor, lease, layout.keep_mask)
    fragments = []

    def split_once():
        rt.io.on_write = None
        left = rt.core.node_by_id(match(rt, key[:5]).best_match_node)
        right = next(iter(left.children.values()))
        fragments.extend((left, right))
        for edge in fragments:
            assert edge.write_through_pending_id == right.id
            assert not edge.context_hole and edge.context_path_ref == 1
            assert edge.component_data[rt.full].lock_ref == 1
            assert len(edge.component_data[rt.full].host_value) == 3
        assert rt.cache.evict_host(128) == 0
        if fail:
            raise RuntimeError("injected cold backup failure")

    rt.io.on_write = split_once
    if fail:
        with pytest.raises(RuntimeError, match="injected cold"):
            evict(rt, 6)
        assert all(not n.backuped and not n.context_hole for n in fragments)
        assert not rt.ctrl.ack_write_queue and not rt.ctrl.write_queue
        assert rt.host.available_size() == 128
        check(rt, 26)
    assert evict(rt, 6) == 6
    assert len(fragments) == 2
    assert rt.io.write_fences == [rt.ctrl.load_fence_stream] * (3 if fail else 1)
    assert all(n.context_hole and n.backuped for n in fragments)
    assert sorted(i for row in rt.io.writes for i in row) == list(range(2, 8))
    check(rt, 26)
    rt.cache.dec_lock_ref(anchor, lease)
    drain(rt)


def test_stale_reload_generation_does_not_publish_or_leak(build, monkeypatch):
    rt = build()
    anchor, lease, _ = holes(rt)
    rt.cache.dec_lock_ref(anchor, lease)
    req = branch(rt)
    available = rt.alloc.available_size()
    commit = rt.core.commit_context_load
    with monkeypatch.context() as patch:
        patch.setattr(
            rt.core,
            "commit_context_load",
            lambda nid, xfer, gen, ids: commit(nid, xfer, object(), ids),
        )
        with pytest.raises(RuntimeError, match="Stale"):
            reload(rt, req)
    assert rt.alloc.available_size() == available
    assert len(rt.core.evictable_host_holes) == 3
    drain(rt)


def test_mixed_host_and_logical_holes_repair_only_the_missing_interval(build):
    from sglang.srt.mem_cache.common import release_kv_cache
    from test_context_multihole_recovery import adder_for, prepare_batch

    rt = build()
    anchor, lease, key = holes(rt)
    # Make [16,18) the coldest host copy. Reclaim only that one.
    match(rt, key[:15])
    assert rt.cache.evict_host(1) == 2
    rt.cache.dec_lock_ref(anchor, lease)
    req = branch(rt)
    assert req.context_host_demand.nonzero().flatten().tolist() == [8, 9, 10]
    adder = adder_for(rt.cache, rt.alloc, None)
    adder.add_one_req(req, False, None)
    assert adder.can_run_list == [req] and rt.io.loads == [[8, 9, 10]]
    assert req.context_recovery_plan.intervals == ((16, 18), (40, 44))
    assert len(req.prefix_indices) == 16
    assert req.context_recovery_source[2].nonzero().numel() == 36
    batch = prepare_batch(req, rt.cache, rt.alloc, rt.rows)
    assert batch.prefill_input_ids_cpu.tolist() == [16, 17]
    batch.context_completions[0].complete(rt.alloc)
    release_kv_cache(req, rt.cache, is_insert=False)
    drain(rt)


def test_pressure_pins_sources_before_device_allocation(build):
    from sglang.srt.mem_cache.radix_cache import RadixKey

    rt = build(size=7)
    anchor, lease, _ = holes(rt)
    rt.cache.dec_lock_ref(anchor, lease)
    insert(rt, RadixKey(array("q", range(200, 279))))
    assert rt.alloc.available_size() == rt.host.available_size() == 0
    req = branch(rt)
    reload(rt, req)
    # Making room in HBM also tried to reclaim DRAM. Only the dead hole
    # could be recycled while the other two were still needed by H2D.
    assert rt.io.loads == [HOLES[2:]]
    assert rt.io.device[req.prefix_indices[2:], 0].tolist() == list(range(2, 40))
    assert req.context_recovery_plan.intervals == ((40, 44),)
    drain(rt)


@pytest.mark.parametrize(
    "io,layout",
    [
        ("kernel", "layer_first"),
        ("kernel", "page_first"),
        ("direct", "layer_first"),
        ("direct", "page_first_direct"),
    ],
)
def test_transfer_index_mapping_on_unsorted_slots(build, io, layout):
    rt = build(disabled=True)
    rt.ctrl.io_backend = io
    rt.host.layout = layout
    rt.host.supports_per_pool_backup_indices = False
    rt.host.can_use_write_back_jit = False
    drops = {7: [(0, 2)]}
    key, _ = structured(rt, 16, drops)
    insert(rt, key)
    assert evict(rt, 1) == 16
    node = rt.core.node_by_id(match(rt, key).last_host_node)
    cd = node.component_data[rt.full]
    # Permute physical backing independently of raw order. The direct
    # layer_first backend sorts host indices and must permute targets too.
    cd.host_value = cd.host_value.flip(0)
    rt.host.kv[cd.host_value] = rt.host.kv[cd.host_value].flip(0)
    req = request(rt, list(range(18)), drops)
    reload(rt, req)
    assert rt.io.device[req.prefix_indices, 0].tolist() == list(range(16))
    drain(rt)


def test_quota_declines_tail_without_phantom_residency(build):
    rt = build(disabled=True)
    drops = {7: [(0, 2)]}
    key, _ = structured(rt, 16, drops)
    insert(rt, key)
    match(rt, key[:5])
    assert evict(rt, 1) == 11
    req = request(rt, list(range(18)), drops)
    assert req.host_hit_length == 11
    reload(rt, req, quota=5)
    assert req.host_loaded_length == 0 and not rt.io.loads
    assert req.context_exact_prefix_len == len(req.context_source_positions) == 5
    assert req.context_resident.tolist() == [True] * 5
    assert req.context_recovery_plan.intervals == ((5, 18),)
    assert req.best_match_node == req.last_node == req.last_host_node
    drain(rt)


@pytest.mark.parametrize("busy", ["running", "admitted"])
def test_busy_quota_preserves_host_hit_until_next_tick(build, busy):
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.schedule_policy import AddReqResult
    from sglang.srt.mem_cache.common import release_kv_cache
    from test_context_multihole_recovery import adder_for, prepare_batch

    rt = build(disabled=True)
    drops = {9: [(1, 4)]}
    key, _ = structured(rt, 22, drops)
    insert(rt, key)
    match(rt, key[:5])
    assert evict(rt, 1) == 17
    req = request(rt, list(range(24)), drops)
    demand = req.context_host_demand
    plan = req.context_recovery_plan
    anchor = req.best_match_node
    adder = adder_for(rt.cache, rt.alloc, None)
    if busy == "running":
        adder.running_batch = ScheduleBatch(
            reqs=[NS(sampling_params=req.sampling_params, output_ids=[])], device="cpu"
        )
    else:
        adder.can_run_list.append(object())
    # The transfer itself fits. Its 5 newly locked resident rows cost extra.
    adder.memory_budget.total_offset = 107
    assert adder.rem_total_tokens == 21
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    assert req not in adder.can_run_list and not rt.io.loads
    assert req.context_host_demand is demand and req.context_recovery_plan is plan
    assert req.best_match_node == anchor and req.host_hit_length == 17
    assert req.context_usage is None and not req.context_admission_error
    check(rt)

    # A subsequent idle tick can admit the request with a single H2D.
    if busy == "running":
        req.init_next_round_input(rt.cache)
    idle = adder_for(rt.cache, rt.alloc, None)
    idle.add_one_req(req, False, None)
    assert idle.can_run_list == [req] and req.host_loaded_length == 17
    assert rt.io.loads == [list(range(5, 22))]
    assert req.context_recovery_plan.intervals == ((22, 24),)
    batch = prepare_batch(req, rt.cache, rt.alloc, rt.rows, chunked=False)
    assert batch.prefill_input_ids_cpu.tolist() == [22, 23]
    batch.context_completions[0].complete(rt.alloc)
    release_kv_cache(req, rt.cache, is_insert=False)
    drain(rt)


@pytest.mark.parametrize("chunk", [0, -1])
def test_exhausted_chunk_skips_host_admission(build, monkeypatch, chunk):
    from sglang.srt.managers.schedule_policy import AddReqResult
    from test_context_multihole_recovery import adder_for

    rt = build(disabled=True)
    drops = {9: [(1, 4)]}
    key, _ = structured(rt, 22, drops)
    insert(rt, key)
    assert evict(rt, 1) == 22
    req = request(rt, list(range(24)), drops)
    adder = adder_for(rt.cache, rt.alloc, chunk)
    monkeypatch.setattr(
        rt.cache, "init_load_back", lambda _: pytest.fail("unexpected H2D")
    )
    assert adder.add_one_req(req, False, None) == AddReqResult.NO_TOKEN
    assert req.host_hit_length == 22 and not rt.io.loads
    drain(rt)


@pytest.mark.parametrize(
    "reason", ["idle", "idle_oversize", "busy_oversize", "busy_reclaimed"]
)
def test_declined_load_replans_when_waiting_cannot_help(build, monkeypatch, reason):
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.schedule_policy import AddReqResult
    from test_context_multihole_recovery import adder_for

    rt = build(disabled=True)
    drops = {9: [(1, 4)]}
    key, _ = structured(rt, 22, drops)
    insert(rt, key)
    match(rt, key[:5])
    assert evict(rt, 1) == 17
    req = request(rt, list(range(26)), drops)
    adder = adder_for(rt.cache, rt.alloc, None)
    running = (
        []
        if reason.startswith("idle")
        else [NS(sampling_params=req.sampling_params, output_ids=[])]
    )
    adder.running_batch = ScheduleBatch(reqs=running, device="cpu")
    adder.memory_budget.total_offset = 128
    if reason == "busy_reclaimed":
        assert rt.cache.evict_host(17) == 17
    with monkeypatch.context() as patch:
        if reason.endswith("oversize"):
            # Only the 17 host rows would fit, not the entire locked path.
            patch.setattr(rt.alloc, "size", 21)
        result = adder.add_one_req(req, False, None)
        assert result == AddReqResult.NO_TOKEN
        if reason.endswith("oversize"):
            assert "simultaneous KV tokens" in req.context_admission_error
    assert not req.needs_host_load_back() and req.context_host_demand is None
    assert not rt.io.loads and req.context_exact_prefix_len == 5
    assert req.context_recovery_plan.intervals == ((5, 26),)
    assert req.best_match_node == req.last_node
    drain(rt)


@pytest.mark.parametrize("fail_alloc", [False, True])
def test_dead_tail_anchor_pinned_through_cold_backup_pressure(
    build, monkeypatch, fail_alloc
):
    from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams
    from sglang.srt.mem_cache.radix_cache import RadixKey

    rt = build(size=16)
    key, _ = structured(rt, 16, {7: [(0, 2)]})
    insert(rt, key)
    assert evict(rt, 1) == 16
    anchor = rt.core.node_by_id(match(rt, key).last_host_node)
    # Inject the sparse mask at the transfer boundary. The original ID stays
    # on the skipped suffix when the one fully cold edge splits at row 12.
    demand = torch.arange(16) < 12
    params = InitLoadBackParams(
        best_match_node=anchor.id,
        host_hit_length=12,
        req=NS(kv=NS(mamba_pool_idx=None), context_host_demand=demand),
    )
    _, layout = structured(rt, 128, {32: [(2, 14)]})
    victim = RadixKey.from_context(layout, extra_key="pressure")
    insert(rt, victim)
    end = match(rt, victim).last_device_node
    lease = rt.cache.inc_lock_ref(end).to_dec_params()
    rt.cache.configure_context_drop_lock(end, lease, layout.keep_mask)
    assert rt.host.available_size() == rt.alloc.available_size() == 0
    calls = []
    evict_host = rt.cache.evict_host

    def under_pressure(n):
        calls.append(n)
        assert anchor.evicted and not anchor.children and len(anchor.key) == 4
        assert anchor.context_load_generation is None
        assert anchor.component_data[rt.full].host_lock_ref == 1
        assert anchor not in rt.core.evictable_host_leaves
        assert anchor.parent.context_load_generation is not None
        assert anchor.parent.component_data[rt.full].host_lock_ref == 1
        return evict_host(n)

    with monkeypatch.context() as patch:
        patch.setattr(rt.cache, "evict_host", under_pressure)
        if fail_alloc:
            patch.setattr(rt.ctrl, "load", lambda **kw: None)
        row = rt.cache._load_context(params)
    assert calls == [12]
    assert rt.core.node_by_id(anchor.id) is anchor and anchor.backuped
    assert anchor.component_data[rt.full].host_lock_ref == 0
    if fail_alloc:
        assert row is None and not rt.io.loads and anchor.evicted
        assert anchor in rt.core.evictable_host_leaves
    else:
        assert rt.io.loads == [list(range(12))]
        assert rt.io.device[row[:12], 0].tolist() == list(range(12))
        assert row[12:].tolist() == [-1] * 4 and anchor.context_hole
        assert anchor in rt.core.evictable_host_holes
    check(rt, 116)
    rt.cache.dec_lock_ref(end, lease)
    drain(rt)
