"""Insert validation and the one-tokenization public frontend contract."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from test_rules import CharacterTokenizer

pytest_plugins = ("test_rules", "test_context_frontend")


def messages(explicit=False):
    ids = [0, 1, -2, -1, 2, 3]
    return [dict(role="user", content=str(i), **({"index": i} if explicit or i < 0 else {}))
            for i in ids]


@pytest.mark.parametrize("explicit", [False, True])
def test_single_tokenization_and_default_indices(context_modules, explicit):
    rules, provenance, planner = context_modules
    ms = messages(explicit)
    tokenizer = CharacterTokenizer()
    trace = provenance.build_template_token_provenance(
        tokenizer, ms, tools=None, add_generation_prompt=True, enable_thinking=None)
    p = planner.compile_chat_program(ms, trace, None, [-1], {3: -1, -1: -2})
    assert tokenizer.calls == 1
    assert rules.normalize_message_indices(ms) == (0, 1, -2, -1, 2, 3)
    assert sorted(p.input_ids) == sorted(trace.input_ids)
    assert p.to_wire()["version"] == 7
    assert p.to_json_wire()["version"] == 8


@pytest.mark.parametrize("json_wire,old_version", [(False, 5), (True, 6)])
def test_old_insert_window_semantics_rejected(context_modules, json_wire, old_version):
    from test_insert_ir import program

    p = program(context_modules)
    wire = p.to_json_wire() if json_wire else p.to_wire()
    wire["version"] = old_version
    with pytest.raises(ValueError, match="version"):
        context_modules[2].ContextProgram.from_wire(wire, p.input_ids)


@pytest.mark.parametrize("indices,insert,error", [
    ([0, None], {}, "all specify"),
    ([1, 2], {}, "must be 0"),
    ([None, -2, None], {1: -2}, "without gaps"),
    ([None, -1, -1, None], {1: -1}, "unique"),
    ([None, -1, None], {}, "exactly one"),
    ([None, -1, None], {9: -1}, "missing"),
    ([None, -1, None], {0: -1, 1: -1}, "more than once"),
    ([None, -1, None], {-1: -1}, "cycle"),
    ([None, -1, None], {1: "-1"}, "negative integer"),
    ([True, None], {}, "integer"),
])
def test_bad_format(context_modules, indices, insert, error):
    ms = [dict(role="user", content="x", **({"index": i} if i is not None else {})) for i in indices]
    with pytest.raises(ValueError, match=error):
        context_modules[0].InsertRule.from_payload(insert, ms)


def test_unborn_anchor_and_drop_rejected(context_modules):
    rules, _, planner = context_modules
    ms = messages()
    trace = SimpleNamespace(input_ids=list(range(6)), owners=list(range(6)))
    with pytest.raises(ValueError, match="anchor"):
        planner.compile_chat_program(ms, trace, None, [], {0: -1, -1: -2})
    drop = rules.parse_drop_rule(None, ms, legacy_drop_message={1: [-1]})
    with pytest.raises(ValueError, match="unborn"):
        planner.compile_chat_program(ms, trace, drop, [], {3: -1, -1: -2})


def test_indexed_future_drop_rejected_before_tokenization(context_modules):
    ms = [{"index": i, "role": "user", "content": ""} for i in range(2)]
    with pytest.raises(ValueError, match="future message"):
        context_modules[0].parse_drop_rule(None, ms, legacy_drop_message={0: [1]})


def test_long_insert_without_reposition_can_overlap_append_positions(context_modules):
    import importlib

    _, _, planner = context_modules
    ms = [{"role": "user", "content": "x", **({"index": -1} if i == 1 else {})}
          for i in range(4)]
    trace = SimpleNamespace(input_ids=list(range(11)), owners=[0]+[1]*8+[2, 3])
    program = planner.compile_chat_program(ms, trace, None, [], {2: -1})
    assert program.layout.birth_positions.tolist() == [0, 1, *range(1, 9), 2]
    assert program.layout.next_position == 3
    storage = importlib.import_module(planner.__package__ + ".request_storage")
    assert storage.validate_positions(program, 16) == 11
    with pytest.raises(ValueError, match="RoPE limit"):
        storage.validate_positions(program, 8)


@pytest.mark.skipif(sys.platform != "linux", reason="native SRT runtime requires Linux")
def test_native_frontend_and_qwen_rejection(chat):
    from sglang.srt.context_system.planner import ContextProgram
    from sglang.srt.entrypoints.openai.protocol import ChatCompletionRequest
    ms = messages()
    req = ChatCompletionRequest(messages=ms, insert={"3": -1, "-1": -2}, reposition=[-1])
    # Native model dump roundtrips preserve omitted optional indices.
    req = ChatCompletionRequest.model_validate(req.model_dump())
    tokenizer = chat.tokenizer_manager.tokenizer
    original = tokenizer.__class__.__call__
    calls = []
    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)
    with patch.object(type(tokenizer), "__call__", counted):
        result = chat._process_messages(req, False)
    assert len(calls) == 1
    p = ContextProgram.from_wire(result.context_program, result.prompt_ids)
    assert len(p.layout.insert_spans) == 6
    assert req.context_index_metadata()["context_message_indices"] == [0, 1, -2, -1, 2, 3]
    config = chat.tokenizer_manager.model_config
    config.hf_config.architectures = ["Qwen3_5ForConditionalGeneration"]
    config._resolved_model_arch = "Qwen3_5ForConditionalGeneration"
    with pytest.raises(ValueError, match="Insert|insert"):
        chat._process_messages(req, False)


def test_insert_reposition_requires_owned_tokens(context_modules):
    rules, _, planner = context_modules
    # Non-Insert baseline rejects a zero-token reposition owner.
    ordinary_ms = [{"role": "user", "content": str(i)} for i in range(3)]
    ordinary_trace = SimpleNamespace(input_ids=[0, 1], owners=[0, 2])
    with pytest.raises(ValueError, match="Cannot map reposition message ID 1"):
        planner.compile_chat_program(ordinary_ms, ordinary_trace, None, [1], None)

    # Insert must reject zero-token ordinary and negative reposition owners consistently.
    ms = [
        {"role": "user", "content": str(i), **({"index": i} if i < 0 else {})}
        for i in (0, -1, 1, 2, 3)
    ]
    trace = SimpleNamespace(input_ids=[0, 100, 2, 3], owners=[0, 1, 3, 4])
    with pytest.raises(ValueError, match="Cannot map reposition message ID 1"):
        planner.compile_chat_program(ms, trace, None, [1], {3: -1})

    neg_zero_ms = [
        {"role": "user", "content": str(i), **({"index": i} if i < 0 else {})}
        for i in (0, -1, 1, 2)
    ]
    neg_zero_trace = SimpleNamespace(input_ids=[0, 1, 2], owners=[0, 2, 3])
    with pytest.raises(ValueError, match="Cannot map reposition message ID -1"):
        planner.compile_chat_program(neg_zero_ms, neg_zero_trace, None, [-1], {2: -1})

    # A valid token-owning message whose drop empties live tokens still fails at post-hook.
    nonempty_ms = [
        {"role": "user", "content": str(i), **({"index": i} if i < 0 else {})}
        for i in (0, -1, 1, 2)
    ]
    nonempty_trace = SimpleNamespace(input_ids=[0, 100, 1, 2], owners=[0, 1, 2, 3])
    drop = rules.parse_drop_rule(None, nonempty_ms, legacy_drop_message={1: [0, 1]})
    with pytest.raises(ValueError, match="has no active tokens"):
        planner.compile_chat_program(nonempty_ms, nonempty_trace, drop, [1], {2: -1})


def test_insert_reposition_valid_owner_parity(context_modules):
    from test_insert_ir import all_reads

    rules, _, planner = context_modules
    # Zero-token ordinary message 1 is allowed when not targeted by reposition.
    ms = [
        {"role": "user", "content": str(i), **({"index": i} if i < 0 else {})}
        for i in (0, -1, 1, 2, 3)
    ]
    trace = SimpleNamespace(input_ids=[0, 100, 2, 3], owners=[0, 1, 3, 4])
    p_neg = planner.compile_chat_program(ms, trace, None, [-1], {3: -1})
    assert p_neg.layout.next_position == 4
    assert any(rec[0] == 2 for rec in p_neg.layout.records.tolist())

    # Ordinary, negative, and combined valid owners keep exact execution semantics.
    full_trace = SimpleNamespace(input_ids=[0, 100, 1, 2, 3], owners=[0, 1, 2, 3, 4])
    drop_1 = rules.parse_drop_rule(None, ms, legacy_drop_message={2: [1]})
    p_drop_only = planner.compile_chat_program(ms, full_trace, drop_1, [], {3: -1})
    p_ord = planner.compile_chat_program(ms, full_trace, drop_1, [2], {3: -1})
    p_both = planner.compile_chat_program(ms, full_trace, drop_1, [2, -1], {3: -1})
    assert [r for r in p_drop_only.layout.records.tolist() if r[0] == 2] == []
    assert [r for r in p_ord.layout.records.tolist() if r[0] == 2] == [[2, 2, -1]]
    assert [r for r in p_both.layout.records.tolist() if r[0] == 2] == [
        [2, 2, -1],
        [2, 3, -1],
    ]
    assert p_ord.layout.next_position == 3
    assert p_both.layout.positions.tolist() == [0, 1, 2, 1, 3]

    # Chained Insert still executes child (-2) before parent (-1) post-hook.
    chained = messages(explicit=True)
    chained_trace = SimpleNamespace(input_ids=list(range(6)), owners=list(range(6)))
    p_chain = planner.compile_chat_program(
        chained, chained_trace, None, [-1], {3: -1, -1: -2}
    )
    reads = all_reads(context_modules, p_chain)
    assert p_chain.layout.insert_spans.tolist() == [3, 4, 3, 4, 5, 4]
    assert [r for r in p_chain.layout.records.tolist() if r[0] == 2] == [[2, 4, -1]]
    assert len(reads) == 6


@pytest.mark.skipif(sys.platform != "linux", reason="native SRT runtime requires Linux")
def test_overlapping_insert_enforces_active_plus_generation_context_len():
    from unittest.mock import Mock

    import torch
    from sglang.srt.environ import envs
    from sglang.srt.managers.io_struct import GenerateReqInput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.tokenizer_manager import TokenizerManager
    from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
    from sglang.srt.runtime_context import get_context, get_parallel

    def make_layout(active: int, next_position: int, *, overlap: bool):
        total = max(active, next_position)
        birth = torch.arange(total, dtype=torch.int32)
        if overlap and active > next_position:
            birth = birth % max(1, next_position)
        keep = torch.zeros(total, dtype=torch.bool)
        keep[:active] = True
        return SimpleNamespace(
            birth_positions=birth,
            transition_old_positions=torch.empty(0, dtype=torch.int32),
            transition_new_positions=torch.empty(0, dtype=torch.int32),
            positions=birth,
            keep_mask=keep,
            next_position=next_position,
            insert_spans=torch.tensor([active], dtype=torch.int32) if overlap else torch.empty(0, dtype=torch.int32),
        )

    def make_tm(context_len: int, *, allow_auto_truncate: bool = False):
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.context_len = context_len
        tm.model_config = SimpleNamespace(context_len=context_len)
        tm.server_args = SimpleNamespace(enable_custom_logit_processor=False)
        tm.num_reserved_tokens = 0
        tm.allow_auto_truncate = allow_auto_truncate
        tm.validate_total_tokens = True
        tm.is_generation = True
        tm._validate_token_ids_logprob = Mock()
        return tm

    def make_sched(context_len: int, kv_capacity: int = 200000):
        sched = Scheduler.__new__(Scheduler)
        sched.model_config = SimpleNamespace(context_len=context_len)
        sched.max_req_len = context_len - 1
        sched.max_total_num_tokens = kv_capacity
        sched.page_size = 1
        sched.kv_shard_widening = 1
        sched.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        sched.sliding_window_size = None
        sched.chunked_prefill_size = None
        sched.token_to_kv_pool_allocator = TokenToKVPoolAllocator(
            size=kv_capacity,
            dtype=torch.int64,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        sched.token_to_kv_pool_allocator.page_size = 1
        return sched

    with get_context().override_server_args(
        enable_return_hidden_states=False,
        return_hidden_states_mode=None,
        enable_custom_logit_processor=False,
    ), get_parallel().override(attn_dcp_size=1):
        # Overlapping Insert: active=65000, next_position=30000, context_len=65536 -> only 536 new tokens fit.
        prog_overlap = SimpleNamespace(layout=make_layout(65000, 30000, overlap=True))
        req_bad = GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 1000})
        with pytest.raises(ValueError, match="maximum context length"):
            make_tm(65536)._validate_one_request(req_bad, [1], context_program=prog_overlap)

        req_trunc = GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 1000})
        make_tm(65536, allow_auto_truncate=True)._validate_one_request(
            req_trunc, [1], context_program=prog_overlap
        )
        assert req_trunc.sampling_params["max_new_tokens"] == 536

        req_ok = GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 536})
        make_tm(65536)._validate_one_request(req_ok, [1], context_program=prog_overlap)

        sched = make_sched(65536)
        for req_gen in (1000, None):
            sreq = SimpleNamespace(
                rid="overlap-budget",
                origin_input_ids=[0] * 65000,
                context_program=prog_overlap,
                sampling_params=SimpleNamespace(max_new_tokens=req_gen, min_new_tokens=0),
            )
            sched.init_req_max_new_tokens(sreq)
            assert sreq.sampling_params.max_new_tokens == 536

        # Overlapping Insert exceeding context_len in active length (70000 >= 65536) fails upfront.
        prog_huge = SimpleNamespace(layout=make_layout(70000, 30000, overlap=True))
        for truncate in (False, True):
            with pytest.raises(ValueError, match="longer than the model's context length"):
                make_tm(65536, allow_auto_truncate=truncate)._validate_one_request(
                    GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 16}),
                    [1],
                    context_program=prog_huge,
                )
        sreq_huge = SimpleNamespace(
            rid="overlap-huge",
            origin_input_ids=[0] * 70000,
            context_program=prog_huge,
            sampling_params=SimpleNamespace(max_new_tokens=16, min_new_tokens=0),
        )
        sched.init_req_max_new_tokens(sreq_huge)
        assert sreq_huge.sampling_params.max_new_tokens == 0

        # Non-overlapping Drop without Reposition (next_position > active) stays bounded by next_position.
        prog_drop = SimpleNamespace(layout=make_layout(20000, 65000, overlap=False))
        with pytest.raises(ValueError, match="maximum context length"):
            make_tm(65536)._validate_one_request(
                GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 1000}),
                [1],
                context_program=prog_drop,
            )
        make_tm(65536)._validate_one_request(
            GenerateReqInput(input_ids=[1], sampling_params={"max_new_tokens": 536}),
            [1],
            context_program=prog_drop,
        )
        sreq_drop = SimpleNamespace(
            rid="drop-budget",
            origin_input_ids=[0] * 65000,
            context_program=prog_drop,
            sampling_params=SimpleNamespace(max_new_tokens=1000, min_new_tokens=0),
        )
        sched.init_req_max_new_tokens(sreq_drop)
        assert sreq_drop.sampling_params.max_new_tokens == 536
