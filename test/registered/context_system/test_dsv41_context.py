"""CPU tests for paged V4.1 Context. Only device-specific kernels are substituted."""

import ast
import copy
import json
import random
import re
import sys
from array import array
from contextlib import contextmanager
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
import torch
from test_ir import ROOT, args

pytest_plugins = ("test_ir", "test_context_radix_key")
SRT = ROOT / "python/sglang/srt"
INDEX = "layers/attention/dsv4/v41_indexer/"
NEVER = torch.iinfo(torch.int32).max


def definitions(path, *names, **env):
    """Load production methods without importing Triton or allocating CUDA."""
    path = SRT / path
    nodes = []
    for node in ast.parse(path.read_text()).body:
        if getattr(node, "name", "") in names:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef):
            nodes.extend(
                f for f in node.body if f"{node.name}.{getattr(f, 'name', '')}" in names
            )
    assert len(nodes) == len(names)
    source = "from __future__ import annotations\n" + "\n".join(map(ast.unparse, nodes))
    env["torch"] = torch
    exec(compile(source, str(path), "exec"), env)  # noqa: S102 - repository source only
    return NS(**env)


@contextmanager
def isolated_srt():
    # Retain other packages imported during a test. Torch registers operators
    # at module import and cannot safely be reimported in the same process.
    saved = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "sglang"}
    try:
        yield
    finally:
        for key in list(sys.modules):
            if key.split(".")[0] == "sglang":
                sys.modules.pop(key)
        sys.modules.update(saved)


@pytest.fixture
def ds(compiler):
    with isolated_srt():
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.context_system",
            "sglang.srt.entrypoints",
            "sglang.srt.entrypoints.openai",
        ):
            pkg = ModuleType(name)
            pkg.__path__ = [str(ROOT / "python" / name.replace(".", "/"))]
            sys.modules[name] = pkg
        for name in list(sys.modules):
            if name.startswith("sglang.srt.context_system."):
                sys.modules.pop(name)
        sys.modules["sglang.srt.mem_cache.base_prefix_cache"] = NS(
            MatchPrefixParams=NS, EvictParams=NS
        )
        sys.modules["sglang.srt.mem_cache.unified_cache.component_type"] = NS(
            ComponentType=NS(SWA=1)
        )
        sys.modules["sglang.srt.environ"] = NS(
            envs=NS(SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=NS(get=lambda: "python"))
        )
        from sglang.srt.context_system import (
            capabilities,
            dsv41,
            dsv41_kv,
            ir,
            planner,
            provenance,
            request_storage,
            rules,
        )
        from sglang.srt.entrypoints.openai import encoding_dsv41

        ir._load_module = compiler.__globals__["_load_module"]
        ir._load_text_match_module = compiler.__globals__["_load_text_match_module"]
        yield NS(
            compiler=compiler,
            capabilities=capabilities,
            dsv41=dsv41,
            dsv41_kv=dsv41_kv,
            ir=ir,
            planner=planner,
            provenance=provenance,
            request_storage=request_storage,
            rules=rules,
            encoding_dsv41=encoding_dsv41,
        )


def program(ds, n, drops, repos, ids=None):
    layout = ds.compiler(
        *args(list(range(n)) if ids is None else ids, drops, repos),
        paired_positions=True,
    )
    expiry = torch.full((n,), 2**31 - 1, dtype=torch.int32)
    for when, spans in reversed(list(drops.items())):
        for a, b in spans:
            expiry[a:b] = when
    return ds.planner.ContextProgram(layout, expiry, paired_positions=True)


def test_paired_compiler(ds):
    pr = program(ds, 12, {5: [(0, 2), (3, 4)], 8: [(4, 6)], 11: [(10, 11)]}, [4, 7, 10])
    # raw 2 keeps its partner hole. The dropped pending half at 10 removes just one slot.
    assert pr.layout.birth_positions.tolist() == [0, 1, 2, 3, 4, 3, 4, 5, 4, 5, 6, 6]
    assert pr.layout.positions[pr.layout.keep_mask].tolist() == [0, 2, 3, 4, 5, 6]
    assert pr.layout.transition_offsets.tolist() == [0, 2, 4, 4]
    assert pr.final_logical == 7
    assert ds.dsv41.StagePlan.from_program(pr).boundaries == (5, 8, 11, 12)
    for wire in (pr.to_wire(), pr.to_json_wire()):
        read = ds.planner.ContextProgram.from_wire(wire, pr.input_ids)
        assert read.paired_positions and not read.allow_retry
        assert read.with_generated([99]).paired_positions
    mixed = program(ds, 4, {2: [(0, 1)]}, [1])
    assert mixed.layout.birth_positions.tolist() == [0, 1, 2, 3]
    assert not mixed.layout.effective_repositions.any()


def _paired_chat(ds, n, drops, repos=()):
    """One token per public message. Schedules use raw insertion offsets."""
    ids = list(range(n))
    rule = ds.rules.MessageDropRule(
        {
            t - 1: tuple(i for lo, hi in spans for i in range(lo, hi))
            for t, spans in drops.items()
        }
    )
    return ds.planner.compile_chat_program(
        [{"role": "user", "content": "x"}] * n,
        NS(input_ids=ids, owners=ids),
        rule,
        [t - 1 for t in repos],
        paired_positions=True,
        allow_reorder=True,
    )


def test_paired_drop_expiry(ds):
    compiler = ds.planner.TokenEventCompiler
    events = compiler._build_position_range_drop_plan(
        {
            9: [(1, 3), (4, 6)],
            11: [(0, 1), (6, 8), (10, 11)],
            17: [(3, 5), (8, 10), (11, 14), (16, 18)],
            18: [(18, 19)],
        },
        list(range(19)),
    )
    before = {k: v.clone() for k, v in vars(events).items()}
    result = compiler._align_paired_drop_events(events)
    for name, tensor in vars(result).items():
        assert torch.equal(getattr(events, name), before[name])
        assert tensor.dtype == torch.int32 and tensor.device.type == "cpu"
        assert tensor.ndim == 1 and tensor.is_contiguous()
    assert result.event_insert_offsets.tolist() == [10, 12, 18]
    assert result.range_offsets.tolist() == [0, 1, 3, 6]
    # The two runs at 18 around the surviving [14, 16) must stay separate.
    assert result.raw_ranges.tolist() == [4, 6, 0, 2, 6, 8, 2, 4, 8, 14, 16, 18]
    assert result.full_token_visible_until.tolist() == (
        [12, 12, 18, 18, 10, 10, 12, 12] + [18] * 6 + [NEVER] * 2 + [18, 18, NEVER]
    )


def test_paired_deferred_completion(ds):
    drops = {10: [(3, 9)]}
    first = _paired_chat(ds, 12, drops, [10])
    assert first.layout.drop_ranges.tolist() == [4, 8]
    assert first.visible_until[[3, 8]].tolist() == [NEVER, NEVER]
    drops[14] = [(2, 3), (9, 12)]
    later = _paired_chat(ds, 16, drops, [10, 14])
    assert later.layout.drop_insert_offsets.tolist() == [10, 14]
    assert later.layout.drop_range_offsets.tolist() == [0, 1, 3]
    assert later.layout.drop_ranges.tolist() == [4, 8, 2, 4, 8, 12]
    assert later.visible_until[2:12].tolist() == [14, 14] + [10] * 4 + [14] * 4
    assert later.layout.positions[later.layout.keep_mask].tolist() == list(range(6))


def test_paired_odd_tail(ds):
    single = _paired_chat(ds, 1, {1: [(0, 1)]}, [1])
    assert single.visible_until.tolist() == [NEVER]
    drops = {5: [(0, 2), (4, 5)]}
    pr = _paired_chat(ds, 5, drops, [5])
    assert pr.final_logical == 3 and pr.visible_until[4] == NEVER
    assert pr.with_generated([99]).visible_until[4:].tolist() == [NEVER, NEVER]
    state = ds.dsv41.DSV41Context(pr, pr.input_ids, None)
    pos = pr.layout.birth_positions.clone()
    ds.dsv41._move(pr.layout, pos, 1)
    state._select(NS(), 1, pos)
    pool = NS()  # No compressor state: clearing this live half would fail.
    ds.dsv41_kv.init_visibility(pool, torch.zeros((1, 8)))
    state._visibility(pool, 0, 5)
    assert pool.dsv4_akv_visible[0, :3].all()
    assert _paired_chat(ds, 6, drops, [5]).visible_until[4:].tolist() == [NEVER, NEVER]
    drops[6] = [(5, 6)]
    later = _paired_chat(ds, 7, drops, [5, 6])
    assert later.visible_until[4:].tolist() == [6, 6, NEVER]
    assert later.layout.birth_positions.tolist() == [0, 1, 2, 3, 4, 3, 2]


def test_paired_empty_and_terminal_events(ds):
    plan = ds.dsv41.StagePlan.from_program
    empty = _paired_chat(ds, 8, {4: [(1, 3)]}, [4])
    assert empty.layout.drop_insert_offsets.tolist() == []
    assert empty.layout.drop_range_offsets.tolist() == [0]
    assert empty.layout.drop_ranges.tolist() == []
    assert empty.visible_until.tolist() == [NEVER] * 8
    assert empty.layout.ignored_repositions.tolist() == [True]
    assert plan(empty).boundaries == (8,)

    # A trigger with no surviving spans can still compact an earlier Drop.
    pending = _paired_chat(ds, 8, {4: [(0, 2)], 6: [(3, 4)]}, [6])
    assert pending.layout.drop_insert_offsets.tolist() == [4]
    assert pending.layout.effective_repositions.tolist() == [True]
    assert plan(pending).boundaries == (4, 6, 8)
    drops = {4: [(2, 3)], 8: [(3, 4)]}
    no_jump = _paired_chat(ds, 8, drops, [4])
    assert no_jump.final_logical == 8 and not no_jump.layout.keep_mask[2:4].any()
    jump = _paired_chat(ds, 8, drops, [4, 8])
    assert jump.layout.drop_insert_offsets.tolist() == [8]
    assert jump.layout.effective_repositions.tolist() == [False, True]
    assert jump.layout.ignored_repositions.tolist() == [True, False]
    assert jump.final_logical == 6 and plan(jump).boundaries == (8,)
    tail = _paired_chat(ds, 8, {8: [(6, 8)]}, [8])
    assert tail.layout.transition_offsets.tolist() == [0, 0]
    assert tail.final_logical == 6 and tail.layout.effective_repositions.all()


def test_paired_drop_properties(ds):
    # Independent online oracle: mark raw requests cumulatively, retire only
    # complete pairs, and compact the live sequence only at requested jumps.
    rng = random.Random(20261223)
    for case in range(72):
        n = rng.randint(12, 80)
        times = sorted(rng.sample(range(2, n), 6) + [n])
        drops = {}
        for t in times:
            start = rng.randrange(t)
            end = rng.randint(start + 1, t)
            drops[t] = [(start, end), (end - 1, rng.randint(end, t))]
        if case % 3 == 0:
            repos = []
        elif case % 3 == 1:
            repos = times
        else:
            repos = sorted(rng.sample(range(1, n + 1), 5))
        pr = _paired_chat(ds, n, drops, repos)
        layout = pr.layout
        positions = layout.birth_positions.clone()
        requested = set()
        expiry = [NEVER] * n
        cursor = stage = 0
        effective = []
        for t in range(1, n + 1):
            assert layout.birth_positions[t - 1] == cursor
            assert cursor % 2 == (t - 1) % 2
            cursor += 1
            for a, b in drops.get(t, ()):
                requested.update(range(a, b))
            for i in range(0, t - 1, 2):
                if expiry[i] == NEVER and i in requested and i + 1 in requested:
                    expiry[i] = expiry[i + 1] = t
            live = [i for i in range(t) if expiry[i] == NEVER]
            assert torch.where(pr.visible_until[:t] > t)[0].tolist() == live
            if t in repos:
                effective.append(cursor != len(live))
                if effective[-1]:
                    stage += 1
                    ds.dsv41._move(layout, positions, stage)
                    cursor = len(live)
                assert positions[live].tolist() == list(range(cursor))
        assert pr.final_logical == cursor
        assert pr.visible_until.tolist() == expiry
        assert layout.effective_repositions.tolist() == effective
        assert layout.ignored_repositions.tolist() == [not x for x in effective]
        assert layout.positions[layout.keep_mask].tolist() == positions[live].tolist()
        triggers = layout.drop_insert_offsets.tolist()
        assert triggers == sorted(set(expiry) - {NEVER})
        offsets = layout.drop_range_offsets.tolist()
        ranges = layout.drop_ranges.view(-1, 2).tolist()
        assert offsets[0] == 0 and offsets[-1] == len(ranges)
        for j, t in enumerate(triggers):
            actual = []
            for a, b in ranges[offsets[j] : offsets[j + 1]]:
                assert 0 <= a < b <= t and a % 2 == b % 2 == 0
                actual.extend(range(a, b))
            assert actual == [i for i, when in enumerate(expiry) if when == t]
        decoded = ds.planner.ContextProgram.from_wire(pr.to_json_wire(), pr.input_ids)
        assert torch.equal(decoded.visible_until, pr.visible_until)


def test_admission(ds):
    opts = NS(
        page_size=256,
        attention_backend="dsv4",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        disaggregation_mode="null",
        pp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        speculative_algorithm=None,
        dllm_algorithm=None,
        enable_deterministic_inference=False,
        radix_cache_backend=None,
        device="cpu",
    )
    model = NS(
        hf_config=NS(
            architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v41"
        ),
        is_multimodal=False,
        dtype=torch.bfloat16,
        is_hybrid_swa=True,
    )
    validate = ds.capabilities.validate_context_config
    validate(opts, model)
    for name, val in {
        "page_size": 1,
        "attention_backend": "triton",
        "decode_attention_backend": "fa3",
        "pp_size": 2,
        "attn_cp_size": 2,
        "dcp_size": 2,
        "disaggregation_mode": "decode",
        "speculative_algorithm": "EAGLE",
        "enable_decoder_swa_bounded_replay": True,
    }.items():
        with pytest.raises(ValueError):
            validate(NS(**{**vars(opts), name: val}), model)
    with pytest.raises(ValueError):
        validate(opts, model, has_insert=True)
    # V4.1 checkpoints ship a vision_config (is_multimodal=True); text-only
    # Context requests are still allowed while image payloads are rejected in
    # build_dsv41_token_provenance / serving_chat.
    model.is_multimodal = True
    validate(opts, model)
    model.dtype = torch.float32
    with pytest.raises(ValueError):
        validate(opts, model)
    model.dtype = torch.bfloat16
    pr = program(ds, 900, {512: [(0, 400)]}, [511])
    assert ds.request_storage.validate_positions(pr, 512) == 500
    for limit in [500, 511]:
        with pytest.raises(ValueError) as exc:
            ds.request_storage.validate_positions(pr, limit)
        assert str(exc.value) == (
            f"The logical prompt exceeds the model's maximum context length of {limit} "
            "tokens (peak_logical=512, final_logical=500)."
        )
    with pytest.raises(ValueError):
        ds.request_storage.validate_positions(program(ds, 512, {}, []), 512)


class Chars:
    bos_token_id = -1

    def __call__(self, text, **kwargs):
        return {
            "input_ids": self.encode(text),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }

    def encode(self, text):
        return list(map(ord, text))


def chat_renderer(ds, *, env=False, defaults=None):
    renderer = definitions(
        "entrypoints/openai/serving_chat.py",
        "OpenAIServingChat._apply_jinja_template",
        "OpenAIServingChat._resolve_effective_thinking",
        "OpenAIServingChat._get_reasoning_from_request",
        "OpenAIServingChat._force_reasoning_for_request",
        copy=copy,
        encoding_dsv41=ds.encoding_dsv41,
        chat_encoding=NS(dsv41_tool_payload=lambda t: t),
        MessageProcessingResult=NS,
        envs=NS(SGLANG_DEFAULT_THINKING=NS(get=lambda: env)),
        ThinkingMode=NS(CHAT="chat", THINKING="thinking"),
        normalize_assistant_tool_call_arguments=lambda *a, **kw: None,
    )
    chat = type(
        "Chat",
        (),
        {k: v for k, v in vars(renderer).items() if k.startswith("_") and callable(v)},
    )()
    chat.__dict__.update(
        is_gpt_oss=False,
        chat_encoding_spec="dsv41",
        default_chat_template_kwargs=defaults or {},
        reasoning_parser="deepseek-v41",
        template_manager=NS(
            jinja_template_content_format="string", force_reasoning=True
        ),
        tokenizer_manager=NS(tokenizer=Chars()),
        _encode_messages=lambda *a, **kw: None,
        _handle_last_assistant_message=lambda m, r: (m, None),
        _resolve_dsv41_reasoning_effort=lambda e: None,
    )
    return chat


@pytest.mark.parametrize(
    "env,defaults,kwargs,expected",
    [
        (True, {}, None, True),
        (True, {"thinking": True}, {"thinking": False}, False),
        (False, {"thinking": True}, {"thinking": None}, True),
        (True, {"thinking": False}, {}, False),
        (False, {"thinking": False}, {"thinking": True}, True),
        (False, {}, {}, False),
    ],
)
def test_thinking_resolution(ds, env, defaults, kwargs, expected):
    chat = chat_renderer(ds, env=env, defaults=defaults)
    req = NS(chat_template_kwargs=kwargs)
    assert chat._resolve_effective_thinking(req) is expected
    assert chat._get_reasoning_from_request(req) is expected
    assert chat._force_reasoning_for_request(req) is expected


def _check_frame_expiry(ds, messages, trace, rule, repos, *, paired=None):
    """Check R1 ownership before alignment and the exact paired chat result."""
    compile_chat = ds.planner.compile_chat_program
    raw = compile_chat(messages, trace, rule, repos, allow_reorder=True)
    if paired is None:
        paired = compile_chat(
            messages, trace, rule, repos, paired_positions=True, allow_reorder=True
        )
    expiry = raw.visible_until.tolist()
    expected = [NEVER] * len(expiry)
    for i in range(0, len(expiry) - 1, 2):
        expected[i] = expected[i + 1] = max(expiry[i], expiry[i + 1])
    assert paired.paired_positions and paired.input_ids == raw.input_ids
    assert paired.visible_until.tolist() == expected
    assert paired.layout.keep_mask.tolist() == [t == NEVER for t in expected]
    assert paired.layout.drop_insert_offsets.tolist() == sorted(set(expected) - {NEVER})
    return raw


@pytest.mark.parametrize("system", [False, True])
@pytest.mark.parametrize("tools", [False, True])
@pytest.mark.parametrize("response_format", [None, {"type": "json_object"}])
@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("features", ["empty", "drop+repos", "repos"])
def test_chat(ds, system, tools, response_format, thinking, features):
    messages = [
        {"role": "user", "content": "first message"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": "second"},
    ]
    if system:
        messages.insert(0, {"role": "system", "content": "explicit"})
    user = int(system)
    trigger = user + 1
    drop = {"empty": {}, "drop+repos": {str(trigger): [user]}, "repos": None}[features]
    rule = ds.rules.parse_drop_rule(None, messages, legacy_drop_message=drop)
    request = NS(
        messages=[NS(model_dump=lambda m=m: m) for m in messages],
        chat_template_kwargs={},
        tools=[{"type": "function", "function": {"name": "lookup", "parameters": {}}}]
        if tools
        else None,
        response_format=response_format,
        task=None,
        reasoning_effort=None,
        stop=None,
        reposition=[trigger] if features != "empty" else None,
        insert=None,
    )
    chat = chat_renderer(ds, env=thinking)
    plain = chat._apply_jinja_template(request, None, False)
    result = chat._apply_jinja_template(
        request, None, False, context_rule=rule, has_context=True
    )
    enc = ds.encoding_dsv41
    rendered = copy.deepcopy(messages)
    if tools:
        if not system:
            rendered.insert(0, {"role": "system", "content": ""})
        rendered[0]["tools"] = request.tools
    mode = "thinking" if thinking else "chat"
    native = enc.encode_messages(rendered, mode)
    assert result.prompt_ids == plain.prompt_ids == Chars().encode(native)
    trace = ds.provenance.build_dsv41_token_provenance(
        rendered, Chars(), synthetic_system=tools and not system, thinking_mode=mode
    )
    assert trace.owner_offset == int(not system)
    start = native.index(enc.USER_SP_TOKEN)
    end = start + len(enc.USER_SP_TOKEN + "first message")
    assert set(trace.owners[:start]) == {0}
    assert set(trace.owners[start:end]) == {1}
    assert trace.owners[-1] == len(messages) + trace.owner_offset
    pr = ds.planner.ContextProgram.from_wire(result.context_program, result.prompt_ids)
    raw = _check_frame_expiry(ds, messages, trace, rule, request.reposition, paired=pr)
    assert bool(pr.layout.drop_insert_offsets.numel()) == bool(drop)
    if drop:
        assert pr.final_logical < len(result.prompt_ids)
        assert torch.where(~raw.layout.keep_mask)[0].tolist() == list(range(start, end))
        assert pr.layout.drop_ranges.tolist() == [start + start % 2, end - end % 2]
        assert pr.layout.drop_insert_offsets.tolist() == [
            native.rindex(enc.USER_SP_TOKEN)
        ]
    else:
        assert pr.layout.keep_mask.all()


def test_sorted_tool_provenance(ds):
    enc = ds.encoding_dsv41
    calls = [
        {"id": i, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        for i in "ab"
    ]
    messages = [
        {
            "role": "system",
            "content": "",
            "tools": [
                {"type": "function", "function": {"name": "lookup", "parameters": {}}}
            ],
        },
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "", "tool_calls": calls},
        {"role": "tool", "tool_call_id": "b", "content": "result-B"},
        {"role": "tool", "tool_call_id": "a", "content": "result-A"},
        {"role": "user", "content": [{"type": "text", "text": "final"}]},
    ]
    build = ds.provenance.build_dsv41_token_provenance
    trace = build(messages, Chars(), synthetic_system=True)
    text = trace.rendered_text
    assert text == enc.encode_messages(messages, "chat")
    a, b = map(text.index, ("result-A", "result-B"))
    assert a < b
    assert trace.owners[a] == 4 and trace.owners[b] == 3
    assert trace.owners[text.rindex(enc.USER_SP_TOKEN)] == 4
    assert trace.owners[text.rindex("final") - 2 : text.rindex("final")] == [5, 5]
    assert trace.owners[-1] == 6
    rule = ds.rules.parse_drop_rule(None, messages[1:], legacy_drop_message={"3": [3]})
    pr = _check_frame_expiry(ds, messages[1:], trace, rule, [2, 3])
    kept = "".join(c for c, keep in zip(text, pr.layout.keep_mask.tolist()) if keep)
    assert "result-A" not in kept
    assert enc.USER_SP_TOKEN + "<tool_result>result-B</tool_result>\n\nfinal" in kept
    assert pr.layout.drop_insert_offsets.tolist() == [text.index("\n\nfinal")]
    with pytest.raises(ValueError):
        build(messages, Chars(), canonical_text="bad")
    with pytest.raises(ValueError):
        build([{"role": "user", "content": [{"type": "image_url"}]}], Chars())
    thinking = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "A", "reasoning_content": "secret"},
        {"role": "user", "content": "Q2"},
    ]
    assert (
        "secret" not in build(thinking, Chars(), thinking_mode="thinking").rendered_text
    )


@pytest.mark.parametrize("children", ["A", "AB", "ABC", "ABU"])
@pytest.mark.parametrize("reverse", [False, True])
def test_user_frame_lifetimes(ds, children, reverse, monkeypatch):
    enc = ds.encoding_dsv41
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "call"},
    ]
    parts = []
    for name in children:
        user = name == "U"
        messages.append({"role": "user" if user else "tool", "content": name})
        parts.append(name if user else enc.tool_output_template.format(content=name))
    # Drop one child at each subsequent assistant boundary.
    trigger = len(messages)
    messages += [{"role": "assistant", "content": str(i)} for i in range(len(parts))]
    trace = ds.provenance.build_dsv41_token_provenance(messages, Chars())
    order = list(range(len(parts)))
    if reverse:
        order.reverse()
    drops = {str(trigger + i): [child + 2] for i, child in enumerate(order)}
    rule = ds.rules.parse_drop_rule(None, messages, legacy_drop_message=drops)
    original = type(rule).position_events

    def inspect(self, context):
        for i, part in enumerate(parts):
            body = "".join(
                trace.rendered_text[a:b] for a, b in context.owner_ranges[i + 2]
            )
            assert body == part
        return original(self, context)

    monkeypatch.setattr(type(rule), "position_events", inspect)
    pr = _check_frame_expiry(ds, messages, trace, rule, list(map(int, drops)))
    start = trace.rendered_text.rindex(enc.USER_SP_TOKEN)
    end = start + len(enc.USER_SP_TOKEN + "\n\n".join(parts))
    assert len(pr.layout.drop_insert_offsets) == len(parts)
    alive = set(range(len(parts)))
    for child, boundary in zip(order, pr.layout.drop_insert_offsets.tolist()):
        alive.remove(child)
        kept = "".join(
            trace.rendered_text[i]
            for i in range(start, end)
            if pr.visible_until[i] > boundary
        )
        expected = "\n\n".join(parts[i] for i in sorted(alive))
        assert kept == (enc.USER_SP_TOKEN + expected if alive else "")


def test_grouped_frame_offsets(ds):
    """A header and a double newline can each be one token, not one per char."""
    enc = ds.encoding_dsv41

    def tokenize(text, **kwargs):
        pattern = re.escape(enc.USER_SP_TOKEN) + r"|\n\n|."
        offsets = [m.span() for m in re.finditer(pattern, text, re.DOTALL)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}

    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", "content": "call"},
        *[{"role": "tool", "content": name} for name in "ABC"],
        {"role": "assistant", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]
    trace = ds.provenance.build_dsv41_token_provenance(messages, tokenize)
    rule = ds.rules.parse_drop_rule(
        None, messages, legacy_drop_message={"5": [3], "6": [2, 3, 4]}
    )
    pr = _check_frame_expiry(ds, messages, trace, rule, [5, 6])
    early, late = pr.layout.drop_insert_offsets.tolist()
    (_, (header,)), (_, (before_b,)), (_, (before_c,)) = trace.user_frames[-1]
    assert pr.visible_until[header] == pr.visible_until[before_c] == late
    assert pr.visible_until[before_b] == early


@pytest.mark.parametrize("header", [369, 370])
def test_paired_user_frames_4697(ds, header):
    enc = ds.encoding_dsv41
    messages = [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "A"},
        {"role": "tool", "content": "B"},
        {"role": "assistant", "content": "one"},
        {"role": "assistant", "content": "two"},
    ]
    # Replay the V4.1 offsets of the parallel tool block, using one character
    # per token outside it to exercise both parities without a model download.
    start = enc.encode_messages(messages, "chat").rindex(enc.USER_SP_TOKEN)
    messages[0]["content"] = "Q" * (header - start)

    def tokenize(text, **kwargs):
        a = ["<", "tool", "_result", ">A", "</", "tool", "_result"]
        b = ["<", "tool", "_result", ">", "B", "</", "tool", "_result", ">"]
        pieces = [enc.USER_SP_TOKEN, *a, ">\n\n", *b]
        assert text.startswith("".join(pieces), header)
        ids = list(map(ord, text[:header]))
        offsets = [(i, i + 1) for i in range(header)]
        pos = header
        for piece in pieces:
            ids.append(4697 if piece == ">\n\n" else len(ids))
            offsets.append((pos, pos + len(piece)))
            pos += len(piece)
        ids.extend(map(ord, text[pos:]))
        offsets.extend((i, i + 1) for i in range(pos, len(text)))
        return {"input_ids": ids, "offset_mapping": offsets}

    trace = ds.provenance.build_dsv41_token_provenance(messages, tokenize)
    assert trace.user_frames[-1] == ((3, (header,)), (4, ()))
    fused = header + 8
    assert trace.cross_owner_tokens == 1
    assert trace.input_ids[fused] == 4697 and trace.owners[fused] == 3
    rule = ds.rules.parse_drop_rule(
        None, messages, legacy_drop_message={"4": [2], "5": [3]}
    )
    pr = ds.planner.compile_chat_program(
        messages, trace, rule, [4, 5], paired_positions=True, allow_reorder=True
    )
    raw = _check_frame_expiry(ds, messages, trace, rule, [4, 5], paired=pr)
    early, late = raw.layout.drop_insert_offsets.tolist()
    assert raw.visible_until[fused] == early and raw.visible_until[header] == late
    if header % 2:
        # The header and the last '>' border permanently surviving turns.
        assert pr.visible_until[header] == pr.visible_until[header + 17] == NEVER
        assert pr.visible_until[fused] == early
        assert pr.layout.drop_ranges.tolist() == [370, 378, 378, 386]
    else:
        # The separator is fused to A's '>' and paired with B's opening '<'.
        assert pr.visible_until[fused] == pr.visible_until[fused + 1] == late
        assert pr.layout.drop_ranges.tolist() == [372, 378, 370, 372, 378, 388]


def test_immediate_drop_separator_and_assistant_prefix(ds):
    messages = [
        {"role": "user", "content": "init"},
        {"role": "assistant", "content": "call"},
        {"role": "tool", "content": "A"},
        {"role": "tool", "content": "B"},
    ]
    trace = ds.provenance.build_dsv41_token_provenance(messages, Chars())
    messages.append({"role": "assistant", "content": "prefix"})
    trace = ds.provenance.append_assistant_prefix(trace, Chars(), "prefix", owner=4)
    assert trace.owners[-1] == 5 and trace.owner_offset == 1
    rule = ds.rules.parse_drop_rule(None, messages, legacy_drop_message={"2": [2]})
    pr = _check_frame_expiry(ds, messages, trace, rule, [2])
    text = trace.rendered_text
    boundary = text.index("<tool_result>B")
    assert pr.layout.drop_insert_offsets.tolist() == [boundary]
    removed = "".join(
        c for c, keep in zip(text, pr.layout.keep_mask.tolist()) if not keep
    )
    assert removed == "<tool_result>A</tool_result>\n\n"
    assert pr.visible_until[boundary - 1] == boundary
    assert pr.visible_until[boundary] > len(text)


@pytest.mark.parametrize(
    "message,expected",
    [
        (
            "The logical prompt exceeds the model's maximum context length of 10 tokens.",
            "context_length_exceeded",
        ),
        (
            "The input is longer than the model's context length (20 tokens).",
            "context_length_exceeded",
        ),
        ("Invalid tool choice", "BadRequestError"),
    ],
)
def test_length_error_responses(message, expected):
    base = definitions(
        "entrypoints/openai/serving_base.py",
        "_admission_error_type",
        "OpenAIServingBase.create_error_response",
        "OpenAIServingBase.create_streaming_error_response",
        ErrorResponse=lambda **kw: NS(model_dump=lambda: kw),
        ORJSONResponse=NS,
        json=json,
    )
    response = base.create_error_response(None, message)
    sse = json.loads(base.create_streaming_error_response(None, message))["error"]
    assert response.status_code == sse["code"] == 400
    assert response.content == sse
    assert sse["type"] == expected and sse["message"] == message
    assert base._admission_error_type(message, "Internal", 500) == "Internal"


def test_paged_radix(ds, key_types):
    Key, Data = key_types
    ids = array("q", range(777))

    def make(drop):
        pr = program(ds, len(ids), {300: [(drop, 100)]}, [])
        return Key(ids, context=Data.from_layout(pr.layout))

    plain, a, b = Key(ids), make(1), make(2)
    assert a.child_key(256) == plain.child_key(256)
    assert a.child_key_at(256, 256)[0] == "context-v2"
    assert a.child_key_at(256, 256) != b.child_key_at(256, 256)
    assert a.match(b, 256) == a.match(plain, 256) == plain.match(a, 256) == 256
    assert a.match(make(1), 256) == len(a.page_aligned(256)) == 768


def matcher(ds, key_types, pr, available, missing=False):
    Key = key_types[0]
    state = ds.dsv41.DSV41Context(pr, pr.input_ids, "tenant")
    req = NS(kv=NS(), context_force_miss=False, context_usage=None)
    req.make_prefix_key = lambda ids, limit: Key(
        ids, limit=limit, context=req.context_key_data, cache_salt=state.salt
    )
    root = NS()
    tree = NS(tree_core=NS(root_node=root, node_by_id=lambda x: x))

    def match(params):
        k = params.key
        n = max(
            [k.match(x, 256) for x in available if x.cache_salt == k.cache_salt] or [0]
        )
        node = root
        for i in range(0, n, 256):
            node = NS(
                key=k[i : i + 256],
                parent=node,
                component_data={1: NS(value=None if missing and i == 0 else True)},
            )
        return NS(
            device_indices=torch.arange(n),
            last_device_node=node,
            last_host_node=node,
            best_match_node=node,
        )

    tree.match_prefix = match
    state.match(req, tree)
    return state, req


def test_paired_deferred_radix_prefix(ds, key_types):
    drops = {768: [(0, 256), (300, 301)]}
    first = _paired_chat(ds, 1300, drops, [768])
    drops[1536] = [(301, 302)]
    later = _paired_chat(ds, 1540, drops, [768, 1536])
    assert first.visible_until[300] == NEVER
    assert later.visible_until[300:302].tolist() == [1536, 1536]
    assert first.layout.positions[400] != later.layout.positions[400]

    def prefix(pr):
        state, req = matcher(ds, key_types, pr, [])
        ds.dsv41._move(pr.layout, state.positions, 1)
        state._select(req, 1, state.positions)
        return req.make_prefix_key(state.ids, 1024), req.context_key_data.records

    old, old_records = prefix(first)
    new, new_records = prefix(later)
    assert old.cache_salt == new.cache_salt
    assert old_records == new_records[: len(old_records)]
    assert old.match(new, 256) == 1024
    hit, _ = matcher(ds, key_types, later, [old])
    assert (hit.stage, hit.matched_raw) == (1, 1280)
    # Changing an already effective pair must invalidate the earlier salt.
    changed = _paired_chat(
        ds, 1540, {**drops, 768: [(2, 258), (300, 301)]}, [768, 1536]
    )
    assert matcher(ds, key_types, changed, [old])[0].matched_raw == 0


def test_paired_visibility_and_usage(ds, key_types):
    drops = {520: [(496, 498), (500, 501)], 526: [(501, 502)]}
    pr = _paired_chat(ds, 527, drops, [526])
    state, req = matcher(ds, key_types, pr, [])
    state, req = matcher(ds, key_types, pr, [req.make_prefix_key(state.ids, 512)])
    assert state.matched_raw == 512
    pool = NS()
    ds.dsv41_kv.init_visibility(pool, torch.zeros((2, 1024)))
    pool.dsv4_akv_enabled = True
    req.kv.req_pool_idx = 1
    req.context_prefill_started = False
    visible = definitions(INDEX + "scoring.py", "visible_mask").visible_mask

    def prefill(start, end, ratio, selected):
        req.extend_range = NS(start=start, end=end, length=end - start)
        receipt = state.prepare(req, pool)
        ds.dsv41_kv.record_index_reads(pool, ratio, torch.tensor([[selected]]))
        receipt.complete(NS(free=lambda slots: None))

    def check_masks(raw, holes):
        state._visibility(pool, 1, raw)
        length = raw - state.raw_offset
        mask = visible(pool, 1, length, 1)
        assert torch.where(~mask)[0].tolist() == holes
        assert torch.equal(mask[::2], mask[1::2])
        assert torch.equal(visible(pool, 1, length // 2, 2), mask[::2])
        pages = torch.arange(length, length - 128, -1)[None]
        expected = pages.clone()
        for pos in holes:
            expected[expected == pos] = -1
        ds.dsv41_kv.mask_swa(pool, pages, torch.tensor([1]), torch.tensor([length]))
        assert torch.equal(pages, expected)

    prefill(512, 520, 2, 0)
    check_masks(520, [496, 497])
    prefill(520, 526, 2, 250)  # Read both deferred contributors before expiry.
    ds.dsv41._move(pr.layout, state.positions, 1)
    state._select(req, 1, state.positions)
    check_masks(526, [])
    prefill(522, 523, 1, 506)  # Moved raw 510.
    usage = req.context_usage.snapshot()
    assert (usage.cached_tokens, usage.repos_tokens) == (4, 1)
    assert usage.drop_skipped_tokens == 2
    assert usage.raw_matched_tokens == 512 and usage.matched_unread_tokens == 505
    assert usage.actual_prefill_tokens == 15


def test_salted_reuse_and_missing_swa(ds, key_types):
    drops = {768: [(0, 512)], 1536: [(768, 1280)]}
    pr = program(ds, 2049, drops, [767, 1535])
    state, req = matcher(ds, key_types, pr, [])
    assert state.stage == 0
    keys = [req.make_prefix_key(state.ids, 512)]
    for stage in (1, 2):
        ds.dsv41._move(pr.layout, state.positions, stage)
        state._select(req, stage, state.positions)
        assert not state.can_publish(state.compacted - 1)
        keys.append(req.make_prefix_key(state.ids, (1024 if stage == 2 else 768)))
    later = program(ds, 2050, drops, [767, 1535])
    for i, target in enumerate([512, 1280, 2048]):
        hit, _ = matcher(ds, key_types, later, keys[: i + 1])
        assert (hit.stage, hit.matched_raw) == (i, target)
    ids = list(range(2050))
    ids[42] = 1234
    changed = program(ds, 2050, drops, [767, 1535], ids)
    assert matcher(ds, key_types, changed, keys)[0].matched_raw == 0
    rewind = program(ds, 900, {768: [(200, 768)]}, [767])
    assert matcher(ds, key_types, rewind, keys)[0].matched_raw == 512
    miss, req = matcher(ds, key_types, rewind, keys, missing=True)
    assert miss.matched_raw == 0
    stats = req.context_usage.snapshot()
    assert stats.swa_page_evicted == 1 and stats.swa_row_not_materialized == 0
    assert stats.swa_recovery_miss_tokens == 512
    assert stats.raw_matched_tokens == stats.logical_matched_tokens == 0


def test_swa_salt_diagnostics(ds, key_types):
    # Stage 1 compacts to 512. A later jump revives rows before 512 - 128.
    pr = program(ds, 1030, {768: [(0, 256)], 1024: [(512, 1024)]}, [767, 1023])
    state, req = matcher(ds, key_types, pr, [])
    keys = [req.make_prefix_key(state.ids, 512)]
    ds.dsv41._move(pr.layout, state.positions, 1)
    state._select(req, 1, state.positions)
    keys.append(req.make_prefix_key(state.ids, 512))
    hit, req = matcher(ds, key_types, pr, keys)
    stats = req.context_usage.snapshot()
    assert hit.stage == 0 and hit.matched_raw == 512
    assert stats.swa_row_not_materialized == 1 and stats.swa_page_evicted == 0
    assert stats.swa_recovery_miss_tokens == 256
    short = program(ds, 613, {600: [(256, 456)]}, [599])
    _, req = matcher(ds, key_types, short, [])
    assert req.context_usage.snapshot().salt_prefix_not_publishable == 1


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("decode", [False, True])
def test_mixed_indexers_and_swa(ds, ratio, decode):
    candidates = definitions(
        "../kernels/ops/attention/dsv4/candidate_blocks.py",
        "select_candidate_block_ids",
        "topk_among_blocks",
        _CANDIDATE_PIN_MODE="current",
        F=torch.nn.functional,
    )
    pick = candidates.select_candidate_block_ids
    scores = torch.tensor([[9.0, 1.0, 4.0, 2.0, -torch.inf, -torch.inf]])
    assert pick(scores, 6, 1, 2).item() == 2
    assert pick(scores, 6, 1, 2, exclude_empty=True).item() == 0

    def logits(q, weights, slots, lens, *_):
        return slots.float().masked_fill(
            torch.arange(slots.size(1)) >= lens[:, None], -torch.inf
        )

    scoring = definitions(
        INDEX + "scoring.py",
        "visible_mask",
        "prefill_requests",
        "_score_chunks",
        "write_prefill",
        "decode_scores",
        "write_decode",
        _TORCH_SCORE_BUDGET_BYTES=32,
        RequestScores=NS,
        ChunkScores=NS,
        DecodeScores=NS,
        fp4_index_logits_decode=logits,
    )
    full = definitions(
        INDEX + "full_topk.py", "FullTopKIndexer", **vars(scoring)
    ).FullTopKIndexer
    dense = definitions(
        INDEX + "dense_blocks.py",
        "DenseBlocksBackend",
        BlockIds=NS,
        select_candidate_block_ids=pick,
        topk_among_blocks=candidates.topk_among_blocks,
        **vars(scoring),
    ).DenseBlocksBackend
    pool = NS(
        get_low_ratio_index_k_dequant=lambda l, s: s.float(),
        get_index_k_with_scale_buffer=lambda l: torch.empty(1, 68 * 8),
    )
    table = torch.arange(32).reshape(4, 8)
    kv = ds.dsv41_kv
    kv.init_visibility(pool, table)
    pool.dsv4_akv_enabled = True
    pool.dsv4_akv_active[[1, 3]] = True
    pool.dsv4_akv_slots.update((1, 3))
    pool.dsv4_akv_visible[1:] = False
    pool.dsv4_akv_visible[1, [1, 4]] = True
    req = torch.tensor([3, 1, 2])
    pos = torch.tensor([6, 7, 5])
    pages = torch.arange(8).expand(3, 8).clone()
    kv.mask_swa(pool, pages, req, pos)
    assert pages[1].tolist() == [-1, -1, -1, 3, -1, -1, 6, -1]
    assert pages[2].tolist() == list(range(8))
    idx = NS(
        index_topk=8,
        queries=lambda q, f: q,
        head_weights=lambda x: x,
        scores=lambda q, k, w: k.expand(len(q), -1),
    )
    inputs = NS(
        compress_ratio=ratio,
        req_rows=req,
        positions=pos,
        layer_id=2,
        indexer=idx,
        x=pos,
        q_lora=torch.ones(3, 1),
        freqs_cis=table[0],
        rows_per_request=[1, 1, 1],
        paged_metadata=NS(max_compressed_seq_len=8),
    )
    out = NS(
        page_indices=torch.empty(3, 8, dtype=torch.int32),
        raw_indices=torch.empty(3, 8, dtype=torch.int32),
    )

    def reset():
        out.page_indices.fill_(-1)
        out.raw_indices.fill_(-1)

    out.reset = reset
    shared = {
        "token_to_kv_pool": pool,
        "req_to_token": table,
        "use_deep_gemm_prefill": False,
    }
    f = full(**shared, use_deep_gemm_decode=False)
    d = dense(**shared, candidate_topk_blocks=4, candidate_block_size=2)

    def check():
        for i, expected in enumerate(
            [[], [1 // ratio, 4 // ratio], list(range(6 // ratio))]
        ):
            assert out.raw_indices[i].tolist() == expected + [-1] * (8 - len(expected))
            assert out.page_indices[i].tolist() == [
                8 * int(req[i]) // ratio + j for j in expected
            ] + [-1] * (8 - len(expected))

    (f.topk_decode if decode else f.topk_prefill)(inputs, out)
    check()
    blocks = (d.publish_decode if decode else d.publish_prefill)(inputs, out)
    check()
    assert blocks.blocks[0].eq(-1).all()
    (d.consume_decode if decode else d.consume_prefill)(inputs, blocks, out)
    check()
    kv.reset_slot(pool, 1)
    assert scoring.visible_mask(pool, 1, 8 // ratio, ratio).all()
    assert not scoring.visible_mask(pool, 3, 8 // ratio, ratio).any()


def test_engram_raw(ds):
    man = definitions(
        "model_executor/model_runner_components/ngram_embedding_manager.py",
        "NgramEmbeddingManager._prepare_engram_history",
    )
    hasher = definitions(
        "layers/engram.py",
        "EngramHasher.forward",
        "EngramHasher._torch_hash_ids",
        MODE_DECODE=0,
        MODE_VERIFY=1,
        MODE_EXTEND=2,
        _cuda_kernels=lambda x: False,
        compute_engram_hash_ids=lambda tokens, blocked, *args: tokens.masked_fill(
            blocked, 0
        ),
    )
    h = NS(
        history=torch.zeros((4, 3), dtype=torch.int32),
        max_ngram_size=4,
        pad_row=3,
        pad_id=0,
        token_map=None,
        multipliers=None,
        primes=None,
        offsets=None,
        image_token_id=None,
    )
    h._torch_hash_ids = lambda *a: hasher._torch_hash_ids(h, *a)
    mode = NS(
        is_prebuilt=lambda: False,
        is_extend_without_speculative=lambda: True,
        is_decode=lambda: False,
        is_target_verify=lambda: False,
        is_extend=lambda: True,
    )
    req = NS(
        extend_range=NS(start=1),
        dsv41=NS(raw_offset=4, raw_ids=[11, 12, 13, 14, 15, 16]),
        full_untruncated_fill_ids=[15, 16],
    )
    batch = NS(
        forward_mode=mode,
        reqs=[req],
        positions=torch.tensor([1]),
        engram_positions=torch.tensor([5]),
        req_pool_indices=torch.tensor([1]),
        extend_seq_lens=torch.tensor([1]),
        extend_start_loc=torch.tensor([0]),
        out_cache_loc=None,
    )
    man._prepare_engram_history(NS(engram_hasher=h), batch)
    assert batch.engram_history.tolist() == [[13, 14, 15]]
    assert hasher.forward(h, torch.tensor([16]), batch).tolist() == [[16, 15, 14, 13]]
    mode.is_decode = lambda: True
    batch.engram_positions += 1
    assert hasher.forward(h, torch.tensor([17]), batch).tolist() == [[17, 16, 15, 14]]


@pytest.mark.parametrize("stage_start", [0, 20])
def test_window_archive_uses_allocated_swa_layers(ds, stage_start):
    # The Flash checkpoint includes three NextN entries after its 40 target layers.
    methods = definitions(
        "mem_cache/deepseek_v4_memory_pool.py",
        "DeepSeekV4TokenToKVPool._swa_local_layer_id",
        "DeepSeekV4TokenToKVPool.get_swa_key_buffer_radix",
    )
    buffers = [
        torch.full((1, 584), i, dtype=torch.uint8) for i in range(stage_start, 40)
    ]
    pool = NS(
        compression_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        _stage_start=stage_start,
        _stage_end=40,
        request_window=None,
        swa_kv_pool=NS(get_key_buffer=buffers.__getitem__),
        birth_swa_rope_tail={i: None for i in range(stage_start, 40)},
        swa_page_size=1,
        get_swa_key_layout=lambda: NS(name="V4", data_bytes=576, scale_bytes=8),
        translate_loc_from_full_to_swa=lambda x: x,
        wait_layer_transfer=lambda layer: None,
    )
    pool._swa_local_layer_id = methods._swa_local_layer_id.__get__(pool)
    pool.get_swa_key_buffer_radix = methods.get_swa_key_buffer_radix.__get__(pool)
    row = torch.tensor([0])
    archive = ds.dsv41_kv.WindowArchive(row, row)
    archive.save(pool, row, row, 0, 1)
    assert {i: x[0, 0].item() for i, x in archive.layers.items()} == {
        i: i for i in range(stage_start, 40)
    }


POOL = "mem_cache/deepseek_v4_memory_pool.py"
POOL_CLASS = "DeepSeekV4TokenToKVPool."


@pytest.mark.parametrize("disabled", [False, True])
def test_birth_tails_cli(disabled):
    import argparse

    from sglang.srt.arg_groups.fields.exec_ import ExecFeatures
    from sglang.srt.runtime_context import ParallelContext, RuntimeContext
    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    flags = ["--disable-dsv41-birth-tails"] if disabled else []
    raw = ServerArgs.from_cli_args(parser.parse_args(["--model", "dummy", *flags]))
    assert ExecFeatures().disable_dsv41_birth_tails is False
    # Preserve the previously implicit tail of the positional signature.
    fields = ServerArgs.__struct_fields__
    assert fields[fields.index("grpc_response_timeout_secs") + 1] == (
        "disable_dsv41_birth_tails"
    )
    assert ServerArgs._NS_BY_FIELD["disable_dsv41_birth_tails"] == "exec.features"
    assert raw.disable_dsv41_birth_tails is disabled
    raw.resolve_once()
    context = RuntimeContext(parallel=ParallelContext())
    context.set_server_args(raw)
    assert context.config_bag("exec").features.disable_dsv41_birth_tails is disabled


def test_legacy_visibility(monkeypatch):
    from sglang.srt.context_system.dsv41_kv import init_visibility
    from sglang.srt.runtime_context import get_context

    class CudaTable(torch.Tensor):
        is_cuda = True

    table = torch.zeros(2, 256).as_subclass(CudaTable)
    pool = NS(birth_kv_rope_tail={}, birth_index_rope_tail={}, birth_swa_rope_tail={})
    with get_context().override_server_args(disable_dsv41_birth_tails=True):
        for sm in (8, 10, 9):
            monkeypatch.setattr(
                torch.cuda, "get_device_capability", lambda _, sm=sm: (sm, 0)
            )
            init_visibility(pool, table)
            assert pool.dsv4_akv_supported is (sm == 9)
        assert pool.dsv4_akv_visible.all() and not pool.dsv4_akv_active.any()
        for field in ("request_window", "unified_kv_pool", "uniform_fp8"):
            setattr(pool, field, True)
            init_visibility(pool, table)
            assert not pool.dsv4_akv_supported
            delattr(pool, field)
        init_visibility(pool, torch.zeros(2, 256))
        assert pool.dsv4_akv_supported
        assert pool.birth_kv_rope_tail == pool.birth_index_rope_tail == {}
        assert pool.birth_swa_rope_tail == {}


@pytest.mark.parametrize("ratio", [None, 0.04])
def test_birth_pool_budget(monkeypatch, ratio):
    from contextlib import nullcontext

    from sglang.srt.mem_cache import deepseek_v4_memory_pool as pools
    from sglang.srt.model_executor import pool_configurator as config
    from sglang.srt.runtime_context import get_context, get_exec

    monkeypatch.setattr(pools, "get_platform", lambda: NS(is_sm90=True))
    monkeypatch.setattr(config, "_operator_swa_full_tokens_ratio", lambda: ratio)
    override = get_context().override_server_args(
        page_size=256,
        max_running_requests=2,
        chunked_prefill_size=256,
        dsv4_attn_backend="flashmla",
    )
    override.install()
    try:
        hf = NS(kv_source_layer_ids=[2, 8, 14, 20], model_type="deepseek_v4")
        model = NS(
            hf_config=hf,
            hf_text_config=hf,
            qk_nope_head_dim=448,
            qk_rope_head_dim=64,
            index_head_dim=128,
            context_len=262144,
            window_size=128,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20,
        )
        kvc = NS(
            kv_cache_dtype_str="fp8_e4m3",
            model_config=model,
            layer_info=NS(start_layer=0, end_layer=40),
            pp_size=1,
            attn_dp_size=1,
            sliding_window_size=128,
            page_size=256,
        )
        old = config.DSV4PoolConfigurator(kvc)
        assert not old._birth_tail_bytes
        hf.model_type = "deepseek_v41"
        new = config.DSV4PoolConfigurator(kvc)
        assert new._birth_tail_bytes == 128
        assert new.bytes_per_swa_token - old.bytes_per_swa_token == 5120
        assert new.bytes_per_full_token - old.bytes_per_full_token == pytest.approx(
            640 + (ratio or 0) * 5120
        )
        assert (new.swa_cap_tokens is None) == (ratio is not None)
        assert new._get_swa_fixed_bytes() - old._get_swa_fixed_bytes() == (
            256 * (640 + 5120) + (new.swa_cap_tokens or 0) * 5120
        )
        budget = 512 << 20
        sizes = new.calculate_pool_sizes(budget, 256)
        assert (
            sizes.full_max_total_num_tokens
            < old.calculate_pool_sizes(budget, 256).full_max_total_num_tokens
        )
        assert (
            sizes.full_max_total_num_tokens * new.bytes_per_full_token
            + new._get_swa_fixed_bytes()
            <= budget
        )

        pool = NS(
            _unified_kv=False,
            _stage_start=0,
            _stage_end=40,
            full_size=512,
            swa_size=256,
            page_size=256,
            swa_page_size=256,
            memory_saver_adapter=NS(region=lambda _: nullcontext()),
            device="cpu",
            sources_by_ratio=new.stage_owner_layers,
            birth_kv_rope_tail={},
            birth_index_rope_tail={},
            birth_swa_rope_tail={},
        )
        init = pools.DeepSeekV4TokenToKVPool.init_birth_tails
        assert not init(pool, "deepseek_v4") and not pool.birth_swa_rope_tail
        with get_exec().features.override(disable_dsv41_birth_tails=True):
            legacy = config.DSV4PoolConfigurator(kvc)
            assert not pools.dsv41_birth_tails_supported("deepseek_v41", unified=False)
            assert legacy._birth_tail_bytes == 0
            assert legacy.bytes_per_full_token == old.bytes_per_full_token
            assert legacy.bytes_per_swa_token == old.bytes_per_swa_token
            assert legacy._get_swa_fixed_bytes() == old._get_swa_fixed_bytes()
            assert legacy.calculate_pool_sizes(budget, 256) == old.calculate_pool_sizes(
                budget, 256
            )
            assert not init(pool, "deepseek_v41")
            assert pool.birth_kv_rope_tail == pool.birth_index_rope_tail == {}
            assert pool.birth_swa_rope_tail == {}
        assert init(pool, "deepseek_v41")
        tables = [
            pool.birth_kv_rope_tail,
            pool.birth_index_rope_tail,
            pool.birth_swa_rope_tail,
        ]
        assert (
            sum(t.nbytes for table in tables for t in table.values())
            == 768 * 640 + 512 * 5120
        )
        assert all(
            t.dtype == torch.bfloat16 for table in tables for t in table.values()
        )
        for table in tables[:2]:
            assert {l: t.shape[0] for l, t in table.items()} == {
                2: 384,
                8: 384,
                14: 384,
                20: 768,
            }
        assert len(tables[2]) == 40 and tables[2][39].shape == (512, 64)
    finally:
        override.restore()


def test_birth_support_exclusions():
    features = NS(
        enable_encoder_swa_bounded_replay=False,
        enable_decoder_swa_bounded_replay=False,
        disable_dsv41_birth_tails=False,
    )
    kernel = NS(dsv4_attn_backend="auto")
    platform = NS(is_sm90=True)
    spec = NS(speculative_algorithm=None)
    supported = definitions(
        POOL,
        "dsv41_birth_tails_supported",
        get_platform=lambda: platform,
        get_exec=lambda: NS(features=features, kernel=kernel),
        get_spec=lambda: spec,
    ).dsv41_birth_tails_supported
    assert supported("deepseek_v41", unified=False)
    assert not supported("deepseek_v41", unified=True)
    for obj, field, value in [
        (platform, "is_sm90", False),
        (kernel, "dsv4_attn_backend", "trtllm"),
        (features, "enable_encoder_swa_bounded_replay", True),
        (features, "enable_decoder_swa_bounded_replay", True),
        (features, "disable_dsv41_birth_tails", True),
        (spec, "speculative_algorithm", "EAGLE"),
    ]:
        previous = getattr(obj, field)
        setattr(obj, field, value)
        assert not supported("deepseek_v41", unified=False)
        setattr(obj, field, previous)


@pytest.fixture
def packed_pool(monkeypatch):
    """Real page strides, separate physical SWA mapping and CPU packer oracle."""
    import dataclasses
    from contextlib import nullcontext

    from test_ir import load_file

    kernels = SRT / "../kernels/ops/attention/dsv4"
    quant = load_file("dsv41_test_quant", kernels / "torch_quant.py")
    layouts = load_file("dsv41_test_layout", kernels / "kv_layout.py").KVLayout
    sparse = definitions(
        "layers/attention/dsv4/dsv41_sparse.py",
        "rope_tail",
        "_rope_fq4",
        fake_quant_compressed_kv=quant.fake_quant_compressed_kv,
        fake_quant_fp4=quant.fake_quant_fp4,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.layers.attention.dsv4.dsv41_sparse", sparse
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.dsv41_request_window",
        definitions(
            "mem_cache/dsv41_request_window.py", "copy_packed_tokens", KVLayout=layouts
        ),
    )

    def pack_index(x, *, rne):
        assert rne and x.shape[1] == 128
        blocks = x.float().view(-1, 4, 32)
        scale = quant.ceil_pow2_scale(blocks.abs().amax(-1) / 6.0)
        normalized = blocks / scale[..., None]
        values = quant.round_fp4(normalized.clamp(-6, 6)).flatten(1)
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        codes = torch.searchsorted(grid, values.abs()).byte() | (
            (values < 0).byte() << 3
        )
        data = codes[:, ::2] | (codes[:, 1::2] << 4)
        sf = (scale.view(torch.int32) >> 23).byte()
        return data.view(torch.int8), sf.view(torch.int32).flatten()

    monkeypatch.setitem(
        sys.modules,
        "sglang.kernels.ops.attention.dsv4.fp4_indexer",
        NS(quantize_fp4_indexer_tensor=pack_index),
    )
    state_type = definitions(
        "mem_cache/deepseek_v4_compress_state.py", "KVAndScore", dataclasses=dataclasses
    ).KVAndScore
    methods = definitions(
        POOL,
        POOL_CLASS + "init_birth_tails",
        POOL_CLASS + "copy_birth_tails",
        GPU_MEMORY_TYPE_KV_CACHE="kv",
        dsv41_birth_tails_supported=lambda *a, **kw: True,
    )

    def make(pages=4, index_page=64, *, birth_tails=True):
        g = torch.Generator().manual_seed(415)
        layout = layouts.V4
        ratios = [0, 0, 2, 2, 1]
        state = NS(
            ring_size=4, kv_score_buffer=state_type(torch.arange(96.0).reshape(12, 8))
        )
        pool = NS(
            _stage_start=0,
            _stage_end=len(ratios),
            _unified_kv=False,
            device="cpu",
            memory_saver_adapter=NS(region=lambda _: nullcontext()),
            full_size=256 * (pages - 1),
            swa_size=256 * (pages - 1),
            sources_by_ratio={2: [2], 1: [4]},
            compression_ratios=ratios,
            page_size=256,
            swa_page_size=256,
            birth_kv_rope_tail={},
            birth_index_rope_tail={},
            birth_swa_rope_tail={},
            get_attention_compress_states=lambda l: state,
            translate_loc_from_full_to_swa=lambda x: x,
            get_swa_key_layout=lambda: layout,
            get_extra_key_layout=lambda l: layout,
            get_extra_key_page_size=lambda l: 256 // ratios[l],
            get_index_k_page_size=lambda r: index_page,
            _indexer_pool=lambda r: NS(get_bytes_per_token=lambda: 68),
            get_swa_key_bytes_per_token=lambda: 584,
            get_extra_key_bytes_per_token=lambda l: 584,
            sparse=sparse,
            pack_index=pack_index,
            layouts=layouts,
        )
        if birth_tails:
            assert methods.init_birth_tails(pool, "deepseek_v41")
        pool.copy_birth_tails = methods.copy_birth_tails.__get__(pool)
        pool.dsv4_akv_freqs = {
            i: torch.polar(
                torch.ones(2048, 32),
                torch.arange(2048.0)[:, None] * torch.linspace(0.01, 1.0, 32) / (i + 1),
            )
            for i in range(len(ratios))
        }

        def buffer(p):
            # Arbitrary bytes include noncanonical FP8, padding and scale bits.
            table = torch.randint(
                256, (pages, layout.page_bytes(p)), dtype=torch.uint8, generator=g
            )
            tail = table[:, : 576 * p].view(pages, p, 576)[:, :, 448:]
            tail.view(torch.bfloat16).normal_(generator=g)
            if not birth_tails:
                # Incremental rotation actually decodes the FP8 NoPE values.
                table[:, : 576 * p].view(pages, p, 576)[:, :, :448] = 0x38
                table[:, 576 * p :] = 127  # UE8M0 unit scale
            return table

        swa = [buffer(256) for _ in ratios]
        extra = {l: buffer(256 // ratios[l]) for l in (2, 4)}
        index = {
            l: torch.randint(
                256,
                (pages * 256 // ratios[l] // index_page, 68 * index_page),
                dtype=torch.uint8,
                generator=g,
            )
            for l in extra
        }
        for tables in (pool.birth_kv_rope_tail, pool.birth_index_rope_tail):
            for table in tables.values():
                table.normal_(generator=g)
        for table in pool.birth_swa_rope_tail.values():
            table.fill_(-9)  # Unmoved rows must ignore stale slot contents.
        pool.get_swa_key_buffer_radix = swa.__getitem__
        pool.get_extra_key_buffer = extra.__getitem__
        pool.get_index_k_with_scale_buffer = index.__getitem__
        if not birth_tails:
            _legacy_cpu_stores(pool, index, index_page)
        return pool

    return make


def _legacy_cpu_stores(pool, index, page):
    """Use packed pages for both reads and writes between incremental jumps."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4IndexerPool

    for table in index.values():
        table[:, 64 * page :] = 127
    indexer = NS(
        start_layer=0,
        page_size=page,
        index_k_with_scale_buffer=index,
        use_fp4_indexer=True,
    )
    pool.get_low_ratio_index_k_dequant = lambda l, slots: (
        DeepSeekV4IndexerPool.get_index_k_dequant(indexer, l, slots)
    )

    def store_index(layer, slots, x):
        data, scales = pool.pack_index(x, rne=True)
        buf = index[layer]
        p, i = slots // page, slots % page
        buf[:, : 64 * page].view(-1, page, 64)[p, i] = data.view(torch.uint8)
        buf[:, 64 * page :].view(-1, page, 4)[p, i] = scales.view(torch.uint8).view(
            -1, 4
        )

    def store_v4(buf, size, slots, x):
        # Fixture NoPE has unit scale. RoPE is stored as 64 BF16 values.
        p, i = slots // size, slots % size
        data = buf[:, : size * 576].view(len(buf), size, 576)
        data[p, i, :448] = x[:, :448].to(torch.float8_e4m3fn).view(torch.uint8)
        data[p, i, 448:] = x[:, 448:].view(torch.uint8)
        buf[:, size * 576 : size * 584].view(len(buf), size, 8)[p, i] = 127

    pool.set_index_k_fp4 = store_index
    pool.set_extra_key_buffer_fused = lambda l, slots, x: store_v4(
        pool.get_extra_key_buffer(l), pool.get_extra_key_page_size(l), slots, x
    )
    pool.set_swa_key_buffer_radix_fused = lambda l, slots, x: store_v4(
        pool.get_swa_key_buffer_radix(l), pool.swa_page_size, slots, x
    )


def _cpu_birth_kernel():
    # Execute the actual Triton body with CPU pointers, including non-contiguous
    # tail strides, masked writes and duplicate padding slots.
    class Ptr:
        def __init__(self, data, offset=0):
            self.data, self.offset = data, offset

        def __add__(self, n):
            return Ptr(self.data, self.offset + n)

    def store(ptr, value, mask):
        if mask:
            ptr.data[ptr.offset] = value

    tl = NS(
        int64=torch.int64,
        arange=torch.arange,
        load=lambda ptr: ptr.data[ptr.offset],
        store=store,
    )
    kernel = definitions(
        POOL, "_store_birth_tails", triton=NS(jit=lambda f: f), tl=tl
    )._store_birth_tails

    class Launch:
        def __getitem__(self, grid):
            def run(*args, num_warps):
                ptrs = []
                for t in args[:5]:
                    n = (
                        t.untyped_storage().nbytes() // t.element_size()
                        - t.storage_offset()
                    )
                    ptrs.append(Ptr(t.as_strided((n,), (1,))))
                for row in range(grid[0]):
                    tl.program_id = lambda _, row=row: row
                    kernel(*ptrs, *args[5:])

            return run

    return Launch()


@pytest.mark.parametrize("batch", [1, 16, 32])
def test_capture_ordinary_akv_and_padding(ds, packed_pool, batch):
    pool = packed_pool()
    methods = definitions(
        POOL, POOL_CLASS + "store_birth_tails", _store_birth_tails=_cpu_birth_kernel()
    )
    pool.store_birth_tails = methods.store_birth_tails.__get__(pool)
    write = definitions(
        "layers/attention/deepseek_v4_backend.py",
        "DeepseekV4AttnBackend._low_ratio_write_group",
        KVLayout=pool.layouts,
        _rope_fq4=pool.sparse._rope_fq4,
    )._low_ratio_write_group
    calls = []
    indexer = NS(
        owns_k=True,
        rope_head_dim=64,
        forward_wk=lambda x: calls.append("wk") or x[:, :128],
        k_norm=lambda k: calls.append("norm") or k * 2,
    )
    layer = NS(
        layer_id=2,
        compressor=NS(finish=lambda x: x + 1),
        indexer=indexer,
        freqs_cis=pool.dsv4_akv_freqs[2],
        rope_head_dim=64,
    )
    backend = NS(token_to_kv_pool=pool)
    packed = {}
    pool.set_index_k_fp4 = lambda **kw: packed.update(index=kw["cache_k"])
    pool.set_extra_key_buffer_fused = lambda **kw: packed.update(kv=kw["cache_k"])
    outputs = [pool.birth_kv_rope_tail[2], pool.birth_index_rope_tail[2]]
    expected = [x.clone() for x in outputs]
    pos = torch.arange(batch) * 2
    for active in (False, True):
        pool.dsv4_akv_enabled = active
        x = torch.randn((batch, 512), dtype=torch.bfloat16)
        slots = torch.arange(128, 128 + batch, dtype=torch.int32)
        slots[1::3], slots[2::3] = 0, -1
        valid = slots > 0
        latent = x + 1
        k = latent[:, :128] * 2
        calls.clear()
        write(backend, layer, x, slots, pos)
        assert calls == ["wk", "norm"]
        assert torch.equal(
            packed["index"], pool.sparse._rope_fq4(k, layer.freqs_cis[pos], 64)
        )
        for want, out, src in zip(expected, outputs, [latent, k], strict=True):
            want[slots[valid].long()] = src[valid, -64:]
            assert torch.equal(out, want)
    slots.zero_()
    write(backend, layer, x, slots, pos)
    # The graph's slot vector can have extra capacity beyond the projection.
    pool.store_birth_tails(2, torch.tensor([0, 129]), latent[:1], k[:1])
    for out, want in zip(outputs, expected, strict=True):
        assert torch.equal(out, want)
    # With the sidecars disabled the same projection feeds the normal stores.
    pool.birth_kv_rope_tail.clear()
    pool.birth_index_rope_tail.clear()
    pool.birth_swa_rope_tail.clear()
    slots.fill_(128)
    calls.clear()
    expected_packed = packed.copy()
    packed.clear()
    write(backend, layer, x, slots, pos)
    assert calls == ["wk", "norm"]
    for kind in ("index", "kv"):
        assert torch.equal(packed[kind], expected_packed[kind])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA Graph replay")
@pytest.mark.parametrize("batch", [1, 16, 32])
def test_birth_cuda_graph(batch):
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        out = torch.full((2, 64, 64), -1, device="cuda", dtype=torch.bfloat16)
        pool = NS(birth_kv_rope_tail={2: out[0]}, birth_index_rope_tail={2: out[1]})
        slots = torch.zeros(batch, dtype=torch.int32, device="cuda")
        kv = torch.randn(batch, 512, device="cuda", dtype=torch.bfloat16)
        index = torch.randn(batch, 128, device="cuda", dtype=torch.bfloat16)
        write = DeepSeekV4TokenToKVPool.store_birth_tails
        write(pool, 2, slots, kv, index)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            write(pool, 2, slots, kv, index)
        slots[::2] = torch.arange(1, batch + 1, 2, device="cuda", dtype=torch.int32)
        graph.replay()
        slots.zero_()
        graph.replay()
        reference = torch.full_like(out, -1)
        reference[0, 1 : batch + 1 : 2] = kv[::2, -64:]
        reference[1, 1 : batch + 1 : 2] = index[::2, -64:]
        assert torch.equal(out, reference)


def _packed_rows(storage, slots, page, width, scale):
    # Independent of the production plane views, including page padding.
    p, i = slots // page, slots % page
    return (
        storage[p[:, None], i[:, None] * width + torch.arange(width)],
        storage[p[:, None], page * width + i[:, None] * scale + torch.arange(scale)],
    )


def _snapshot(pool, rows):
    result = {}
    for ratio, layers in pool.sources_by_ratio.items():
        for layer in layers:
            slots = rows.long() // ratio
            result["kv", layer] = _packed_rows(
                pool.get_extra_key_buffer(layer), slots, 256 // ratio, 576, 8
            )
            result["idx", layer] = _packed_rows(
                pool.get_index_k_with_scale_buffer(layer),
                slots,
                pool.get_index_k_page_size(ratio),
                64,
                4,
            )
            if pool.birth_kv_rope_tail:
                result["birth", layer] = (
                    pool.birth_kv_rope_tail[layer][slots].view(torch.uint8),
                    pool.birth_index_rope_tail[layer][slots].view(torch.uint8),
                )
    slots = pool.translate_loc_from_full_to_swa(rows).long()
    for layer in range(pool._stage_end):
        result["swa", layer] = _packed_rows(
            pool.get_swa_key_buffer_radix(layer), slots, 256, 576, 8
        )
        if pool.birth_swa_rope_tail:
            result["swa_birth", layer] = (
                pool.birth_swa_rope_tail[layer][slots].view(torch.uint8),
            )
    return result


def _assert_identical(actual, expected):
    assert actual.keys() == expected.keys()
    for key in expected:
        for a, b in zip(actual[key], expected[key], strict=True):
            assert a.dtype == b.dtype == torch.uint8 and torch.equal(a, b), key


def _assert_precision(pool, initial, result, src, dst):
    # Compare against full-width, once-only rotation at the final position.
    for (kind, layer), (data, *scale) in initial.items():
        out, *sf = result[kind, layer]
        freq = pool.dsv4_akv_freqs[layer]
        if kind == "swa":
            assert torch.equal(out[:, :448], data[:, :448])
            assert torch.equal(sf[0], scale[0])
            birth = data[:, 448:].view(torch.bfloat16)
            assert torch.equal(result["swa_birth", layer][0], data[:, 448:])
            expected = pool.sparse.rope_tail(
                birth.float(), freq[dst] * freq[src].conj(), 64
            ).bfloat16()
            expected[src == dst] = birth[src == dst]
            assert torch.equal(out[:, 448:], expected.view(torch.uint8))
        elif kind in ("kv", "idx"):
            is_kv = kind == "kv"
            birth = initial["birth", layer][int(not is_kv)]
            assert torch.equal(result["birth", layer][int(not is_kv)], birth)
            ratio = pool.compression_ratios[layer]
            full = torch.nn.functional.pad(
                birth.view(torch.bfloat16), (448 if is_kv else 64, 0), value=17.0
            )
            rotated = pool.sparse._rope_fq4(
                full, freq[dst // ratio * ratio], 64, compressed_kv=is_kv
            )
            if is_kv:
                assert torch.equal(out[:, :448], data[:, :448])
                assert torch.equal(sf[0], scale[0])
                assert torch.equal(out[:, 448:], rotated[:, 448:].view(torch.uint8))
            else:
                packed, scales = pool.pack_index(rotated, rne=True)
                assert torch.equal(out[:, :32], data[:, :32])
                assert torch.equal(sf[0][:, :2], scale[0][:, :2])
                assert torch.equal(out[:, 32:], packed.view(torch.uint8)[:, 32:])
                assert torch.equal(
                    sf[0][:, 2:], scales.view(torch.uint8).view(-1, 4)[:, 2:]
                )


@pytest.mark.parametrize("name", ["V41", "V41_FP4"])
def test_alternate_compressed_tail_planes(ds, packed_pool, monkeypatch, name):
    # SM90 uses V4. Exercise the other compressed format adapters with a
    # sentinel native packer, without enabling any additional device backend.
    pool = packed_pool()
    layout = pool.layouts[name]
    page = 128
    storage = torch.randint(256, (3, layout.page_bytes(page)), dtype=torch.uint8)
    slots = torch.arange(250, 380)
    freq = pool.dsv4_akv_freqs[2][: len(slots)]
    birth = pool.birth_kv_rope_tail[2][: len(slots)]
    planes = (layout.data_bytes, layout.scale_bytes)
    before = _packed_rows(storage, slots, page, *planes)

    def pack(x, scratch, loc, *, page_size, type, layout, freqs_cis):
        assert page_size == page and type == "flashmla"
        assert x.shape == (len(slots), 512) and not x[:, :448].any()
        if name == "V41_FP4":
            assert torch.equal(freqs_cis, freq) and torch.equal(x[:, 448:], birth)
        else:
            assert freqs_cis is None
            assert torch.equal(
                x[:, 448:], pool.sparse._rope_fq4(birth, freq, 64, compressed_kv=True)
            )
        assert torch.equal(loc, torch.arange(len(slots)))
        scratch.fill_(17)
        scratch[:, page * planes[0] :] = 71

    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.attention.dsv4", NS(fused_store_cache=pack)
    )
    ds.dsv41_kv._store_kv_tail((storage, page, layout), slots, birth, freq)
    after = _packed_rows(storage, slots, page, *planes)
    for src, dst, fill in zip(before, after, [17, 71], strict=True):
        split = src.size(1) * 7 // 8
        assert torch.equal(src[:, :split], dst[:, :split])
        assert dst[:, split:].eq(fill).all()


@pytest.mark.parametrize("index_page", [64, 128])
def test_paged_owner_cow(ds, packed_pool, index_page):
    kv = ds.dsv41_kv
    pool = packed_pool(index_page=index_page)
    state = pool.get_attention_compress_states(2)
    old = torch.arange(9)
    live = torch.tensor([True, True, False, False, False, True, True, True, True])
    new = torch.tensor([0, 1, 2, 3, 4, 3, 4, 5, 6])
    archive = kv.WindowArchive(torch.where(live)[0], old)
    src = torch.arange(256, 265)
    dst = torch.arange(512, 519)
    shared = _snapshot(pool, torch.arange(256, 512))
    archive.save(pool, src, old, 0, 9)
    previous = state.kv_score_buffer.kv_score.clone()
    pending = _snapshot(pool, dst[-1:])
    kv.reposition_kv(pool, 1, src, dst, old, new, live, archive, 0)
    # The trailing half-pair has no compressed slot to populate yet.
    after = _snapshot(pool, dst[-1:])
    for kind in ("kv", "idx", "birth"):
        key = (kind, 2)
        _assert_identical({key: after[key]}, {key: pending[key]})
    moved = new[live & (old != new)]
    # Three complete pairs, seven ratio-one rows including the prefix hole,
    # six live SWA rows, and all destination birth sidecars.
    assert ds.dsv41._cow_payload_bytes(pool, archive, new, live, moved, 0, 7) == (
        (3 + 7) * (584 + 68 + 256),
        6 * 5 * (584 + 128),
    )
    _assert_identical(_snapshot(pool, torch.arange(256, 512)), shared)
    # Only the odd member of the pair at 4 survived. Its key is anchored at 2.
    positions = torch.tensor([5, 6, 7])
    _assert_precision(
        pool,
        _snapshot(pool, src[positions]),
        _snapshot(pool, dst[new[positions]]),
        positions,
        new[positions],
    )
    torch.testing.assert_close(state.kv_score_buffer.kv_score[6], previous[4])
    kv.clear_half_group(pool, 1, 7)
    assert state.kv_score_buffer[6].kv.eq(0).all()
    assert state.kv_score_buffer[6].score.isneginf().all()
    torch.testing.assert_close(state.kv_score_buffer.kv_score[:4], previous[:4])

    # Whole pages and a 254-token seam, including the last partial index page.
    for ratio, owners in pool.sources_by_ratio.items():
        for owner in owners:
            src = torch.arange(256, 512)
            dst = src + 256
            before = _snapshot(pool, dst[254:])
            kv._copy_unchanged(pool, owner, src, dst, 254, ratio)
            after = _snapshot(pool, dst)
            for kind in ("kv", "idx", "birth"):
                key = (kind, owner)
                for out, original, suffix in zip(
                    after[key], shared[key], before[key], strict=True
                ):
                    assert torch.equal(out[:254], original[:254])
                    assert torch.equal(out[254:], suffix)
    _assert_identical(_snapshot(pool, torch.arange(256, 512)), shared)


@pytest.mark.parametrize("recapture", [False, True])
def test_birth_precision_at_every_hop(ds, packed_pool, recapture):
    kv = ds.dsv41_kv
    pool = packed_pool()
    raw = torch.arange(80)
    target = raw[-12:]
    original = raw + 256
    initial = _snapshot(pool, original[target])
    direct = None
    for hops in (1, 3, 6, 29):
        row = original
        prev = raw
        for step in range(1, hops + 1):
            if step == 1 or recapture:
                archive = kv.WindowArchive(target, raw)
                archive.save(pool, row, prev, 0, len(raw))
                frozen = {l: x.clone() for l, x in archive.layers.items()}
                assert all(t.shape == (12, 584) for t in frozen.values())
            removed = 2 * (30 * step // hops)
            new = raw - removed
            live = raw >= removed
            dest = torch.arange(len(raw) - removed) + (512 if step % 2 else 768)
            kv.reposition_kv(pool, 1, row, dest, prev, new, live, archive, 0)
            assert all(torch.equal(x, frozen[l]) for l, x in archive.layers.items())
            prev, row = new, dest
        result = _snapshot(pool, row[new[target]])
        _assert_precision(pool, initial, result, target, new[target])
        if direct is None:
            direct = result
        _assert_identical(result, direct)
        _assert_identical(_snapshot(pool, original[target]), initial)
        # Restoring to birth uses a direct BF16 byte copy, even after rotation.
        archive.restore(pool, torch.arange(80) + 768, prev, raw, live, 0)
        for l in archive.layers:
            restored = _snapshot(pool, target + 768)["swa", l]
            assert torch.equal(restored[0], initial["swa", l][0])
            assert torch.equal(restored[1], initial["swa", l][1])
            assert torch.equal(archive.layers[l], frozen[l])


@pytest.mark.parametrize(
    "borrowed, fail", [(True, False), (False, False), (True, True)]
)
def test_staged_continuations_and_cow(ds, key_types, monkeypatch, borrowed, fail):
    """Exercise real stage admission, completion and page ownership on two rows."""
    import dataclasses

    schedule = definitions(
        "managers/schedule_policy.py",
        "_PrefillAdmission",
        "PrefillAdder._fit_context_admission",
        dataclass=dataclasses.dataclass,
        dataclasses=dataclasses,
        AddReqResult=NS(NO_TOKEN=object()),
    )
    adder = NS(
        memory_budget=NS(
            can_allocate_prefill=lambda **kw: True,
            swa_tokens=lambda n, *a, **kw: n + 256,
            remaining_swa=1280,
        ),
        per_req_token_overhead=256,
        rem_chunk_tokens=2048,
        ceil_paged_tokens=lambda n: (n + 255) // 256 * 256,
    )
    pool = NS(
        sources_by_ratio={2: [2, 8, 14], 1: [20]},
        birth_kv_rope_tail={2: None, 8: None, 14: None, 20: None},
        _indexer_pool=lambda ratio: NS(get_bytes_per_token=lambda: 68),
        get_extra_key_bytes_per_token=lambda layer: 288,
        get_swa_key_bytes_per_token=lambda: 584,
        _stage_start=0,
        _stage_end=0,
        translate_loc_from_full_to_swa=lambda x: x,
    )
    rows = torch.arange(3072, dtype=torch.int32).reshape(3, 1024)
    ds.dsv41_kv.init_visibility(pool, rows)
    original = rows.clone()
    frees, allocs, relocations = [], [], []

    def allocate(*inputs):
        n, tail = inputs[-2:]
        allocs.append((n, tail))
        return None if fail else torch.arange(4096, 4096 + n)

    def publish(r, **kw):
        if borrowed:
            r.kv.cache_protected_len = 512
        r.prefix_indices = rows[r.kv.req_pool_idx, : r.extend_range.end].clone()

    allocator = NS(
        get_kvcache=lambda: pool,
        full_available_size=lambda: 1024,
        swa_available_size=lambda: 1024,
        alloc_extend_swa_tail=allocate,
        free=lambda x: None,
    )
    tree = NS(
        token_to_kv_pool_allocator=allocator,
        req_to_token_pool=NS(req_to_token=rows),
        cache_unfinished_req=publish,
        unpin=lambda r: None,
        root_node_handle=lambda extra: 0,
        inc_lock_ref=lambda n: NS(to_dec_params=lambda: None),
        free_kv_row=lambda kv, ranges: frees.extend(ranges),
    )
    monkeypatch.setattr(ds.dsv41, "reposition_kv", lambda *a: relocations.append(a[-1]))
    requests = []
    for i, (boundary, drop) in enumerate([(600, (256, 456)), (301, (4, 5))], 1):
        pr = program(ds, 901, {boundary: [drop]}, [boundary - 1])
        state, r = matcher(ds, key_types, pr, [])
        requests.append(r)
        r.dsv41 = state
        r.context_program = pr
        r.skip_radix_cache_insert = False
        r.context_prefill_started = False
        r.kv.req_pool_idx = i
        r.extra_key = None
        r.kv.get_evicted_seqlen = lambda c: 0
        r.kv.set_evicted_seqlen = lambda c, l: None
        r.set_extend_range = lambda s, e, r=r: setattr(
            r, "extend_range", NS(start=s, end=e, length=e - s)
        )
        adm = schedule._fit_context_admission(
            adder, r, schedule._PrefillAdmission(0, 901, 12, False)
        )
        assert adm.extend_len == boundary and adm.is_chunked
        if i == 1:
            assert adm.context_extra_pages == adm.context_future_pages == 256
            assert state.cow_reserve(600, private=True) == (512, 512)
            adder.memory_budget.remaining_swa = 1024
            assert (
                schedule._fit_context_admission(
                    adder, r, schedule._PrefillAdmission(0, 901, 12, False)
                )
                is schedule.AddReqResult.NO_TOKEN
            )
            adder.memory_budget.remaining_swa = 1280
        r.set_extend_range(0, boundary)
        receipt = state.prepare(r, pool)
        # The mocked GPU copy has two allocated SWA layers.
        state.archive.layers = {0: None, 1: None}
        ok = state.finish(r, tree)
        receipt.complete(allocator)
        assert r.context_usage.snapshot().actual_prefill_tokens == boundary
        assert ok == (i == 2 or not fail)
    assert pool.dsv4_akv_active.tolist() == [False, True, True]
    assert not pool.dsv4_akv_visible[2, 4] and pool.dsv4_akv_visible[1, 4]
    assert requests[1].dsv41.raw_offset == 0
    torch.testing.assert_close(rows[2], original[2])
    stats = requests[0].context_usage.snapshot()
    if fail:
        assert stats.cow_full_bytes == stats.cow_swa_bytes == 0
        assert not frees and not relocations and requests[0].dsv41.stage == 0
        torch.testing.assert_close(rows, original)
    else:
        first = 0 if borrowed else 256
        assert stats.cow_full_bytes == (400 - first) // 2 * 5 * (288 + 68 + 256)
        assert stats.cow_swa_bytes == 128 * 2 * (584 + 128)
        assert allocs == [(400 - first, 144)] and relocations == [first]
        assert frees == [(512 if borrowed else 256, 600)]
        assert (
            rows[1, first].item() == 4096 and rows[1, 399].item() == 4096 + 399 - first
        )
        torch.testing.assert_close(rows[1, :first], original[1, :first])
        assert requests[0].dsv41.next_end(400, 301) == 701
        assert pool.dsv4_akv_raw_offset.tolist() == [0, 200, 0]
    requests[0].dsv41.release(pool, 1)
    assert pool.dsv4_akv_active.tolist() == [False, False, True]
    assert pool.dsv4_akv_raw_offset.tolist() == [0, 0, 0]


@pytest.fixture
def native_cache(compiler, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "test/registered/unit/mem_cache"))
    import test_unified_radix_cache_unittest as native
    from sglang.srt.context_system import dsv41, dsv41_kv, planner
    from sglang.srt.mem_cache.allocator import paged
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
    from sglang.srt.runtime_context import reset_context

    monkeypatch.setattr(native, "get_device", lambda: "cpu")
    cache, allocator, rows = native.build_fixture(
        native.CacheConfig(
            components=(ComponentType.FULL, ComponentType.SWA),
            page_size=256,
            kv_size=4096,
            sliding_window_size=128,
            num_layers=2,
            full_attention_layer_ids=(1,),
            max_context_len=1536,
        )
    )
    try:

        def request(n, drops, repos):
            plan = program(NS(compiler=compiler, planner=planner), n, drops, repos)
            return native.Req(
                str(n),
                "",
                array("q", range(n)),
                native.SamplingParams(max_new_tokens=256),
                cache_salt="tenant",
                context_program=plan.to_wire(),
            )

        # Native tree, slot allocation and resource accounting. Only replace
        # the CUDA writes, covered separately by the packed layout test.
        pool = allocator.get_kvcache()
        monkeypatch.setattr(pool, "_stage_start", 0, raising=False)
        monkeypatch.setattr(pool, "_stage_end", 0, raising=False)
        monkeypatch.setattr(pool, "sources_by_ratio", {}, raising=False)
        monkeypatch.setattr(pool, "birth_kv_rope_tail", {}, raising=False)
        dsv41_kv.init_visibility(pool, rows.req_to_token)
        monkeypatch.setattr(dsv41, "reposition_kv", lambda *args: None)

        def cpu_extend(prefix, end, last, free, out, _, page_size):
            paged.alloc_extend_naive(prefix, end, last, free, out, page_size, "cpu")

        monkeypatch.setattr(paged, "alloc_extend_kernel", {(1,): cpu_extend})
        yield cache, allocator, rows, request
    finally:
        reset_context()


def test_plain_and_relocated_radix_birth_hits(native_cache, packed_pool, monkeypatch):
    from sglang.srt.context_system import dsv41, dsv41_kv
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator, rows, request = native_cache
    full, swa = allocator.full_available_size(), allocator.swa_available_size()
    pool = packed_pool(pages=21)  # Last four pages are independent oracle scratch.
    pool.translate_loc_from_full_to_swa = lambda x: allocator.full_to_swa_index_mapping[
        x.long()
    ]
    dsv41_kv.init_visibility(pool, rows.req_to_token)
    monkeypatch.setattr(allocator, "get_kvcache", lambda: pool)
    monkeypatch.setattr(dsv41, "reposition_kv", dsv41_kv.reposition_kv)

    plain = allocator.full_attn_allocator.alloc(1024)
    allocator.set_full_to_swa_mapping(plain, allocator.swa_attn_allocator.alloc(1024))
    key = RadixKey(array("q", range(1024)), cache_salt="tenant")
    cache.insert(InsertParams(key=key, value=plain))
    target = torch.tensor([1000, 1001])
    initial = _snapshot(pool, plain[target])

    def pin(req):
        req.init_next_round_input(cache)
        req.lock_receipt = cache.inc_lock_ref(req.last_node).to_dec_params()
        req.dsv41.on_pin(req, cache)
        [slot] = rows.alloc([req])
        row = rows.req_to_token[slot]
        assert len(req.prefix_indices) == 1024
        row[:1024] = req.prefix_indices
        return row

    def extend(req, row, start, end):
        prefix, length = torch.tensor([start]), torch.tensor([end])
        last = row[start - 1 : start].long()
        row[start:end] = allocator.alloc_extend(
            prefix, prefix, length, length, last, end - start
        )
        req.set_extend_range(start, end)
        req.kv.kv_allocated_len = req.kv.kv_committed_len = end
        receipt = req.dsv41.prepare(req, pool)
        assert req.dsv41.finish(req, cache)
        receipt.complete(allocator)

    first = request(1225, {1040: [(0, 200)]}, [1039])
    row = pin(first)
    assert first.dsv41.stage == 0
    assert torch.equal(row[:1024], plain)
    extend(first, row, 1024, 1040)
    assert first.dsv41.positions[1000] == 800
    mid = _snapshot(pool, row[target - 200])
    _assert_precision(pool, initial, mid, target, target - 200)
    extend(first, row, 840, 1024)
    cache.cache_unfinished_req(first, chunked=True)
    extend(first, row, 1024, 1025)
    release_kv_cache(first, cache)

    # A suffix drop brings the original pair back inside the SWA window.
    second = request(
        1227, {1040: [(0, 200)], 1226: [(200, 400), (1040, 1224)]}, [1039, 1225]
    )
    row = pin(second)
    assert second.dsv41.stage == 1 and second.dsv41.matched_raw == 1224
    shared = row[target - 200].clone()
    _assert_identical(_snapshot(pool, shared), mid)
    extend(second, row, 1024, 1026)
    assert second.dsv41.positions[1000] == 600
    final = _snapshot(pool, row[target - 400])
    _assert_precision(pool, initial, final, target, target - 400)
    _assert_identical(_snapshot(pool, shared), mid)
    _assert_identical(_snapshot(pool, plain[target]), initial)

    # Direct 1000 -> 600, with a fresh archive and private physical slots.
    raw = torch.arange(1024)
    archive = dsv41_kv.WindowArchive(target, raw)
    archive.save(pool, plain, raw, 0, 1024)
    direct = torch.arange(624) + 17 * 256
    with monkeypatch.context() as m:
        m.setattr(pool, "translate_loc_from_full_to_swa", lambda x: x)
        dsv41_kv.reposition_kv(
            pool, 1, plain, direct, raw, raw - 400, raw >= 400, archive, 0
        )
        _assert_identical(_snapshot(pool, direct[target - 400]), final)

    extend(second, row, 642, 643)
    release_kv_cache(second, cache)
    cache.evict(EvictParams(num_tokens=full, swa_num_tokens=swa))
    assert (allocator.full_available_size(), allocator.swa_available_size()) == (
        full,
        swa,
    )
    assert not pool.dsv4_akv_slots


def _legacy_swa_tail(pool, layer, tail, src, dst):
    freq = pool.dsv4_akv_freqs[layer]
    x = pool.sparse.rope_tail(tail.float(), freq[dst] * freq[src].conj(), 64)
    groups = x.reshape(-1, 2, 32)
    peak = groups.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = (peak / 448).log2().ceil().exp2()
    fp8 = (groups / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (fp8.float() * scale).flatten(1).bfloat16()


@pytest.mark.parametrize("index_page", [64, 128])
def test_legacy_incremental_reposition(packed_pool, index_page):
    from sglang.srt.context_system import dsv41, dsv41_kv

    pool = packed_pool(pages=7, index_page=index_page, birth_tails=False)
    raw = old = torch.arange(320)
    original = row = raw + 256
    shared = _snapshot(pool, original)
    archive = dsv41_kv.WindowArchive(raw, raw)
    archive.save(pool, row, old, 0, len(row))
    for layer, values in archive.layers.items():
        assert values.shape == (320, 512) and values.dtype == torch.bfloat16
        assert torch.equal(
            values[:, 448:].view(torch.uint8), shared["swa", layer][0][:, 448:]
        )

    # First 258 tokens cover a full page plus an unaligned seam. Re-read the
    # first jump's quantized values for the second jump, never the original.
    for removed, base in [(2, 768), (6, 1280)]:
        live = (raw < 258) | (raw >= 258 + removed)
        new = torch.where(raw < 258, raw, raw - removed)
        target = torch.where(live & (old != new))[0]
        dest = torch.arange(len(raw) - removed) + base
        tails = {l: x[target, -64:] for l, x in archive.layers.items()}
        dsv41_kv.reposition_kv(pool, 1, row, dest, old, new, live, archive, 0)
        assert dsv41._cow_payload_bytes(
            pool, archive, new, live, new[target], 0, len(dest)
        ) == (len(dest) * 3 // 2 * (584 + 68), 128 * pool._stage_end * 584)
        prefix = _snapshot(pool, dest[:258])
        for key, planes in prefix.items():
            if key[0] in ("kv", "idx"):
                for out, src in zip(planes, shared[key], strict=True):
                    assert torch.equal(out, src[:258])
        for layer, tail in tails.items():
            expected = _legacy_swa_tail(pool, layer, tail, old[target], new[target])
            assert torch.equal(archive.layers[layer][target, -64:], expected)
        for ratio, (layer,) in pool.sources_by_ratio.items():
            src, dst = old[target[::ratio]], new[target[::ratio]]
            before, after = row[src] // ratio, dest[dst] // ratio
            freq = pool.dsv4_akv_freqs[layer]
            delta = freq[dst] * freq[src].conj()
            buf = pool.get_extra_key_buffer(layer)
            layout = pool.get_extra_key_layout(layer)
            prev = dsv41_kv._read(buf, before, 256 // ratio, layout)
            want = pool.sparse._rope_fq4(prev, delta, 64, compressed_kv=True)
            payload, _ = _packed_rows(buf, after, 256 // ratio, 576, 8)
            assert torch.equal(
                payload[:, :448],
                want[:, :448].to(torch.float8_e4m3fn).view(torch.uint8),
            )
            assert torch.equal(payload[:, 448:], want[:, 448:].view(torch.uint8))
            index = pool.get_low_ratio_index_k_dequant(layer, before)
            data, scales = pool.pack_index(
                pool.sparse.rope_tail(index, delta, 64), rne=True
            )
            packed, sf = _packed_rows(
                pool.get_index_k_with_scale_buffer(layer), after, index_page, 64, 4
            )
            assert torch.equal(packed, data.view(torch.uint8))
            assert torch.equal(sf, scales.view(torch.uint8).view(-1, 4))
        _assert_identical(_snapshot(pool, original), shared)
        old, row = new, dest


def test_legacy_fp4_fused_rotation(packed_pool, monkeypatch):
    from sglang.srt.context_system import dsv41_kv

    pool = packed_pool(birth_tails=False)
    values = torch.randn(2, 512, dtype=torch.bfloat16)
    monkeypatch.setattr(dsv41_kv, "_read", lambda *a: values)
    pool.get_extra_key_layout = lambda l: pool.layouts.V41_FP4
    writes = []
    pool.set_extra_key_buffer_fused = lambda *a, **kw: writes.append((a, kw))
    x, y = torch.tensor([8, 10]), torch.tensor([2, 4])
    dst = 256 + y // 2
    dsv41_kv._reposition_incremental(pool, 2, 128 + x // 2, dst, x, y)
    [((layer, loc, data), kwargs)] = writes
    assert layer == 2 and torch.equal(loc, dst) and data is values
    freq = pool.dsv4_akv_freqs[layer]
    assert torch.equal(kwargs["freqs_cis"], freq[y] * freq[x].conj())


@pytest.mark.parametrize("birth_tails", [True, False], ids=["strict", "legacy"])
def test_private_swa_same_page_rewind(
    native_cache, packed_pool, monkeypatch, birth_tails
):
    from sglang.srt.context_system import dsv41, dsv41_kv
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    cache, allocator, rows, request = native_cache
    pools = (allocator.full_attn_allocator, allocator.swa_attn_allocator)
    free = [p.get_all_free_pages().sort().values for p in pools]
    full, swa = allocator.full_available_size(), allocator.swa_available_size()
    pool = packed_pool(pages=17, birth_tails=birth_tails)
    pool.translate_loc_from_full_to_swa = lambda x: allocator.full_to_swa_index_mapping[
        x.long()
    ]
    dsv41_kv.init_visibility(pool, rows.req_to_token)
    monkeypatch.setattr(allocator, "get_kvcache", lambda: pool)
    monkeypatch.setattr(dsv41, "reposition_kv", dsv41_kv.reposition_kv)

    # Effective events: raw 730 is deferred at 768, then deleted with its partner.
    req = request(781, {768: [(100, 318)], 780: [(730, 772)]}, [767, 779])
    req.init_next_round_input(cache)
    req.lock_receipt = cache.inc_lock_ref(req.last_node).to_dec_params()
    [slot] = rows.alloc([req])
    row = rows.req_to_token[slot]

    def allocate(start, end):
        prefix, length = torch.tensor([start]), torch.tensor([end])
        last = row[start - 1 : start].long() if start else torch.tensor([-1])
        row[start:end] = allocator.alloc_extend(
            prefix, prefix, length, length, last, end - start
        )
        req.set_extend_range(start, end)
        req.kv.kv_allocated_len = req.kv.kv_committed_len = end

    def finish():
        receipt = req.dsv41.prepare(req, pool)
        assert req.dsv41.finish(req, cache)
        receipt.complete(allocator)

    allocate(0, 768)
    # Snapshot each source at birth, before a jump can release its pages.
    original = _snapshot(pool, row[610:730])
    finish()
    assert req.dsv41.compacted == 550 and req.kv.cache_protected_len == 0
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 256
    assert not req.dsv41.can_publish(562)
    # Poison only the unmaterialized rows before the second jump. The first
    # SWA window starts at 422, but the next starts at 392 on the same page.
    slots = pool.translate_loc_from_full_to_swa(row[392:422]).long()
    assert (slots > 0).all()
    for layer in range(pool._stage_end):
        data, scales = dsv41_kv._planes(
            pool.get_swa_key_buffer_radix(layer), 256, pool.get_swa_key_layout()
        )
        data[slots // 256, slots % 256] = 0xA5
        scales[slots // 256, slots % 256] = 0xA5
        if birth_tails:
            birth = pool.birth_swa_rope_tail[layer]
            assert birth[slots].eq(-9).all()
            birth.view(torch.uint8)[slots] = 0xA5
    allocate(550, 562)
    appended = _snapshot(pool, row[554:562])
    finish()
    assert req.dsv41.compacted == 520 and req.dsv41.stage == 2
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 256
    assert pool.dsv4_akv_visible[slot, :520].all()
    final = _snapshot(pool, row[392:520])
    allocate(520, 521)
    finish()
    release_kv_cache(req, cache)
    cache.evict(EvictParams(num_tokens=full, swa_num_tokens=swa))
    assert allocator.full_available_size() == full
    assert allocator.swa_available_size() == swa
    for part, expected in zip(pools, free):
        assert torch.equal(part.get_all_free_pages().sort().values, expected)
    assert not pool.dsv4_akv_slots

    dst = torch.arange(392, 520)
    src = torch.cat((torch.arange(610, 730), torch.arange(554, 562)))
    for (kind, layer), planes in final.items():
        if kind in ("swa", "swa_birth"):
            for plane in planes:
                stale = plane.eq(0xA5).all(1)
                assert not stale.any(), f"unwritten SWA rows: {dst[stale].tolist()}"
    initial_swa = {
        k: tuple(torch.cat(parts) for parts in zip(v, appended[k], strict=True))
        for k, v in original.items()
        if k[0] == "swa"
    }
    if birth_tails:
        _assert_precision(pool, initial_swa, final, src, dst)
    else:
        for key, (data, scales) in initial_swa.items():
            payload, sf = final[key]
            expected = _legacy_swa_tail(
                pool, key[1], data[:, 448:].view(torch.bfloat16), src, dst
            )
            assert torch.equal(payload[:, :448], data[:, :448])
            assert torch.equal(sf, scales)
            assert torch.equal(payload[:, 448:], expected.view(torch.uint8))


def test_native_paged_cache(compiler, native_cache):
    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.common import release_kv_cache
    from sglang.srt.mem_cache.radix_cache import RadixKey

    cache, allocator, rows, make_request = native_cache
    pool = allocator.get_kvcache()
    ids = list(range(512))

    def key(start):
        return RadixKey.from_context(
            compiler(*args(ids, {321: [(start, 8)]}, []), paired_positions=True)
        )

    value = allocator.full_attn_allocator.alloc(512)
    allocator.full_to_swa_index_mapping[value] = allocator.swa_attn_allocator.alloc(512)
    cache.insert(InsertParams(key=key(0), value=value))
    for k, n in [(key(0), 512), (key(1), 256), (RadixKey(array("q", ids)), 256)]:
        result = cache.match_prefix(MatchPrefixParams(key=k))
        torch.testing.assert_close(result.device_indices, value[:n])

    def request(n):
        return make_request(n, {768: [(0, 512)], 1536: [(768, 1280)]}, [767, 1535])

    first = request(2049)
    first.init_next_round_input(cache)
    state = first.dsv41
    first.lock_receipt = cache.inc_lock_ref(first.last_node).to_dec_params()
    [slot] = rows.alloc([first])
    row = rows.req_to_token[slot]
    for start, end in ((0, 768), (256, 1024), (512, 1024)):
        length = end - start
        full = allocator.full_attn_allocator.alloc(length)
        allocator.set_full_to_swa_mapping(
            full, allocator.swa_attn_allocator.alloc(length)
        )
        row[start:end] = full
        first.set_extend_range(start, end)
        first.kv.kv_allocated_len = first.kv.kv_committed_len = end
        receipt = state.prepare(first, pool)
        assert state.finish(first, cache)
        receipt.complete(allocator)
    cache.cache_unfinished_req(first, chunked=True)
    dest = first.prefix_indices
    assert state.stage == 2 and first.kv.cache_protected_len == 1024
    for n in (2050, 2051):
        follow = request(n)
        follow.init_next_round_input(cache)
        assert follow.dsv41.stage == 2 and follow.dsv41.matched_raw == 2048
        assert len(follow.prefix_indices) == 1024 and follow.dsv41.raw_offset == 1024
        torch.testing.assert_close(follow.prefix_indices, dest)
    # The next turn can reuse a full page that spans the final prompt
    # token and 255 committed decode KV rows. The last sample has no KV.
    suffix = allocator.full_attn_allocator.alloc(256)
    allocator.set_full_to_swa_mapping(suffix, allocator.swa_attn_allocator.alloc(256))
    row[1024:1280] = suffix
    first.set_extend_range(1024, 1025)
    first.kv.kv_allocated_len = first.kv.kv_committed_len = 1025
    receipt = state.prepare(first, pool)
    assert state.finish(first, cache)
    receipt.complete(allocator)
    first.output_ids.extend(range(2049, 2305))
    first.kv.kv_allocated_len = first.kv.kv_committed_len = 1280
    release_kv_cache(first, cache)
    assert not pool.dsv4_akv_slots
    follow = request(2305)
    follow.init_next_round_input(cache)
    assert follow.dsv41.matched_raw == 2304
    torch.testing.assert_close(follow.prefix_indices, torch.cat((dest, suffix)))


def _publish_unaligned_jump(native_cache, *, second_jump=False):
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    cache, allocator, rows, request = native_cache
    drops = {600: [(256, 456)]}
    if second_jump:
        drops[650] = [(0, 50)]
    req = request(763 if second_jump else 713, drops, [raw - 1 for raw in drops])
    req.init_next_round_input(cache)
    req.lock_receipt = cache.inc_lock_ref(req.last_node).to_dec_params()
    [slot] = rows.alloc([req])
    row = rows.req_to_token[slot]

    def extend(start, end):
        prefix, length = torch.tensor([start]), torch.tensor([end])
        last = row[start - 1 : start].long() if start else torch.tensor([-1])
        row[start:end] = allocator.alloc_extend(
            prefix, prefix, length, length, last, end - start
        )
        req.set_extend_range(start, end)
        req.kv.kv_allocated_len = req.kv.kv_committed_len = end
        receipt = req.dsv41.prepare(req, allocator.get_kvcache())
        assert req.dsv41.finish(req, cache)
        receipt.complete(allocator)

    extend(0, 512)
    cache.cache_unfinished_req(req, chunked=True)
    assert req.kv.cache_protected_len == 512
    extend(512, 600)
    assert req.dsv41.raw_offset == 200 and req.kv.kv_committed_len == 400
    assert req.kv.get_evicted_seqlen(ComponentType.SWA) == 256
    assert req.kv.cache_protected_len == 0
    if second_jump:
        # The intermediate 450-token prefix cannot publish the 400-token
        # compacted state (only 256 aligned tokens). The next one can.
        extend(400, 450)
        assert req.dsv41.stage == 2 and req.dsv41.raw_offset == 250
        assert req.kv.cache_protected_len == 0
    # Complete the existing partial page, then publish under the new salt.
    extend(400, 512)
    cache.cache_unfinished_req(req, chunked=True)
    assert req.kv.cache_protected_len == 512
    extend(512, 513)
    return req


@pytest.mark.parametrize("second_jump", [False, True])
def test_unaligned_reposition_reclaims_pages(native_cache, monkeypatch, second_jump):
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams
    from sglang.srt.mem_cache.common import release_kv_cache

    cache, allocator, _, _ = native_cache
    full, swa = allocator.full_available_size(), allocator.swa_available_size()
    pools = (allocator.full_attn_allocator, allocator.swa_attn_allocator)
    free = [p.get_all_free_pages().sort().values for p in pools]
    calls = []
    publish = cache.cache_unfinished_req

    def track(req, **kwargs):
        calls.append((req.dsv41.stage, req.extend_range.end))
        return publish(req, **kwargs)

    monkeypatch.setattr(cache, "cache_unfinished_req", track)
    req = _publish_unaligned_jump(native_cache, second_jump=second_jump)
    assert calls == [(0, 512), (0, 600), (2 if second_jump else 1, 512)]
    release_kv_cache(req, cache)
    cache.evict(EvictParams(num_tokens=full, swa_num_tokens=swa))
    assert allocator.full_available_size() == full
    assert allocator.swa_available_size() == swa
    # Equal counts alone would miss a leaked page paired with a double free.
    for part, expected in zip(pools, free):
        torch.testing.assert_close(part.get_all_free_pages().sort().values, expected)


@pytest.mark.parametrize("generated", [[], [991]])
def test_retract_rematches_logical_prefix(native_cache, generated, monkeypatch):
    from sglang.srt.mem_cache.common import release_kv_cache

    cache, allocator, rows, _ = native_cache
    req = _publish_unaligned_jump(native_cache)
    req.output_ids.extend(generated)
    prefix = req.prefix_indices.clone()
    if generated:
        # Backup must use the logical row, including its aligned SWA suffix.
        row = rows.req_to_token[req.kv.req_pool_idx, :513].long()
        indices, [swa] = cache._retraction_device_transfers(req)
        torch.testing.assert_close(indices[:513], row)
        torch.testing.assert_close(
            swa.device_indices[:257],
            allocator.translate_loc_from_full_to_swa(row[256:]).long(),
        )

        def load_copy(saved, indices, **kwargs):
            torch.testing.assert_close(saved, row)
            torch.testing.assert_close(indices.long(), row)

        monkeypatch.setattr(
            allocator, "get_cpu_copy", lambda ids, **kw: ids.long().clone()
        )
        monkeypatch.setattr(allocator, "load_cpu_copy", load_copy)
        req.offload_kv_cache(rows, allocator)
        req.load_kv_cache(rows, allocator)
        assert req.kv.retraction_backup is None
    release_kv_cache(req, cache, is_insert=False)
    for _ in range(2):
        # A repeated retract can interrupt a rematch before a new slot is pinned.
        state = req.dsv41
        state.pending = True
        state.archive.layers[0] = torch.ones(1)
        req.reset_for_retract()
        assert not state.pending and not state.initialized and not state.archive.layers
        req.init_next_round_input(cache)
        assert req.dsv41.initialized and req.dsv41.stage == 1
        assert req.dsv41.matched_raw == 712 and req.dsv41.raw_offset == 200
        assert req.dsv41.raw_ids == req.origin_input_ids + req.output_ids
        assert req.seqlen == len(req.full_untruncated_fill_ids) == 513 + len(generated)
        assert list(req.full_untruncated_fill_ids[512:]) == [712, *generated]
        torch.testing.assert_close(req.prefix_indices, prefix)


@pytest.mark.parametrize("decode", [False, True])
def test_graph_metadata(ds, monkeypatch, decode):
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.model_executor.runner_utils.capture_mode",
        NS(skip_low_ratio_indexer=lambda ratio: True),
    )
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.attention.dsv4.v41_indexer.scoring",
        definitions(INDEX + "scoring.py", "visible_mask"),
    )

    def fill(_, lens, pages, *, raw_indices, **kwargs):
        pages[:] = torch.arange(pages.shape[1])
        if raw_indices is not None:
            raw_indices.copy_(pages)

    backend = definitions(
        "layers/attention/deepseek_v4_backend.py",
        "DeepseekV4AttnBackend.init_forward_metadata_in_graph",
        DSV4RawDecodeMetadata=type(None),
        DSV4RawVerifyMetadata=type(None),
        DSV4Metadata=NS,
        fill_all_compressed_indices=fill,
    )
    rows = torch.tensor([2, 1] if decode else [2, 2, 1])
    p = {r: torch.empty((len(rows), 8 // r), dtype=torch.int32) for r in (1, 2)}
    raw = {r: None if decode else torch.empty_like(x) for r, x in p.items()}
    core = NS(
        low_ratios=(2, 1),
        page_size=256,
        page_table=None,
        sparse_topk_lengths=lambda r: None,
        sparse_page_indices=p.get,
        sparse_raw_indices=raw.get,
    )
    pool = NS()
    table = torch.zeros(4, 8, dtype=torch.int32)
    ds.dsv41_kv.init_visibility(pool, table)
    pool.dsv4_akv_enabled = True
    pool.dsv4_akv_slots.add(2)
    pool.dsv4_akv_active[2] = True
    pool.dsv4_akv_visible[2, :3] = False
    pool.dsv4_akv_raw_offset[2] = 20
    selected = tuple(torch.zeros(8 // r + 1, dtype=torch.bool) for r in (1, 2))
    pool.dsv4_akv_reads[2] = (slice(0, len(rows) - 1), selected)
    b = NS(
        is_dsv41=True,
        token_to_kv_pool=pool,
        req_to_token=table,
        forward_metadata=NS(core_metadata=core, low_ratio_req_indices=rows),
    )
    batch = NS(
        forward_mode=NS(is_idle=lambda: False, is_decode=lambda: decode),
        req_pool_indices=torch.tensor([2, 1]),
        positions=torch.full_like(rows, 7),
        out_cache_loc=None,
    )
    backend.init_forward_metadata_in_graph(b, batch)
    assert batch.engram_positions.tolist() == [27] * (len(rows) - 1) + [7]
    assert p[2][0].tolist() == [-1, 1, 2, 3] and p[2][-1].tolist() == [0, 1, 2, 3]
    assert p[1][0].tolist() == [-1, -1, -1, 3, 4, 5, 6, 7]
    if decode:
        assert not any(flags.any() for flags in selected)
    else:
        for ratio, flags in enumerate(selected, start=1):
            torch.testing.assert_close(raw[ratio], p[ratio])
            # Exclude the scatter sink. The ordinary row must not contribute.
            torch.testing.assert_close(flags[:-1], p[ratio][0] >= 0)
    ds.dsv41_kv.reset_slot(pool, 2)
    backend.init_forward_metadata_in_graph(b, batch)
    assert p[2][0].tolist() == [0, 1, 2, 3]
    torch.testing.assert_close(batch.engram_positions, batch.positions)


def test_selected_read_union(ds, key_types):
    # 4 was cleared as a pending half. 6 survives in a mixed compressed pair.
    pr = program(ds, 515, {5: [(4, 5)], 256: [(6, 7)], 512: [(0, 2)]}, [511])
    state, req = matcher(ds, key_types, pr, [])
    ds.dsv41._move(pr.layout, state.positions, 1)
    state._select(req, 1, state.positions)
    state, req = matcher(ds, key_types, pr, [req.make_prefix_key(state.ids, 512)])
    assert state.matched_raw == 514
    pool = NS()
    ds.dsv41_kv.init_visibility(pool, torch.zeros((4, 1024)))
    req.kv.req_pool_idx = 1
    req.context_prefill_started = False
    req.extend_range = NS(start=512, end=513, length=1)
    receipt = state.prepare(req, pool, offset=1)
    ds.dsv41_kv.record_index_reads(pool, 1, torch.tensor([[0, 1], [9, -1]]))
    ds.dsv41_kv.record_index_reads(pool, 2, torch.tensor([[0, 0], [1, 2]]))
    ds.dsv41_kv.record_index_reads(pool, 2, torch.tensor([[0, 0], [-1, 2]]))
    allocator = NS(free=lambda slots: None)
    receipt.complete(allocator)
    receipt.complete(allocator)
    usage = req.context_usage.snapshot()
    assert (usage.raw_matched_tokens, usage.logical_matched_tokens) == (514, 512)
    assert usage.matched_unread_tokens == 514 - 4 - 3
    assert all(type(value) is int for value in vars(usage).values())
    resumed = type(req.context_usage).from_snapshot(usage)
    assert resumed.snapshot() == usage
    resumed.record_decode()
    assert resumed.snapshot().actual_decode_tokens == 1
    processor = definitions(
        "entrypoints/openai/usage_processor.py",
        "UsageProcessor",
        final=lambda cls: cls,
        PromptTokensDetails=NS,
        UsageInfo=NS,
    ).UsageProcessor
    meta = {"prompt_tokens": 515, "completion_tokens": 1, "context_usage": vars(usage)}
    regular = processor.calculate_response_usage([{"meta_info": meta}])
    streamed = processor.calculate_streaming_usage(
        {0: 515}, {0: 0}, {0: 1}, {}, 1, context_usage={0: vars(usage)}
    )
    assert regular == streamed
    assert vars(regular.prompt_tokens_details) == {
        "cached_tokens": 4,
        "repos_tokens": 0,
        "drop_skipped_tokens": 3,
    }
    assert receipt.read_cached.nonzero().flatten().tolist() == [5, 6, 7, 11]
    assert (
        usage.cached_tokens,
        usage.drop_skipped_tokens,
        usage.actual_prefill_tokens,
    ) == (4, 3, 1)


def test_ordinary_batches_with_other_active_slots():
    has_context = definitions(
        "layers/attention/deepseek_v4_backend.py",
        "DeepseekV4AttnBackend._has_dsv41_context",
    )._has_dsv41_context
    backend = NS(is_dsv41=True, token_to_kv_pool=NS(dsv4_akv_slots={2, 3}))
    assert not has_context(backend, NS(dsv41_context_batch=False))
    assert has_context(backend, NS(dsv41_context_batch=True))
    assert has_context(backend, NS())
    backend.token_to_kv_pool.dsv4_akv_slots.clear()
    assert not has_context(backend, NS())
