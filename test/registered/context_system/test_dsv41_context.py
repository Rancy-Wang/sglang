"""CPU tests for paged V4.1 Context. Only device-specific kernels are substituted."""

import ast
import copy
import json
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
    assert pr.paired_positions
    assert bool(pr.layout.drop_insert_offsets.numel()) == bool(drop)
    if drop:
        assert pr.final_logical < len(result.prompt_ids)
        assert torch.where(~pr.layout.keep_mask)[0].tolist() == list(range(start, end))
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
    pr = ds.planner.compile_chat_program(
        messages[1:],
        trace,
        rule,
        [2, 3],
        None,
        paired_positions=True,
        allow_reorder=True,
    )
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
    pr = ds.planner.compile_chat_program(
        messages,
        trace,
        rule,
        list(map(int, drops)),
        paired_positions=True,
        allow_reorder=True,
    )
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
    pr = ds.planner.compile_chat_program(
        messages, trace, rule, [5, 6], paired_positions=True, allow_reorder=True
    )
    early, late = pr.layout.drop_insert_offsets.tolist()
    (_, (header,)), (_, (before_b,)), (_, (before_c,)) = trace.user_frames[-1]
    assert pr.visible_until[header] == pr.visible_until[before_c] == late
    assert pr.visible_until[before_b] == early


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
    pr = ds.planner.compile_chat_program(
        messages, trace, rule, [2], paired_positions=True, allow_reorder=True
    )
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
def test_window_archive_uses_allocated_swa_layers(ds, monkeypatch, stage_start):
    # The Flash checkpoint includes three NextN entries after its 40 target layers.
    methods = definitions(
        "mem_cache/deepseek_v4_memory_pool.py",
        "DeepSeekV4TokenToKVPool._swa_local_layer_id",
        "DeepSeekV4TokenToKVPool.get_swa_key_buffer_radix",
    )
    buffers = [torch.tensor([[i]]) for i in range(stage_start, 40)]
    pool = NS(
        compression_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        _stage_start=stage_start,
        _stage_end=40,
        request_window=None,
        swa_kv_pool=NS(get_key_buffer=buffers.__getitem__),
        swa_page_size=256,
        get_swa_key_layout=lambda: None,
        translate_loc_from_full_to_swa=lambda x: x,
        wait_layer_transfer=lambda layer: None,
    )
    pool._swa_local_layer_id = methods._swa_local_layer_id.__get__(pool)
    pool.get_swa_key_buffer_radix = methods.get_swa_key_buffer_radix.__get__(pool)
    monkeypatch.setattr(ds.dsv41_kv, "_read", lambda buf, slots, *args: buf[slots])
    row = torch.tensor([0])
    archive = ds.dsv41_kv.WindowArchive(row)
    archive.save(pool, row, row, 0, 1)
    assert {i: x.item() for i, x in archive.layers.items()} == {
        i: i for i in range(stage_start, 40)
    }


@pytest.mark.parametrize("index_page", [64, 128])
def test_paged_owner_cow(ds, monkeypatch, index_page):
    import dataclasses

    from test_ir import load_file

    kv = ds.dsv41_kv
    quant = load_file(
        "dsv41_test_quant", SRT / "../kernels/ops/attention/dsv4/torch_quant.py"
    )
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.attention.dsv4.torch_quant", quant
    )
    sparse = definitions(
        "layers/attention/dsv4/dsv41_sparse.py",
        "rope_tail",
        "_rope_fq4",
        fake_quant_compressed_kv=quant.fake_quant_compressed_kv,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.srt.layers.attention.dsv4.dsv41_sparse", sparse
    )
    dequant = definitions(
        "../kernels/ops/attention/dsv4/dequant_k_cache.py",
        "dequantize_k_cache_paged_ref",
        NOPE_ROPE_BYTES=576,
        PADDED_SCALE_PER_TOKEN=8,
        DIM_NOPE=448,
        DIM_ROPE=64,
        TILE_SIZE=64,
        NUM_SCALE_TILES=7,
        fp8_dtype=torch.float8_e4m3fn,
        dequantize_k_cache_paged=None,
    )
    monkeypatch.setitem(
        sys.modules, "sglang.kernels.ops.attention.dsv4.dequant_k_cache", dequant
    )
    values = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.layers.quantization.fp8",
        NS(DSV4_DEQUANT_FP4_TABLE=torch.cat((values, -values))),
    )
    layout = NS(name="V4", data_bytes=576, scale_bytes=8)
    monkeypatch.setitem(
        sys.modules,
        "sglang.srt.mem_cache.dsv41_request_window",
        definitions(
            "mem_cache/dsv41_request_window.py",
            "copy_packed_tokens",
            KVLayout=NS(V4=layout),
        ),
    )
    pool_methods = definitions(
        "mem_cache/deepseek_v4_memory_pool.py",
        "DeepSeekV4IndexerPool.get_index_k_dequant",
        "DeepSeekV4TokenToKVPool.get_low_ratio_index_k_dequant",
        "DeepSeekV4TokenToKVPool.set_index_k_fp4",
    )
    state_type = definitions(
        "mem_cache/deepseek_v4_compress_state.py", "KVAndScore", dataclasses=dataclasses
    ).KVAndScore
    state = NS(
        ring_size=4, kv_score_buffer=state_type(torch.arange(96.0).reshape(12, 8))
    )
    ratios = [0, 0, 2, 2, 1]
    pool = NS(
        compression_ratios=ratios,
        _stage_start=0,
        _stage_end=len(ratios),
        sources_by_ratio={2: [2], 1: [4]},
        swa_page_size=256,
        get_attention_compress_states=lambda l: state,
        translate_loc_from_full_to_swa=lambda x: x,
        get_swa_key_layout=lambda: layout,
        get_extra_key_layout=lambda l: layout,
        get_extra_key_page_size=lambda l: 256 // ratios[l],
        wait_layer_transfer=lambda l: None,
    )
    pool.dsv4_akv_freqs = {
        i: torch.polar(
            torch.ones(16, 32), torch.arange(16.0)[:, None].expand(16, 32) / (i + 1)
        )
        for i in range(5)
    }

    def buf(p):
        x = torch.zeros((2, p * 584), dtype=torch.uint8)
        x[0, : 576 * p].view(p, 576)[:, :448] = 0x38
        x[0, : 576 * p].view(p, 576)[:, 448:].view(torch.bfloat16).fill_(1.0)
        x[0, p * 576 :] = 127
        return x

    swa = [buf(256) for i in range(5)]
    extra = {2: buf(128), 4: buf(256)}
    index = {}
    writes = {}

    def store(kind, l, loc, x):
        assert (kind, l) not in writes
        writes[kind, l] = (loc.tolist(), x)

    def indexer(l, p):
        table = torch.zeros((512 // ratios[l] // p, 68 * p), dtype=torch.uint8)
        table[0, : 64 * p] = 0x22
        table[0, 64 * p :] = 127
        obj = NS(
            page_size=p,
            index_k_with_scale_buffer=[table],
            start_layer=0,
            use_fp4_indexer=True,
        )
        obj.get_index_k_dequant = lambda i, s: pool_methods.get_index_k_dequant(
            obj, i, s
        )
        obj.set_index_fp4 = lambda i, s, x: store(
            "index", l, s, quant.fake_quant_fp4(x)
        )
        return obj

    for l in extra:
        index[ratios[l]] = indexer(l, index_page)
    pool.get_index_k_page_size = lambda ratio: index[ratio].page_size
    pool.layer_mapping = {l: (ratios[l], 0, None) for l in extra}
    pool._indexer_pool = index.__getitem__
    pool.get_index_k_with_scale_buffer = lambda l: index[
        ratios[l]
    ].index_k_with_scale_buffer[0]
    pool.get_low_ratio_index_k_dequant = lambda l, s: (
        pool_methods.get_low_ratio_index_k_dequant(pool, l, s)
    )
    pool.set_index_k_fp4 = lambda l, s, x: pool_methods.set_index_k_fp4(pool, l, s, x)
    pool.get_swa_key_buffer_radix = swa.__getitem__
    pool.get_extra_key_buffer = extra.__getitem__
    pool.set_extra_key_buffer_fused = lambda *a: store("extra", *a)
    pool.set_swa_key_buffer_radix_fused = lambda *a: store("swa", *a)
    sources = [
        *swa,
        *extra.values(),
        *(pool.get_index_k_with_scale_buffer(l) for l in extra),
    ]
    before = [x[0].clone() for x in sources]
    old = torch.arange(9)
    live = torch.tensor([True, True, False, False, False, True, True, True, True])
    new = torch.tensor([0, 1, 2, 3, 4, 3, 4, 5, 6])
    archive = kv.WindowArchive(torch.where(live)[0])
    archive.save(pool, old, old, 0, 9)
    previous = state.kv_score_buffer.kv_score.clone()
    kv.reposition_kv(pool, 1, old, torch.arange(256, 263), old, new, live, archive, 0)
    pool.get_extra_key_bytes_per_token = lambda layer: 288
    pool.get_swa_key_bytes_per_token = lambda: 584
    for idx in index.values():
        idx.get_bytes_per_token = lambda: 68
    moved = new[live & (old != new)]
    # 3 complete pairs, 7 ratio-one rows including the unchanged prefix hole,
    # and 6 live SWA rows across all five layers.
    assert ds.dsv41._cow_payload_bytes(pool, archive, new, live, moved, 0, 7) == (
        (3 + 7) * (288 + 68),
        6 * 5 * 584,
    )
    for x, src in zip(sources, before):
        torch.testing.assert_close(x[0], src)
    for l in range(5):
        slots, x = writes["swa", l]
        assert slots == [256, 257, 259, 260, 261, 262]
        freq = pool.dsv4_akv_freqs[l]
        expected = sparse.rope_tail(
            torch.ones_like(x).float(), freq[new[live]] * freq[old[live]].conj(), 64
        )
        tail = expected[2:, -64:].reshape(-1, 32)
        scale = (tail.abs().amax(-1, keepdim=True) / 448).log2().ceil().exp2()
        expected[2:, -64:] = (
            (tail / scale).to(torch.float8_e4m3fn).float() * scale
        ).reshape(-1, 64)
        torch.testing.assert_close(x, expected.to(x.dtype))
    for l, src, dst in [(2, [4, 6], [2, 4]), (4, [5, 6, 7, 8], [3, 4, 5, 6])]:
        freq = pool.dsv4_akv_freqs[l]
        delta = freq[dst] * freq[src].conj()
        assert extra[l][1, 0] == extra[l][0, 0]
        for kind, quantize in [
            ("extra", quant.fake_quant_compressed_kv),
            ("index", quant.fake_quant_fp4),
        ]:
            slots, x = writes[kind, l]
            assert slots == [(256 + i) // ratios[l] for i in dst]
            torch.testing.assert_close(
                x, quantize(sparse.rope_tail(torch.ones_like(x), delta, 64))
            )
    torch.testing.assert_close(state.kv_score_buffer.kv_score[6], previous[4])
    kv.clear_half_group(pool, 1, 7)
    assert state.kv_score_buffer[6].kv.eq(0).all()
    assert state.kv_score_buffer[6].score.isneginf().all()
    torch.testing.assert_close(state.kv_score_buffer.kv_score[:4], previous[:4])

    for owner in extra:
        ratio = ratios[owner]
        table = pool.get_index_k_with_scale_buffer(owner)
        start = 256 // ratio // index_page
        assert table[start, 0] == 0x22 and table[start, index_page * 64] == 127
        table[:start].random_()
        table[start:].zero_()
        source = table[:start].clone()
        kv._copy_unchanged(
            pool, owner, torch.arange(256), torch.arange(256, 512), 254, ratio
        )
        torch.testing.assert_close(table[:start], source)
        # Copy both planes over whole index pages and the final partial page.
        for width, base in [(64, 0), (4, index_page * 64)]:
            plane = table[:, base : base + width * index_page].reshape(-1, width)
            end = 254 // ratio
            dest = 256 // ratio
            torch.testing.assert_close(plane[:end], plane[dest : dest + end])
            assert not plane[dest + end :].any()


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
        assert stats.cow_full_bytes == (400 - first) // 2 * 5 * (288 + 68)
        assert stats.cow_swa_bytes == 128 * 2 * 584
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
        dsv41_kv.init_visibility(pool, rows.req_to_token)
        monkeypatch.setattr(dsv41, "reposition_kv", lambda *args: None)

        def cpu_extend(prefix, end, last, free, out, _, page_size):
            paged.alloc_extend_naive(prefix, end, last, free, out, page_size, "cpu")

        monkeypatch.setattr(paged, "alloc_extend_kernel", {(1,): cpu_extend})
        yield cache, allocator, rows, request
    finally:
        reset_context()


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
