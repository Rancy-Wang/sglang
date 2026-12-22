"""Request semantics and one-render provenance without a server or model."""

import importlib
import os
import random
import sys
import types
from pathlib import Path
from typing import ClassVar

import pytest
from test_ir import ROOT, load_file


@pytest.fixture(scope="module")
def context_modules():
    package = types.ModuleType("context_boundary_test")
    package.__path__ = [str(ROOT / "python/sglang/srt/context_system")]
    sys.modules[package.__name__] = package
    rules = importlib.import_module(package.__name__ + ".rules")
    provenance = importlib.import_module(package.__name__ + ".provenance")
    planner = importlib.import_module(package.__name__ + ".planner")
    kernel = load_file(
        "context_boundary_kernel",
        ROOT / "python/sglang/kernels/ops/attention/context_plan.py",
    )
    rules._load_text_match_module = kernel.load_context_text_match
    ir = importlib.import_module(package.__name__ + ".ir")
    ir._load_module = kernel.load_context_plan
    return rules, provenance, planner


class CharacterTokenizer:
    is_fast = True
    special_tokens_map: ClassVar[dict] = {}
    chat_template = (
        "{% for message in messages %}"
        "{{ '<' + message['role'] + '>' + message['content'] }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}"
    )

    def __init__(self):
        self.calls = 0

    def get_chat_template(self, *, tools):
        return self.chat_template

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        assert not add_special_tokens and return_offsets_mapping
        self.calls += 1
        return {
            "input_ids": list(map(ord, text)),
            "offset_mapping": [(i, i + 1) for i in range(len(text))],
        }


def test_native_utf8_overlapping_and_ordered(context_modules):
    rules, _, _ = context_modules
    rng = random.Random(20260917)
    for _ in range(250):
        text = "".join(rng.choices("aa界😀ba", k=80))
        patterns = [text[i : i + rng.randrange(1, 5)] for i in rng.sample(range(70), 8)]
        assert rules.find_all(text, patterns) == rules.find_all_reference(
            text, patterns
        )
        sources = [text[i : i + 12] for i in range(0, 60, 12)]
        selected = sorted(rng.sample(range(len(sources)), 3))
        targets = [sources[i][3:6] for i in selected]
        keys = [i % 2 for i in range(len(sources))]
        target_keys = [keys[i] for i in selected]
        assert rules.find_ordered_latest(
            sources, targets, source_keys=keys, pattern_keys=target_keys
        ) == rules.find_ordered_latest_reference(
            sources, targets, source_keys=keys, pattern_keys=target_keys
        )
    with pytest.raises(ValueError, match="maximum"):
        rules.find_all("aaaa", ["a"], max_matches=2)


def test_compiler_failure_is_not_silent_fallback(context_modules, monkeypatch):
    rules, _, _ = context_modules

    def unavailable():
        raise RuntimeError("compiler unavailable")

    monkeypatch.setattr(rules, "_load_text_match_module", unavailable)
    with pytest.raises(RuntimeError, match="unavailable"):
        rules.find_all("test", ["test"])
    assert rules.find_all("test", ["test"], allow_fallback=True) == [[(0, 4)]]


def test_message_trigger_after_whole_message_and_reposition(context_modules):
    rules, provenance, planner = context_modules
    messages = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "new"},
    ]
    tokenizer = CharacterTokenizer()
    trace = provenance.build_template_token_provenance(
        tokenizer,
        messages,
        tools=None,
        add_generation_prompt=True,
        enable_thinking=None,
    )
    assert tokenizer.calls == 1
    assert trace.rendered_text == "<user>old<assistant>answer<user>new<assistant>"
    rule = rules.parse_drop_rule(None, messages, legacy_drop_message={1: [0]})
    program = planner.compile_chat_program(messages, trace, rule, [1])
    boundary = len("<user>old<assistant>answer")
    removed = len("<user>old")
    assert program.visible_until[:removed].tolist() == [boundary] * removed
    assert program.layout.birth_positions[boundary] == boundary - removed
    assert program.layout.next_position == len(trace.input_ids) - removed
    assert program.layout.drop_ranges.tolist() == [0, removed]
    assert program.layout.records[program.layout.token_to_key[removed], 2] == 0
    assert trace.owners[-len("<assistant>") :] == [3] * len("<assistant>")


def test_text_occurrence_and_protocol_aware_keep(context_modules):
    rules, _, _ = context_modules
    messages = [{"role": "user", "content": "界界界"}]
    rule = rules.parse_drop_rule(
        {
            "type": "text_drop",
            "drop_messages": [{"role": "user", "content": "界界", "occurrence": 2}],
        },
        messages,
    )
    assert rule.selections[0].spans == ((1, 3),)
    full = [
        {"role": "tool", "tool_call_id": "one", "content": "target"},
        {"role": "tool", "tool_call_id": "two", "content": "target"},
    ]
    kept = rules.parse_drop_rule(
        {"type": "keep_text_drop", "full_messages": full}, [full[0]]
    )
    assert kept.keep_spans == ((0, 6), None)
    assert rules.parse_drop_rule(kept.to_wire(), full, allow_internal=True) == kept
    with pytest.raises(ValueError, match="reserved"):
        rules.parse_drop_rule(kept.to_wire(), full)


def test_partial_keep_retains_template_and_crossing_token(context_modules):
    rules, provenance, planner = context_modules
    trace = provenance.TemplateTokenProvenance(
        input_ids=[10, 11, 12, 13, 14],
        owners=[0, 0, 0, 0, 1],
        offsets=[(0, 3), (3, 8), (8, 18), (18, 22), (22, 25)],
        rendered_text="[U]alpha assistant[/U][A]",
        char_owners=[0] * 22 + [1] * 3,
        cross_owner_tokens=0,
    )
    messages = [{"role": "user", "content": "alpha assistant"}]
    rule = rules.KeepTextDropRule(tuple(messages), ((6, 12),))
    program = planner.compile_chat_program(messages, trace, rule, None)
    assert program.layout.drop_ranges.tolist() == [1, 2]
    assert program.layout.keep_mask.tolist() == [True, False, True, True, True]


def test_thinking_field_is_retained_and_dropped_at_its_owner(context_modules):
    rules, provenance, planner = context_modules
    messages = [
        {"role": "assistant", "content": "answer", "reasoning_content": "reason"},
        {"role": "user", "content": "next"},
    ]
    tokenizer = CharacterTokenizer()
    tokenizer.chat_template = "{% for m in messages %}{{ '<'+m.role+'>' }}{% if m.reasoning_content %}{{ m.reasoning_content }}{% endif %}{{ m.content }}{% endfor %}{% if add_generation_prompt %}{{ '<assistant>' }}{% endif %}"
    trace = provenance.build_template_token_provenance(
        tokenizer,
        messages,
        tools=None,
        add_generation_prompt=True,
        enable_thinking=None,
    )
    rule = rules.parse_drop_rule({"type": "thinking_drop"}, messages)
    program = planner.compile_chat_program(messages, trace, rule, None)
    assert program.layout.drop_ranges.tolist() == [11, 17]
    assert program.visible_until[11:17].tolist() == [23] * 6


def test_reordered_owners_cannot_silently_move_event(context_modules):
    _, _, planner = context_modules
    with pytest.raises(RuntimeError, match="reordered"):
        planner.TokenEventCompiler._query_epochs_from_owners([0, 2, 1, 3], 3)


def test_original_mini_provenance_differential(context_modules):
    source = os.environ.get("MINI_SGLANG_REFERENCE")
    if not source:
        pytest.skip("requires fixed mini checkout")
    _, provenance, _ = context_modules
    reference = load_file(
        "mini_boundary_provenance",
        Path(source) / "python/minisgl/tokenizer/template_provenance.py",
    )
    messages = [
        {"role": "user", "content": "界界"},
        {"role": "assistant", "content": "answer"},
        {"role": "tool", "content": "result"},
    ]
    kwargs = {"tools": None, "add_generation_prompt": True, "enable_thinking": None}
    expected = reference.build_template_token_provenance(
        CharacterTokenizer(), messages, **kwargs
    )
    actual = provenance.build_template_token_provenance(
        CharacterTokenizer(), messages, **kwargs
    )
    assert vars(actual) == vars(expected)


@pytest.mark.parametrize("repos", [None, [1]])
def test_context_program_wire_preserves_canonical_tokens(context_modules, repos):
    import copy

    import torch

    rules, provenance, planner = context_modules
    messages = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "new"},
    ]
    trace = provenance.build_template_token_provenance(
        CharacterTokenizer(),
        messages,
        tools=None,
        add_generation_prompt=True,
        enable_thinking=None,
    )
    program = planner.compile_chat_program(
        messages,
        trace,
        rules.parse_drop_rule(None, messages, legacy_drop_message={1: [0]}),
        repos,
    )
    wire = program.to_wire()
    restored = planner.ContextProgram.from_wire(wire, trace.input_ids)
    assert restored.layout.records is program.layout.records
    assert wire["version"] == 3
    assert program.layout.records.shape[1] == 3
    for old_version in (1, 2):
        legacy = {**wire, "version": old_version}
        with pytest.raises(ValueError, match="wire version"):
            planner.ContextProgram.from_wire(legacy, trace.input_ids)
    wrong_width = copy.deepcopy(wire)
    wrong_width["layout"]["records"] = torch.zeros((len(program.layout.records), 4), dtype=torch.int32)
    with pytest.raises(ValueError, match="three columns"):
        planner.ContextProgram.from_wire(wrong_width, trace.input_ids)
    assert restored.visible_until is program.visible_until
    # Native PD rebootstrap carries generated prefix through HTTP JSON.
    import json

    generated = [31, 32, 33]
    replay = program.with_generated(generated)
    encoded = json.loads(json.dumps(replay.to_json_wire()))
    assert encoded["version"] == 4
    restored = planner.ContextProgram.from_wire(encoded, [*trace.input_ids, *generated])
    assert torch.equal(restored.layout.records, replay.layout.records)
    assert torch.equal(restored.layout.positions, replay.layout.positions)
    assert torch.equal(restored.visible_until, replay.visible_until)
    corrupt_json = copy.deepcopy(encoded)
    corrupt_json["layout"]["records"]["data"] += "!"
    with pytest.raises(ValueError):
        planner.ContextProgram.from_wire(corrupt_json, [*trace.input_ids, *generated])
    with pytest.raises(ValueError, match="canonical input IDs"):
        planner.ContextProgram.from_wire(wire, [1] * len(trace.input_ids))
    corrupt = copy.deepcopy(wire)
    corrupt["layout"]["token_to_key"][0] = -1
    with pytest.raises(ValueError, match="canonical input IDs"):
        planner.ContextProgram.from_wire(corrupt, trace.input_ids)
    corrupt = copy.deepcopy(wire)
    corrupt["visible_until"] = corrupt["visible_until"].to(torch.float32)
    with pytest.raises(ValueError, match="visibility"):
        planner.ContextProgram.from_wire(corrupt, trace.input_ids)


def test_assistant_prefix_keeps_native_separate_tokenization(context_modules):
    _, provenance, _ = context_modules

    class PrefixTokenizer:
        bos_token_id = 100

        def __call__(self, text, *, return_offsets_mapping):
            assert text == "xy" and return_offsets_mapping
            return {
                "input_ids": [100, 11, 12],
                "offset_mapping": [(0, 0), (0, 1), (1, 2)],
            }

    trace = provenance.TemplateTokenProvenance([10], [1], [(0, 3)], "[A]", [1, 1, 1], 0)
    result = provenance.append_assistant_prefix(trace, PrefixTokenizer(), "xy", owner=1)
    assert result.input_ids == [10, 11, 12]
    assert result.owners == [1, 1, 1]
    assert result.offsets == [(0, 3), (3, 4), (4, 5)]
    assert result.rendered_text == "[A]xy"
    assert trace.input_ids == [10]


def test_owner_runs_preserve_unicode_offsets_and_public_list(context_modules):
    import re

    _, provenance, _ = context_modules
    pattern = re.compile(r"\[([BEGH]):(-?\d+)\]")
    text, runs = provenance._parse_character_owners(
        "头[B:0]甲[B:-1]a[E:-1][E:0]-[B:1]😀乙[E:1]尾",
        pattern, message_count=2, add_generation_prompt=True,
    )
    assert text == "头甲a-😀乙尾"
    assert runs.ends == [4, 6, 7]
    expected = [0] * 4 + [1, 1, 2]
    offsets = [(0, 0), (0, 4), (3, 6), (4, 5), (4, 5), (6, 7), (0, 0), (1, 7)]

    def tokenizer(value, **kwargs):
        assert value == text
        return {"input_ids": range(len(offsets)), "offset_mapping": offsets}

    actual = provenance._token_provenance(tokenizer, text, runs, add_special_tokens=False)
    dense = provenance._token_provenance(tokenizer, text, expected, add_special_tokens=False)
    assert actual == dense
    assert type(actual.char_owners) is list
    assert actual.char_owners[3:] + [3] == [0, 1, 1, 2, 3]
    assert actual.cross_owner_tokens == 2
    assert actual.owners == [0, 0, 0, 1, 1, 2, 2, 0]
    with pytest.raises(RuntimeError, match="outside traceable"):
        provenance._parse_character_owners(
            "not traced", pattern, message_count=2, add_generation_prompt=False,
        )
    for value, expected in [
        ("", []), ("X", [0]), ("[B:0]x[E:0]YZ", [0, 1, 1]),
        ("[B:0]x[E:0][G:-1]y[H:-1]Z", [0, 1, 1]),
    ]:
        _, parsed = provenance._parse_character_owners(
            value, pattern, message_count=1, add_generation_prompt=True,
        )
        assert parsed.expand() == expected


def test_disjoint_drop_ranges_match_first_effective_event_oracle(context_modules, monkeypatch):
    import torch

    _, _, planner = context_modules
    compiler = planner.TokenEventCompiler
    rng = random.Random(20261219)
    epochs = [i // 4 * 2 for i in range(128)]
    for overlap in (False, True):
        for _ in range(100):
            events = {}
            for start in range(0, 120, 4):
                event = rng.randint(epochs[start + 3], epochs[-1] + 2)
                events.setdefault(event, []).append((start, start + rng.randint(1, 4)))
            if overlap:
                events.setdefault(epochs[-1] + 4, []).append((0, 120))
            assert (compiler._disjoint_drop_events(events, epochs) is None) == overlap
            actual = compiler._build_position_range_drop_plan(events, epochs)
            with monkeypatch.context() as patch:
                patch.setattr(compiler, "_disjoint_drop_events", staticmethod(lambda *_: None))
                expected = compiler._build_position_range_drop_plan(events, epochs)
            for name in vars(expected):
                assert torch.equal(getattr(actual, name), getattr(expected, name)), name
    with pytest.raises(ValueError, match="cannot hide"):
        compiler._build_position_range_drop_plan({0: [(0, 5)]}, epochs)


def test_fast_provenance_reuses_native_lists_and_normalizes_mixed_types(
    context_modules,
):
    import numpy as np

    _, provenance, _ = context_modules
    raw = {"input_ids": [1, 2], "offset_mapping": [(0, 1), (1, 3)]}

    def tokenizer(text, **kwargs):
        assert text == "甲😀b" and kwargs["return_offsets_mapping"]
        return raw

    def trace():
        return provenance._token_provenance(
            tokenizer, "甲😀b", [0, 0, 1], add_special_tokens=False
        )

    native = trace()
    assert native.input_ids is raw["input_ids"]
    assert native.offsets is raw["offset_mapping"]
    assert native.owners == [0, 0] and native.cross_owner_tokens == 1
    for ids, offsets in (
        ([1, np.int32(2)], [(0, 1), [np.int64(1), 3]]),
        (np.array([1, 2]), np.array([[0, 1], [1, 3]])),
        ([1, 2], [(0, 1), (1, np.int32(3))]),
    ):
        raw.update(input_ids=ids, offset_mapping=offsets)
        result = trace()
        assert result == native
        assert type(result.input_ids) is list and type(result.offsets) is list
        assert all(type(i) is int for i in result.input_ids)
        assert all(type(pair) is tuple for pair in result.offsets)
        assert all(type(i) is int for pair in result.offsets for i in pair)


def test_single_rust_encoding_skips_validation_and_custom_encoding_falls_back(
    context_modules, monkeypatch
):
    _, provenance, _ = context_modules

    class Batch(dict):
        pass

    class Encoding:
        __module__ = "tokenizers"

    batch = Batch(input_ids=[7, 8], offset_mapping=[(0, 1), (1, 2)])
    batch.encodings = [Encoding()]

    def encode():
        return provenance._encode_with_offsets(
            lambda text, **kwargs: batch, "ab", add_special_tokens=False
        )

    with monkeypatch.context() as patch:
        patch.setattr(
            provenance, "all", lambda _: pytest.fail("unexpected scan"), raising=False
        )
        ids, offsets = encode()
        assert ids is batch["input_ids"] and offsets is batch["offset_mapping"]

    batch.update(input_ids=[7, "8"], offset_mapping=[(0, 1), ["1", 2]])
    for encodings in ([object()], [Encoding(), Encoding()], []):
        batch.encodings = encodings
        assert encode() == ([7, 8], [(0, 1), (1, 2)])
    batch.encodings = [Encoding()]
    batch["input_ids"] = (7, "8")
    assert encode() == ([7, 8], [(0, 1), (1, 2)])
