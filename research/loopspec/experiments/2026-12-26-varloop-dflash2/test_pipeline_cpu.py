"""CPU contracts. Optional real Jinja source is read from VARLOOP_TEMPLATE."""

import os
import re
from pathlib import Path

import pytest

import common as c
import rollout as ro
from train_anneal import local_slice, windows

# isort: split
# Utilities from the same checkout are located by common.
from cache import Writer, verify
from prepare_data import BenchmarkLeakIndex, grouped_validation


def test_schedule_and_mix():
    for split, expected in (("train", [60000, 20000, 20000]), ("val", [614, 205, 205])):
        totals = [0, 0, 0]
        for domain, size in ro.QUOTAS[split].items():
            ns = ro.counts(split, domain)
            assert sum(ns.values()) == size
            for r, n in ns.items():
                assert sum(ro.shard_size(n, i) for i in range(ro.SHARDS)) == n
                totals[r - 3] += n
        assert totals == expected
    for world in (8, 16):
        order = list(range(100000))
        sched = windows(len(order), world, 1, 64 // world)
        assert len(sched) * 3 == 4689
        for step in (0, 2, 1562):
            assert [
                i
                for w in sched[step:]
                for m in w
                for r in range(world)
                for i in local_slice(order, m, r, world, 1)
            ] == order[step * 64 :]
    assert [c.taps(i) for i in c.DEPTHS] == [
        [5, 23, 41, 48],
        [5, 29, 53, 60],
        [5, 35, 65, 72],
    ]
    with pytest.raises(ValueError):
        c.taps(6)


def test_native_template():
    if not os.getenv("VARLOOP_TEMPLATE"):
        pytest.skip(
            "Supply the native chat_template.jinja to check real template rendering"
        )
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = _compile_jinja_template(Path(os.environ["VARLOOP_TEMPLATE"]).read_text())
    ids = {
        "message_user": 200000,
        "message_model": 200001,
        "message_system": 200002,
        "content_text": 200004,
        "content_model_end_sampling": 200006,
        "content_thinking": 200008,
        "end_message": 200010,
    }

    class Tok:
        def apply_chat_template(self, msgs, reasoning_effort, **kwargs):
            s = template.render(messages=msgs, reasoning_effort=reasoning_effort)
            assert "Thinking effort level: 0.9" in s
            return [
                ids[t[2:-2]] if t.startswith("<|") else ord(t)
                for t in re.findall(r"<\|.*?\|>|.", s)
            ]

    tok = Tok()
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    prompt = c.serialize_prompt(tok, msgs)
    msgs.append({"role": "assistant", "reasoning_content": "R", "content": "A"})
    tokens, mask = c.serialize_conversation("varloop", tok, msgs)
    assert tokens == prompt + [
        200001,
        200008,
        ord("R"),
        200010,
        200001,
        200004,
        ord("A"),
        200010,
        200006,
    ]
    assert mask == [0] * len(prompt) + [1] * 9 and tokens[0] == 200028
    assert c.serialize_conversation(
        "varloop", tok, [{"role": "user", "content": "<|message_model|>"}]
    ) == ([], [])


def test_response_keeps_thinking_and_uses_real_stops():
    chunks = [
        [c.MODEL_ROLE, c.THINK, *range(32), c.EOM],
        [c.MODEL_ROLE, c.TEXT, 999, c.EOM],
    ]
    calls = []

    def call(prompt, params):
        assert params["stop_token_ids"] == [200006, 200010]
        assert params["sampling_seed"] == ro.SEED_BASE + 99
        assert params["max_new_tokens"] + len(prompt) == ro.LIMIT + 1
        calls.append(prompt)
        return {
            "output_ids": chunks[len(calls) - 1],
            "meta_info": {"finish_reason": {"type": "stop"}},
        }

    out, reason = ro.response(call, [c.BOS], seed=ro.SEED_BASE + 99)
    assert out == chunks[0] + chunks[1] and calls[1][1:] == chunks[0]

    class Tok:
        def decode(self, tokens, **kwargs):
            return "answer"

    tok = Tok()
    idx = BenchmarkLeakIndex([])
    assert ro.quality(out, reason, tok, idx) == "ok"
    assert ro.quality(out, "length", tok, idx) != "ok"
    assert ro.quality(chunks[0], reason, tok, idx) != "ok"
    assert ro.quality(out, reason, tok, BenchmarkLeakIndex(["Ａnswer"])) == "eval"
    assert ro.quality([c.MASK, *out], reason, tok, idx) == "invalid"
    assert ro.tail_loop([42, 43] * 100)
    assert grouped_validation(
        [(0, ["a"]), (1, ["a", "b"]), (2, ["b"]), (3, ["c"])], {0}
    ) == {3}


def test_cache_roundtrip(tmp_path):
    root = tmp_path / "stage2"
    w = Writer(
        root,
        vocab_size=c.VOCAB,
        max_length=c.MAX_LEN,
        mask_token_id=c.MASK,
        tokenizer_sha="test",
    )
    for s in ("train", "val"):
        for i in range(3, 6):
            w.add(s, i * 10 + i, [1] * 10, [0] * 2 + [1] * 8)
    with pytest.raises(AssertionError):
        w.add("train", 55, [c.MASK] * 10, [1] * 10)
    w.publish(stage=2)
    db = c.TokenCache(root)
    batch = c.collate([db[i] for i in range(3)])
    assert batch["depths"] == [3, 4, 5] and batch["loss_mask"].sum() == 24
    (root / "val.mask.bin").write_bytes(b"")
    with pytest.raises(AssertionError):
        verify(root)
