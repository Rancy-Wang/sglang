"""CPU contracts. Optional real Jinja source is read from VARLOOP_TEMPLATE."""

import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import common as c
import pipeline
import pytest
import rollout as ro
from train_anneal import local_slice, windows

# isort: split
# Utilities from the same checkout are located by common.
from cache import Writer, verify
from prepare_data import BenchmarkLeakIndex, grouped_validation


@pytest.fixture
def history(tmp_path, monkeypatch):
    run = tmp_path / "formal"
    state = {
        "wandb_project": "varloop-dflash2",
        "wandb_run_id": "test",
        "entity": "user",
        "status": "finished",
        "wandb_last_uploaded_step": 3,
    }
    c.save(run / "wandb-events/state.json", state)
    recipe = {
        "wandb_mode": "online",
        "wandb_run_id": "test",
        "stage": 1,
        "val_rows": 8,
        "total_steps": 3,
        "learning_rate": 5e-4,
    }
    metrics = {"loss": 10.2, "ce_loss": 9.8, "acc": 0.01, "accepted_draft_tokens": 0.02}
    initial = {
        "step": 0,
        "full": True,
        "samples": 8,
        "metrics": {k: {"value": v} for k, v in metrics.items()},
    }
    c.save(run / "validation-step-0.json", initial)
    zero = [
        {
            "_step": 0,
            "val/full": 1,
            "val/samples": 8,
            **{f"val/{k}": v for k, v in metrics.items()},
        }
    ]
    rows = [{"_step": i, "train/lr": 5e-4, "train/loss": 8.0 / i} for i in range(1, 4)]

    def scan_history(**kwargs):
        if kwargs == {"min_step": 0, "max_step": 1, "use_cache": False}:
            return iter(zero)
        assert kwargs == {
            "keys": ["_step", "train/lr", "train/loss"],
            "min_step": 1,
            "page_size": 1000,
            "use_cache": False,
        }
        return iter(rows)

    public = SimpleNamespace(
        state="finished", lastHistoryStep=3, scan_history=scan_history
    )
    api = SimpleNamespace(run=lambda path: public)
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(Api=lambda timeout: api))
    return run, recipe, zero, rows


def test_wandb_final(history):
    run, recipe, zero, rows = history
    assert pipeline.wandb_final("varloop", run, recipe)["status"] == "finished"
    origin = run.parent / "original"
    origin.mkdir()
    (run / "validation-step-0.json").rename(origin / "validation-step-0.json")
    recipe.update(stage=2, history_runs=[str(origin), str(run.parent / "later")])
    rows[-1]["train/lr"] = 0.0
    zero[0].update({"train/loss": None, "train/lr": None})
    assert pipeline.wandb_final("varloop", run, recipe)["status"] == "finished"
    zero[0]["val/acc"] = 0.9
    with pytest.raises(AssertionError):
        pipeline.wandb_final("varloop", run, recipe)


@pytest.mark.parametrize(
    "change",
    [
        lambda z, t: z.clear(),
        lambda z, t: z.append(z[0]),
        lambda z, t: z[0].update(_step=1),
        lambda z, t: z[0].update({"train/loss": 0.0}),
        lambda z, t: z[0].update({"train/lr": 0.0}),
        lambda z, t: z[0].update({"val/ce_loss": 1.0}),
        lambda z, t: t.pop(),
        lambda z, t: t.pop(1),
        lambda z, t: t.insert(1, t[0]),
        lambda z, t: t[0].update({"train/loss": float("nan")}),
        lambda z, t: t[0].update({"train/lr": float("inf")}),
        lambda z, t: t[-1].update({"train/lr": 0.0}),
    ],
)
def test_wandb_final_rejects_invalid_history(history, change):
    run, recipe, zero, rows = history
    change(zero, rows)
    with pytest.raises((AssertionError, ValueError)):
        pipeline.wandb_final("varloop", run, recipe)


def test_publisher_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "TOOL_REPO", tmp_path)
    with pytest.raises(PermissionError), c.pipeline_scope("publish"):
        pytest.fail("arbitrary tool path")
    monkeypatch.setattr(c, "TOOL_REPO", c.PUBLISH_REPO)
    for action in ("prepare", "smoke", "gate", "formal", "transport-worker"):
        with pytest.raises(PermissionError), c.pipeline_scope(action):
            pytest.fail(action)
    monkeypatch.setattr(c, "checked_revision", lambda repo, branch: "tool-sha")
    with c.pipeline_scope("publish"):
        assert c._publisher.get() == "tool-sha"
    assert c._publisher.get() is None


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
