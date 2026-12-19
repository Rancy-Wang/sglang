"""CPU-only cache, schedule, publication and paired-estimator regression tests."""

import json
import os

import pytest

for name in ("D2_ROOT", "M", "REPO", "PAPER", "ROOT"):
    os.environ.setdefault(name, "/tmp")
from cache import Writer, verify
from common import MASK, TokenCache
from train_anneal import windows, local_slice
from eval_compare import paired, compare
from export_dory import validate_completion
from gate_train import check_files
from build_onpolicy_cache import quality
from wandb_tracking import PendingStep


def test_windows():
    for size, steps, tail in [(869630, 13588, 62), (100000, 1563, 32)]:
        for n in (1, 2, 4, 8):
            sched = windows(size, n, 2, 32 // n)
            assert len(sched) == steps

            def order(window):
                return [
                    i
                    for m in window
                    for rank in range(n)
                    for i in local_slice(range(size), m, rank, n, 2)
                ]

            assert order(sched[-1]) == list(range(size - tail, size))
            assert [i for w in sched for i in order(w)] == list(range(size))


def test_audit(tmp_path):
    root = tmp_path / "cache"
    w = Writer(root)
    ids = [4, 9, 10, 12, 22, 23, 24, 13, 11]
    mask = [0] * 4 + [1] * 5
    with pytest.raises(AssertionError):
        w.add("train", 1, ids[:-1] + [MASK], mask)
    w.add("train", 0, ids, mask)
    w.add("val", 1, ids, mask)
    assert w.publish(smoke=True)["train"]["mask_conflicts"] == 0
    assert TokenCache(root, "val")[0]["loss_mask"].tolist() == mask
    (root / "train.tokens.bin").write_bytes(b"bad")
    with pytest.raises(AssertionError):
        verify(root)


def test_quality():
    class Mock:
        def decode(self, *a, **kw):
            return ""

        def matches(self, t):
            return False

    row = dict(
        prompt_ids=[3, 12, 8],
        output_ids=list(range(100, 140)) + [13, 100, 11],
        finish="stop",
    )

    def check():
        return quality(row, Mock(), Mock())

    assert check() == "ok"
    row["output_ids"][-1] = 13
    assert check() == "bad_stop"
    row["output_ids"][-1] = MASK
    assert check() == "mask"


def test_pairing():
    def rec(t):
        return dict(
            input_ids=[[42]],
            output_ids=[[12, 13, 11]],
            names=["x"],
            index=1,
            sampling_params={},
            whole_decode_tokens=2,
            decode_s=t,
            active_row_cycles=2,
            verified_draft_tokens=0,
            accepted_draft_tokens=0,
            prefill_s=1,
            ttft_s=1,
            e2e_s=t + 1,
            output_tokens=3,
            prompt_tokens=1,
            decode_tokens=2,
            live_B_seconds=t,
            graph=True,
            retractions=0,
            raw=[{"meta": {"finish_reason": {"type": "stop"}}}],
        )

    a, b = [rec(2), rec(4)], [rec(1), rec(2)]
    assert paired(a, b)["ci95"] == [2.0, 2.0]
    b[0]["output_ids"][0][1] = 15
    assert compare(a, b)["differences"][0]["at"] == 1
    b[0]["input_ids"] = [[11]]
    with pytest.raises(AssertionError):
        paired(a, b)


def test_reject_partial_and_corrupt(tmp_path):
    from common import hashes, sha

    with pytest.raises(ValueError):
        validate_completion({"smoke": True}, {}, {}, {})
    for name in (
        "model.pt",
        "rank0.pt",
        "canonical/model.safetensors",
        "profiles/rank0.pkl",
    ):
        f = tmp_path / name
        f.parent.mkdir(exist_ok=True)
        f.write_bytes(b"x")
    meta = dict(
        recipe=dict(world_size=1),
        profiles=hashes(tmp_path / "profiles"),
        model_file_sha256=sha(tmp_path / "model.pt"),
        ranks_sha256=[sha(tmp_path / "rank0.pt")],
        canonical_sha256=hashes(tmp_path / "canonical"),
    )
    (tmp_path / "complete.json").write_text(json.dumps(meta))
    assert check_files(tmp_path) == meta
    (tmp_path / "canonical/model.safetensors").write_bytes(b"changed")
    with pytest.raises(AssertionError):
        check_files(tmp_path)


def test_wandb_step():
    class Fake:
        step = 0

        def log(self, metrics, step):
            rows.append((step, metrics))

    rows = []
    sender = PendingStep(Fake(), remote_last=1)
    for step, key in [(1, "a"), (2, "train"), (2, "val"), (3, "train")]:
        sender.add(dict(step=step, metrics={key: step}))
    sender.emit()
    assert rows == [(2, {"train": 2, "val": 2}), (3, {"train": 3})]
