"""The relay must be testable without import-time CUDA, NFS or SSH side effects."""

import json
from unittest.mock import patch

import pytest
import torch

from admit import check_host_memory, ready
from audit import save
from evaluate import METHODS, paired_test
from features import local_attention, replay_layers
from holdout import split_groups
from measure import known_edge, observe
from probe import validate
from serve import server_flags
from train import SIZES, TRIALS, order_for, window


def test_release_is_evidence_driven(tmp_path):
    with patch("subprocess.check_output", side_effect=AssertionError):
        assert ready("a11", tmp_path) == "wait"
        with pytest.raises(PermissionError):
            ready("other", tmp_path)
        a10 = tmp_path / "logs/vl-a10-s2-chain-r18.rc"
        a11 = tmp_path / "logs/vl-a11-s2-chain-r18.rc"
        a11.parent.mkdir()
        a11.write_text("0")
        save(
            tmp_path / "evidence/varloop-stage2-export.json",
            {
                "reload": {"passed": True, "cases": [1], "source": "lock"},
                "recipe": {"stage": 2, "total_steps": 4689},
                "wandb": {"status": "finished", "wandb_last_uploaded_step": 4689},
                "files": {"w": "abc"},
                "source": "lock",
                "checkpoint_sha256": "abc",
            },
        )
        assert ready("a11", tmp_path) == "wait"
        results = tmp_path / "results/paired"
        save(results / "suite.json", [1])
        assert ready("a11", tmp_path) == "pilot" and ready("a10", tmp_path) == "wait"
        a10.write_text("1")
        with pytest.raises(RuntimeError):
            ready("a11", tmp_path)
        a10.write_text("0")
        assert ready("a10", tmp_path) == "wait"
        (results / "paired-metrics.csv").write_text("header\nrow")
        save(
            results / "report.json",
            {"passed": True, "source": "lock", "rows": [1], "devices": [0]},
        )
        assert [ready(h, tmp_path) for h in ("a10", "a11")] == ["released"] * 2
        (results / "report.json").write_text('{"passed":false}')
        with pytest.raises(AssertionError):
            ready("a10", tmp_path)


def test_component_discarded_bridge(tmp_path):
    lines = [["a"], ["Ｄ", "A"], ["d"], ["independent"], ["inDEPENDENT"], ["other"]]
    source = tmp_path / "rows"
    source.write_text(
        "".join(
            json.dumps(
                {"conversations": [{"role": "user", "content": u} for u in users]}
            )
            + "\n"
            for users in lines
        )
    )
    groups = split_groups(source, len(lines), {0}, [2, 3, 4, 5], [1], {})
    assert groups["eligible_policy_ids"] == []
    assert sorted(x["rows"] for v in groups["groups"].values() for x in v) == [
        [1, 2],
        [3],
    ]


@pytest.mark.parametrize("world", [8, 16])
@pytest.mark.parametrize("stage", ["pilot", "3A", "3B"])
def test_global_schedule(stage, world):
    n, epochs, steps = SIZES[stage]
    assert len(TRIALS) == 8 and len(METHODS) == 9
    for epoch in range(epochs):
        order = order_for(stage, epoch)
        blocks = (n + 63) // 64
        assert len(order) == n == len(set(order)) and steps == blocks * epochs
        if stage != "pilot":
            assert min(order) == 0 and max(order) == n - 1
        for j in range(blocks):
            parts = [window(order, j, rank, world) for rank in range(world)]
            actual = [i for m in zip(*parts, strict=True) for i in m if i is not None]
            assert actual == order[64 * j : 64 * j + 64]


def test_actual_law_support_and_head_reach():
    # Tail proposals 1 and 3 are outside support. Only proposal 1 gets tested.
    event = {
        "W": 7,
        "h": 3,
        "sampling": True,
        "tokens": [5] * 7,
        "graph": True,
        "raw": 2,
        "verified": 5,
        "published": 3,
        "valid": [True, True, False],
        "prob": [[1, 1, 1, 0, 1, 1]] * 2
        + [
            [0, 0.2, 0.4, 0.5, 1, 1],
            [0.7, 0.2, 0.8, 0, 1, 1],
            [0, 0.6, 0.1, 0.8, 1, 1],
        ],
    }
    out = observe([event])["3"]
    assert out["head_reach"] == 1 and out["net_tail_adt"] == 0
    assert out["zero_support_all"] == 2 / 3 and out["zero_support_rejected"] == 1
    assert out["overlap"] == pytest.approx(1.3 / 3)
    with pytest.raises(AssertionError):
        observe([dict(event, h=2)])
    with pytest.raises(AssertionError):
        observe([dict(event, raw=3)])


def test_forced_predecessor_outside_candidates():
    class Oracle:
        def score_candidates(self, **kwargs):
            assert kwargs["predecessor_ids"].tolist() == [99, 1, 4]
            return kwargs["unary_logits"]

    ids = torch.arange(16).repeat(3, 1)
    values = (ids == torch.tensor([[1], [4], [3]])).float()
    r = known_edge(Oracle(), None, torch.tensor([99, 1, 4, 17]), ids, values)
    assert r.tolist() == [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize("teacher", [True, False])
def test_replay_isolation(teacher):
    torch.manual_seed(41)
    q, k, v = torch.randn(3, 6, 2, 4)
    cache = {p: torch.randn(2, 11, 2, 4) for p in (1, 2, 3)}
    base = torch.tensor([4, 4, 4, 4, 4, 8])
    slot = torch.tensor([0, 1, 2, 0, 1, 0])
    phases = {1: torch.tensor([0, 5]), 2: torch.tensor([1, 3]), 3: torch.tensor([2, 4])}
    y = local_attention(q, k, v, cache, base, slot, phases, teacher)
    for p, items in phases.items():
        for i in items:
            offset = slot[i]
            end = base[i] + (offset if teacher else 0)
            left = i if teacher else i - offset
            K, V = [
                torch.cat((bank[:end], own[left : i + 1]))
                for bank, own in zip(cache[p], (k, v), strict=True)
            ]
            weights = torch.einsum("hd,nhd->hn", q[i], K).div(2).softmax(-1)
            torch.testing.assert_close(y[i], torch.einsum("hn,nhd->hd", weights, V))


def test_gate_choice_and_coverage():
    errors = {
        "taps": [0.0] * 5,
        "readout": 0,
        "unary": 0,
        "boundary_gap": 0,
        "logits": 0,
        "kv": [0] * 5,
        "q_l1": None,
    }
    rows = [
        {
            "group": g,
            "h": h,
            "W": w,
            "errors": errors,
            "sampling": False,
            "scores": {
                m: [1, 1, 2.0] for m in ("real", "off", "phase", "d0", "replay")
            },
        }
        for h in range(1, 5)
        for w in (7, 8)
        for g in range(128)
    ]
    assert validate(rows)["proxy"] == "C2"
    for r in rows:
        r["scores"]["d0"][2] -= 0.021
    assert validate(rows)["proxy"] == "C3"
    with pytest.raises(AssertionError):
        validate(rows[128:])
    errors["logits"] = 0.7
    with pytest.raises(AssertionError):
        validate(rows)


def test_sampling_uses_distribution_not_token_equality():
    xs = [[1, 2], [3, 4]] * 6
    assert paired_test(xs, list(reversed(xs))) == {"tv": 0.0, "p": 1.0}


def test_host_memory_distinguishes_stale_swap_from_thrashing():
    low = {
        "MemAvailable": 100 * 1024**2,
        "SwapTotal": 8 * 1024**2,
        "SwapFree": 8 * 1024**2,
    }
    with pytest.raises(BlockingIOError):
        check_host_memory(low, sample_seconds=0)

    mid = {"MemAvailable": 200 * 1024**2, "SwapTotal": 8 * 1024**2, "SwapFree": 0}
    with (
        patch("admit.swap_counters", side_effect=AssertionError("should not sample")),
        pytest.raises(BlockingIOError),
    ):
        check_host_memory(mid, sample_seconds=0)

    high = {"MemAvailable": 1700 * 1024**2, "SwapTotal": 8 * 1024**2, "SwapFree": 0}
    with (
        patch(
            "admit.swap_counters",
            side_effect=[
                {"pswpin": 10, "pswpout": 20},
                {"pswpin": 535, "pswpout": 520},
            ],
        ),
        pytest.raises(BlockingIOError),
    ):
        check_host_memory(high, sample_seconds=0)

    with patch(
        "admit.swap_counters",
        side_effect=[
            {"pswpin": 10, "pswpout": 20},
            {"pswpin": 10, "pswpout": 20},
        ],
    ):
        assert check_host_memory(high, sample_seconds=0) == (high, 0)

    small_swap = {
        "MemAvailable": 150 * 1024**2,
        "SwapTotal": 8 * 1024**2,
        "SwapFree": 7 * 1024**2,
    }
    with patch("admit.swap_counters", side_effect=AssertionError("should not sample")):
        assert check_host_memory(small_swap, sample_seconds=0) == (small_swap, 0)


def test_replay_layers_sets_and_clears_forward_context():
    from sglang.srt.model_executor.forward_context import (
        get_forward_context,
        has_forward_context,
    )

    assert not has_forward_context()
    sentinel = object()
    for invariant in (False, True):
        seen = []

        def make_layer(i, expected=invariant, log=seen):
            def layer(pos, hidden, fb, depth):
                ctx = get_forward_context()
                assert ctx.attn_backend is sentinel
                assert ctx.use_lcs_v2_linear is expected
                assert depth == 0
                log.append(i)
                return hidden + 1

            return layer

        layers = [make_layer(i) for i in range(46)]
        taps = replay_layers(
            layers, sentinel, None, 1, None, invariant_linear=invariant
        )
        assert seen == list(range(2, 46))
        assert taps == [1, 12, 23, 34, 45]
        assert not has_forward_context()


def test_invariant_linear_scoped_only_to_gate2_tensor_probe():
    timed = server_flags(0, "V1", False)
    assert "SGLANG_LCS_DEBUG_INVARIANT_LINEAR" not in timed
    details_only = server_flags(
        0, "V3", True, details=True, tensors=False, folder="/tmp/ol30-test"
    )
    assert "SGLANG_LCS_DEBUG_INVARIANT_LINEAR" not in details_only
    assert details_only["OL30_SAVE_TENSORS"] == "0"
    gate2_probe = server_flags(
        0, "V3", True, details=True, tensors=True, folder="/tmp/ol30-test"
    )
    assert gate2_probe["SGLANG_LCS_DEBUG_INVARIANT_LINEAR"] == "1"
    assert gate2_probe["OL30_SAVE_TENSORS"] == "1"
