"""The relay must be testable without import-time CUDA, NFS or SSH side effects."""

import json
from unittest.mock import patch

import pytest
import relay
import torch
import train
from admit import check_host_memory, ready
from audit import read, save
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
    assert train.CASES == {"C0": None, "C1": "off", "C3": "replay"}
    assert len(TRIALS) == 6 and len(METHODS) == 9
    assert set(TRIALS.values()) == {
        (c, lr) for c in ("C0", "C1", "C3") for lr in (1e-4, 3e-4)
    }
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


@pytest.fixture
def gate_rows():
    errors = {
        "readout": 0,
        "unary": 0,
        "boundary_gap": 0,
        "logits": 0,
        "kv": [0] * 5,
        "q_l1": None,
    }
    return [
        {
            "group": g,
            "h": h,
            "W": w,
            "errors": dict(errors, taps=[0.0] * 5, fc=0) if h > 1 else errors.copy(),
            "sampling": False,
            "scores": {
                m: [1, 1, 2.0] for m in ("real", "off", "phase", "d0", "replay")
            },
        }
        for h in range(1, 5)
        for w in (7, 8)
        for g in range(128)
    ]


def test_gate_choice_and_coverage(gate_rows):
    rows = gate_rows
    assert validate(rows)["proxy"] == "C3"
    for r in rows:
        r["scores"]["d0"][2] -= 0.021
    result = validate(rows)
    assert result["proxy"] == "C3"
    assert result["d0_minus_real"]["mean"] == pytest.approx(-0.021)
    with pytest.raises(AssertionError):
        validate(rows[128:])


@pytest.mark.parametrize("key", ["taps", "readout", "logits"])
def test_gate_percentile_and_peak(gate_rows, key):
    points = [r["errors"] for r in gate_rows if key in r["errors"]]

    def set_error(i, value):
        points[i][key] = [0, 0, 0, 0, value] if key == "taps" else value

    for i in range(len(points)):
        set_error(i, 0.05)
    set_error(0, 0.20)
    assert validate(gate_rows)["error_stats"][key] == {
        "n": 768 if key == "taps" else 1024,
        "p99": 0.05,
        "max": 0.20,
        "over_0_05": 1,
    }
    for bad in (0.20001, float("nan")):
        set_error(0, bad)
        with pytest.raises(AssertionError):
            validate(gate_rows)
    for i in range(16):
        set_error(i, 0.051)
    with pytest.raises(AssertionError):
        validate(gate_rows)


@pytest.mark.parametrize(
    "key,limit",
    [
        ("fc", 0.02),
        ("kv", 0.03),
        ("unary", 0.02),
        ("boundary_gap", 0.125),
        ("q_l1", 0.05),
    ],
)
def test_gate_pointwise_limits(gate_rows, key, limit):
    event = gate_rows[-1]["errors"]
    event[key] = [limit] * 5 if key == "kv" else limit
    assert validate(gate_rows)["passed"]
    event[key] = [0] * 4 + [limit + 1e-6] if key == "kv" else limit + 1e-6
    with pytest.raises(AssertionError):
        validate(gate_rows)


@pytest.mark.parametrize(
    "low_gain,high_h1,winner",
    [
        (0.125, 2.98, "C3-3e-4"),
        (0.125, 2.97, "C3-1e-4"),
        (0.0, 2.97, None),
    ],
)
def test_paired_selection_and_formal_admission(
    tmp_path, monkeypatch, low_gain, high_h1, winner
):
    source = {"sglang": "test"}
    for module in (relay, train):
        monkeypatch.setattr(module, "HOME", tmp_path)
        monkeypatch.setattr(module, "check_cpu", lambda: source)
    monkeypatch.setattr(relay, "BASE", tmp_path)
    monkeypatch.setattr("serve.pilot_ids", lambda n: [(g, []) for g in range(n)])
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(train, "sha", lambda p: train.MANIFEST.get(p.parent, "gate"))
    gate = {"source": source, "passed": True, "proxy": "C3"}
    save(tmp_path / "gate2.json", gate)
    save(tmp_path / "evidence/3A-export.json", gate)
    for name, (case, lr) in TRIALS.items():
        # C1 wins on raw score but is never a formal candidate.
        score = {"C0": 1, "C1": 2, "C3": 1 + (low_gain if lr == 1e-4 else 0.25)}[case]
        h1 = 2 if lr == 1e-4 else (high_h1 if case == "C3" else 3)
        save(
            tmp_path / name / "h1-step-256.json",
            {"metrics": {"accepted_draft_tokens": h1}},
        )
        for i in range(8):
            save(
                tmp_path / f"pilot-{name}-{i}.json",
                {"source": source, "scores": {str(g): score for g in range(i, 192, 8)}},
            )
    if winner is None:
        with pytest.raises(RuntimeError, match="no C3"):
            relay.select()
    else:
        relay.select()
    path = tmp_path / "selection.json"
    result = read(path)
    assert result["winner"] == winner and result["passed"] == bool(winner)
    assert set(result["paired"]) == set(TRIALS)
    assert result["paired"]["C3-3e-4"]["vs_C1"]["ci95"] == [-0.75, -0.75]
    assert result["paired"]["C1-1e-4"]["vs_C0"]["mean"] == 1
    for stage in ("3A", "3B"):
        if winner:
            recipe = train.configure(stage)
            assert recipe["case"] == "C3"
            assert recipe["learning_rate"] == (
                TRIALS[winner][1] if stage == "3A" else 3e-4
            )
        else:
            with pytest.raises(AssertionError):
                train.configure(stage)
    for bad in ("C1-1e-4", "C3-1e-4" if winner == "C3-3e-4" else "C3-3e-4"):
        path.write_text(json.dumps(dict(result, passed=True, winner=bad)))
        with pytest.raises(AssertionError):
            train.configure("3A")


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
    seen = []

    def make_layer(i):
        def layer(pos, hidden, fb, depth):
            ctx = get_forward_context()
            assert ctx.attn_backend is sentinel
            assert not ctx.use_lcs_v2_linear
            assert depth == 0
            seen.append(i)
            return hidden + 1

        return layer

    layers = [make_layer(i) for i in range(46)]
    taps = replay_layers(layers, sentinel, None, 1, None)
    assert seen == list(range(2, 46))
    assert taps == [1, 12, 23, 34, 45]
    assert not has_forward_context()


def test_production_linear_for_timing_and_probe():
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
    assert "SGLANG_LCS_DEBUG_INVARIANT_LINEAR" not in gate2_probe
    assert gate2_probe["OL30_SAVE_TENSORS"] == "1"
