"""CPU tests for paired Raven metrics and exactness."""

import os

import pytest

os.environ.setdefault("D2_ROOT", "/tmp/rh-dflash2-cpu-test")
from raven_eval import paired, parity, distribution, WIDTHS, plan


def row(dt, device="GPU-a"):
    return dict(
        input_ids=[[128000, 2]],
        uuid=device,
        names=["q"],
        sampling_params={"top_p": 0.7},
        group="B1/greedy",
        decode_s=dt,
        whole_decode_tokens=8,
        output_tokens=9,
        e2e_s=dt + 1,
        output_ids=[[7, 8]],
        raw=[dict(meta=dict(finish_reason={"type": "length"}))],
    )


def test_matching():
    stats = paired([row(4), row(2)], [row(2), row(1)])
    assert stats["decode"]["ci95"] == [2.0, 2.0]
    assert stats["e2e"]["ratio"] == pytest.approx(8 / 5)
    with pytest.raises(AssertionError):
        paired([row(1)], [row(1, "GPU-b")])
    with pytest.raises(AssertionError):
        paired([row(1)], [dict(row(1), input_ids=[[128000, 3]])])


def test_parity_checks_tokens_and_finish():
    stop = row(1)
    stop["raw"][0]["meta"]["finish_reason"]["type"] = "stop"
    b = parity([row(1)] * 3, [row(1), dict(row(1), output_ids=[[7, 9]]), stop])
    assert (b["exact"], b["total"]) == (1, 3)
    assert [d["pos"] for d in b["differences"]] == [1, 2]


def test_sampling_distributions():
    a = [[[1, 2]] * 16] * 16
    b = [[[1, 3]] * 16] * 16
    assert distribution(a, a)["tv"] == 0
    assert distribution(a, b)["tv"] == 1
    assert distribution(a, b)["permutation_p"] < 0.01


def test_case_plan(monkeypatch):
    import raven_eval

    monkeypatch.setattr(
        raven_eval,
        "load_eval_texts",
        lambda: {str(i): [str(i * 100 + j) for j in range(50)] for i in range(7)},
    )
    monkeypatch.setattr(
        raven_eval,
        "render",
        lambda _, msgs, style: [128000] + [int(msgs[0]["content"])] * 18,
    )
    a = plan(None, "raw")
    assert a == plan(None, "raw") and tuple(a) == WIDTHS
    for b, groups in a.items():
        assert len(groups) == (56 if b == 1 else 8)
        assert all(len({p["name"] for p in g}) == b for g in groups)
