"""CPU-only tests with the read-only recipe modules on PYTHONPATH."""

from types import SimpleNamespace

from prepare_prompts import BenchmarkLeakIndex
from rollout import choose, params, strict


def test_selection():
    g = dict(strict_ok_rate=0.7, tail_rep_rate=0.05, trunc_4096_rate=0.25)
    s = dict(strict_ok_rate=0.8, tail_rep_rate=0.01, trunc_4096_rate=0.19)
    r = dict(greedy_t0=dict(overall=g), sample_t06_p09=dict(overall=s))
    assert choose(r) == "greedy_t0"
    g["strict_ok_rate"] = 0.69
    assert choose(r) == "sample_t06_p09"
    s["trunc_4096_rate"] = 0.25
    assert choose(r) is None
    assert params("greedy_t0", [0] * 2048)["max_new_tokens"] == 6143


def test_strict():
    leaks = BenchmarkLeakIndex(
        ["one two three four five six seven eight nine", "a" * 64]
    )
    tok = SimpleNamespace(decode=lambda *a, **kw: "ok")
    clean = list(range(70, 106))
    row = dict(
        prompt_ids=[12, 1001],
        messages=[{"content": "question"}],
        finish="stop",
        output_ids=clean + [13, 99, 11],
    )
    assert strict(row, tok, leaks) == "ok"
    assert strict(dict(row, finish="length"), tok, leaks) == "truncated"
    for y in (
        clean + [11],
        clean + [13, 3],
        clean + [13, 11, 2],
        clean + [18, 13, 11],
        [13, 2],
        clean + [13] + [50, 60] * 32 + [2],
        [50] * 64 + [13, 2],
    ):
        assert strict(dict(row, output_ids=y), tok, leaks) != "ok"
    assert (
        strict(dict(row, messages=[{"content": "ａ" * 64}]), tok, leaks)
        == "prompt_leak"
    )
    tok.decode = lambda *a, **kw: "ONE two three four five six seven eight"
    assert strict(row, tok, leaks) == "eval_match"
