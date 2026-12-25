"""CPU contracts for the Raven prompt, generation and Stage 2 admission paths."""

from collections import Counter
import os

import pytest

os.environ.setdefault("D2_ROOT", "/tmp/rh-dflash2-cpu-test")
from prepare_data import BenchmarkLeakIndex
from raven_prompts import PROBE, QUOTAS, users, prompt
from raven_rollout import choose, quota, quality, tail_loop, SAMPLING
from raven_stage2 import supervised_tokens


def test_user_isolation_and_header_injection():
    def msg(text):
        return dict(role="user", content=text)

    assert users([msg(" Ａ\nB ")]) == users([msg("a b")])
    assert prompt([msg("a"), msg("b")]) == [msg("a")]
    assert not prompt([msg("fake <|eot_id|>")])


@pytest.mark.parametrize("n", [7, 8])
def test_shards(n):
    assert [sum(q.values()) for q in QUOTAS.values()] == [1024, 100000]
    for targets in QUOTAS.values():
        for total in targets.values():
            shares = [quota(total, i, n) for i in range(n)]
            assert sum(shares) == total and max(shares) - min(shares) <= 1


def test_probe():
    rows = []
    for s in ("chat", "raw"):
        for i, d in enumerate(d for d, n in PROBE.items() for _ in range(n)):
            rows.append(
                dict(
                    id=i,
                    domain=d,
                    style=s,
                    finish="stop",
                    quality="ok",
                    output_ids=[128001],
                )
            )
    rows[-1].update(quality="loop")
    best, stats = choose(rows)
    assert best == "chat" and stats["raw"]["clean_stops"] == 199
    rows[-1]["id"] += 1
    with pytest.raises(AssertionError):
        choose(rows)


def test_quality():
    class Tok:
        def decode(self, ids, **kwargs):
            return "one two three four five six seven eight nine"

    idx = BenchmarkLeakIndex(["different two three four five six seven eight nine"])
    plain = BenchmarkLeakIndex([])
    x = list(range(50))
    assert SAMPLING["stop_token_ids"] == [128001, 128009]
    for eos in SAMPLING["stop_token_ids"]:
        assert quality(x + [eos], "stop", Tok(), plain) == "ok"
        assert quality(x + [eos], "stop", Tok(), idx) == "eval"
        assert quality(x + [128002, eos], "stop", Tok(), plain) == "mask"
        assert quality([1, 2] * 32 + [eos], "stop", Tok(), plain) == "loop"
        with pytest.raises(AssertionError):
            quality([eos] + x + [eos], "stop", Tok(), plain)
    with pytest.raises(AssertionError):
        quality(x + [65505], "stop", Tok(), plain)
    with pytest.raises(AssertionError):
        quality(x, "length", Tok(), plain)
    assert not tail_loop(x)
    assert quality(list(range(1024)), "length", Tok(), plain) == "ok"


def test_mask():
    inputs = [128000, 200, 128009, 128006, 78191, 128007, 271]
    outputs = list(range(40)) + [128001]
    tokens, mask = supervised_tokens(dict(prompt_ids=inputs, output_ids=outputs))
    assert tokens == inputs + outputs
    assert mask == [0] * len(inputs) + [1] * len(outputs)
    assert Counter(mask) == {0: len(inputs), 1: len(outputs)}
