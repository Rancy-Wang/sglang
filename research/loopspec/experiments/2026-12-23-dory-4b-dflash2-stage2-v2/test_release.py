"""Reject incomplete schedules, mismatched pairs and false greedy parity."""

import pytest
from paired_v2 import paired, compare
from publish_v2 import expected_samples, validate_recipe


def test_budget():
    assert [expected_samples(i) for i in (781, 782, 783, 1564, 2346)] == [
        99968,
        100000,
        100128,
        200000,
        300000,
    ]
    with pytest.raises((AssertionError, KeyError)):
        validate_recipe(
            dict(stage=2, train_rows=100000, val_rows=1024, total_steps=4689)
        )


def test_pairs():
    ref = [
        dict(
            input_ids=[[1, i]],
            names=[str(i)],
            sampling_params={"top_k": 1},
            uuid="test",
            group="suite48/greedy",
            index=i,
            whole_decode_tokens=32,
            decode_s=i + 1,
            output_tokens=33,
            e2e_s=i + 2,
            decode_tokens=32,
            active_row_cycles=16,
            accepted_draft_tokens=16,
            verified_draft_tokens=112,
            output_ids=[[5, 2]],
            raw=[dict(meta=dict(finish_reason=dict(type="stop", matched=2)))],
        )
        for i in range(8)
    ]
    alt = [
        dict(
            r,
            decode_s=r["decode_s"] / 2,
            e2e_s=r["e2e_s"] / 2,
            active_row_cycles=8,
            verified_draft_tokens=56,
        )
        for r in ref
    ]
    result = paired(ref, alt, True)
    assert all(m["ratio"] == 2 and m["ci95"] == [2, 2] for m in result.values())
    assert compare(ref, alt)["exact"] == 8
    alt[1]["raw"] = [dict(meta=dict(finish_reason=dict(type="length")))]
    alt[0]["output_ids"] = [[7, 2]]
    assert compare(ref, alt)["exact"] == 6
    for key in ("uuid", "sampling_params", "input_ids", "index"):
        with pytest.raises(AssertionError):
            paired(ref, [dict(alt[0], **{key: None}), *alt[1:]])
    with pytest.raises(ValueError):
        paired(ref, alt[:-1])
