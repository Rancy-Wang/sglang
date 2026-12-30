"""Count proposals before rejection separately from emitted prefixes."""

import math
from collections import Counter, defaultdict

import numpy as np


def ratio(n, d):
    return n / d if d else None


def observe(rows):
    counts = defaultdict(Counter)
    for row in rows:
        h, w, raw, n = row["h"], row["W"], row["raw"], row["verified"]
        assert (
            row["graph"]
            and w in (7, 8)
            and 1 <= h <= 4
            and h - 1 <= n < w
            and 0 <= raw <= n
        )
        assert len(row["tokens"]) == w and all(row["valid"][: h - 1])
        c = counts[h]
        c["calls"] += 1
        c["reach"] += int(raw >= h - 1)
        c["first"] += int(raw >= h)
        c["accepted"] += max(0, raw - h + 1)
        c["published_tail"] += max(0, min(row["published"], raw) - h + 1)
        c["tail_chances"] += int(raw >= h - 1 and n >= h)
        c["proposed"] += n - h + 1
        if row["sampling"]:
            assert h != 2 and len(row["prob"]) == n
            for j in range(h - 1, n):
                p, q, overlap, zero, ps, qs = row["prob"][j]
                assert all(
                    math.isfinite(x) and -1e-5 <= x <= 1.005
                    for x in [p, q, overlap, zero]
                )
                assert q > 0 and max(abs(ps - 1), abs(qs - 1)) < 0.005
                c["draws"] += 1
                c["zero_all"] += int(p == 0)
                c["expected_zero"] += zero
                c["overlap"] += overlap
                if j <= raw:
                    c["tested"] += 1
                    c["zero_tested"] += int(p == 0)
                    c["overlap_tested"] += overlap
                    if j == raw:
                        c["reject"] += 1
                        c["zero_reject"] += int(p == 0)
                    else:
                        assert p > 0
    total = sum(x["calls"] for x in counts.values())
    assert total > 0
    return {
        str(h): {
            "counts": dict(c),
            "frequency": c["calls"] / total,
            "head_reach": c["reach"] / c["calls"],
            "first_tail_accept": ratio(c["first"], c["tail_chances"]),
            "conditional_tail_adt": ratio(c["accepted"], c["tail_chances"]),
            "net_tail_adt": c["published_tail"] / c["calls"],
            "overlap": ratio(c["overlap"], c["draws"]),
            "overlap_tested": ratio(c["overlap_tested"], c["tested"]),
            "zero_support_all": ratio(c["zero_all"], c["draws"]),
            "zero_support_expected": ratio(c["expected_zero"], c["draws"]),
            "zero_support_tested": ratio(c["zero_tested"], c["tested"]),
            "zero_support_rejected": ratio(c["zero_reject"], c["reject"]),
        }
        for h, c in sorted(counts.items())
    }


def paired(values):
    """Paired means, resampling source groups with replacement, never individual tokens."""
    x = np.asarray(values, dtype=np.float64)
    assert x.ndim == 1 and len(x) > 1 and np.isfinite(x).all()
    rng = np.random.default_rng(42)
    means = np.concatenate(
        [rng.choice(x, (128, len(x))).mean(axis=1) for _ in range(32)]
    )
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
    }


def known_edge(selector, x, targets, ids, values):
    """Force every known predecessor, even when absent from K. No teacher p renormalization."""
    import torch

    scores = selector.score_candidates(
        candidate_ids=ids,
        unary_logits=values,
        hidden_states=x,
        predecessor_ids=targets[..., :-1],
    )
    chosen = ids.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
    hit = chosen == targets[..., 1:]
    recall = (ids == targets[..., 1:, None]).any(-1)
    return torch.stack((hit.float(), recall.float(), hit.int().cumprod(-1).float()), -1)
