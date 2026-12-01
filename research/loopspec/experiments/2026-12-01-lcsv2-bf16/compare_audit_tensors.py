"""Compare complete raw logits and 192 layer outputs on the same AR prefix."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch


def compare(directory):
    result = {}
    for bs in (1, 8):
        first = Counter()
        seen = set()
        layer_max = torch.zeros(4, 48)
        layer_different = torch.zeros(4, 48, dtype=torch.int64)
        total_elements = 0
        positions = []
        for path in sorted((directory / "lcs").glob(f"lcs-b{bs}-*.pt")):
            lcs = torch.load(path, weights_only=True, map_location="cpu")
            for j, logits in enumerate(lcs["logits"]):
                pos = lcs["generated"] + j
                key = lcs["rid"], pos
                assert key not in seen
                seen.add(key)
                ar_rid = lcs["rid"].replace("lcs-", "ar-", 1)
                ar = torch.load(
                    directory / "ar" / f"{ar_rid}-{pos:04d}.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                assert ar["generated"] == pos and ar["rid"] == ar_rid
                a = ar["logits"][0]
                assert torch.isfinite(logits).all() and torch.isfinite(a).all()
                ah, lh = ar["layers"][:, :, 0], lcs["layers"][:, :, j]
                assert ah.shape == lh.shape == (4, 48, 2048)
                err = (ah.float() - lh.float()).abs()
                layer_max = torch.maximum(layer_max, err.amax(-1))
                different = (ah != lh).sum(-1)
                layer_different += different
                total_elements += 2048
                indices = (different.flatten() != 0).nonzero().flatten()
                first[str(int(indices[0])) if len(indices) else "identical"] += 1
                ai, li = int(a.argmax()), int(logits.argmax())
                centered = (logits - logits[ai]) - (a - a[ai])
                ulp = float(torch.pow(2.0, torch.floor(torch.log2(a[ai].abs())) - 7))
                gap = float(a[ai] - a[li])
                positions.append(
                    dict(
                        rid=lcs["rid"],
                        position=pos,
                        raw_max=float((logits - a).abs().max()),
                        centered_max=float(centered.abs().max()),
                        centered_rms=float(centered.square().mean().sqrt()),
                        argmax_fork=ai != li,
                        outside_ar_ulp=ai != li and gap > ulp,
                        ar_gap=gap,
                        ar_ulp=ulp,
                    )
                )
        assert len(seen) == bs * 2 * 127, (bs, len(seen))
        result[str(bs)] = dict(
            positions=len(seen),
            forks=sum(p["argmax_fork"] for p in positions),
            outside_ar_ulp=sum(p["outside_ar_ulp"] for p in positions),
            first_different_layer_histogram=dict(first),
            layer_max_abs=layer_max.tolist(),
            layer_different_fraction=(layer_different / total_elements).tolist(),
            raw_logits_max=max(p["raw_max"] for p in positions),
            centered_logits_max=max(p["centered_max"] for p in positions),
            worst_positions=sorted(
                positions, key=lambda p: p["centered_max"], reverse=True
            )[:20],
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.directory)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                bs: {
                    key: value
                    for key, value in row.items()
                    if key
                    not in (
                        "layer_max_abs",
                        "layer_different_fraction",
                        "worst_positions",
                    )
                }
                for bs, row in result.items()
            },
            indent=2,
        )
    )
