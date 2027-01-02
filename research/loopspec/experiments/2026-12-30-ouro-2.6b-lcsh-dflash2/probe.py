"""Collect paired true-head observations on four serving strata, then replay offline."""

import sys
from collections import defaultdict

import numpy as np
import torch
from admit import HOME, check_cpu, check_gpu
from audit import read, save
from contract import load_draft
from features import Capture
from measure import known_edge, paired
from serve import OLD_STAGE1, details, pilot_ids

CANDIDATES = ("real", "off", "d0", "phase", "replay")


def error(x, y):
    assert x.shape == y.shape
    x, y = x.float(), y.float()
    return float((x - y).norm() / y.norm().clamp_min(1e-8))


def tail(draft, batch, mode, shallow=None, kv=None):
    from specforge.algorithms.objectives.lcsh import prepare
    from specforge.modeling.draft.layers.attention.gqa import GQAAttention

    b = {**batch}
    if mode == "off":
        b.pop("lcsh_valid")
        b["lcsh_off"] = torch.ones_like(b["anchors"], dtype=torch.bool)
    else:
        b["lcsh_shallow"] = shallow
    block, features = prepare(draft.config.draft, b)
    if kv is not None:

        def record(module, args, kwargs):
            return args, dict(kwargs, output_kv=True)

        def inspect(module, args, out):
            x, info = out
            kv.append(
                torch.stack(
                    [t[0, :, -11:-8, :].transpose(0, 1) for t in (info.key, info.value)]
                )
            )
            return x

        hooks = [
            hook
            for module in draft.modules()
            if isinstance(module, GQAAttention)
            for hook in [
                module.register_forward_pre_hook(record, with_kwargs=True),
                module.register_forward_hook(inspect),
            ]
        ]
    try:
        out = draft(block.input_ids, features, block.layer_inputs, output_logits=False)
        return out.hidden_states[0, 1:]
    finally:
        if kv is not None:
            for hook in hooks:
                hook.remove()


def gate(draft, truth, hidden, kv, e):
    h, w = e["h"], e["W"]
    ref = truth["readout"]
    logits = draft.compute_logits(hidden).float()
    golden = draft.compute_logits(ref).float()
    ids = truth["ids"].long()
    assert ids.shape == (7, 16)
    unary = golden.gather(-1, ids)
    # Recompute the actual Markov conditional along the realized path, including forced predecessors.
    pred = torch.tensor(e["tokens"][:-1], device=ids.device)
    scores = draft.candidate_selector.score_candidates(
        candidate_ids=ids[: w - 1],
        unary_logits=truth["unary"][: w - 1],
        hidden_states=ref[: w - 1],
        predecessor_ids=pred,
    )
    qdiff = None
    if truth["q"] is not None:
        q = scores.float().softmax(-1)[h - 1 :]
        qdiff = float((q - truth["q"][h - 1 :]).abs().sum(-1).max())
    else:
        actual = ids[: w - 1].gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        expected = torch.tensor(e["tokens"][1:], device=ids.device)
        margin = scores.float().topk(2).values.diff(dim=-1).abs().flatten()
        assert not (
            (actual[h - 1 :] != expected[h - 1 :]) & (margin[h - 1 :] > 0.125)
        ).any()
    assert len(kv) == 5
    head_errors = (
        [
            error(x[:, : h - 1], y[:, : h - 1])
            for x, y in zip(kv, truth["kv"], strict=True)
        ]
        if h > 1
        else []
    )
    observed = golden.topk(16).indices
    same = (ids.sort(-1).values == observed.sort(-1).values).all(-1)
    frontier = (golden.topk(16).values[:, -1] - unary.amin(-1)).clamp_min(0)
    return {
        "kv": head_errors,
        "readout": error(hidden, ref),
        "logits": error(logits, golden),
        "unary": error(unary, truth["unary"]),
        "topk_equal": int(same.sum()),
        "boundary_gap": float(frontier.max()),
        "q_l1": qdiff,
    }


@torch.inference_mode()
def compare(draft, capture, folder, row, e):
    a, h, w = e["a"], e["h"], e["W"]
    origin = row["ids"] + row["out"]
    head = e["tokens"][:h]
    assert origin[a] == head[0] and 1 <= h <= 4
    # Never substitute a rejected head with the published correction.
    ids = origin[:a] + head + [16] * (8 - h)
    mask = torch.ones(1, len(ids))
    b = {
        "anchors": torch.tensor([[a]]),
        "lcsh_h": torch.tensor([[h]]),
        "lcsh_w": torch.tensor([[w]]),
        "anchor_keep": torch.ones(1, 1, dtype=torch.bool),
        "input_ids": torch.tensor([ids]),
        "loss_mask": mask,
        "attention_mask": mask.bool(),
    }
    result = capture.capture(b, ["d0", "phase", "replay"])
    b.update({k: result[k] for k in ("hidden_states", "lcsh_valid")})
    b = {k: v.cuda() for k, v in b.items()}
    truth = torch.load(folder / e["evidence"], map_location="cuda:0", weights_only=True)
    original = truth["raw"][None, None]
    kv = []
    real = tail(draft, b, "real", original, kv)
    errors = gate(draft, truth, real, kv, e)
    if h > 1:
        errors["fc"] = error(
            draft.fusion(truth["raw"][None])[0, : h - 1], truth["shallow"][: h - 1]
        )
        errors["taps"] = [
            error(x, y)
            for x, y in zip(
                result["replay"][0, 0, : h - 1].cuda().chunk(5, -1),
                truth["raw"][: h - 1].chunk(5, -1),
                strict=True,
            )
        ]
    output = {
        "group": row["group"],
        "h": h,
        "W": w,
        "sampling": e["sampling"],
        "errors": errors,
        "scores": {},
    }
    if len(origin) >= a + w and origin[a : a + h] == head and e["raw"] >= h - 1:
        labels = torch.tensor(origin[a + h - 1 : a + w], device=real.device)
        for mode in CANDIDATES:
            hidden = (
                real
                if mode == "real"
                else tail(
                    draft, b, mode, None if mode == "off" else result[mode].cuda()
                )
            )
            x = hidden[h - 1 : w - 1]
            values, idx = draft.compute_logits(x).float().topk(16)
            metrics = known_edge(draft.candidate_selector, x, labels, idx, values)
            output["scores"][mode] = [
                float(metrics[0, 0]),
                float(metrics[:, 1].mean()),
                float(metrics[:, 2].sum()),
            ]
    return output


def validate(rows):
    # Relative L2 ceilings are predeclared BF16 implementation tolerances, not measured scores.
    errors = [r["errors"] for r in rows]
    assert {(r["h"], r["W"]) for r in rows} == {
        (h, w) for h in range(1, 5) for w in (7, 8)
    }
    assert all(not r["sampling"] or r["h"] != 2 for r in rows)
    # One worst tap per event with a shallow head. h=1 has no observation.
    taps = []
    for r in rows:
        x = r["errors"]
        if r["h"] > 1:
            assert len(x["taps"]) == 5 and np.isfinite(x["taps"]).all()
            taps.append(max(x["taps"]))
        assert x.get("fc", 0) <= 0.02 and max(x["kv"] or [0]) <= 0.03
        assert x["unary"] <= 0.02 and x["boundary_gap"] <= 0.125
        if x["q_l1"] is not None:
            assert x["q_l1"] <= 0.05
    stats = {}
    for key in ("taps", "readout", "logits"):
        values = np.asarray(taps if key == "taps" else [x[key] for x in errors])
        assert np.isfinite(values).all()
        stats[key] = {
            "n": len(values),
            "p99": float(np.quantile(values, 0.99)),
            "max": float(values.max()),
            "over_0_05": int((values > 0.05).sum()),
        }
    assert all(v["p99"] <= 0.05 and v["max"] <= 0.20 for v in stats.values()), stats
    report = {}
    for h in (1, 2, 3, 4):
        for w in (7, 8):
            z = [r for r in rows if r["h"] == h and r["W"] == w and r["scores"]]
            assert z, (h, w)
            report[f"h{h}-w{w}"] = {
                m: np.mean([x["scores"][m] for x in z], axis=0).tolist()
                for m in CANDIDATES
            }
    delta = defaultdict(list)
    for r in rows:
        if r["h"] > 1 and r["scores"]:
            delta[r["group"]].append(r["scores"]["d0"][2] - r["scores"]["real"][2])
    assert len(delta) >= 128
    ci = paired([np.mean(x) for x in delta.values()])
    return {
        "passed": True,
        "buckets": report,
        "d0_minus_real": ci,
        "error_stats": stats,
        "proxy": "C3",
    }


def run(gpu):
    source = check_cpu()
    folder = HOME / f"probe-{gpu}"
    sampling = bool(gpu & 2)
    version = "V3" if gpu >= 4 else "V1"
    rows = details(
        folder, gpu, version, OLD_STAGE1, sampling, pilot_ids(192)[gpu % 2 :: 2], True
    )
    uuid = check_gpu(gpu)
    capture = Capture(gpu, folder / "capture.log")
    try:
        draft, _ = load_draft()
        draft = draft.eval().cuda()
        results = [
            compare(draft, capture, folder, r, e)
            for r in rows
            for e in r["events"]
            if "evidence" in e
        ]
        save(
            folder / "comparison.json",
            {"source": source, "uuid": uuid, "rows": results},
        )
    finally:
        capture.close()


def collect():
    source = check_cpu()
    results = []
    groups = defaultdict(set)
    for i in range(8):
        folder = HOME / f"probe-{i}"
        x = read(folder / "comparison.json")
        y = read(folder / "probe.json")
        assert x["source"] == source and x["uuid"] == y["uuid"]
        groups[(y["version"], y["sampling"])].update(r["group"] for r in y["rows"])
        results.extend(x["rows"])
    assert len(groups) == 4 and all(
        g == {x[0] for x in pilot_ids(192)} for g in groups.values()
    )
    save(
        HOME / "gate2.json",
        {
            **validate(results),
            "source": source,
            "columns": ["first_tail_acc", "recall16", "tail_adt"],
        },
    )


if __name__ == "__main__":
    run(int(sys.argv[1]))
