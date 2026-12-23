"""One host, one A100 UUID, four sequential methods, paired HTTP batches."""

import argparse
from collections import defaultdict
import json
import re
import time

import numpy as np
from common import (
    ROOT,
    STOPS,
    STAGE1,
    STAGE2,
    hashes,
    prompt,
    read,
    save,
    sha,
    tokenizer,
)
from eval_compare import WIDTHS, plan, totals, compare
from recipe import sources, protected, STAGE2_V2
from serve_v2 import server, bench

MODELS = {"ar": None, "epoch1": STAGE1, "v1": STAGE2, "v2": STAGE2_V2}
MODES = {"greedy": None, "sampling": 0.95, "p07": 0.7}


def paired(left, right, accept=False):
    for a, b in zip(left, right, strict=True):
        for key in ("input_ids", "sampling_params", "names", "index", "uuid", "group"):
            assert a[key] == b[key], key
    samples = np.random.default_rng(20261223).integers(
        len(left), size=(10000, len(left))
    )
    pairs = dict(
        decode=("whole_decode_tokens", "decode_s"), e2e=("output_tokens", "e2e_s")
    )
    if accept:
        pairs.update(
            accept_length=("decode_tokens", "active_row_cycles"),
            accept_rate=("accepted_draft_tokens", "verified_draft_tokens"),
        )

    def rate(rows, fields):
        values = np.array([[r[k] for k in fields] for r in rows], dtype=np.float64)
        agg = values[samples].sum(1)
        assert (agg[:, 1] > 0).all()
        return values[:, 0].sum() / values[:, 1].sum(), agg[:, 0] / agg[:, 1]

    result = {}
    for name, fields in pairs.items():
        l, ls = rate(left, fields)
        r, rs = rate(right, fields)
        assert (ls > 0).all()
        result[name] = dict(
            ratio=float(r / l), ci95=np.quantile(rs / ls, [0.025, 0.975]).tolist()
        )
    return result


def summarize(data):
    summary = {}
    for group, rows in data.items():
        assert set(rows) == set(MODELS)
        metrics = {m: totals(rs) for m, rs in rows.items()}
        for m, items in rows.items():
            assert all(
                r["retractions"] == 0 and r["graph"] and r["live_B_seconds"] > 0
                for r in items
            ), (group, m)
            assert len(items) == (48 if group.startswith("suite48/") else 8)
        entry = dict(
            metrics=metrics,
            v2_v1=paired(rows["v1"], rows["v2"], True),
            v2_ar=paired(rows["ar"], rows["v2"]),
            epoch1_ar=paired(rows["ar"], rows["epoch1"]),
        )
        if group.endswith("/greedy"):
            entry["parity"] = {
                m: compare(rows["ar"], rows[m]) for m in ("epoch1", "v1", "v2")
            }
            entry["parity"]["v2_vs_v1"] = compare(rows["v1"], rows["v2"])
        summary[group] = entry
    assert set(data) == {
        f"{name}/{mode}"
        for name in ["suite48", "smoke7", *[f"B{b}" for b in WIDTHS]]
        for mode in MODES
    }
    return summary


def evaluate(dest, gpu):
    src = sources()
    before = protected(published=True)
    pub = ROOT / "evidence/v2-export.json"
    export = read(pub)
    assert export["published"] == hashes(STAGE2_V2) and export["protected"] == before
    dest.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    legacy, mt = plan(tok)
    cases = [(g, MODES[g.split("/")[1]], n, items) for g, _, n, items in legacy]
    cases.extend(
        (g.replace("/sampling", "/p07"), 0.7, n, items)
        for g, s, n, items in legacy
        if s
    )
    save(
        dest / "plan.json",
        dict(
            cases=cases,
            mt=mt,
            primary="suite48/sampling",
            source=src,
            export=sha(pub),
            models={m: str(p) for m, p in MODELS.items()},
        ),
    )
    data = defaultdict(lambda: defaultdict(list))
    histories = {}
    uuid, host = export["uuid"], None
    for key, model in MODELS.items():
        folder = dest / key
        if host is not None:
            # Let the previous service's utilization sample expire before admission.
            time.sleep(4)
        with server(folder, gpu, model, expected=uuid) as (run, device):
            assert host in (None, device["host"])
            host, uuid = device["host"], device["uuid"]
            for width in WIDTHS:
                for sample in MODES.values():
                    run([cases[0][3][0]["input_ids"]] * width, 32, sample)
            with (
                (folder / "service.log").open(errors="replace") as log,
                (folder / "batches.jsonl").open("x") as output,
            ):
                log.seek(0, 2)

                def measure(group, sample, limit, items):
                    batch = [r["input_ids"] for r in items]
                    assert (
                        max(map(len, batch)) + limit <= 8192
                        and sum(map(len, batch)) + len(batch) * limit < 98304
                    )
                    rec = run(batch, limit, sample, measure=True)
                    bench.validate(rec, batch, set(STOPS), limit)
                    assert rec["prefill_s"] is not None and rec["retractions"] == 0
                    text = log.read()
                    graph = bool(
                        re.search(
                            r"Decode batch[^\n]*#running-req: "
                            + str(len(batch))
                            + r",[^\n]*cuda graph: True",
                            text,
                        )
                    )
                    assert (
                        rec["uuid"] == uuid and graph and rec["live_B_seconds"] > 0
                    ), (key, group, graph)
                    assert rec["sampling_params"]["top_p"] == (
                        1.0 if sample is None else sample
                    )
                    rec.update(
                        names=[r["name"] for r in items],
                        group=group,
                        method=key,
                        graph=graph,
                        index=len(data[group][key]),
                    )
                    print(json.dumps(rec), file=output, flush=True)
                    data[group][key].append(rec)
                    print(
                        key,
                        group,
                        rec["index"],
                        rec["output_tokens"],
                        rec["whole_decode_tok_s"],
                        flush=True,
                    )
                    return rec

                for group, sample, limit, items in cases:
                    result = measure(group, sample, limit, items)
                    if group.startswith("smoke7") and items[0]["name"] == "MT-Bench#0":
                        if model is None:
                            ids = result["output_ids"][0]
                            text = "<think>\n" + tok.decode(
                                ids[:-1] if ids[-1] in STOPS else ids,
                                skip_special_tokens=False,
                            )
                            msgs = [
                                dict(role="user", content=mt[0]),
                                dict(role="assistant", content=text),
                                dict(role="user", content=mt[1]),
                            ]
                            histories[group] = dict(
                                name="MT-Bench#0-turn2",
                                input_ids=prompt(tok, msgs),
                                history=ids,
                            )
                            save(dest / "ar-histories.json", histories)
                        measure(group, sample, limit, [histories[group]])
    summary = summarize(data)
    assert protected(published=True) == before and export["published"] == hashes(
        STAGE2_V2
    )
    save(
        dest / "comparison.json",
        dict(
            host=host,
            uuid=uuid,
            source=src,
            groups=summary,
            bootstrap=dict(seed=20261223, resamples=10000),
            plan=sha(dest / "plan.json"),
            batches={m: sha(dest / m / "batches.jsonl") for m in MODELS},
        ),
    )
    print("Primary", summary["suite48/sampling"]["v2_v1"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--gpu", type=int, default=0)
    a = p.parse_args()
    assert a.tag.isidentifier()
    evaluate(ROOT / "results" / a.tag, a.gpu)
