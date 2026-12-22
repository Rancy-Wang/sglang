"""Sequential same-card HTTP measurements. No observation hooks in the timed path."""

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import numpy as np

# Keep the measured runtime pinned when invoking a newer experiment driver.
if os.environ.get("D2_TASK"):
    sys.path.insert(0, os.environ["D2_TASK"])

from common import (
    ROOT,
    STOPS,
    STAGE1,
    STAGE2,
    hashes,
    prompt,
    provenance,
    read,
    revision,
    save,
    tokenizer,
)
from prepare_prompts import load_eval_texts
from export_dory import protected
from service import server, bench

WIDTHS = (1, 2, 4, 8, 16)
MODELS = {"ar": None, "epoch1": STAGE1, "onpolicy": STAGE2}


def plan(tok):
    texts = load_eval_texts()

    def render(d, i):
        q = texts[d][i]
        return dict(
            name=f"{d}#{i}", input_ids=prompt(tok, [dict(role="user", content=q)])
        )

    suite = [
        render(d, i) for d in ("MATH-500", "HumanEval", "GSM8K") for i in range(16)
    ]
    smoke = [render(d, 0) for d in texts]
    rng = random.Random(20261219)
    cases = []
    for sample in (False, True):
        mode = "sampling" if sample else "greedy"
        for group, items, limit in [("smoke7", smoke, 256), ("suite48", suite, 512)]:
            for r in items:
                cases.append((f"{group}/{mode}", sample, limit, [r]))
        for b in WIDTHS:
            for i in range(8):
                cases.append((f"B{b}/{mode}", sample, 256, rng.sample(suite, b)))
    return cases, texts["MT-Bench"][:2]


def totals(rows):
    def total(k):
        return sum(r[k] for r in rows)

    n, cases = total("active_row_cycles"), sum(len(r["input_ids"]) for r in rows)
    v = total("verified_draft_tokens")
    return dict(
        cases=cases,
        batches=len(rows),
        decode_tok_s=total("whole_decode_tokens") / total("decode_s"),
        prefill_s=total("prefill_s"),
        ttft_s=total("ttft_s"),
        e2e_s=total("e2e_s"),
        decode_s=total("decode_s"),
        e2e_tok_s=total("output_tokens") / total("e2e_s"),
        prompt_tokens=total("prompt_tokens"),
        output_tokens=total("output_tokens"),
        decode_tokens=total("decode_tokens"),
        whole_decode_tokens=total("whole_decode_tokens"),
        retractions=total("retractions"),
        cycles=n,
        accepted=total("accepted_draft_tokens"),
        verified=v,
        accept_rate=total("accepted_draft_tokens") / v if v else None,
        accept_length=total("decode_tokens") / n if v else None,
        live_width_s=total("live_B_seconds"),
        full_width_graph_batches=sum(r["graph"] for r in rows),
    )


def paired(left, right):
    assert len(left) == len(right)
    for a, b in zip(left, right, strict=True):
        assert (
            a["input_ids"] == b["input_ids"]
            and a["sampling_params"] == b["sampling_params"]
        )
    samples = np.random.default_rng(20261219).integers(
        len(left), size=(10000, len(left))
    )

    def rate(rows):
        x = np.array(
            [[r["whole_decode_tokens"], r["decode_s"]] for r in rows], dtype=np.float64
        )
        aggregate = x[samples].sum(1)
        return aggregate[:, 0] / aggregate[:, 1]

    ratios = rate(right) / rate(left)
    return dict(
        ratio=totals(right)["decode_tok_s"] / totals(left)["decode_tok_s"],
        ci95=np.quantile(ratios, [0.025, 0.975]).tolist(),
        resamples=len(samples),
    )


def compare(ref, rows):
    errors = []
    n = 0
    for a, b in zip(ref, rows, strict=True):
        for name, x, y, u, v in zip(
            a["names"],
            a["output_ids"],
            b["output_ids"],
            a["raw"],
            b["raw"],
            strict=True,
        ):
            n += 1
            stops = [r["meta"]["finish_reason"] for r in (u, v)]
            if x != y or stops[0] != stops[1]:
                i = next(
                    (i for i, (l, r) in enumerate(zip(x, y)) if l != r),
                    min(len(x), len(y)),
                )
                errors.append(
                    dict(
                        id=name,
                        batch=a["index"],
                        at=i,
                        ar=x[i : i + 8],
                        actual=y[i : i + 8],
                        lengths=[len(x), len(y)],
                        stop=stops,
                    )
                )
    return dict(exact=n - len(errors), total=n, differences=errors)


def summarize(data):
    report = {}
    for group, triplet in data.items():
        baseline, first, second = [triplet[m] for m in MODELS]
        summary = {key: totals(rows) for key, rows in triplet.items()}
        if group.startswith("B"):
            assert all(
                t["full_width_graph_batches"] > 0 and t["live_width_s"] > 0
                for t in summary.values()
            ), (group, summary)
        entry = dict(
            metrics=summary,
            stage1_ar=paired(baseline, first),
            stage2_ar=paired(baseline, second),
            stage2_stage1=paired(first, second),
        )
        if group.endswith("/greedy"):
            entry["parity"] = {
                key: compare(baseline, triplet[key]) for key in ("epoch1", "onpolicy")
            }
        report[group] = entry
    return report


def evaluate(dest, gpu):
    src = provenance()
    first = protected()
    second = read(ROOT / "evidence/stage2-export.json")
    assert hashes(STAGE2) == second["published"]
    dest.mkdir(parents=True, exist_ok=False)
    tok = tokenizer()
    cases, mt = plan(tok)
    save(
        dest / "plan.json",
        dict(
            cases=cases,
            mt=mt,
            primary="suite48/sampling",
            source=src,
            driver=revision(Path(__file__).parent),
        ),
    )
    data = defaultdict(lambda: defaultdict(list))
    histories = {}
    uuid = host = None
    for key, model in MODELS.items():
        folder = dest / key
        if uuid is not None:
            # Let the previous service's utilization sample expire before admission.
            time.sleep(4)
        with server(
            folder,
            gpu,
            "dflash2" if model else "ar",
            model,
            bs=16,
            context=8192,
            capacity=98304,
            expected=uuid,
        ) as (run, device):
            assert host in (None, device["host"])
            host, uuid = device["host"], device["uuid"]
            for width in WIDTHS:
                for sample in (False, True):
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
    assert protected() == first and hashes(STAGE2) == second["published"]
    save(
        dest / "comparison.json",
        dict(
            host=host,
            uuid=uuid,
            source=src,
            groups=summary,
            stage1=first["weights"],
            stage2=second["weights"],
            primary=summary["suite48/sampling"]["stage2_stage1"],
        ),
    )
    print("Primary", summary["suite48/sampling"]["stage2_stage1"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("gpu", type=int)
    a = p.parse_args()
    evaluate(a.dest, a.gpu)
