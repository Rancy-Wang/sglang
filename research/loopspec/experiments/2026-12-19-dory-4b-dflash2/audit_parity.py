"""Replay measured greedy disagreements with native target logprobs, outside timing."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
from threading import Barrier
import time

# The audit script may be newer than the measured runtime. Use its original
# launcher, models, and checkpoints, and verify provenance before issuing work.
if os.environ.get("D2_TASK"):
    sys.path.insert(0, os.environ["D2_TASK"])

from common import ROOT, STAGE2, hashes, provenance, read, revision, save, sha
from eval_compare import MODELS, compare
from export_dory import protected
from service import bench, server


def observe(reply, recorded, pos, pair):
    out = reply["output_ids"]
    meta = reply["meta_info"]
    assert not meta.get("num_retractions", 0)
    assert len(out) == meta["completion_tokens"]
    result = dict(prefix=out[:pos] == recorded[:pos], replay=out[pos : pos + 1])
    result["matched"] = result["prefix"] and result["replay"] == recorded[pos : pos + 1]
    if pos >= len(out):
        return result
    top = meta["output_top_logprobs"][pos]
    scores = {idx: value for value, idx, *_ in top}
    emitted = meta["output_token_logprobs"][pos]
    assert emitted[1] == out[pos]
    result.update(
        top=top[:2],
        winner=abs(emitted[0] - max(scores.values())) < 1e-5,
        scores=[scores.get(idx) for idx in pair],
    )
    return result


def replay(url, row):
    ids = row["input_ids"]
    start = Barrier(len(ids))
    assert row["sampling_params"]["temperature"] == 0

    def request(prompt):
        payload = dict(
            input_ids=prompt,
            sampling_params=row["sampling_params"],
            return_logprob=True,
            logprob_start_len=-1,
            top_logprobs_num=8,
            return_output_ids=True,
        )
        start.wait(timeout=30)
        with bench.http(url, "/generate", payload) as response:
            return json.load(response)

    with ThreadPoolExecutor(max_workers=len(ids)) as workers:
        return list(workers.map(request, ids))


def cases(base, summary):
    def load(method):
        with (base / method / "batches.jsonl").open() as f:
            return [r for r in map(json.loads, f) if r["group"].endswith("/greedy")]

    batches = []
    for triple in zip(*map(load, MODELS), strict=True):
        ref = triple[0]
        group, index = ref["group"], ref["index"]
        probes = []
        for row in triple[1:]:
            for k in (
                "input_ids",
                "names",
                "group",
                "index",
                "sampling_params",
                "uuid",
            ):
                assert row[k] == ref[k]
            for d in compare([ref], [row])["differences"]:
                lane = ref["names"].index(d["id"])
                pair = d["ar"][:1] + d["actual"][:1]
                probes.append(
                    dict(
                        group=group,
                        batch=index,
                        lane=lane,
                        other=row["method"],
                        name=d["id"],
                        pos=d["at"],
                        pair=pair,
                    )
                )
        if probes:
            batches.append((dict(zip(MODELS, triple, strict=True)), probes))
    expected = sum(
        len(p["differences"])
        for g in summary["groups"].values()
        for p in g.get("parity", {}).values()
    )
    assert sum(len(probes) for _, probes in batches) == expected > 0
    return batches


def audit(base, dest, gpu):
    report = read(base / "comparison.json")
    assert provenance() == report["source"]
    assert protected()["weights"] == report["stage1"]
    second = read(ROOT / "evidence/stage2-export.json")
    assert (
        hashes(STAGE2) == second["published"] and second["weights"] == report["stage2"]
    )
    batches = cases(base, report)
    dest.mkdir(parents=True, exist_ok=False)
    source = dict(
        runtime=report["source"],
        audit=revision(Path(__file__).parent),
        uuid=report["uuid"],
        comparison=sha(base / "comparison.json"),
    )
    save(dest / "source.json", source)
    for method, draft in MODELS.items():
        folder = dest / method
        if draft:
            time.sleep(4)
        with server(
            folder,
            gpu,
            "dflash2" if draft else "ar",
            draft,
            bs=16,
            context=8192,
            capacity=98304,
            expected=report["uuid"],
        ) as (_, device):
            assert device["host"] == report["host"]
            port = read(folder / "server.json")["info"]["port"]
            with (folder / "observations.jsonl").open("x") as log:
                for rows, probes in batches:
                    todo = [
                        p
                        for p in probes
                        if method in ("ar", p["other"]) and len(p["pair"]) == 2
                    ]
                    if not todo:
                        continue
                    row = rows[method]
                    replies = replay(f"http://127.0.0.1:{port}", row)
                    for p in todo:
                        lane = p["lane"]
                        p[method] = observe(
                            replies[lane], row["output_ids"][lane], p["pos"], p["pair"]
                        )
                        print(json.dumps(p), file=log, flush=True)
                    print(method, row["group"], row["index"], len(todo), flush=True)
    save(dest / "probes.json", [p for _, probes in batches for p in probes])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("gpu", type=int)
    args = parser.parse_args()
    audit(args.base, args.dest, args.gpu)
