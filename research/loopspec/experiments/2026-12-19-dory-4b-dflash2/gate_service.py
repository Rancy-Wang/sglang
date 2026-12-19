"""Real graph/eager A/B checks. Any wrong token, stop, or cursor fails the gate."""

import argparse
import json
from pathlib import Path
import sys

from common import HERE, provenance, read, save
from service import server
from gate_target import checked


def validate_cycles(folder, name, base, force, sampling, graph):
    rows = [
        r
        for r in map(json.loads, (folder / "cycles.jsonl").read_text().splitlines())
        if r["case"] == name
    ]
    assert rows and len({r["head_ptr"] for r in rows}) == 1
    if force is not None:
        assert rows[0]["a"] == [force] and len(rows) > 1, rows[0]
    pos = base
    for i, row in enumerate(rows):
        assert row["prefix"] == [pos] and row["positions"] == [
            list(range(pos, pos + 8))
        ]
        assert row["target_graph"] == row["draft_graph"] == graph, row
        assert row["sampler"] == ("_SelectorDraftSampler" if graph else "NoneType")
        assert row["q_checked"] == sampling
        if i:
            assert row["block"][0][0] == rows[i - 1]["bonus"][0]
        pos += row["commit"][0]
    return [r["a"][0] for r in rows]


def main(root, dest, gpu):
    import torch

    dest.mkdir(parents=True, exist_ok=False)
    inputs = read(root / "inputs.json")
    uuid = read(root / "target.json")["uuid"]
    reference = {}
    diffs = []
    summary = {}

    def compare(key, gold, res):
        a, b = gold["output_ids"], res["output_ids"]
        if a != b or gold["meta"]["finish_reason"] != res["meta"]["finish_reason"]:
            at = next(
                (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
            )
            diffs.append(
                dict(
                    key=key,
                    at=at,
                    gold=a,
                    actual=b,
                    expected_stop=gold["meta"]["finish_reason"],
                    actual_stop=res["meta"]["finish_reason"],
                )
            )
            save(dest / "differences.json", diffs)

    with server(dest / "ar", gpu, "ar", expected=uuid) as (run, _):
        for name, ids in inputs.items():
            reference[name] = run([ids], 24)[0]
        save(dest / "ar.json", reference)
    for mode in ("graph", "eager"):
        folder = dest / mode
        with server(
            folder, gpu, "dflash2", root / "smoke", mode=mode, audit=True, expected=uuid
        ) as (run, _):

            def request(key, name, force=None, sample=False):
                ids = inputs[name]
                capture = key in ("short", "1025", "2049")
                case = dict(
                    name=key,
                    force=force,
                    length=len(ids),
                    capture=capture,
                    ar=reference[name]["output_ids"],
                )
                save(folder / "probe.json", case)
                rec = run([ids], 24, sample)[0]
                (folder / "probe.json").unlink()
                save(folder / (key + ".json"), rec)
                if not sample:
                    compare(mode + "/" + key, reference[name], rec)
                if capture:
                    a, b = (
                        torch.load(
                            base / (name + ".pt"), map_location="cpu", weights_only=True
                        )
                        for base in (root / "capture", folder)
                    )
                    delta = (
                        (a.float() - b.float())
                        .abs()
                        .amax(0)
                        .view(5, 2560)
                        .amax(1)
                        .tolist()
                    )
                    print("tap max_abs", key, delta, flush=True)
                    assert torch.equal(a, b), delta
                summary[mode + "/" + key] = validate_cycles(
                    folder, key, len(ids), force, sample, mode == "graph"
                )

            for name in inputs:
                request(name, name)
            for n in (0, 3, 7):
                request("force" + str(n), "1020" if n != 7 else "2044", n)
            request("sample", "1025", sample=True)
            request("sample-short", "short", sample=True)
    for method in ("loopspec", "lcs"):
        with server(dest / method, gpu, method, expected=uuid) as (run, _):
            for name in ("short", "1025"):
                record = run([inputs[name]], 24)[0]
                save(dest / method / (name + ".json"), record)
                compare(method + "/" + name, reference[name], record)
    assert (
        checked(
            dest / "sampling",
            gpu,
            27460 + gpu * 20,
            [
                sys.executable,
                "-u",
                str(HERE / "gate_sampling.py"),
                str(dest / "sampling"),
                str(dest / "graph/sample.pt"),
            ],
        )
        == uuid
    )
    save(
        dest / "report.json",
        dict(uuid=uuid, cycles=summary, diffs=diffs, **provenance()),
    )
    if diffs:
        raise ValueError(("greedy differences", len(diffs)))
    print("Serving gates passed", uuid)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("gpu", type=int)
    a = p.parse_args()
    main(a.root, a.dest, a.gpu)
