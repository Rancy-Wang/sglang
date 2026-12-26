"""Run after release only. Measure actual same-UUID residency on a fresh TP1 process."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from capture import load, run
from common import BOS, ROOT, provenance, read, save
from service import admit, free_port, released


def worker(storage, dest):
    import torch

    released()
    source = provenance()
    port = free_port()
    nccl = free_port()
    assert nccl != port
    bench, model = load(0, 1, storage, 2, port, nccl, probe=True)
    alloc = torch.cuda.memory_allocated()
    parameter_bytes = sum(t.nbytes for t in model.parameters())
    buffers = sum(t.nbytes for t in model.buffers())
    cases = {}
    for r in (3, 4, 5):
        ids = [BOS] + list(range(1, 8192))
        scores, features = run(bench, model, ids, r)
        assert features.shape == (8192, 9216)
        cases[str(r)] = {
            "top1": int(scores.argmax()),
            "logits": scores.float().flatten().tolist(),
            "sample": features[-1].float().tolist(),
        }
    save(
        dest / f"{storage}.json",
        {
            "source": source,
            "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
            "parameters": parameter_bytes,
            "buffers": buffers,
            "allocated_with_kv": alloc,
            "cases": cases,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
        },
    )


def compare(a, b):
    import numpy as np

    assert a["uuid"] == b["uuid"] and a["source"] == b["source"]
    assert set(a["cases"]) == set(b["cases"]) == {"3", "4", "5"}
    rows = {}
    for r, ref in a["cases"].items():
        other = b["cases"][r]
        row = {"top1_equal": ref["top1"] == other["top1"]}
        for field in ("logits", "sample"):
            x, y = np.asarray(ref[field]), np.asarray(other[field])
            assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all()
            row[field + "_rel_l2"] = float(
                np.linalg.norm(x - y) / max(np.linalg.norm(x), 1e-20)
            )
        rows[r] = row
    return {
        "source": a["source"],
        "uuid": a["uuid"],
        "cases": rows,
        "bf16_bytes": a["parameters"] + a["buffers"],
        "packed_bytes": b["parameters"] + b["buffers"],
        "bf16_reserved": a["peak_reserved"],
        "packed_reserved": b["peak_reserved"],
        "exact": all(
            x["top1_equal"] and x["logits_rel_l2"] == x["sample_rel_l2"] == 0
            for x in rows.values()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--worker", choices=["bf16", "w4a16"])
    a = p.parse_args()
    released()
    path = a.folder.resolve()
    assert path.is_relative_to(ROOT / "evidence")
    if a.worker:
        worker(a.worker, path)
    else:
        path.mkdir(parents=True, exist_ok=False)
        for storage in ("bf16", "w4a16"):
            with (
                admit(path / storage, [a.gpu], free_port()) as ids,
                (path / f"{storage}.log").open("x") as log,
            ):
                subprocess.run(
                    [sys.executable, "-u", __file__, str(path), "--worker", storage],
                    check=True,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=ids[0]),
                )
        save(
            path / "comparison.json",
            compare(read(path / "bf16.json"), read(path / "w4a16.json")),
        )
