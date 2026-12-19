"""Dory Gate 4, including independent uninterrupted and resumed eight-step runs."""

import argparse
import json
from pathlib import Path
import random
import shutil

from common import ROOT, hashes, read, save, provenance, sha, tokenizer, prompt
from cache import Writer
from launch import training
from preflight import export
from service import server


def cache(dest):
    tok = tokenizer()
    head = prompt(
        tok,
        [dict(role="user", content="List some fruits and count how many there are.")],
    )
    words = tok.encode(" apple orange pear banana mango", add_special_tokens=False)
    end = tok.encode("</think>\nFive fruits.<|im_end|>", add_special_tokens=False)
    assert end[-1] == 11
    w = Writer(dest)
    indices = list(range(512))
    random.Random(42).shuffle(indices)
    for split, n in [("train", 512), ("val", 16)]:
        for i in range(n):
            length = 8192 if split == "train" and i in indices[:16] else 640
            body = length - len(head) - len(end)
            ids = head + (words * ((body // len(words)) + 1))[:body] + end
            w.add(split, i, ids, [0] * len(head) + [1] * (length - len(head)))
    report = w.publish(smoke=True)
    assert report["train"]["longest"] == 8192
    return report


def check_files(folder):
    meta = read(folder / "complete.json")
    assert meta["model_file_sha256"] == sha(folder / "model.pt")
    assert meta["canonical_sha256"] == hashes(folder / "canonical")
    assert meta["profiles"] == hashes(folder / "profiles")
    assert len(meta["profiles"]) == meta["recipe"]["world_size"]
    assert len(meta["ranks_sha256"]) == meta["recipe"]["world_size"]
    for rank, digest in enumerate(meta["ranks_sha256"]):
        assert sha(folder / f"rank{rank}.pt") == digest
    return meta


def compare(a, b):
    import torch
    import numpy as np

    def same(x, y):
        assert type(x) is type(y)
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for k in x:
                same(x[k], y[k])
        elif isinstance(x, (list, tuple)):
            assert len(x) == len(y)
            for v, w in zip(x, y):
                same(v, w)
        elif isinstance(x, np.ndarray):
            assert np.array_equal(x, y)
        elif isinstance(x, torch.Tensor):
            assert torch.equal(x, y), (x.shape, x.dtype)
        else:
            assert x == y

    ma, mb = map(check_files, (a, b))
    for rank in range(ma["recipe"]["world_size"]):

        def batches(root):
            return (root / f"batches-{rank}.jsonl").read_text().splitlines()

        assert (
            batches(a.parent) == batches(b.parent)[2 * ma["recipe"]["accumulation"] :]
        )
    print(
        "Post-resume sample IDs, input IDs, masks and raw target features match",
        flush=True,
    )
    for field in (
        "step",
        "consumed_samples",
        "epoch_cursor",
        "step_in_epoch",
        "weight_tensor_sha256",
    ):
        same(ma[field], mb[field])
    for rank in range(ma["recipe"]["world_size"]):
        x, y = [
            torch.load(base / f"rank{rank}.pt", map_location="cpu", weights_only=False)
            for base in (a, b)
        ]
        assert set(x) == {"optimizer", "rng"}
        same(x, y)
        del x, y

    def trace(run):
        return [
            (r["step"], r["consumed_samples"], r["learning_rate"], r["metrics"])
            for r in map(json.loads, (run / "training.jsonl").read_text().splitlines())
        ]

    same(trace(a.parent), trace(b.parent)[2:])
    same(
        read(a.parent / "validation-step-8.json"),
        read(b.parent / "validation-step-8.json"),
    )
    return ma["weight_tensor_sha256"]


def reload_model(path, folder, inputs, gpu, uuid):
    with server(folder, gpu, "dflash2", path, expected=uuid) as (run, _):
        rows = {}
        for key in ("short", "1025", "2049"):
            for sample in (False, True):
                out = run([inputs[key]], 24, sample)[0]
                assert out["output_ids"] and out["meta"]["spec_verify_ct"] > 0
                rows[f"{key}-{sample}"] = out
    save(folder / "reload.json", dict(rows=rows, inputs=inputs))


def backup(src, dst):
    check_files(src)
    assert not dst.exists()
    shutil.copytree(src, dst)
    expected = hashes(src)
    assert hashes(dst) == expected
    save(dst.with_suffix(".sha256.json"), expected)


def main(a):
    base = a.dest
    base.mkdir(parents=True, exist_ok=False)
    data = base / "data"
    sizes = cache(data)
    gpu = a.gpus[0]
    target = read(a.target / "target.json")
    assert not read(a.service / "report.json")["diffs"]
    src = provenance()

    def smoke(key, stage, end, *extra):
        folder = base / key
        training(
            folder,
            stage,
            a.gpus,
            data,
            a.batch,
            a.chunk,
            ["--stop-after", end, "--quick-val", 16, *extra],
        )
        outcome = read(folder / "outcome.json")
        assert (
            outcome["smoke"]
            and outcome["step"] == end
            and not outcome["stopped_by_signal"]
            and outcome["consumed_samples"] == end * 64
        )
        return folder / f"step-{end:07d}"

    start = smoke("first", 1, 2)
    resumed = smoke("resume", 1, 8, "--resume", start)
    continuous = smoke("continuous", 1, 8)
    digest = compare(resumed, continuous)
    seed = ROOT / "seed-checkpoints" / ("smoke-" + base.name)
    backup(resumed, seed)
    warm = smoke("warm", 2, 1, "--init-checkpoint", seed)
    assert read(warm.parent / "init-check.json")["weight_tensor_sha256"] == digest
    assert hashes(seed) == read(seed.with_suffix(".sha256.json"))
    dest = base / "export"
    weights = export(resumed / "canonical", dest)
    reload_model(
        dest, base / "reload", read(a.target / "inputs.json"), gpu, target["uuid"]
    )
    assert weights == hashes(dest)
    save(
        base / "report.json",
        dict(
            layout=[len(a.gpus), a.batch, a.chunk],
            source=src,
            exact_resume=True,
            warm=True,
            weights=digest,
            export=weights,
            sizes=sizes,
            target=str(a.target),
            service=str(a.service),
        ),
    )
    print("Gate 4 passed", base, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    p.add_argument("service", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--batch", type=int, default=2)
    main(p.parse_args())
