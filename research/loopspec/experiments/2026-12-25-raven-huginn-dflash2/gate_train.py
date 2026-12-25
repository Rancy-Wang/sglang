"""8-GPU max-length smoke + exact 2->8 resume gate + warm-start + reload for Raven/Huginn."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import socket

from cache import Writer, verify, verify_stage1
from common import (
    HERE,
    ROOT,
    get_spec,
    hashes,
    provenance,
    read,
    save,
    serialize_prompt,
    sha,
    tokenizer,
)
from launch import inventory, training
from preflight import export


def make_smoke_cache(model_key, dest):
    spec = get_spec(model_key)
    tok = tokenizer(model_key)
    head = serialize_prompt(
        model_key,
        tok,
        [dict(role="user", content="List some fruits and count how many there are.")],
    )
    words = tok.encode(" apple orange pear banana mango", add_special_tokens=False)
    end_text = "Five fruits.<|eot_id|>" if model_key == "raven" else "Five fruits.<|end_turn|>"
    end = tok.encode(end_text, add_special_tokens=False)
    max_len = spec["max_length"]
    w = Writer(
        dest,
        vocab_size=spec["vocab_size"],
        max_length=max_len,
        mask_token_id=spec["mask_token_id"],
        tokenizer_sha=sha(spec["target"] / "tokenizer.json"),
    )
    indices = list(range(512))
    random.Random(42).shuffle(indices)
    for split, n in (("train", 512), ("val", 16)):
        for i in range(n):
            length = max_len if (split == "train" and i in indices[:16]) else 640
            body = length - len(head) - len(end)
            ids = head + (words * ((body // len(words)) + 1))[:body] + end
            w.add(split, i, ids, [0] * len(head) + [1] * (length - len(head)))
    report = w.publish(smoke=True, model_key=model_key)
    assert report["train"]["longest"] == max_len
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
    import numpy as np
    import torch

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

        assert batches(a.parent) == batches(b.parent)[2 * ma["recipe"]["accumulation"] :]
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


def backup(src, dst):
    check_files(src)
    assert not dst.exists()
    shutil.copytree(src, dst)
    expected = hashes(src)
    assert hashes(dst) == expected
    save(dst.with_suffix(".sha256.json"), expected)


def interrupted_reload(base, uuid):
    """Allow only a contested, unfinished reload of this H1 run."""
    assert base == ROOT / "checkpoints/smoke-huginn-s1" and base.resolve() == base
    folder = base / "reload"
    for path in (
        ROOT / "checkpoints/huginn-stage1-e1",
        ROOT / "checkpoints/huginn-stage1",
        ROOT / "evidence/formal-gates-huginn-s1.json",
        base / "report.json",
        folder / "reload.json",
    ):
        if os.path.lexists(path):
            raise FileExistsError(path)
    assert not folder.is_symlink()
    result = read(folder / "exit.json")
    reason = result["contested"]
    assert result["rc"] != 0 and reason["uuid"] == uuid and reason["contested"]
    archive = base / f"reload-contested-{reason['service']}"
    if os.path.lexists(archive):
        raise FileExistsError(archive)
    return archive


def checked_export(path, expected):
    weights = hashes(path)
    digest = hashlib.sha256(json.dumps(weights, sort_keys=True).encode()).hexdigest()
    if not weights or digest != expected:
        raise ValueError("Export differs from the independent CPU audit")
    return weights


def publish_once(path, report):
    # A competing launcher must never lose its report to a replace().
    tmp = path.with_suffix(f".{os.getpid()}.new")
    save(tmp, report)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["raven", "huginn"], required=True)
    p.add_argument("--target-gate", type=Path, required=True)
    p.add_argument("--dest", type=Path, required=True)
    p.add_argument("--data-manifest", type=Path, required=True)
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--chunk", type=int, default=256)
    p.add_argument("--resume-reload", metavar="AUDITED_EXPORT_SHA256")
    p.add_argument("--check-only", action="store_true", help="Audit recovery without GPU or writes")
    a = p.parse_args()
    if not __debug__:
        p.error("Gate checks require Python assertions")

    base = a.dest
    recover = a.resume_reload is not None
    if a.check_only and not recover:
        p.error("--check-only requires --resume-reload")
    data = base / "data"
    gpu = a.gpus[0]
    gate = read(a.target_gate / "gate-target.json")
    assert gate["passed"] is True and gate["model_key"] == a.model_key
    if recover:
        assert socket.gethostname().split(".")[0] == "a11"
        assert (a.model_key, a.batch, a.chunk) == ("huginn", 1, 256)
        assert a.target_gate == ROOT / "evidence/gate-target-huginn"
        assert a.data_manifest == ROOT / "datasets/huginn-stage1-4096/manifest.json"
        archive = interrupted_reload(base, gate["uuid"])
        sizes = verify(data)
        assert sizes["train"]["longest"] == 4096
        assert (sizes["train"]["rows"], sizes["val"]["rows"]) == (512, 16)
    else:
        base.mkdir(parents=True, exist_ok=False)
        sizes = make_smoke_cache(a.model_key, data)
    src = provenance()
    assert gate["source"] == src and gate["preflight"] and gate["reload"]["passed"]
    assert a.gpus == list(range(8)) and a.data_manifest.name == "manifest.json"
    formal_sizes = verify_stage1(a.data_manifest.parent, a.model_key)
    manifest = sha(a.data_manifest)
    peaks = {}
    result_uuids = []

    def smoke(key, stage, end, *extra):
        folder = base / key
        checkpoint = folder / f"step-{end:07d}"
        if recover:
            recipe = read(folder / "recipe.json")
            meta = read(checkpoint / "complete.json")
            assert recipe == meta["recipe"] and recipe["source"] == src
            assert meta["step"] == end and meta["consumed_samples"] == end * 64
            assert recipe["smoke"] and recipe["model_key"] == a.model_key
            assert (
                recipe["stage"], recipe["world_size"], recipe["batch_size"],
                recipe["chunk_size"], recipe["accumulation"],
            ) == (stage, 8, 1, 256, 8)
            assert recipe["data_manifest_sha256"] == sha(data / "manifest.json")
            assert recipe["training_script_sha256"] == sha(HERE / "train_anneal.py")
        else:
            training(
                a.model_key, folder, stage, a.gpus, data, a.batch, a.chunk,
                ["--stop-after", end, "--quick-val", 16, "--keep-last", 0, *extra],
            )
        outcome = read(folder / "outcome.json")
        result = read(folder / "exit.json")
        assert result["rc"] == 0 and result["uuids"][0] == gate["uuid"]
        assert set(result["uuids"]) == set(result["peak_mib"]) and len(result["peak_mib"]) == 8
        if not result_uuids:
            result_uuids.extend(result["uuids"])
        assert result_uuids == result["uuids"]
        peaks[key] = max(result["peak_mib"].values())
        print("peak MiB", key, peaks[key], flush=True)
        assert min(result["peak_mib"].values()) > 0 and peaks[key] < 72 * 1024, peaks
        assert (
            outcome["smoke"]
            and outcome["step"] == end
            and not outcome["stopped_by_signal"]
            and outcome["consumed_samples"] == end * 64
        )
        return checkpoint

    start = smoke("first", 1, 2)
    check_files(start)
    resumed = smoke("resume", 1, 8, "--resume", start)
    assert read(resumed.parent / "resume-check.json")["passed"]
    continuous = smoke("continuous", 1, 8)
    digest = compare(resumed, continuous)
    seed = ROOT / "seed-checkpoints" / f"smoke-{a.model_key}-{base.name}"
    if recover:
        assert read(seed / "complete.json") == read(resumed / "complete.json")
    else:
        backup(resumed, seed)
    warm = smoke("warm", 2, 1, "--init-checkpoint", seed)
    check_files(warm)
    init = read(warm.parent / "init-check.json")
    assert init["passed"] and init["weight_tensor_sha256"] == digest
    assert hashes(seed) == read(seed.with_suffix(".sha256.json"))
    dest = base / "export"
    if recover:
        weights = checked_export(dest, a.resume_reload)
        assert archive == interrupted_reload(base, gate["uuid"])
        if a.check_only:
            print("CPU recovery audit passed. Real reload still required.", flush=True)
            return
    else:
        weights = export(a.model_key, resumed / "canonical", dest)

    from gate_target import reload_model

    if recover:
        assert [inventory(i)["uuid"] for i in a.gpus] == result_uuids
        assert archive == interrupted_reload(base, gate["uuid"])
        (base / "reload").rename(archive)
    reload_model(
        a.model_key,
        dest,
        base / "reload",
        read(a.target_gate / "preflight/inputs.json"),
        gpu,
        expected_uuid=gate["uuid"],
    )
    assert weights == hashes(dest)
    assert sha(a.data_manifest) == manifest and provenance() == src
    report = dict(
        model_key=a.model_key,
        stage=1,
        layout=[len(a.gpus), a.batch, a.chunk],
        source=src,
        manifest=manifest,
        formal_sizes=formal_sizes,
        peak_mib=peaks,
        uuids=result_uuids,
        exact_resume=True,
        warm=True,
        weights=digest,
        export=weights,
        sizes=sizes,
        target_gate=str(a.target_gate),
        passed=True,
    )
    if recover:
        report["recovery_driver_sha256"] = sha(Path(__file__))
    publish = publish_once if recover else save
    publish(base / "report.json", report)
    publish(ROOT / f"evidence/formal-gates-{a.model_key}-s1.json", report)
    print("gate_train PASSED", a.model_key, base, flush=True)


if __name__ == "__main__":
    main()
