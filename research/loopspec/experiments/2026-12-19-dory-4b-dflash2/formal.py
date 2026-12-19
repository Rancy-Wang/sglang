"""Revalidate prerequisites against the exact data and runtime before torchrun."""

import argparse
from collections import Counter
import json
import netrc
import os
from pathlib import Path
import subprocess

from common import (
    HERE,
    ROOT,
    LEGACY_DATA_DIR,
    PROJECT,
    TAPS,
    MASK,
    TokenCache,
    provenance,
    read,
    save,
    sha,
)
from build_onpolicy_cache import POOLS, QUOTAS, ONPOLICY, pool, PARAMS
from cache import verify
from launch import training
from export_dory import SEED, protected
from preflight import target_view


def unchanged(sha0, paths):
    repo = Path(os.environ["D2_REPO"])
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "diff",
            "--exit-code",
            "--quiet",
            sha0,
            "HEAD",
            "--",
            "python/sglang/srt",
            *[str((HERE / f).relative_to(repo)) for f in paths],
        ],
        check=True,
    )


def gate_checks(gate, source):
    g4 = read(gate / "report.json")
    target = Path(g4["target"])
    service = Path(g4["service"])
    g1 = read(target / "target.json")
    g3 = read(service / "report.json")
    for r in (g1, g3, g4["source"]):
        assert (
            r["specforge_sha"] == source["specforge_sha"]
            and r["versions"] == source["versions"]
        )
    unchanged(g1["sglang_sha"], ["capture_worker.py", "dory-4b-dflash2.json"])
    unchanged(
        g3["sglang_sha"],
        ["service.py", "gate_sampling.py", "audit_server.py", "gate_service.py"],
    )
    unchanged(
        g4["source"]["sglang_sha"],
        [
            "common.py",
            "capture.py",
            "capture_worker.py",
            "train_epoch.py",
            "train_anneal.py",
            "wandb_tracking.py",
            "gate_train.py",
            "launch.py",
            "preflight.py",
            "convert.py",
        ],
    )
    cpu = read(target / "cpu.json")
    assert cpu["relative_l2"] < 0.004 and cpu["mask"] == MASK
    proof = read(target / "capture/evidence.json")
    assert (
        proof["hook_exact"]
        and proof["logits_unchanged"]
        and proof["heads_equal"]
        and proof["taps"] == TAPS
    )
    assert not g3["diffs"] and g3["uuid"] == g1["uuid"]
    for mode in ("graph", "eager"):
        for k in (
            "short",
            "1020",
            "1023",
            "1024",
            "1025",
            "2044",
            "2047",
            "2048",
            "2049",
            "sample",
            "sample-short",
        ):
            assert g3["cycles"][mode + "/" + k]
        for n in (0, 3, 7):
            assert g3["cycles"][f"{mode}/force{n}"][0] == n
    for key in ("ar", "graph", "eager", "lcs", "loopspec", "sampling"):
        assert read(service / key / "exit.json")["contested"] is None
    sampler = read(service / "sampling/evidence.json")
    assert (
        sampler["real"]["samples"] == sampler["synthetic"]["samples"] == 16384
        and sampler["replay"] >= 3
    )
    assert g4["exact_resume"] and g4["warm"] and (gate / "reload/reload.json").exists()
    for name in ("first", "resume", "continuous", "warm"):
        assert read(gate / name / "exit.json")["rc"] == 0
    return g4


def audit(stage, pools=POOLS, legacy=LEGACY_DATA_DIR, onpolicy=ONPOLICY):
    frozen = read(pools / "reserved.json")
    for filename, digest in frozen["files"].items():
        assert sha(pools / filename) == digest, filename
    sizes = {}
    planned = {}
    for key, path in [("epoch1", legacy), ("onpolicy", onpolicy)][:stage]:
        sizes[key] = verify(path)
        meta = read(path / "manifest.json")["metadata"]
        assert (
            not meta["smoke"]
            and not meta["prefill_supervised"]
            and meta["reservations"] == sha(pools / "reserved.json")
        )
        for split in ("train", "val"):
            ids = set(map(int, TokenCache(path, split).index[:, 2]))
            part = (
                "train" if split == "train" else ("val1" if key == "epoch1" else "val2")
            )
            planned[key, part] = ids
    counts = Counter()
    expected = {}
    pool_groups = set()
    for split, quotas in QUOTAS.items():
        part = "train" if split == "train" else "val2"
        for d, n in quotas.items():
            for row in pool(split, d, pools):
                k = row["prompt_id"]
                assert (
                    k not in expected
                    and row["group"] not in pool_groups
                    and MASK not in row["prompt_ids"]
                )
                assert row["split"] == split and row["domain"] == d
                expected[k] = (part, row["group"])
                pool_groups.add(row["group"])
                if stage == 2 and k in planned["onpolicy", part]:
                    counts[split + "/" + d] += 1
            if stage == 2:
                assert counts[split + "/" + d] == n
    users = {}
    groups = {}
    with (pools / "groups.jsonl").open() as f:
        for line in f:
            i, g, part, keys = json.loads(line)
            if g:
                assert groups.setdefault(g, part) == part
            for u in keys:
                assert users.setdefault(u, part) == part
            if i in expected:
                assert expected.pop(i) == (part, g)
            for (_, wanted), ids in planned.items():
                if i in ids:
                    assert part == wanted
                    ids.remove(i)
    assert not expected and not any(planned.values())
    if stage == 2:
        assert (
            sizes["onpolicy"]["train"]["rows"] == 100000
            and sizes["onpolicy"]["val"]["rows"] == 1024
        )
        assert meta["contract"]["sampling"] == PARAMS
        for f, h in meta["files"].items():
            assert sha(f) == h
    return dict(
        sizes=sizes,
        selected=counts,
        heldout_users_in_training=0,
        heldout_groups_in_training=0,
        benchmarks=frozen["eval"],
        excluded=frozen["raw"],
        frozen=sha(pools / "reserved.json"),
    )


def main(a):
    import wandb

    assert (
        netrc.netrc(os.environ["NETRC"]).authenticators("api.wandb.ai")
        and wandb.Api(timeout=20).viewer.id
    )
    source = provenance()
    target_view()
    g4 = gate_checks(a.gate, source)
    n, batch, chunk = g4["layout"]
    assert n == len(a.gpus)
    stage = a.stage
    run = ROOT / "checkpoints" / a.name
    assert run.parent == ROOT / "checkpoints" and not run.exists()
    evidence = ROOT / "evidence" / a.name
    evidence.mkdir(exist_ok=False)
    data = LEGACY_DATA_DIR if stage == 1 else ONPOLICY
    audit_report = audit(stage)
    save(evidence / "audit.json", audit_report)
    print(audit_report, flush=True)
    proof = dict(
        stage=stage,
        source=source,
        layout=g4["layout"],
        gate=str(a.gate),
        gate_sha=sha(a.gate / "report.json"),
        manifest=sha(data / "manifest.json"),
        audit=sha(evidence / "audit.json"),
    )
    args = [
        "--wandb-mode",
        "online",
        "--wandb-project",
        PROJECT,
        "--wandb-name",
        a.name,
    ]
    if stage == 2:
        seed = protected()
        proof.update(
            seed=sha(SEED / "complete.json"),
            legacy=sha(LEGACY_DATA_DIR / "manifest.json"),
        )
        args += ["--legacy-val", LEGACY_DATA_DIR]
        warm = evidence / "warm"
        training(
            warm,
            2,
            a.gpus,
            data,
            batch,
            chunk,
            ["--init-checkpoint", SEED, "--stop-after", 1, "--quick-val", 16],
        )
        state = read(warm / "init-check.json")
        assert state["passed"] and state["weight_tensor_sha256"] == seed["weights"]
        assert read(warm / "outcome.json")["step"] == 1
        proof["warm_start"] = state
        protected()
        if not a.resume:
            args += ["--init-checkpoint", SEED]
    if a.resume:
        args += ["--resume", a.resume]
    proof["passed"] = True
    save(evidence / "gates.json", proof)
    training(
        run,
        stage,
        a.gpus,
        data,
        batch,
        chunk,
        [*args, "--formal-gates", evidence / "gates.json"],
    )
    outcome = read(run / "outcome.json")
    assert (
        outcome["full_epoch"]
        and not outcome["smoke"]
        and not outcome["stopped_by_signal"]
    )
    if stage == 2:
        assert outcome["step"] == 4689 and outcome["consumed_samples"] == 300000
        protected()
    print("Training finished", run, outcome, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", type=int, choices=(1, 2))
    p.add_argument("gate", type=Path)
    p.add_argument("name")
    p.add_argument("--gpus", type=int, nargs="+", required=True)
    p.add_argument("--resume", type=Path)
    main(p.parse_args())
