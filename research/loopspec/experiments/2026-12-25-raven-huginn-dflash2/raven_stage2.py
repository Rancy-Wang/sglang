"""Fail closed at cache publication, eight-GPU smoke, formal training and export."""

import argparse
from collections import Counter
import math
import random
import shutil
import subprocess
import sys

import numpy as np

from cache import Writer, verify, verify_stage1
from common import HERE, ROOT, TokenCache, hashes, provenance, read, sha, tokenizer
from raven_prompts import (
    DATA,
    LEGACY,
    OUT,
    POOL,
    QUOTAS,
    SEED,
    SPEC,
    S1,
    leaks,
    lines,
    render,
    users,
)
from raven_rollout import assert_ready, buckets, quality, quota, saved, selected

TARGET = ROOT / "evidence/gate-target-raven-s2"
GATES = ROOT / "evidence/formal-gates-raven-s2.json"
SMOKE = ROOT / "checkpoints/smoke-raven-s2"
RUN = ROOT / "checkpoints/raven-stage2-e3"
GPUS = list(range(8))


def supervised_tokens(row):
    prompt, out = row["prompt_ids"], row["output_ids"]
    assert prompt[0] == 128000 and len(out) >= 32
    return prompt + out, [0] * len(prompt) + [1] * len(out)


def build():
    style = selected()
    plan = read(OUT / "contract.json")
    assert plan["source"] == provenance() and plan["style"] == style
    assert plan["probe"] == sha(OUT / "probe.json") and plan["pool"] == sha(
        POOL / "manifest.json"
    )
    completed = read(OUT / "complete.json")
    assert completed["contract"] == sha(OUT / "contract.json")
    tok, index = tokenizer("raven"), leaks()
    held = {s: set(map(int, TokenCache(LEGACY, s).index[:, 2])) for s in QUOTAS}
    reserved = {k for p in read(POOL / "probe.json") for k in p["group"]}
    prompts = {}
    n = len(plan["gpus"])
    for s, domains in QUOTAS.items():
        for d in domains:
            for k, p in enumerate(lines(buckets(s, d))):
                i = p["id"]
                assert p["domain"] == d and i not in prompts and i not in held["val"]
                assert (i in held["train"]) == (s == "train")
                assert {h.hex() for h in users(p["messages"])} <= set(p["group"])
                assert p["group"] and reserved.isdisjoint(p["group"])
                reserved.update(p["group"])
                prompts[i] = (s, d, k % n, p["messages"])
    seen = set()
    accepted = {s: [] for s in QUOTAS}
    reasons = Counter()
    for shard, uuid in enumerate(plan["uuids"]):
        folder = OUT / f"shard-{shard}"
        proof = read(folder / "complete.json")
        assert completed["shards"][shard] == sha(folder / "complete.json")
        assert proof["done"] and proof["uuid"] == uuid
        assert proof["files"] == {
            str(f.relative_to(folder)): sha(f) for f in saved(folder)
        }
        counts = Counter()
        for f in saved(folder):
            for r in lines(f):
                i = r["id"]
                assert i not in seen
                seen.add(i)
                s, d, j, msgs = prompts[i]
                assert (s, d, j, uuid, style) == (
                    r["split"],
                    r["domain"],
                    shard,
                    r["uuid"],
                    r["style"],
                )
                assert r["prompt_ids"] == render(tok, msgs, style)
                reason = quality(r["output_ids"], r["finish"], tok, index)
                assert reason == r["quality"]
                reasons[reason] += 1
                if reason != "ok":
                    continue
                assert all(not index.matches(m["content"]) for m in msgs)
                counts[s, d] += 1
                accepted[s].append(r)
        assert all(
            counts[s, d] == quota(total, shard, n)
            for s, q in QUOTAS.items()
            for d, total in q.items()
        )
        print("verified", shard, counts, reasons, flush=True)
    assert len(plan["uuids"]) == len(set(plan["uuids"])) == n > 0
    tmp = DATA.with_suffix(".partial")
    assert not DATA.exists() and not DATA.is_symlink()
    w = Writer(
        tmp,
        tokenizer_sha=sha(SPEC["target"] / "tokenizer.json"),
        **{k: SPEC[k] for k in ("vocab_size", "mask_token_id", "max_length")},
    )
    finish = {}
    for split, rows in accepted.items():
        assert Counter(r["domain"] for r in rows) == QUOTAS[split]
        finish[split] = dict(Counter(r["finish"] for r in rows))
        random.Random(20261225).shuffle(rows)
        for r in rows:
            w.add(split, r["id"], *supervised_tokens(r))
    sizes = w.publish(
        model_key="raven",
        stage=2,
        quotas=QUOTAS,
        finish=finish,
        reasons=dict(reasons),
        contract=sha(OUT / "contract.json"),
        rollout=sha(OUT / "complete.json"),
        legacy=sha(LEGACY / "manifest.json"),
        stage1_train_in_val=0,
        shared_users=0,
        eval_hits=0,
    )
    for split, rows in accepted.items():
        c = TokenCache(tmp, split)
        for (pos, length, i), r in zip(c.index, rows, strict=True):
            sl = slice(pos, pos + length)
            tokens, mask = supervised_tokens(r)
            assert (
                i == r["id"]
                and np.array_equal(c.tokens[sl], tokens)
                and np.array_equal(c.mask[sl], mask)
            )
    assert not DATA.exists() and not DATA.is_symlink()
    tmp.rename(DATA)
    print("cache", sizes, finish, sha(DATA / "manifest.json"), flush=True)


def protected():
    from gate_train import check_files

    assert_ready()
    subprocess.run(["sha256sum", "-c", ROOT / "evidence/protected.sha256"], check=True)
    assert hashes(SEED) == read(SEED.with_suffix(".sha256.json")) == read(S1)["seed"]
    m = check_files(SEED)
    assert (
        m["step"] == 13767
        and m["consumed_samples"] == 881041
        and not m["recipe"]["smoke"]
    )
    assert m["weight_tensor_sha256"] == read(S1)["weights"]
    return m["weight_tensor_sha256"]


def inputs():
    verify_stage1(LEGACY, "raven")
    sizes = verify(DATA)
    m = read(DATA / "manifest.json")
    meta = m["metadata"]
    assert (
        meta["quotas"] == QUOTAS and meta["stage"] == 2 and meta["model_key"] == "raven"
    )
    assert meta["shared_users"] == meta["stage1_train_in_val"] == meta["eval_hits"] == 0
    assert all(sizes[s]["rows"] == sum(QUOTAS[s].values()) for s in QUOTAS)
    assert (
        m["tokenizer"] == sha(SPEC["target"] / "tokenizer.json")
        and m["mask_token_id"] == 128002
    )
    assert meta["rollout"] == sha(OUT / "complete.json") and meta["contract"] == sha(
        OUT / "contract.json"
    )
    assert meta["legacy"] == sha(LEGACY / "manifest.json")
    return dict(
        model_key="raven",
        stage=2,
        source=provenance(),
        layout=[8, 2, 256],
        manifest=sha(DATA / "manifest.json"),
        legacy=meta["legacy"],
        seed=sha(SEED / "complete.json"),
        formal_sizes=sizes,
        seed_weights=protected(),
    )


def cards():
    from launch import inventory

    if shutil.disk_usage(ROOT).free < 128 * (1 << 30):
        raise OSError("Insufficient checkpoint space")
    return [inventory(i)["uuid"] for i in GPUS]


def gate():
    from gate_train import check_files, compare, publish_once
    from gate_target import reload_model
    from launch import training
    from preflight import export

    assert not GATES.exists()
    report = inputs()
    uuids = cards()
    if not TARGET.exists():
        subprocess.run(
            [
                sys.executable,
                "-u",
                HERE / "gate_target.py",
                "--model-key",
                "raven",
                "--gpu",
                "0",
                "--dest",
                TARGET,
            ],
            check=True,
        )
    g = read(TARGET / "gate-target.json")
    assert g["passed"] and g["source"] == report["source"] and g["model_key"] == "raven"
    assert g["uuid"] == uuids[0] and g["reload"]["passed"]
    SMOKE.mkdir(exist_ok=False)
    peaks = {}

    def smoke(name, end, resume=None):
        folder = SMOKE / name
        assert cards() == uuids
        init = ["--resume", resume] if resume else ["--init-checkpoint", SEED]
        training(
            "raven",
            folder,
            2,
            GPUS,
            DATA,
            2,
            256,
            ["--stop-after", end, "--quick-val", 16, "--legacy-val", LEGACY, *init],
        )
        exit_info = read(folder / "exit.json")
        assert exit_info["rc"] == 0 and exit_info["uuids"] == uuids
        mem = exit_info["peak_mib"]
        assert set(mem) == set(uuids) and all(0 < x < 72 * 1024 for x in mem.values())
        peaks[name] = max(mem.values())
        outcome = read(folder / "outcome.json")
        assert outcome["smoke"] and not outcome["stopped_by_signal"]
        assert outcome["step"] == end and outcome["consumed_samples"] == 64 * end
        if resume:
            assert read(folder / "resume-check.json")["passed"]
        else:
            warm = read(folder / "init-check.json")
            assert warm["passed"] and warm["seed_step"] == 13767
            assert warm["weight_tensor_sha256"] == report["seed_weights"]
        result = folder / f"step-{end:07d}"
        assert check_files(result)["recipe"]["source"] == report["source"]
        return result

    start = smoke("first", 2)
    resumed = smoke("resume", 8, start)
    continuous = smoke("continuous", 8)
    digest = compare(resumed, continuous)
    dest = SMOKE / "export"
    files = export("raven", resumed / "canonical", dest)
    reload_model(
        "raven",
        dest,
        SMOKE / "reload",
        read(TARGET / "preflight/inputs.json"),
        0,
        expected_uuid=g["uuid"],
    )
    assert files == hashes(dest) and inputs() == report
    report.update(
        peak_mib=peaks,
        exact_resume=True,
        warm=True,
        uuids=uuids,
        passed=True,
        export=files,
        weights=digest,
        target_gate=sha(TARGET / "gate-target.json"),
    )
    publish_once(SMOKE / "report.json", report)
    publish_once(GATES, report)
    print("Stage 2 gate passed", peaks, digest, flush=True)


def train():
    from launch import training

    gate_info = read(GATES)
    assert gate_info == read(SMOKE / "report.json")
    assert all(gate_info[k] == v for k, v in inputs().items())
    assert gate_info["passed"] and gate_info["exact_resume"] and gate_info["warm"]
    assert set(gate_info["peak_mib"]) == {"first", "resume", "continuous"}
    assert all(0 < x < 72 * 1024 for x in gate_info["peak_mib"].values())
    assert gate_info["target_gate"] == sha(TARGET / "gate-target.json")
    assert cards() == gate_info["uuids"] and not SPEC["stage2_export"].exists()
    training(
        "raven",
        RUN,
        2,
        GPUS,
        DATA,
        2,
        256,
        [
            "--init-checkpoint",
            SEED,
            "--legacy-val",
            LEGACY,
            "--formal-gates",
            GATES,
            "--epochs",
            3,
            "--lr",
            0.0003,
            "--scheduler",
            "cosine",
            "--warmup-ratio",
            0.05,
            "--min-lr-ratio",
            0,
            "--keep-last",
            2,
            "--wandb-mode",
            "online",
            "--wandb-project",
            SPEC["wandb_project"],
            "--wandb-name",
            "raven-llama-3.2-dflash2-stage2-e3",
        ],
    )


def publish():
    from export_model import publish as export

    assert protected() == read(RUN / "init-check.json")["weight_tensor_sha256"]
    outcome = read(RUN / "outcome.json")
    assert (
        outcome["step"],
        outcome["consumed_samples"],
        outcome["epochs_completed"],
    ) == (4689, 300000, 3)
    for j, row in enumerate(lines(RUN / "training.jsonl"), 1):
        assert j == row["step"] and all(
            math.isfinite(row["metrics"][k]) for k in ("loss", "grad_norm")
        )
    assert j == 4689 and row["learning_rate"] == 0
    for step in (0, 4689):
        for name, n in [("validation", 1024), ("validation-legacy", 878)]:
            v = read(RUN / f"{name}-step-{step}.json")
            assert v["full"] and v["samples"] == n and v["step"] == step
            assert all(math.isfinite(x["value"]) for x in v["metrics"].values())
    export("raven", RUN, TARGET, 0)
    protected()
    assert (
        hashes(SPEC["stage2_export"])
        == read(ROOT / "evidence/raven-stage2-export.json")["published"]
    )


if __name__ == "__main__":
    actions = dict(build=build, gate=gate, train=train, publish=publish)
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=list(actions))
    args = p.parse_args()
    assert_ready()
    actions[args.phase]()
