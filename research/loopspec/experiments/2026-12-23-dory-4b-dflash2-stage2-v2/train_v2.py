"""Dory v2 admission, synthetic 8K resume test and gated multi-epoch run."""

import argparse
import json
import netrc
import os
from pathlib import Path
import random
import shutil
import time

from anneal_v2 import NAME, GBS
from cache import Writer
from common import PROJECT, ROOT, prompt, read, save, sha, tokenizer
from gate_train import check_files, compare
from launch_v2 import training
from preflight import target_view
from recipe import DATA, LEGACY, SEED, TASK, V1, sources, protected
from rollout import audit_data


def fixture(dest):
    tok = tokenizer()
    head = prompt(
        tok,
        [dict(role="user", content="List five fruits and count how many there are.")],
    )
    words = tok.encode(" apple orange pear banana mango", add_special_tokens=False)
    end = tok.encode("</think>\nFive fruits.<|im_end|>", add_special_tokens=False)
    assert end[-1] == 11
    order = list(range(1024))
    random.Random(42).shuffle(order)
    # Every rank sees a full 2 x 8192 microbatch in step 1 and again after resume.
    full = set(order[:16] + order[2 * GBS : 2 * GBS + 16])
    writer = Writer(dest)
    for split, n in (("train", 1024), ("val", 16)):
        for i in range(n):
            length = 8192 if split == "train" and i in full else 640
            count = length - len(head) - len(end)
            ids = head + (words * (count // len(words) + 1))[:count] + end
            writer.add(split, i, ids, [0] * len(head) + [1] * (length - len(head)))
    report = writer.publish(smoke=True)
    assert report["train"]["longest"] == 8192
    return report, order


def warm_check(run, seed):
    init = read(run / "init-check.json")
    assert init["passed"] and init["weight_tensor_sha256"] == seed["weights"]
    assert Path(init["source"]) == SEED
    return init


def gate(dest, chunk):
    dest.mkdir(parents=True, exist_ok=False)
    src = sources()
    inputs = protected()
    target_view()
    data = dest / "data"
    sizes, order = fixture(data)
    peaks = {}

    def run(label, step, resume=None):
        folder = dest / label
        args = ["--resume", resume] if resume else ["--init-checkpoint", SEED]
        training(folder, data, chunk, ["--stop-after", step, "--quick-val", 16, *args])
        state = read(folder / "outcome.json")
        assert (
            state["step"] == step and state["smoke"] and not state["stopped_by_signal"]
        )
        assert state["consumed_samples"] == step * GBS
        if not resume:
            warm_check(folder, inputs)
        result = read(folder / "exit.json")
        assert result["rc"] == 0 and len(result["peak_mib"]) == 8
        peaks[label] = max(result["peak_mib"].values())
        if peaks[label] > 70 * 1024:
            raise MemoryError((chunk, label, peaks))
        for rank in range(8):
            first = json.loads(
                (folder / f"batches-{rank}.jsonl").read_text().splitlines()[0]
            )
            pos = (2 * GBS if resume else 0) + 2 * rank
            assert list(map(int, first[0])) == order[pos : pos + 2]
        path = folder / f"step-{step:07d}"
        assert check_files(path)["step"] == step
        time.sleep(5)
        return path

    start = run("first", 2)
    resumed = run("resume", 8, start)
    full = run("continuous", 8)
    digest = compare(resumed, full)
    assert inputs == protected()
    report = dict(
        layout=[8, 2, chunk],
        source=src,
        exact_resume=True,
        peak_mib=peaks,
        seed=inputs,
        weights=digest,
        sizes=sizes,
        training_script=sha(TASK / "anneal_v2.py"),
        launcher=sha(TASK / "launch_v2.py"),
    )
    save(dest / "report.json", report)
    print("Gate passed", report, flush=True)


def formal(gate, run, resume):
    import wandb

    src = sources()
    seed = protected()
    target_view()
    proof = read(gate / "report.json")
    assert proof["exact_resume"] and proof["seed"] == seed
    assert all(proof["source"][k] == v for k, v in src.items() if k != "driver_sha")
    assert proof["training_script"] == sha(TASK / "anneal_v2.py") and proof[
        "launcher"
    ] == sha(TASK / "launch_v2.py")
    assert max(proof["peak_mib"].values()) <= 70 * 1024
    assert proof["layout"][:2] == [8, 2]
    chunk = proof["layout"][2]
    assert not run.exists() and shutil.disk_usage(ROOT).free > (140 << 30)
    assert netrc.netrc(os.environ["NETRC"]).authenticators("api.wandb.ai")
    assert wandb.Api(timeout=30).viewer.id
    evidence = ROOT / "evidence" / run.name
    evidence.mkdir(exist_ok=False)
    audit = audit_data()
    assert read(ROOT / "evidence/data-audit.json") == audit
    save(evidence / "audit.json", audit)
    print("Fresh full audit", audit, flush=True)
    warm = evidence / "warm"
    training(
        warm,
        DATA,
        chunk,
        ["--init-checkpoint", SEED, "--stop-after", 1, "--quick-val", 16],
    )
    assert read(warm / "outcome.json")["consumed_samples"] == GBS
    assert check_files(warm / "step-0000001")["step"] == 1
    init = warm_check(warm, seed)
    assert seed == protected()
    save(
        evidence / "gates.json",
        dict(
            stage=2,
            passed=True,
            source=src,
            layout=proof["layout"],
            gate=str(gate),
            gate_sha=sha(gate / "report.json"),
            manifest=audit["manifest"],
            audit=sha(evidence / "audit.json"),
            legacy=sha(LEGACY / "manifest.json"),
            v1=sha(V1 / "manifest.json"),
            seed=seed["seed_manifest"],
            warm_start=init,
        ),
    )
    args = ["--init-checkpoint", SEED]
    if resume:
        assert resume.resolve().is_relative_to((ROOT / "checkpoints").resolve())
        assert not check_files(resume)["recipe"]["smoke"]
        args = ["--resume", resume]
    training(
        run,
        DATA,
        chunk,
        [
            *args,
            "--wandb-mode",
            "online",
            "--wandb-project",
            PROJECT,
            "--wandb-name",
            NAME,
            "--formal-gates",
            evidence / "gates.json",
        ],
    )
    outcome = read(run / "outcome.json")
    assert (
        outcome["full_epoch"]
        and not outcome["stopped_by_signal"]
        and not outcome["smoke"]
    )
    assert (outcome["step"], outcome["consumed_samples"]) == (2346, 300000)
    assert read(run / "exit.json")["rc"] == 0
    assert (
        json.loads((run / "training.jsonl").read_text().splitlines()[-1])[
            "learning_rate"
        ]
        == 0
    )
    assert seed == protected()
    print("Training finished", outcome, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["smoke", "train"])
    p.add_argument("gate")
    p.add_argument("--chunk", type=int, choices=[256, 128], default=256)
    p.add_argument("--run", default=NAME)
    p.add_argument("--resume", type=Path)
    a = p.parse_args()
    assert (
        a.gate.isidentifier() and a.run.startswith(NAME) and Path(a.run).name == a.run
    )
    folder = ROOT / "evidence" / a.gate
    if a.action == "smoke":
        gate(folder, a.chunk)
    else:
        formal(folder, ROOT / "checkpoints" / a.run, a.resume)
