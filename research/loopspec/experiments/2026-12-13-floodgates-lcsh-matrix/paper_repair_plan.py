"""Immutable inputs and version choices for the December 17 paired campaign."""

import os
from pathlib import Path

from campaign import jobs, key, read
from paper_ouro14 import checksum
from paper_schema import OURO14, OURO26, V1_26_WEIGHT, V2_WEIGHT, base_spec
from prompts import DATASETS, MODELS, STOPS, model_path
from safety import HOST, NFS, PAPER as STORE, command
from sampling_queue import BASE as RETEST, ENGINE
from watch_claims import PAPER, SHA

BASE = STORE / "paired-20261217"
OPS = Path(__file__).resolve().parents[4]
D14 = "b2be9bfeee9e8d2744b73b6797038f5fc5a56eb73e668af2c8f1752dbeaef021"
MANIFEST14 = "9b6a26ffbcd6dc616d404d76277dc8b73897eff095ecd21cf2612bee8efc07e7"
CONFIG14 = "a1b2e5270570aeb04b8c0e66afb9114d27f33c95f2dc0892381f6829828958e5"
RAVEN = MODELS[3]
HYBRID = "lcsh-dflash2"
V2 = "lcsh-dflash2-v2"
COMMON = ("ar", "loopspec", "lcs", "fg-fixed", "fg-cost")
# The last three groups already have complete baseline pairs in the old ledger.
OPEN = {("GSM8K", 1), ("MATH-500", 1), ("HumanEval", 4), ("HumanEval", 8)}
ADD = {("MATH-500", 2), ("MATH-500", 4), ("HumanEval", 2)}
HOSTS = {"a10", "a11"}
A11 = (
    "GPU-7ec706d4-ff8b-5a41-ae89-0ea2488746de",
    "GPU-a60cb678-4cad-2398-4792-51350e82fc83",
    "GPU-ad5d9cfb-e3d2-310e-1371-9a1666fcbdd9",
    "GPU-5ee22192-4a69-c09b-7d2b-03ce1c64e608",
    "GPU-4744fc85-f2c7-28cf-7122-b2eb49639b41",
    "GPU-b05e21bb-50bb-3e8e-e8a5-3dba8e0bd24c",
    "GPU-14379b9a-07a2-0406-94ca-368a777cd712",
    "GPU-9a38aceb-c791-48f7-802f-58e1df195ee3",
)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def methods(s):
    model = s["model"]
    k = (s["datasets"][0], s["batch"])
    if model == OURO14:
        return ("ar", "dflash2-v2", V2)
    if model == RAVEN and k in {("MATH-500", 16), ("HumanEval", 16)} and s["sampling"]:
        return COMMON
    if model != OURO26:
        return ()
    if k in ADD:
        return ("ar", "lcs", V2) if s["sampling"] else ("ar", V2)
    if k in OPEN or (s["sampling"] and k in {("MT-Bench", 1), ("BBH", 1)}):
        return COMMON + ("dflash2",) + ((V2,) if s["sampling"] else (HYBRID, V2))
    return ()


def priority(s):
    # Start the largest request counts early, and reserve first-wave slots
    # for the two Raven gaps and both 1.4B BBH jobs.
    ds = s["datasets"][0]
    if s["model"] == OURO26 and ds in ("BBH", "GSM8K"):
        return 0
    if s["model"] == RAVEN:
        return 1
    if ds == "BBH":
        return 2
    if s["model"] == OURO26:
        return 3
    return 4


def plan():
    work = [s for s in jobs(True) if methods(s)]
    require(len(work) == len(set(map(key, work))) == 48, "repair group coverage")

    def order(s):
        ds = s["datasets"][0]
        return priority(s), -len(methods(s)) * DATASETS[ds][2] / s["batch"], key(s)

    return {key(s): s for s in sorted(work, key=order)}


def parts(s):
    n = DATASETS[s["datasets"][0]][2]
    b = s["batch"]
    yield "full", b, n // b
    if n % b:
        yield "tail", n % b, 1


def draft(model, tag):
    if tag.endswith("-v2"):
        require(
            (model == OURO14 and tag in (V2, "dflash2-v2"))
            or (model == OURO26 and tag == V2),
            "draft scope",
        )
        return Path.home() / "models" / (
            model + "-DFlash2-onpolicy100k"
        ), D14 if model == OURO14 else V2_WEIGHT
    if tag in (HYBRID, "dflash2"):
        require(model == OURO26, "wrong v1")
        return None, V1_26_WEIGHT
    return None, None


def check_exports():
    from paper_ouro14 import verify_targets
    from paper_ouro26 import verify_export

    verify_targets()
    verify_export(targets=True)
    d, sha = draft(OURO14, V2)
    config = d / "config.json"
    manifest = d / "export-manifest.json"
    require(
        d.resolve() == d
        and checksum(manifest) == MANIFEST14
        and checksum(config) == CONFIG14,
        "1.4B v2 invalid export",
    )
    m = read(manifest)
    c = read(config)
    expected = dict(
        model_name=OURO14,
        target_model_path=str(Path.home() / "models" / OURO14),
        full_epochs=True,
        epochs_completed=3,
        total_ut_steps=4,
        physical_layers=24,
        global_step=4689,
        consumed_samples=300000,
        target_layer_ids=[1, 6, 11, 16, 21],
    )
    require(
        all(m.get(k) == v for k, v in expected.items())
        and c["architectures"] == ["DFlash2DraftModel"]
        and c["sliding_window"] == 2048
        and m["artifacts"]["model.safetensors"] == sha,
        "1.4B training contract",
    )
    require(
        {x.name for x in d.glob("*.safetensors")} == {"model.safetensors"},
        "unexpected shards",
    )
    for name, h in m["artifacts"].items():
        f = d / name
        require(
            f.parent == d and f.resolve() == f and checksum(f) == h, "artifact " + name
        )
    for model in (OURO14, OURO26):
        require(
            read(model_path(model) / "config.json")["total_ut_steps"] == 4,
            "full target depth",
        )


def original(s, part):
    src = PAPER / key(s)
    b = read(src / "binding.json")
    require(
        b
        == dict(
            base_spec(s),
            host=b["host"],
            uuid=b["uuid"],
            env=read(PAPER / "approval.json")["env"],
        )
        and b["env"]["sha"] == SHA,
        "original group drift",
    )
    folder = src / part
    job = read(folder / "job.json")
    _, batch, n = next(t for t in parts(s) if t[0] == part)
    data = folder / "cases.json"
    require(
        job
        == dict(
            b, batch=batch, requested_batch=s["batch"], input_sha256=checksum(data)
        ),
        "input hash or job mismatch",
    )
    cases = read(data)
    require(
        len(cases) == n
        and all(
            c["dataset"] == s["datasets"][0]
            and len(c["rows"]) == batch
            and set(c["stops"]) == set(STOPS[s["model"]])
            for c in cases
        ),
        "cohort mismatch",
    )
    return job, cases


def engine(s):
    return ENGINE if s["sampling"] else SHA


def environment(version):
    if version == SHA:
        return read(PAPER / "approval.json")["env"]
    require(version == ENGINE, "unknown engine")
    a = read(RETEST / "sampling-approval.json")
    require(a["old_sha"] == SHA and a["env"]["sha"] == ENGINE, "sampling not released")
    return a["env"]


def runtime(version):
    env = environment(version)
    repo = Path(env["sglang"]).parents[2]
    require(
        repo.name in ("sglang-fg-01a26ffa-paper", "sglang-fg-01a26ffa-sampling-pre")
        and repo.resolve() == repo,
        "unapproved runtime directory",
    )
    return repo, dict(
        os.environ,
        REPO=str(repo),
        PYTHONPATH=str(repo / "python"),
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
    )


def ops():
    require(
        HOST in HOSTS
        and command("findmnt", "-n", "-T", str(STORE), "-o", "SOURCE,FSTYPE").split()
        == [NFS, "nfs4"]
        and BASE.resolve() == BASE,
        "unexpected host or NFS",
    )

    def git(*a):
        return command("git", "--no-optional-locks", "-C", str(OPS), *a)

    require(
        git("branch", "--show-current") == "loopspec-test"
        and not git("status", "--porcelain")
        and git("remote", "get-url", "origin")
        == "https://github.com/Rancy-Wang/sglang.git",
        "unclean ops checkout",
    )
    return git("rev-parse", "HEAD")
