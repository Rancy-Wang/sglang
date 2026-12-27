"""Track A inputs and measurement helpers, scoped to the two R32 models."""

import os
import re
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "2026-12-20-paper-main-2k"))
import campaign2k as legacy
import matrix2k as m
import measure2k as old
import sampling_guard

__all__ = ["legacy", "m", "old"]

HOST = m.HOST
CARDS = {"a12": range(8), "a13": range(1, 8)}
MODELS = (m.RAVEN, m.HUG)
METHODS = ("ar", "dflash2", "lcsh-dflash2")
EXCLUDED_DATASETS = frozenset({"BBH"})
BASE = m.PAPER / "max2048" / m.BASE_SHA
PREFIX = "raven-huginn-dflash2-lcsh-"
STOPS = {m.RAVEN: [128001, 128009], m.HUG: [65505, 65508]}
TAPS = {m.RAVEN: [1, 50, 99, 148, 197], m.HUG: [1, 33, 65, 97, 129]}
DRAFTS = {
    m.RAVEN: "894dc3b718f729e2935777de63a43636535bcd4d1f4db30900d46859c7a35c85",
    m.HUG: "77b48dfef6239ee2ba0ce42528cf185ee66b17fce288d386452c7c7e194642e4",
}
CONFIGS = {
    m.RAVEN: "6128e2acf3b1f649fd994e7a61f7d566a20ecd703d9761f8d8833191eff40dc2",
    m.HUG: "127339b0321f2f3f886dbe2bb311a727688fdc41df2733647f92d918c1e3b403",
}
require, read, save, once, sha = m.require, m.read, m.save, m.once, m.sha
# Scope imported admission and per-request audit helpers in this process only.
m.CARDS = m.devices.VALID = CARDS
m.STOPS = STOPS
m.DRAFTS = DRAFTS
os.environ["REPO"] = str(REPO)


def matrix():
    return {k: j for k, j in m.matrix().items() if j["model"] in MODELS}


def active():
    return {k: j for k, j in matrix().items() if j["dataset"] not in EXCLUDED_DATASETS}


def revision(root):
    return root.name.removeprefix(PREFIX)


def workspace():
    require(
        HOST in CARDS and m.devices.command("hostname", "-f") == HOST + ".mit.edu", HOST
    )
    require(
        Path.cwd() == REPO == m.HOME / "repo/sglang-raven-huginn-lcsh-2k", "checkout"
    )
    require(os.environ["PYTHONPATH"] == str(REPO / "python"), "source mapping")

    def git(*args):
        return m.devices.command("git", *args)

    commit = git("rev-parse", "HEAD")
    require(
        git("branch", "--show-current") == "loopspec-test"
        and git("rev-parse", "origin/loopspec-test") == commit
        and git("remote", "get-url", "origin") == "git@github.com:Rancy-Wang/sglang.git"
        and not git("status", "--porcelain"),
        "dirty/unpublished checkout",
    )
    root = BASE.parent / (PREFIX + commit)
    require(
        root == root.resolve()
        and (BASE / "locks").is_dir()
        and (BASE / "locks").resolve() == BASE / "locks",
        "paths",
    )
    require(sha(BASE / "manifest.json") == m.BASE_HASH, "Track A manifest drift")
    os.environ.update(
        ROOT=str(root), CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false"
    )
    return root


def environment(root):
    from importlib.metadata import version

    import sglang

    require(
        Path(sglang.__file__).resolve() == REPO / "python/sglang/__init__.py", "package"
    )
    data = {
        "host": HOST,
        "python": sys.executable,
        "revision": revision(root),
        "sglang": sglang.__file__,
        "cuda_home": os.environ.get("CUDA_HOME"),
        "packages": {
            k: version(k) for k in ("torch", "triton", "transformers", "sglang")
        },
    }
    once(root / f"environment-{HOST}.json", data)
    print(data, flush=True)


def draft(model):
    return m.HOME / "models" / (model + "-DFlash2-onpolicy100k")


def verify_draft(model):
    folder = draft(model)
    key = m.SHORT[model]
    evidence = (
        m.HOME
        / "experiments/loopspec/2026-12-25-raven-huginn-dflash2/evidence"
        / f"{key}-stage2-export.json"
    )
    export = read(evidence)
    cfg = read(folder / "config.json")
    require(
        export["stage"] == 2
        and export["model_key"] == key
        and export["path"] == str(folder)
        and sha(folder / "config.json")
        == CONFIGS[model]
        == export["published"]["config.json"]
        and sha(folder / "model.safetensors")
        == DRAFTS[model]
        == export["published"]["model.safetensors"]
        and cfg["architectures"] == ["DFlash2DraftModel"]
        and cfg["dflash_config"]["target_layer_ids"] == TAPS[model]
        and cfg["dflash_config"]["selector_top_k"] == (32 if model == m.RAVEN else 16),
        ("draft drift", key),
    )
    return {
        "path": str(folder),
        "sha256": DRAFTS[model],
        "config_sha256": CONFIGS[model],
        "export_sha256": sha(evidence),
        "run_id": export["wandb"]["wandb_run_id"],
    }


def inputs(spec, model, ds):
    sub = BASE / "inputs" / m.SHORT[model]
    path = sub / (ds + ".json")
    require(
        ds not in EXCLUDED_DATASETS
        and sha(path) == spec["inputs"][ds]["sha256"]
        and sha(sub / "template.json") == spec["template_sha256"],
        ("input drift", path),
    )
    rows = read(path)
    require(len(rows) == m.COUNTS[ds], ds)
    return rows


def manifest_data():
    baseline = read(BASE / "manifest.json")
    jobs = matrix()
    require(
        baseline["runtime_sha"] == m.BASE_SHA
        and baseline["max_new_tokens"] == 2048
        and baseline["seed"] == 0
        and baseline["warmup"] == 32
        and all(baseline["jobs"][k] == job for k, job in jobs.items())
        and len(active()) == 56,
        "Track A protocol",
    )
    models = {}
    for model in MODELS:
        spec = dict(baseline["models"][model])
        path = m.HOME / "models" / model
        require(
            spec["path"] == str(path)
            and spec["depth"] == 32
            and sha(path / "config.json") == spec["config_sha256"]
            and sha(path / "tokenizer.json") == spec["tokenizer_sha256"],
            "target drift",
        )
        spec["track_a_stop_token_ids"] = spec["stop_token_ids"]
        spec["stop_token_ids"] = STOPS[model]
        spec["draft"] = verify_draft(model)
        for ds in m.COUNTS.keys() - EXCLUDED_DATASETS:
            inputs(spec, model, ds)
        models[model] = spec
    return {
        "parent_sha": m.BASE_SHA,
        "parent_manifest_sha256": m.BASE_HASH,
        "models": models,
        "jobs": jobs,
        "methods": list(METHODS),
        "depth": 32,
        "max_new_tokens": 2048,
        "warmup": 32,
        "seed": 0,
        "verify_width": 8,
        "excluded_datasets": sorted(EXCLUDED_DATASETS),
        "lock_dir": str(BASE / "locks"),
        "greedy": {"temperature": 0, "top_k": 1, "top_p": 1},
        "sampling": {"temperature": 1.0, "top_k": -1, "top_p": 0.7},
    }


def prepare(root):
    environment(root)
    path = root / "manifest.json"
    once(path, dict(runtime_sha=revision(root), **manifest_data()))
    once(root / "manifest.sha256.json", sha(path))
    print("Prepared", root, sha(path), flush=True)


def manifest(root):
    path = root / "manifest.json"
    require(sha(path) == read(root / "manifest.sha256.json"), "manifest drift")
    data = read(path)
    require(
        data["runtime_sha"] == revision(root)
        and data["jobs"] == matrix()
        and data["methods"] == list(METHODS)
        and data["verify_width"] == 8
        and all(data["models"][k]["stop_token_ids"] == STOPS[k] for k in MODELS),
        "protocol drift",
    )
    return data


def bind(root, job, card):
    require(m.allowed(card) and active()[job["key"]] == job, "job or device")
    return dict(
        **job,
        host=card["host"],
        uuid=card["uuid"],
        index=card["index"],
        runtime_sha=revision(root),
        manifest_sha256=sha(root / "manifest.json"),
    )


def inventory(index):
    if index not in CARDS.get(HOST, ()):
        raise PermissionError((HOST, index))
    cmd = m.devices.command
    scope = ("-i", str(index))
    fmt = "--format=csv,noheader,nounits"
    clients = cmd("nvidia-smi", *scope, "--query-compute-apps=gpu_uuid,pid", fmt)
    if clients:
        raise BlockingIOError("active GPU client")
    gpus = cmd(
        "nvidia-smi",
        *scope,
        "--query-gpu=index,name,uuid,memory.used,utilization.gpu",
        fmt,
    )
    lines = cmd("nvidia-smi", "pmon", "-c", "1", *scope, "-s", "u")
    uuid = m.devices.parse(gpus, clients, lines, HOST, index)
    require(
        re.fullmatch(r"GPU-[0-9a-f-]{36}", uuid) and uuid != m.RESERVED_UUID, "UUID"
    )
    return {
        "host": HOST,
        "index": index,
        "uuid": uuid,
        "pmon": lines,
        "apps": clients,
        "gpus": gpus,
        "time": time.time(),
    }


def busy(card):
    idx = card["index"]
    if idx not in CARDS[HOST] or card["host"] != HOST:
        raise PermissionError(card)
    path = BASE / f"heartbeat-{HOST}.json"
    if path.exists():
        data = read(path)
        if time.time() - data["time"] < 15 and (
            idx in data.get("pending_indices", []) or str(idx) in data["active"]
        ):
            return True
    return any(idx in group for group in legacy.workers(BASE, HOST))


@contextmanager
def device(root, card):
    path = BASE / "locks" / card["uuid"]
    if busy(card) or path.exists():
        raise BlockingIOError("shared device busy")
    try:
        path.mkdir()
    except FileExistsError as exc:
        raise BlockingIOError("lease race") from exc
    owner = {
        "host": HOST,
        "pid": os.getpid(),
        "timestamp": time.time(),
        "revision": revision(root),
    }
    try:
        save(path / "owner.json", owner)
        current = inventory(card["index"])
        if current["uuid"] != card["uuid"] or busy(card):
            raise BlockingIOError("raced with another assignment")
        once(
            root / "admission" / HOST / f"{time.time_ns()}.json",
            {"owner": owner, "card": current},
        )
        yield
    finally:
        if (path / "owner.json").exists() and read(path / "owner.json") == owner:
            (path / "owner.json").unlink()
            path.rmdir()


@contextmanager
def supervised(root, path, job, port, args, env):
    index = job["index"]
    owner = read(BASE / "locks" / job["uuid"] / "owner.json")
    require(owner["pid"] == os.getpid() and owner["host"] == HOST, "lost lease")
    if busy(job):
        raise BlockingIOError("other assignment")
    query = sampling_guard.query

    def scoped(*argv):
        if argv[0] == "pmon":
            require(argv[argv.index("-i") + 1] == str(index), "wrong pmon scope")
            return query(*argv)
        return query("-i", str(index), *argv)

    # Keep both the preflight and every watchdog poll on this one GPU.
    with (
        patch.object(m.devices, "inventory", inventory),
        patch.object(sampling_guard, "query", scoped),
        m.devices.supervised(path, index, port, args, extra_env=env) as result,
    ):
        pre = result[2]
        require(
            (pre["host"], pre["uuid"], pre["revision"])
            == (HOST, job["uuid"], revision(root)),
            "admission mismatch",
        )
        yield result
