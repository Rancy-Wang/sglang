"""Immutable protocol for Dory 1.0-4B DFlash2 + LCSH 2048-token main table."""

import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-20-paper-main-2k"))
import campaign2k as legacy
import matrix2k as m
import measure2k as old

__all__ = ["legacy", "m", "old"]

BASE_SHA = "d10137c0ea0ea5743f51e4e85d2ecda45e2b0571"
BASE_HASH = "6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d"
BASE = m.PAPER / "max2048" / BASE_SHA
CARDS = {"a12": range(8), "a13": range(1, 8)}
MODELS = (m.DORY_NAME,)
METHODS = ("ar", "dflash2", "lcsh-dflash2")
DRAFT_METHODS = ("dflash2", "lcsh-dflash2")
DRAFT_PATH = m.HOME / "models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k"
DRAFT_EXPORT = (
    m.HOME
    / "experiments/loopspec/2026-12-19-dory-4b-dflash2/evidence/stage2-export.json"
)
DRAFT_SHA = "6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754"
DRAFT_CFG_SHA = "07be7a2c047b17ecd54a8cb34642ef28e89bd6a7974612f8f38ff50c7240416f"
GATES = [
    ("dflash2", 16, "greedy"),
    ("dflash2", 16, "sampling"),
    ("lcsh-dflash2", 16, "greedy"),
    ("lcsh-dflash2", 16, "sampling"),
]
REPO = m.HOME / "repo/sglang-dory-dflash2-lcsh-2k-r3"
PRIMARY = (
    m.HOME
    / "repo/sglang-01a26ffa-max2048"
    / m.HERE.relative_to(m.REPO)
    / "measure2k.py"
)
HOST = m.HOST
require = m.require
read = m.read


def matrix():
    return {k: v for k, v in m.matrix().items() if v["model"] == m.DORY_NAME}


def revision(root):
    return root.name.removeprefix("dory-dflash2-lcsh-")


def workspace():
    cmd = m.devices.command
    require(HOST in CARDS and cmd("hostname", "-f") == HOST + ".mit.edu", HOST)
    require(
        HERE.parents[3] == Path.cwd() == REPO
        and os.environ.get("PYTHONPATH") == str(REPO / "python"),
        "isolated checkout",
    )
    require(
        cmd("git", "branch", "--show-current") == "loopspec-test"
        and not cmd("git", "status", "--porcelain"),
        "unclean checkout",
    )
    require(
        cmd("findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(m.PAPER)).split()
        == ["s1-ib:/data_raid5/NFS/home", "nfs4"],
        "mount",
    )
    root = BASE.parent / ("dory-dflash2-lcsh-" + cmd("git", "rev-parse", "HEAD"))
    require(
        root == root.resolve()
        and BASE == BASE.resolve()
        and (BASE / "locks").is_dir()
        and (BASE / "locks").resolve() == BASE / "locks",
        "paths",
    )
    require(m.sha(BASE / "manifest.json") == BASE_HASH, "baseline manifest changed")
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
        "sglang": sglang.__file__,
        "python": sys.executable,
        "revision": revision(root),
        "packages": {
            k: version(k) for k in ("torch", "triton", "transformers", "sglang")
        },
    }
    m.once(root / f"environment-{HOST}.json", data)
    print(data, flush=True)


def verify_draft():
    export = read(DRAFT_EXPORT)
    require(
        export["path"] == str(DRAFT_PATH)
        and export["published"]["model.safetensors"] == DRAFT_SHA
        and export["published"]["config.json"] == DRAFT_CFG_SHA
        and read(DRAFT_PATH / "config.json")["architectures"] == ["DFlash2DraftModel"]
        and m.sha(DRAFT_PATH / "model.safetensors") == DRAFT_SHA
        and m.sha(DRAFT_PATH / "config.json") == DRAFT_CFG_SHA,
        "Dory Stage 2 draft verification failed",
    )
    return {
        "path": str(DRAFT_PATH),
        "sha256": DRAFT_SHA,
        "config_sha256": DRAFT_CFG_SHA,
        "export_sha256": m.sha(DRAFT_EXPORT),
    }


def copy_input(source, target, expected):
    require(m.sha(source) == expected, "frozen data drift")
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        stage = target.with_name(f".{target.name}-{HOST}-{os.getpid()}")
        try:
            with stage.open("xb") as f:
                f.write(source.read_bytes())
            require(m.sha(stage) == expected, "input copy")
            os.link(stage, target)
        finally:
            stage.unlink(missing_ok=True)
    require(
        target.resolve() == target
        and not os.path.samefile(source, target)
        and m.sha(target) == expected,
        "unverified frozen input",
    )


def prepare(root):
    environment(root)
    source = read(BASE / "manifest.json")
    jobs = matrix()
    require(
        source["runtime_sha"] == BASE_SHA
        and source["max_new_tokens"] == 2048
        and source["warmup"] == 32
        and source["seed"] == 0
        and source["shards"] == 16,
        "baseline protocol",
    )
    require(
        len(jobs) == 60 and all(source["jobs"][k] == j for k, j in jobs.items()),
        "matrix changed",
    )
    spec = dict(source["models"][m.DORY_NAME])
    require(
        spec["path"] == str(m.M)
        and spec["depth"] == 4
        and spec["kv_mode"] == "per_loop"
        and spec["stop_token_ids"] == [2, 11],
        "Dory spec mismatch",
    )
    require(
        m.sha(m.M / "config.json") == spec["config_sha256"]
        and m.sha(m.M / "tokenizer.json") == spec["tokenizer_sha256"],
        "Dory target drift",
    )
    spec["draft"] = verify_draft()
    sub = Path("inputs") / m.SHORT[m.DORY_NAME]
    copy_input(
        BASE / sub / "template.json",
        root / sub / "template.json",
        spec["template_sha256"],
    )
    for ds, n in m.COUNTS.items():
        name = sub / (ds + ".json")
        copy_input(BASE / name, root / name, spec["inputs"][ds]["sha256"])
        rows = read(root / name)
        require(len(rows) == n, ds)
    m.once(
        root / "manifest.json",
        {
            "runtime_sha": revision(root),
            "parent_sha": BASE_SHA,
            "parent_manifest_sha256": BASE_HASH,
            "models": {m.DORY_NAME: spec},
            "jobs": jobs,
            "methods": list(METHODS),
            "depth": 4,
            "kv_mode": "per_loop",
            "max_new_tokens": 2048,
            "warmup": 32,
            "seed": 0,
            "bbh_shards": 16,
            "gates": GATES,
            "pure_verify": "SM80 fixed-QKV equality, ordered HTTP SSE B16x128 parity and dual speedup",
            "stop_token_ids": [2, 11],
            "sampling": {"temperature": 1.0, "top_k": -1, "top_p": 0.7},
            "lock_dir": str(BASE / "locks"),
        },
    )
    print("Prepared", root, flush=True)


def manifest(root):
    data = read(root / "manifest.json")
    require(
        data["runtime_sha"] == revision(root)
        and data["jobs"] == matrix()
        and data["methods"] == list(METHODS)
        and data["parent_manifest_sha256"] == BASE_HASH
        and data["max_new_tokens"] == 2048
        and data["gates"] == [list(g) for g in GATES]
        and data["stop_token_ids"] == m.STOPS[m.DORY_NAME]
        and data["depth"] == 4
        and data["kv_mode"] == "per_loop"
        and data["lock_dir"] == str(BASE / "locks"),
        "unexpected experiment",
    )
    return data


def inputs(root, job):
    spec = manifest(root)["models"][m.DORY_NAME]
    sub = Path("inputs") / m.SHORT[m.DORY_NAME]
    name = sub / (job["dataset"] + ".json")
    require(
        m.sha(root / name)
        == spec["inputs"][job["dataset"]]["sha256"]
        == m.sha(BASE / name)
        and m.sha(root / sub / "template.json") == spec["template_sha256"],
        "input drift",
    )
    return read(root / name)


def bind(root, job, card):
    require(
        card["host"] in CARDS
        and card["index"] in CARDS[card["host"]]
        and job == matrix()[job["key"]],
        "out-of-scope device/job",
    )
    return dict(
        **job,
        host=card["host"],
        index=card["index"],
        uuid=card["uuid"],
        runtime_sha=revision(root),
        baseline_sha=BASE_SHA,
        manifest_sha256=m.sha(root / "manifest.json"),
    )


def detached_workers():
    """Surviving Track A children are invisible to a restarted control process."""
    busy = {}
    lines = subprocess.check_output(
        ["ps", "-ww", "-u", str(os.getuid()), "-o", "pid=,args="],
        text=True,
        timeout=5,
    )
    for line in lines.splitlines():
        fields = line.split()
        if len(fields) < 5 or fields[-3:-1] != [str(PRIMARY), "worker"]:
            continue
        key = fields[-1]
        if "/" in key:
            continue
        card = read(BASE / "bindings" / (key + ".json"))
        require(
            card["host"] == HOST and card["runtime_sha"] == BASE_SHA, "worker drift"
        )
        busy[card["index"]] = {"pid": int(fields[0]), "key": key}
    return busy


def primary_busy(host, index):
    path = BASE / f"heartbeat-{host}.json"
    if not path.is_file():
        return False
    state = read(path)
    require(state["runtime_sha"] == BASE_SHA, "controller identity")
    active = state["active"].get(str(index))
    return bool(active) and not (BASE / "settled" / (active["key"] + ".json")).is_file()


def shared_path(card):
    host, index, uuid = card["host"], card["index"], card["uuid"]
    require(
        host == HOST
        and index in CARDS[host]
        and uuid.startswith("GPU-")
        and "/" not in uuid,
        "device scope",
    )
    return BASE / "locks" / uuid


@contextmanager
def device(root, card):
    path = shared_path(card)
    if primary_busy(HOST, card["index"]) or path.exists():
        raise BlockingIOError("primary occupied")
    with m.devices.lease(path):
        owner = read(path / "owner.json")
        require(owner["pid"] == os.getpid() and owner["host"] == HOST, "lease owner")
        current = m.devices.inventory(card["index"])
        if (
            current["uuid"] != card["uuid"]
            or primary_busy(HOST, card["index"])
            or card["index"] in detached_workers()
        ):
            raise BlockingIOError("primary assignment or UUID changed")
        log = root / "admission" / HOST / f"{time.time_ns()}-{os.getpid()}.json"
        m.once(log, {"owner": owner, "lease": str(path), "after_acquire": current})
        yield


def owns(card):
    path = shared_path(card)
    owner = read(path / "owner.json")
    require(owner["pid"] == os.getpid() and owner["host"] == HOST, "lost shared lease")
