"""Immutable extension to the two Ouro Greedy cells of the 2048 campaign."""

import os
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
MODELS = (m.O26, m.O14)
METHODS = ("ar", "loopcache")
GATE_SIZES = {m.O26: 16, m.O14: 1}
REPO = m.HOME / "repo/sglang-01a26ffa-max2048-loopcache"
HOST = m.HOST
require = m.require
read = m.read


def matrix():
    return {
        k: v
        for k, v in m.matrix().items()
        if v["mode"] == "greedy" and v["model"] in MODELS
    }


def revision(root):
    return root.name.removeprefix("loopcache-")


def workspace():
    cmd = m.devices.command
    require(HOST in m.CARDS and cmd("hostname", "-f") == HOST + ".mit.edu", HOST)
    require(
        HERE.parents[3] == Path.cwd() == REPO
        and os.environ["PYTHONPATH"] == str(REPO / "python"),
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
    root = BASE.parent / ("loopcache-" + cmd("git", "rev-parse", "HEAD"))
    require(
        root == root.resolve()
        and BASE == BASE.resolve()
        and (BASE / "locks").is_dir()
        and (BASE / "locks").resolve() == BASE / "locks",
        "paths",
    )
    require(m.sha(BASE / "manifest.json") == BASE_HASH, "baseline manifest changed")
    require(
        not any(
            os.environ.get(k)
            for k in (
                "SGLANG_BATCH_INVARIANT",
                "SGLANG_ENABLE_DETERMINISTIC_INFERENCE",
                "SPECVQ_INVARIANT_MATH",
                "SGLANG_LOOPSPEC_AR_AUDIT",
                "SGLANG_LOOPSPEC_NUCLEUS_AUDIT",
                "SGLANG_PLUGINS",
            )
        ),
        "unexpected serving override",
    )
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


def verify_model(model, spec):
    path = m.prompts.model_path(model)
    require(
        model in MODELS
        and spec["path"] == str(path)
        and spec["depth"] == 4
        and spec["stop_token_ids"] == m.STOPS[model] == [2],
        model,
    )
    require(
        m.sha(path / "config.json") == spec["config_sha256"]
        and read(path / "config.json")["total_ut_steps"] == 4
        and m.sha(path / "tokenizer.json") == spec["tokenizer_sha256"],
        "checkpoint drift",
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
    targets = {}
    for model in MODELS:
        data = source["models"][model]
        verify_model(model, data)
        spec = {k: v for k, v in data.items() if k != "draft"}
        targets[model] = spec
        sub = Path("inputs") / m.SHORT[model]
        copy_input(
            BASE / sub / "template.json",
            root / sub / "template.json",
            spec["template_sha256"],
        )
        tok = m.tokenizer(model)
        require(
            tok.chat_template == read(root / sub / "template.json")["chat_template"],
            "template drift",
        )
        for ds, n in m.COUNTS.items():
            name = sub / (ds + ".json")
            copy_input(BASE / name, root / name, spec["inputs"][ds]["sha256"])
            rows = read(root / name)
            require(
                len(rows) == n
                and max(len(x["input_ids"]) for x in rows)
                == spec["inputs"][ds]["longest"]
                < 8192,
                ds,
            )
            require(
                all(row == m.prompts.render(tok, model, row["turns"]) for row in rows),
                ("render drift", model, ds),
            )
        print("validated", model, flush=True)
    m.once(
        root / "manifest.json",
        {
            "runtime_sha": revision(root),
            "parent_sha": BASE_SHA,
            "parent_manifest_sha256": BASE_HASH,
            "models": targets,
            "jobs": jobs,
            "methods": list(METHODS),
            "mode": "greedy",
            "loopcache_method": 1,
            "depth": 4,
            "max_new_tokens": 2048,
            "warmup": 32,
            "seed": 0,
            "bbh_shards": 16,
            "lock_dir": str(BASE / "locks"),
        },
    )


def manifest(root):
    data = read(root / "manifest.json")
    require(
        data["runtime_sha"] == revision(root)
        and data["jobs"] == matrix()
        and data["methods"] == list(METHODS)
        and data["parent_manifest_sha256"] == BASE_HASH
        and data["loopcache_method"] == 1,
        "unexpected experiment",
    )
    return data


def inputs(root, job):
    model, ds = job["model"], job["dataset"]
    spec = manifest(root)["models"][model]
    verify_model(model, spec)
    sub = Path("inputs") / m.SHORT[model]
    name = sub / (ds + ".json")
    require(
        m.sha(root / name) == spec["inputs"][ds]["sha256"] == m.sha(BASE / name)
        and m.sha(root / sub / "template.json") == spec["template_sha256"],
        "input drift",
    )
    return read(root / name)


def bind(root, job, card):
    require(
        card["host"] in m.CARDS
        and card["index"] in m.CARDS[card["host"]]
        and job == matrix()[job["key"]],
        "out-of-scope device/job",
    )
    return {
        **m.bind(root, job, card),
        "runtime_sha": revision(root),
        "baseline_sha": BASE_SHA,
    }


def primary_busy(host, index):
    # The original worker briefly drops its service lease between methods.
    # A settled unit can remain in its heartbeat until the next controller poll.
    state = read(BASE / f"heartbeat-{host}.json")
    require(state["runtime_sha"] == BASE_SHA, "controller identity")
    active = state["active"].get(str(index))
    return bool(active) and not (BASE / "settled" / (active["key"] + ".json")).is_file()


def shared_path(card):
    host, index, uuid = card["host"], card["index"], card["uuid"]
    require(
        host == HOST
        and index in m.CARDS[host]
        and uuid.startswith("GPU-")
        and "/" not in uuid,
        "device scope",
    )
    return BASE / "locks" / uuid


@contextmanager
def device(root, card):
    # The main campaign's mkdir is the sole inter-controller mutex. Never
    # unlink an existing lease. The per-service lease is private to this run.
    path = shared_path(card)
    if primary_busy(HOST, card["index"]) or path.exists():
        raise BlockingIOError("primary occupied")
    with m.devices.lease(path):
        owner = read(path / "owner.json")
        require(owner["pid"] == os.getpid() and owner["host"] == HOST, "lease owner")
        current = m.devices.inventory(card["index"])
        if current["uuid"] != card["uuid"] or primary_busy(HOST, card["index"]):
            raise BlockingIOError("primary assignment or UUID changed")
        evidence = {"owner": owner, "lease": str(path), "after_acquire": current}
        log = root / "admission" / HOST / f"{time.time_ns()}-{os.getpid()}.json"
        m.once(log, evidence)
        yield


def owns(card):
    path = shared_path(card)
    owner = read(path / "owner.json")
    require(owner["pid"] == os.getpid() and owner["host"] == HOST, "lost shared lease")


def tick_fields(steps, emitted, accepted, verified):
    require(
        0 <= accepted <= verified <= emitted <= steps <= 4 * emitted,
        "invalid request counters",
    )
    return {
        "steps": steps,
        "emitted": emitted,
        "accepted": accepted,
        "verified": verified,
        "gamma_per_tick": emitted / steps if steps else None,
        "depth_equivalent_gamma": 4 * emitted / steps if steps else None,
    }


def annotate(row):
    if row["method"] == "loopcache":
        row.update(
            tick_fields(
                row["active_row_cycles"],
                row["decode_tokens"],
                row["accepted_draft_tokens"],
                row["verified_draft_tokens"],
            )
        )
        row["loopcache_method"] = 1
        row["cycle_unit"] = "active request tick"
    else:
        row["cycle_unit"] = "AR decode token"
    return row
