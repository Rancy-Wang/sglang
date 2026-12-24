"""Frozen inputs and exclusive device bindings for the 2048-token campaign."""

import hashlib
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
DRIVER = HERE.parents[3]
LEGACY = HERE.parent / "2026-12-13-floodgates-lcsh-matrix"
DORY = HERE.parent / "2026-12-19-dory-loop4"
HOME = Path("/homes/ruoxi07")
PAPER = HOME / "local/lcs/data_for_paper"
M = HOME / "models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
REPO = HOME / "repo/sglang-01a26ffa-max2048"
DORY_REPO = HOME / "repo/sglang-dory-dflash2-lcsh-2k-r3"
BASE_SHA = "d10137c0ea0ea5743f51e4e85d2ecda45e2b0571"
BASE_HASH = "6e674f1d03f7856617260345d817f05861980ba53bd0d3f9af69fc3601f95c1d"
DORY_SHA = "6dbf9f2b457d942716edd130acd6fb00b0c493fc"
DORY_HASH = "cab95f42fc7590f52c2295d28a1e595964b22660a96bb569747c1faceaae3a03"
CARDS = {"a10": range(1, 8), "a11": range(8), "a12": range(8), "a13": range(1, 8)}
RESERVED_UUID = "GPU-28724466-676c-013c-747a-ae88ed3f11ec"
DRIVER_SHA = os.environ.get("LOOPSPEC_DRIVER_SHA")
# Only import the previous dataset readers, not their controllers or output paths.
sys.path[:0] = [str(DORY), str(LEGACY)]
os.environ.update(
    REPO=str(Path.cwd() if Path.cwd() == DORY_REPO else REPO),
    M=str(M),
    PAPER=str(PAPER),
    ROOT=str(HOME / "experiments/loopspec" / LEGACY.name),
)

import devices
import prompts

save = prompts.save

os.environ.pop("ROOT")
HOST = devices.HOST
# Scope this process's preflight, including manual worker entry points.
devices.VALID = CARDS
MODELS = [*prompts.MODELS, M.name]
O26, O14, HUG, RAVEN, DORY_NAME = MODELS
SHORT = dict(zip(MODELS, ("ouro26", "ouro14", "huginn", "raven", "dory"), strict=True))
STOPS = {**prompts.STOPS, M.name: [2, 11]}
DRAFTS = {
    O26: "a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c",
    O14: "b2be9bfeee9e8d2744b73b6797038f5fc5a56eb73e668af2c8f1752dbeaef021",
}
BASE = ["ar", "loopspec", "lcs"]
EXTRA = ["lcsh-dflash2", "dflash2"]
COUNTS = {
    "AIME25": 30,
    "MT-Bench": 80,
    "HumanEval": 164,
    "MATH-500": 500,
    "MBPP": 500,
    "GSM8K": 1319,
    "BBH": 6511,
}
SHARDS = 16
EXCLUDED_DATASETS = frozenset({"BBH"})
LIMIT = 2048
SEED = 0


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def claim(path, data):
    """One NFS winner, with no partially visible JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{HOST}-{os.getpid()}-{time.time_ns()}")
    try:
        with tmp.open("x") as f:
            json.dump(data, f, ensure_ascii=False, allow_nan=False)
        try:
            os.link(tmp, path)
        except FileExistsError:
            return False
        return True
    finally:
        tmp.unlink(missing_ok=True)


def once(path, data):
    if not claim(path, data):
        require(read(path) == data, ("Conflicting immutable data", path))


def methods(model):
    require(model in MODELS, model)
    return BASE + EXTRA if model in DRAFTS else BASE


def matrix():
    jobs = {}
    for ds, n in COUNTS.items():
        for shard in range(SHARDS if ds == "BBH" else 1):
            for b in (1, 2, 4, 8, 16) if ds in ("MATH-500", "HumanEval") else (1,):
                for model in MODELS:
                    for mode in ("greedy", "sampling"):
                        group = f"{SHORT[model]}-{mode}-{ds}-b{b}"
                        key = group
                        split = {"full": [0, n - n % b, b]}
                        if n % b:
                            require(n % b == 4 and b in (8, 16), ds)
                            split["tail"] = [n - 4, n, 4]
                        if ds == "BBH":
                            key += f"-s{shard:02}"
                            split = {
                                "full": [
                                    n * shard // SHARDS,
                                    n * (shard + 1) // SHARDS,
                                    1,
                                ]
                            }
                        jobs[key] = {
                            "key": key,
                            "group": group,
                            "model": model,
                            "dataset": ds,
                            "batch": b,
                            "mode": mode,
                            "segments": split,
                        }
    return jobs


def active_jobs(jobs):
    """Leave the signed-off manifest intact, including its historical partitions."""
    return {k: j for k, j in jobs.items() if j["dataset"] not in EXCLUDED_DATASETS}


def batches(job, segment):
    lo, hi, b = job["segments"][segment]
    for i in range(lo, hi, b):
        for turn in range(2 if job["dataset"] == "MT-Bench" else 1):
            yield i, turn, b


def budget(model, ds, turn, length):
    if (model, ds, turn) == (HUG, "MT-Bench", 1):
        return min(LIMIT, max(1, 4096 - length - 16))
    return LIMIT


def context(model, ds, longest):
    if model == HUG:
        return 4096
    need = longest + LIMIT + 64
    if ds == "MT-Bench" or model == M.name:
        need = max(8192, need)
    return (need + 255) // 256 * 256


def verify_checkout(repo, runtime_sha):
    """The driver supplies experiment scripts only. CWD always pins serving code."""
    require(
        HOST in CARDS and devices.command("hostname", "-f") == HOST + ".mit.edu", HOST
    )
    require(
        DRIVER not in (REPO, DORY_REPO)
        and Path.cwd() == repo
        and os.environ.get("PYTHONPATH") == str(repo / "python")
        and os.environ["REPO"] == str(repo),
        "driver/runtime isolation",
    )
    for tree, expected in ((DRIVER, DRIVER_SHA), (repo, runtime_sha)):
        git = ("git", "-C", str(tree))
        require(
            devices.command(*git, "rev-parse", "HEAD") == expected
            and devices.command(*git, "branch", "--show-current") == "loopspec-test"
            and not devices.command(*git, "status", "--porcelain"),
            ("wrong or dirty checkout", tree, expected),
        )
    require(
        devices.command(
            "findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(PAPER)
        ).split()
        == ["s1-ib:/data_raid5/NFS/home", "nfs4"],
        "NFS",
    )


def checkout():
    verify_checkout(REPO, BASE_SHA)
    root = PAPER / "max2048" / BASE_SHA
    require(
        root.resolve() == root and sha(root / "manifest.json") == BASE_HASH,
        "redirected path or manifest drift",
    )
    os.environ.update(
        ROOT=str(root), CUDA_VISIBLE_DEVICES="", TOKENIZERS_PARALLELISM="false"
    )
    return root


def draft(model):
    return HOME / "models" / (model + "-DFlash2-onpolicy100k")


def verify_draft(model):
    p = draft(model)
    manifest = read(p / "export-manifest.json")
    require(
        manifest["global_step"] == 4689
        and manifest["target_model_path"] == str(HOME / "models" / model)
        and read(p / "config.json")["architectures"] == ["DFlash2DraftModel"]
        and sha(p / "model.safetensors")
        == manifest["artifacts"]["model.safetensors"]
        == DRAFTS[model],
        p,
    )
    return {
        "path": str(p),
        "sha256": DRAFTS[model],
        "config_sha256": sha(p / "config.json"),
        "manifest_sha256": sha(p / "export-manifest.json"),
    }


@lru_cache
def tokenizer(model):
    if model != M.name:
        return prompts.tokenizer(model)
    from sglang.srt.utils.hf_transformers import get_tokenizer

    tok = get_tokenizer(str(M))
    require(
        tok.chat_template == (M / "chat_template.jinja").read_text()
        and read(M / "generation_config.json")["eos_token_id"] == STOPS[model],
        "Dory template or EOS",
    )
    return tok


def environment(root):
    from importlib.metadata import version

    import sglang

    require(
        Path(sglang.__file__).resolve() == REPO / "python/sglang/__init__.py",
        "installation",
    )
    env = {
        "host": HOST,
        "python": sys.executable,
        "sglang": sglang.__file__,
        "runtime_sha": root.name,
        "versions": {
            k: version(k) for k in ("torch", "triton", "transformers", "sglang")
        },
    }
    print(env, flush=True)
    once(root / f"environment-{HOST}.json", env)
    return env


def prepare(root):
    from tokenizers import Tokenizer

    environment(root)
    original = Tokenizer.from_file(str(M / "tokenizer.json"))
    sources = {ds: prompts.source(ds) for ds in COUNTS}
    models = {}
    for model in MODELS:
        target = M if model == M.name else prompts.model_path(model)
        cfg = read(target / "config.json")
        tok = tokenizer(model)
        if model == O14:
            for f in [
                "model.safetensors",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
            ]:
                require(sha(target / f) == sha(HOME / "models" / model / f), f)
        if model == M.name:
            require(
                cfg["architectures"] == ["DoryForCausalLM"]
                and cfg["recurrent_kv_cache_mode"] == "per_loop",
                "Dory config",
            )
        base = root / "inputs" / SHORT[model]
        once(
            base / "template.json",
            {
                "chat_template": tok.chat_template,
                "enable_thinking": model in DRAFTS,
                "add_generation_prompt": True,
            },
        )
        data = {
            "path": str(target),
            "config_sha256": sha(target / "config.json"),
            "tokenizer_sha256": sha(target / "tokenizer.json"),
            "template_sha256": sha(base / "template.json"),
            "stop_token_ids": STOPS[model],
            "depth": 32 if model in (HUG, RAVEN) else 4,
            "kv_mode": "per_loop" if model == M.name else None,
            "draft": verify_draft(model) if model in DRAFTS else None,
            "inputs": {},
        }
        for ds, (turns, files) in sources.items():
            rows = [prompts.render(tok, model, x) for x in turns]
            if model == M.name:
                require(
                    all(
                        original.encode(row["text"], add_special_tokens=False).ids
                        == row["input_ids"]
                        for row in rows
                    ),
                    ("Dory tokenizer drift", ds),
                )
            longest = max(len(x["input_ids"]) for x in rows)
            require(
                len(rows) == COUNTS[ds]
                and longest + LIMIT + 16 <= context(model, ds, longest),
                (model, ds, longest),
            )
            p = base / (ds + ".json")
            once(p, rows)
            data["inputs"][ds] = {
                "files": files,
                "count": len(rows),
                "sha256": sha(p),
                "longest": longest,
            }
        models[model] = data
        print(model, {k: v["longest"] for k, v in data["inputs"].items()}, flush=True)
    once(
        root / "manifest.json",
        {
            "runtime_sha": root.name,
            "models": models,
            "jobs": matrix(),
            "max_new_tokens": LIMIT,
            "warmup": 32,
            "seed": SEED,
            "shards": SHARDS,
        },
    )
    print("Prepared", root, flush=True)


def manifest(root):
    data = read(root / "manifest.json")
    require(
        data["jobs"] == matrix()
        and data["runtime_sha"] == root.name
        and data["max_new_tokens"] == LIMIT,
        "protocol drift",
    )
    return data


def inputs(root, job):
    model, ds = job["model"], job["dataset"]
    spec = manifest(root)["models"][model]
    path = root / "inputs" / SHORT[model] / (ds + ".json")
    require(
        sha(path) == spec["inputs"][ds]["sha256"]
        and sha(Path(spec["path"]) / "config.json") == spec["config_sha256"],
        "input/config drift",
    )
    return read(path)


def allowed(card):
    return (
        card["index"] in CARDS.get(card["host"], ()) and card["uuid"] != RESERVED_UUID
    )


def bind(root, job, card):
    require(job["dataset"] not in EXCLUDED_DATASETS, "excluded dataset")
    require(allowed(card), "excluded GPU")
    return dict(
        **job,
        host=card["host"],
        index=card["index"],
        uuid=card["uuid"],
        runtime_sha=root.name,
        manifest_sha256=sha(root / "manifest.json"),
    )
