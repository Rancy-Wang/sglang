"""Immutable A13 paper protocol. CPU helpers do not initialize CUDA."""

import hashlib
import json
import os
import sys
from pathlib import Path

from devices import HERE, HOST, PREVIOUS, VALID, command
from greedy_witness import validate_audit
from mq_ab import OLD_SHA, aggregate
from phase2 import greedy_errors
from serve import METHODS, SIZES, M, save

# Identify the tested revision even after report-only commits. Require all
# of its evidence and check the runtime and harness diff again at launch.
GATE = command(
    "git",
    "log",
    "-1",
    "--format=%H",
    "--",
    ":(top)python/sglang/srt/models/dory.py",
    ":(top)python/sglang/kernels/ops/attention/lcs_v2.py",
    ":(top)python/sglang/srt/speculative/lcs_info.py",
    ":(top)python/sglang/srt/speculative/lcs_utils.py",
    *(
        str(HERE / name)
        for name in (
            "phase2.py",
            "gpu_checks.py",
            "mq_check.py",
            "mq_ab.py",
            "verify_ar.py",
            "reference.py",
            "devices.py",
            "serve.py",
        )
    ),
)
REGRESSION = GATE
ROOT = Path(os.environ["ROOT"])
PAPER = Path("/homes/ruoxi07/local/lcs/data_for_paper")
REPO = Path(os.environ["REPO"])
CHECKPOINT = {
    "config.json": "d2d086f5949598a043a00d70e2c28c45305bca7703682de3e4f990a7fd3279a4",
    "generation_config.json": "55535fcf0e43be7b7968d51a4223182316000b2799c46d75037c23dcca2e467d",
    "chat_template.jinja": "a0d00f1c12035773c95fe370ef27da2f29da3f8210be3cea5e9d19dcdd56a302",
    "model.safetensors": "207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23",
}
COUNTS = {
    "BBH": 6511,
    "GSM8K": 1319,
    "MATH-500": 500,
    "MBPP": 500,
    "HumanEval": 164,
    "MT-Bench": 80,
    "AIME25": 30,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(
        json.dumps(
            data, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    ).hexdigest()


def file_hash(path):
    with path.open("rb") as file:
        h = hashlib.sha256()
        while chunk := file.read(4 << 20):
            h.update(chunk)
        return h.hexdigest()


def once(path, data):
    """Publish complete data only, never replace a different binding or measurement."""
    if path.exists():
        require(read(path) == data, ("immutable file changed", path))
        return
    tmp = path.with_name(f".{path.name}-{os.getpid()}.pending")
    save(tmp, data)
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def matrix():
    groups = {}
    for ds, n in COUNTS.items():
        for b in SIZES if ds in ("HumanEval", "MATH-500") else (1,):
            for mode in ("greedy", "sampling"):
                key = f"{mode}-{ds}-b{b}"
                cut = n - n % b
                segments = {"full": [0, cut, b]}
                if n > cut:
                    require(n - cut == 4 and b in (8, 16), key)
                    segments["tail"] = [cut, n, 4]
                groups[key] = {
                    "key": key,
                    "dataset": ds,
                    "batch": b,
                    "mode": mode,
                    "segments": segments,
                }
    require(
        len(groups) == 30 and sum(len(g["segments"]) for g in groups.values()) == 38,
        "matrix",
    )
    return groups


def batches(group, segment):
    lo, hi, b = group["segments"][segment]
    for i in range(lo, hi, b):
        for turn in range(2 if group["dataset"] == "MT-Bench" else 1):
            yield i, turn, b


def workspace():
    require(HOST == "a13" and command("hostname", "-f") == "a13.mit.edu", "A13 only")
    require(PAPER == PAPER.resolve() == Path(os.environ["PAPER"]), "paper path")
    require(
        command("findmnt", "-n", "-o", "SOURCE,FSTYPE", "-T", str(PAPER)).split()
        == ["s1-ib:/data_raid5/NFS/home", "nfs4"],
        "NFS",
    )
    require(
        REPO == Path.cwd() == HERE.parents[3]
        and M == Path("/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"),
        "project identity",
    )
    require(
        command("git", "branch", "--show-current") == "loopspec-test"
        and not command("git", "status", "--porcelain"),
        "Unclean or unexpected working tree",
    )
    sha = command("git", "rev-parse", "HEAD")
    command(
        "git",
        "diff",
        "--exit-code",
        GATE,
        sha,
        "--",
        "python",
        str(PREVIOUS),
        *[
            str(HERE / f)
            for f in (
                "devices.py",
                "serve.py",
                "phase2.py",
                "reference.py",
                "verify_ar.py",
                "gpu_checks.py",
                "mq_check.py",
                "mq_ab.py",
            )
        ],
    )
    dest = PAPER / sha / "dory"
    require(dest.resolve() == dest, "Redirected output")
    return dest


def verify_gate():
    root = ROOT / GATE
    evidence = {}

    def acquire(path, rev=GATE):
        files = list((ROOT / rev).glob(path))
        require(len(files) == 1, ("Missing or ambiguous evidence", path))
        p = files[0]
        evidence[str(p)] = file_hash(p)
        return read(p)

    for loops in range(1, 5):
        for mode in ("last_loop", "per_loop"):
            rel = f"phase1/{loops}-{mode}/*/"
            data = acquire(rel + "evidence.json")
            require(
                acquire(rel + "preflight.json")["revision"] == GATE
                and acquire(rel + "exit.json")["rc"] == 0,
                rel,
            )
            require(
                (
                    data["mode"],
                    data["loops"],
                    data["weights"],
                    data["eos"],
                    data["template_sha256"],
                )
                == (mode, loops, 507, [2, 11], CHECKPOINT["chat_template.jinja"]),
                rel,
            )
            require(
                len(data["reference"]) == len(data["graphs"]) == 6
                and all(x["max_abs"] == 0 for x in data["graphs"])
                and sum(sum(x["replays"]) for x in data["graphs"]) == 12
                and set(data["capture_bs"]) >= set(SIZES),
                rel,
            )
            require(
                all(
                    x["same"] and x["max_abs"] <= 2 and x["rmse"] <= 0.35
                    for x in data["graphs"] + data["reference"]
                ),
                rel,
            )
    for k in ("greedy", "sampling", "kernel"):
        rel = f"phase2/{k}/*/"
        # The extra AR experiment is an independent, read-only adjudication
        # of the original stream. Preserve the original nonzero gate exit.
        supplement = k == "greedy" and not list(root.glob(rel + "passed.json"))
        if supplement:
            rev = command("git", "rev-parse", "HEAD")
            obs = "projection/*/"
            passed = acquire(obs + "passed.json", rev)
            require(
                passed["revision"] == rev
                and acquire(obs + "exit.json", rev)["rc"] == 0,
                k,
            )
            require(
                passed["device"]["host"] == "a11"
                and acquire(obs + "preflight.json", rev)["uuid"]
                == passed["device"]["uuid"],
                k,
            )
            for method in METHODS:
                service = rel + method + "/"
                env = acquire(service + "complete.json")
                result = acquire(service + "exit.json")
                require(
                    env["revision"] == GATE
                    and env["host"] == "a11"
                    and env["uuid"] == passed["device"]["uuid"]
                    and result["rc"] == 0
                    and result["contested"] is None,
                    method,
                )
        else:
            passed = acquire(rel + "passed.json")
            require(passed["revision"] == GATE, k)
        if k != "kernel":
            audit = acquire(rel + "audit.json")
            require(
                audit["binding"]
                == [passed["device"]["host"], passed["device"]["uuid"], GATE]
                and (supplement or not audit["errors"])
                and len(audit["comparisons"]) == 51
                and all(
                    sum(
                        row["method"] == m and row["case"].startswith("gsm8k-")
                        for row in audit["comparisons"]
                    )
                    == 8
                    for m in METHODS
                ),
                k,
            )
            if supplement:
                (original,) = root.glob(rel + "audit.json")
                require(file_hash(original) == passed["source"], "changed observations")
                validate_audit(audit, acquire(obs + "samples.json", rev))
            elif k == "greedy":
                require(
                    audit["stop_diffs"] == 0
                    and not greedy_errors(audit["comparisons"]),
                    k,
                )
            else:
                require(not any(x["diffs"] for x in audit["comparisons"]), k)
                require(
                    set(audit["pvalues"]) == set(METHODS)
                    and min(min(pair) for pair in audit["pvalues"].values()) >= 0.001,
                    k,
                )
    require("cpu-ok" in (root / "cpu-sampling.log").read_text(), "Missing CPU gate")
    require(
        set(
            command(
                "git", "diff", "--name-only", OLD_SHA, GATE, "--", "python"
            ).splitlines()
        )
        == {
            "python/sglang/kernels/ops/attention/lcs_v2.py",
            "python/sglang/srt/speculative/lcs_info.py",
            "python/sglang/srt/speculative/lcs_utils.py",
        },
        "regression scope",
    )
    for model in ("Ouro-2.6B-Thinking", "Huginn-3.5B", "Raven-Llama-3.2"):
        result = acquire(f"regression/{model}/*/passed.json", REGRESSION)
        outs = result["outputs"]
        require(
            result["revision"] == REGRESSION
            and set(outs) == set(METHODS)
            and all(v == outs["ar"] for v in outs.values()),
            model,
        )
    mq = acquire("mqcheck/*/passed.json")
    require(
        mq["host"] == "a11"
        and mq["revision"] == GATE
        and acquire("mqcheck/*/exit.json")["rc"] == 0,
        "MQ SDPA",
    )
    ab = acquire("ab/summary.json")
    require(
        ab == aggregate(GATE) and min(ab["throughput"], ab["verify"]) > 1,
        "A11 LCS comparison",
    )
    return evidence


def tokenizer():
    import sglang
    from sglang.srt.utils.hf_transformers import get_tokenizer

    require(
        Path(sglang.__file__).resolve() == REPO / "python/sglang/__init__.py",
        "Unexpected SGLang",
    )
    tok = get_tokenizer(str(M))
    require(
        tok.chat_template == (M / "chat_template.jinja").read_text(), "Dory template"
    )
    return tok


def prepare(dest):
    import prompts
    from tokenizers import Tokenizer

    gate = verify_gate()
    require(
        {k: file_hash(M / k) for k in CHECKPOINT} == CHECKPOINT,
        "Changed checkpoint bytes",
    )
    tok = tokenizer()
    raw = Tokenizer.from_file(str(M / "tokenizer.json"))
    sources = {}
    for ds, n in COUNTS.items():
        path, key, count = prompts.DATASETS[ds]
        if path.is_relative_to(prompts.DATA):
            path = (
                ROOT.parent
                / PREVIOUS.name
                / "assets/datasets"
                / path.relative_to(prompts.DATA)
            )
            prompts.DATASETS[ds] = (path, key, count)
        turns, files = prompts.source(ds)
        rows = [prompts.render(tok, M.name, t) for t in turns]
        require(
            len(rows) == n
            and all(
                len(row["input_ids"]) + 144 <= 4096
                and row["input_ids"]
                == raw.encode(row["text"], add_special_tokens=False).ids
                for row in rows
            ),
            ds,
        )
        target = dest / "inputs" / (ds + ".json")
        once(target, rows)
        sources[ds] = {"files": files, "count": n, "sha256": file_hash(target)}
    once(
        dest / "inputs/chat-template.json",
        {"chat_template": tok.chat_template, "add_generation_prompt": True},
    )
    manifest = {
        "runtime_sha": dest.parent.name,
        "gate": GATE,
        "gate_files": gate,
        "model": M.name,
        "weights": CHECKPOINT,
        "tokenizer_sha256": file_hash(M / "tokenizer.json"),
        "python": sys.executable,
        "source": str(REPO / "python/sglang"),
        "datasets": sources,
        "loops": 4,
        "cache": "per_loop",
        "eos": [2, 11],
        "limit": 128,
        "matrix": matrix(),
    }
    once(dest / "manifest.json", manifest)
    print("Prepared", dest, digest(manifest), flush=True)


def binding(dest, group, card, manifest):
    require(
        card["host"] == "a13"
        and card["index"] in VALID["a13"]
        and card["uuid"].startswith("GPU-"),
        "Invalid device",
    )
    require(
        manifest["runtime_sha"] == dest.parent.name
        and manifest["matrix"][group["key"]] == group,
        "Wrong revision or group",
    )
    return {
        **group,
        "runtime_sha": dest.parent.name,
        "host": card["host"],
        "index": card["index"],
        "uuid": card["uuid"],
        "manifest_sha256": digest(manifest),
        "source_sha256": manifest["datasets"][group["dataset"]]["sha256"],
    }
