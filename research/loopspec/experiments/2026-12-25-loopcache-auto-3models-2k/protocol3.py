"""Read Track A inputs only. Every device operation is scoped to this campaign."""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-25-loopcache-auto-2k"))
import diagnose as d
from diagnose import BASE, BASE_HASH, BENCH, legacy, m, read, require

TRACK = d.old.old
CARDS = {"a12": range(8), "a13": range(1, 8)}
m.devices.VALID = CARDS
MODELS = {m.SHORT[x]: x for x in (m.HUG, m.RAVEN, m.DORY_NAME)}
DATA = ("AIME25", "MT-Bench", "HumanEval", "MATH-500", "MBPP", "GSM8K")
LOG = m.HOME / "experiments/loopspec" / HERE.name
os.environ["ROOT"] = str(BASE)
command = m.devices.command
__all__ = [
    "BASE",
    "BENCH",
    "CARDS",
    "DATA",
    "LOG",
    "MODELS",
    "TRACK",
    "command",
    "d",
    "legacy",
    "m",
    "read",
    "require",
]


def manifest():
    require(m.sha(BASE / "manifest.json") == BASE_HASH, "Track A drift")
    return read(BASE / "manifest.json")


def workspace():
    require(
        m.HOST in CARDS and command("hostname", "-f") == m.HOST + ".mit.edu", "host"
    )
    require(
        Path.cwd() == HERE.parents[3]
        and os.environ["PYTHONPATH"] == str(Path.cwd() / "python"),
        "checkout",
    )
    require(
        command("git", "branch", "--show-current") == "loopspec-test"
        and not command("git", "status", "--porcelain"),
        "worktree",
    )
    return command("git", "rev-parse", "HEAD")


def matrix():
    out = {
        k: j
        for k, j in m.matrix().items()
        if j["dataset"] in DATA
        and j["model"] in MODELS.values()
        and j["mode"] == "greedy"
    }
    require(len(out) == 42, "matrix")
    return out


def inputs(model, ds):
    require(model in MODELS.values() and ds in DATA, "unsupported input")
    spec = manifest()["models"][model]
    path = Path(spec["path"])
    require(
        m.sha(path / "config.json") == spec["config_sha256"]
        and m.sha(path / "tokenizer.json") == spec["tokenizer_sha256"],
        "model drift",
    )
    require(
        spec["depth"] == (4 if model == m.DORY_NAME else 32)
        and spec["stop_token_ids"] == m.STOPS[model],
        "configuration",
    )
    source = BASE / "inputs" / m.SHORT[model] / (ds + ".json")
    require(m.sha(source) == spec["inputs"][ds]["sha256"], "frozen inputs")
    rows = read(source)
    require(len(rows) == m.COUNTS[ds], "size")
    return rows


def cases(model, b, grid):
    raw = inputs(model, "MATH-500")
    bank = [x["input_ids"] for x in raw]
    if grid == "audit":
        continued = bank[:1]
        bank.sort(key=len)
        long_ids = [token for sample in bank[-10:] for token in sample][:1280]
        require(len(long_ids) == 1280, "long context")
        return {
            "short": [bank[99]],
            "continued": continued,
            "long": [long_ids],
            "paired": bank[110 : 110 + min(b, 4)],
        }
    return {f"b{b}": bank[:b]}


def card(index):
    require(index in CARDS.get(m.HOST, ()), "not admitted")
    c = m.devices.inventory(index)
    return {k: c[k] for k in ("host", "index", "uuid")}
