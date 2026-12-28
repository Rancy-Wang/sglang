"""Additional untimed, outcome-stratified checks. No writes to the main matrix."""

import sys
import time
from pathlib import Path

# The driver checkout may contain later changes. Run only the pinned benchmark.
DRIVER = Path(__file__).resolve()
sys.path.insert(
    0, str(Path.cwd() / "research/loopspec/experiments" / DRIVER.parent.name)
)

import protocol as p
import runner
from protocol import m, read, require

RUNTIME = "5fd83a2299127e577f016b9c98b0ea5bdf2f6d46"
LIMIT = 128


def select(pure, hybrid):
    groups = {k: [] for k in ("same", "different", "pure_only", "hybrid_only")}
    for i in sorted(pure.keys() | hybrid.keys()):
        x, y = pure.get(i), hybrid.get(i)
        if any(
            e and not (0 < e["first"] < LIMIT and e["ar"] and e["observed"])
            for e in (x, y)
        ):
            continue
        if x and y:
            label = (
                "same"
                if all(x[k] == y[k] for k in ("first", "ar", "observed"))
                else "different"
            )
        else:
            label = "pure_only" if x else "hybrid_only"
        if len(groups[label]) < 2:
            groups[label].append(i)
    require(all(len(g) == 2 for g in groups.values()), "insufficient examples")
    return [(i, label) for label, indices in groups.items() for i in indices]


def diagnose(root, job, path):
    model, key = job["model"], job["key"]
    spec = p.manifest(root)["models"][model]
    src = p.inputs(spec, model, job["dataset"])
    seg = root / "jobs" / key / "full"
    original = read(root / "settled" / (key + ".json"))
    require(original == p.bind(root, p.active()[key], original), "main binding")
    errors = {}
    for method in p.METHODS[1:]:
        differences = read(seg / method / "audit.json")["errors"]
        require(
            len(differences) == read(seg / method / "result.json")["first_diffs"],
            "count",
        )
        errors[method] = {d["index"]: d for d in differences}
    cases = select(*errors.values())
    report = {
        "runtime_sha": p.revision(root),
        "driver_sha": m.devices.command(
            "git", "-C", str(DRIVER.parent), "rev-parse", "HEAD"
        ),
        "original": original,
        "replay": job,
        "limit": LIMIT,
        "services": {},
        "cases": [],
    }
    prompts = [src[i] for i, _ in cases]
    for i, label in cases:
        report["cases"].append(
            {
                "index": i,
                "stratum": label,
                "original_differences": {k: v.get(i) for k, v in errors.items()},
                "matched_original_prefix": {},
                "first_differences": {},
            }
        )
    for method in p.METHODS:
        point, rows = runner.probe(
            root, job, path / method, method, prompts, LIMIT, audit=True
        )
        report["services"][method] = {
            k: point[k]
            for k in (
                "service",
                "num_retractions",
                "replayed_argmax",
                "counts",
                "tail_calls",
            )
        }
        if method == "ar":
            reference = rows
        for case, base, row in zip(report["cases"], reference, rows, strict=True):
            index = case["index"]
            orig = read(seg / method / "raw" / p.old.name(index, 0))
            require(
                orig["binding"] == original
                and orig["input_ids"] == row["input_ids"]
                and dict(orig["sampling_params"], max_new_tokens=LIMIT)
                == row["sampling_params"],
                "prompt or protocol",
            )
            out = orig["output_ids"][0][:LIMIT]
            case["matched_original_prefix"][method] = out == row["output_ids"][0]
            if method != "ar":
                diffs = runner.greedy_diffs([base], [row])
                if diffs:
                    d = diffs[0]
                    d.pop("prompt")
                    original_diff = case["original_differences"][method]
                    d["reproduced"] = bool(
                        original_diff
                        and all(
                            case["matched_original_prefix"][k] for k in ("ar", method)
                        )
                        and all(
                            original_diff[k] == d[k]
                            for k in ("first", "ar", "observed")
                        )
                    )
                case["first_differences"][method] = diffs
    p.once(path / "audit.json", report)
    print("diagnostic", path / "audit.json", flush=True)


def main():
    root = p.workspace()
    require(p.HOST == "a13" and p.revision(root) == RUNTIME, "only pinned A13 runtime")
    runner.gated(root)
    name, index = sys.argv[1:]
    key = f"{name}-greedy-GSM8K-b1"
    require(key in p.active() and int(index) in p.CARDS[p.HOST], "scope")
    card = p.inventory(int(index))
    job = p.bind(root, p.active()[key], card)
    with p.legacy.reservation(p.BASE, card), p.device(root, card):
        path = root / "diagnostics" / key / str(time.time_ns())
        print("start", path, job["uuid"], flush=True)
        diagnose(root, job, path)


if __name__ == "__main__":
    try:
        main()
    except (BlockingIOError, InterruptedError, FileExistsError) as exc:
        print("DEFER", exc, flush=True)
        sys.exit(75)
