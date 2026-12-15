"""Immutable job and pairing definitions shared by smoke, alignment and main."""

import json
from pathlib import Path
import time
import sys
import subprocess

from prompts import DATASETS, INPUTS, MODELS, ROOT, STOPS, digest, save
from safety import HOST, fast_env, inventory
from paper_schema import (
    BASE_METHODS,
    METHODS,
    SEGMENT,
    V1_LABEL,
    base_spec,
    split_group,
)

HERE = Path(__file__).resolve().parent
BATCHES = (1, 2, 4, 8, 16)
SCALED = ("MATH-500", "HumanEval")
MODES = ("greedy", "sampling")


def methods(model, *, main=True):
    result = list(BASE_METHODS)
    if model == MODELS[0] or (main and model == MODELS[1]):
        result += METHODS
    return result


def key(spec):
    return "__".join(
        [
            spec["stage"],
            spec["model"],
            "-".join(spec["datasets"]),
            str(spec["batch"]),
            MODES[int(spec["sampling"])],
        ]
    )


def spec(stage, model, datasets, b, mode):
    if not datasets or any(ds not in DATASETS for ds in datasets):
        raise ValueError("Only paper datasets are supported")
    if stage == "align" and (tuple(datasets) != SCALED or b not in BATCHES):
        raise ValueError("Alignment requires the two scaled paper datasets")
    if stage in ("smoke", "law") and b != 1:
        raise ValueError("Smoke and distribution checks require batch one")
    if stage == "main" and (
        len(datasets) != 1
        or datasets[0] not in DATASETS
        or b not in BATCHES
        or (b > 1 and datasets[0] not in SCALED)
    ):
        raise ValueError("Invalid paper matrix cell")
    m = methods(model, main=stage == "main")
    if stage == "smoke":
        m = [
            "ar",
            "fg-fixed",
            "fg-cost",
            *[x for x in m if x not in ("ar", "fg-fixed", "fg-cost")],
        ]
    reps, limit = 1, 128
    if stage == "smoke":
        limit = 24
    elif stage == "align":
        m = [
            "ar",
            "ref-fixed",
            "fg-fixed",
            "ref-cost",
            "fg-cost",
            "lcs",
            "lcsh-dflash2",
        ]
        reps = 3
    elif stage == "law":
        reps, limit = 128, 8
        if model == MODELS[0]:
            m += ["ref-fixed", "ref-cost"]
    elif stage != "main":
        raise ValueError(stage)
    return dict(
        stage=stage,
        model=model,
        datasets=list(datasets),
        batch=b,
        sampling=mode == "sampling",
        methods=m,
        repeats=reps,
        limit=limit,
    )


def nucleus_job():
    """Single diagnostic, deliberately outside both evidence manifests."""
    return dict(
        spec("law", MODELS[1], ["GSM8K"], 1, "sampling"),
        stage="nucleus",
        repeats=1,
    )


def profile_jobs():
    """Isolate the two endpoint batches from every performance table."""
    return [
        dict(
            spec("smoke", MODELS[0], ["MATH-500"], 1, "greedy"),
            stage="profile",
            batch=batch,
            methods=["ar", "fg-fixed"] + extra,
        )
        for batch, extra in [(1, []), (16, ["lcs", "lcsh-dflash2"])]
    ]


def release_jobs():
    """Frozen service smoke. Keep the previous full campaign separately auditable."""
    plan = []
    for model in MODELS:
        pure = model == MODELS[0]
        for mode in MODES if pure else ["greedy"]:
            datasets = (
                ["GSM8K", "MATH-500", "HumanEval", "BBH"] if pure else ["MATH-500"]
            )
            plan.append(
                dict(
                    spec("smoke", model, datasets, 1, mode),
                    stage="release",
                    limit=32,
                    methods=["ar", "dflash2"] if pure else ["ar"],
                )
            )
    return plan


def jobs(main=False):
    if main:
        return [
            spec("main", model, [ds], b, mode)
            for model in MODELS
            for ds in DATASETS
            for b in (BATCHES if ds in SCALED else (1,))
            for mode in MODES
        ]
    smoke = [spec("smoke", m, DATASETS, 1, mode) for m in MODELS for mode in MODES]
    law = [spec("law", m, ["GSM8K"], 1, "sampling") for m in MODELS]
    align = [
        spec("align", MODELS[0], SCALED, b, mode) for b in BATCHES for mode in MODES
    ]
    return smoke + law + align


def matrix(base=None, *, approved=False):
    """One row per immutable group, including explicit remainder sizes."""
    for j in jobs(True):
        (ds,) = j["datasets"]
        n, b = DATASETS[ds][2], j["batch"]
        model = j["model"]
        state, binding = ("queued" if approved else "blocked_stage1"), {}
        if base is not None:
            folder = base / key(j)
            if (folder / "binding.json").is_file():
                binding = read(folder / "binding.json")
                if (
                    any(binding[k] != v for k, v in base_spec(j).items())
                    or binding["env"]["sha"] != base.name
                ):
                    raise ValueError("Ledger binding drift")
                state = "running"
                if (folder / "failed.json").is_file():
                    state = "failed"
                elif (folder / "result.json").is_file():
                    res = read(folder / "result.json")
                    if res["binding"] != binding:
                        raise ValueError("Result and binding disagree")
                    state = "needs_review" if res["issues"] else "complete"
                    if split_group(j) and state == "complete":
                        from paper_ouro14 import checked_rows

                        extra = base / SEGMENT / folder.name
                        if (extra / "failed.json").exists():
                            state = "failed"
                        elif not (extra / "result.json").exists():
                            state = "running"
                        else:
                            checked_rows(folder, res)
        yield dict(
            model=model,
            dataset=ds,
            batch=b,
            decoding_mode=MODES[int(j["sampling"])],
            source_rows=n,
            full_batches=n // b,
            tail_rows=n % b,
            turns=1 + int(ds == "MT-Bench"),
            methods="|".join(j["methods"]),
            status=state,
            host=binding.get("host", ""),
            gpu_uuid=binding.get("uuid", ""),
            dflash2={
                MODELS[0]: "checkpoint present",
                MODELS[1]: V1_LABEL,
            }.get(model, "out of scope"),
        )


def read(file):
    return json.loads(file.read_bytes())


def inputs(model, ds):
    if ds not in DATASETS:
        raise ValueError("Unknown benchmark dataset")
    folder = INPUTS / model
    if read(folder / "contract.json")["stop_ids"] != STOPS[model]:
        raise ValueError("Stop conditions changed")
    payload = read(folder / (ds + ".json"))
    rows = payload["rows"]
    if len(rows) != DATASETS[ds][2]:
        raise ValueError("Expected full source split")
    return rows


def split(specification):
    # A remainder is processed on its own real graph at the original UUID.
    # It contributes to coverage, never to the full-B timing denominator.
    cohorts = {}
    model = specification["model"]
    b = specification["batch"]
    for ds in specification["datasets"]:
        rows = inputs(model, ds)
        if specification["stage"] == "align":
            # The same 16 questions at every size, in source order.
            rows = rows[:16]
            if len(rows) != 16 or len(rows) % b:
                raise ValueError("Partial alignment cohort")
        elif specification["stage"] != "main":
            rows = rows[:b]
        for offset in range(0, len(rows), b):
            chosen = rows[offset : offset + b]
            cohorts.setdefault(len(chosen), []).append(
                dict(
                    dataset=ds,
                    start=offset,
                    stops=STOPS[model],
                    rows=chosen,
                )
            )
    return cohorts


def bind(folder, specification, env, uuid):
    folder.mkdir(parents=True, exist_ok=True)
    contract = dict(**specification, uuid=uuid, host=HOST, env=env)
    meta = folder / "binding.json"
    try:
        with meta.open("x") as f:
            json.dump(contract, f, allow_nan=False)
    except FileExistsError:
        if read(meta) != contract:
            raise ValueError("Cannot move, reconfigure, or repin a paired group")
    paths = []
    for actual, cases in split(specification).items():
        sub = folder / ("full" if actual == specification["batch"] else "tail")
        tmp = (json.dumps(cases, ensure_ascii=False, allow_nan=False) + "\n").encode()
        job = {
            **contract,
            "batch": actual,
            "requested_batch": specification["batch"],
            "input_sha256": digest(tmp),
        }
        if (sub / "job.json").exists():
            if (
                job != read(sub / "job.json")
                or digest((sub / "cases.json").read_bytes()) != job["input_sha256"]
            ):
                raise ValueError("Persisted group changed")
        else:
            save(sub / "cases.json", cases)
            save(sub / "job.json", job)
        paths.append(sub)
    return paths


def verify_oracle(sub):
    from report import audit_greedy

    evidence, issues = audit_greedy(sub, "ar")
    save(sub / "ar-differences.json", evidence)
    if issues:
        raise RuntimeError(("Unresolved full-depth AR discrepancy", issues[:3]))


def run(folder, specification, env, uuid):
    if specification["stage"] == "main":
        from safety import run_root

        if specification not in jobs(True) or folder.resolve() != run_root(
            env["sha"], True
        ) / key(specification):
            raise ValueError("Invalid formal job or result destination")
        if (folder / "result.json").exists():
            raise ValueError("Refusing to re-run a settled source")
        specification = base_spec(specification)
    paths = bind(folder, specification, env, uuid)
    for sub in paths:
        for method in specification["methods"]:
            directory = sub / method
            if (directory / "done.json").exists():
                if (
                    method == "ar"
                    and not specification["sampling"]
                    and specification["stage"] != "main"
                ):
                    verify_oracle(sub)
                continue
            for _ in range(60):
                if uuid in inventory()["idle"]:
                    break
                time.sleep(2)
            else:
                raise RuntimeError(
                    "Assigned UUID still occupied, no other GPU may replace it"
                )
            directory.mkdir(exist_ok=True)
            stamp = str(time.time_ns())
            log = directory / (stamp + ".log")
            with log.open("x") as f:
                cmd = [sys.executable, str(HERE / "bench.py"), str(sub), method]
                proc = subprocess.Popen(
                    cmd,
                    cwd=directory if specification["stage"] == "main" else ROOT,
                    env=fast_env(uuid),
                    stdout=f,
                    stderr=subprocess.STDOUT,
                )
                launch = dict(
                    pid=proc.pid,
                    cmd=cmd,
                    log=str(log),
                    uuid=uuid,
                    host=HOST,
                    start=time.time(),
                )
                save(directory / (stamp + ".launch.json"), launch)
                code = proc.wait()
                save(
                    directory / (stamp + ".exit.json"),
                    dict(**launch, exit=code, end=time.time()),
                )
            if code or not (directory / "done.json").exists():
                raise RuntimeError((key(specification), method, code, str(log)))
            if (
                method == "ar"
                and not specification["sampling"]
                and specification["stage"] != "main"
            ):
                verify_oracle(sub)
    if specification in profile_jobs():
        profiles = {}
        for method in specification["methods"]:
            data = read(folder / "full" / method / "0-0-0.json")
            if not data["diagnostic_only"]:
                raise RuntimeError("Profile result marked as a timed measurement")
            profiles[method] = data["kernel_profile"]
        result = dict(
            diagnostic=True,
            issues=[],
            profiles=profiles,
            binding=read(folder / "binding.json"),
        )
        save(folder / "result.json", result)
        return result
    if specification == nucleus_job():
        traces = {}
        for method in specification["methods"]:
            data = read(folder / "full" / method / "0-0-0.json")
            traces[method] = dict(ids=data["output_ids"][0], steps=data["nucleus"])
        result = dict(diagnostic=True, issues=[], traces=traces)
        save(folder / "result.json", result)
        return result
    from report import summarize

    return summarize(folder, env)
