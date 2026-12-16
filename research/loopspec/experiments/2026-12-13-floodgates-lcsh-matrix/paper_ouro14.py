"""Run and validate the last two methods of each seven-method Ouro-1.4B group."""

import argparse
import fcntl
import hashlib
import subprocess
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from campaign import HERE, bind, jobs, key, read
from paper_schema import METHODS, WEIGHT, SEGMENT, base_spec
from prompts import DATASETS, MODELS, model_path, save
from safety import HOST, identity, run_root, fast_env, inventory
from watch_claims import (
    A10_EXTRA,
    PAPER,
    PAPER_HOSTS,
    SHA,
    approved_device,
    local_device,
)

MODEL = MODELS[1]
DRAFT = Path.home() / "models" / (MODEL + "-DFlash2")
TRAIN_TARGET = Path.home() / "models" / MODEL
MANIFEST = "0586e851d1d3aca313f7cb45001337a9422e649f0d32ef460e02cde8481fa6ec"
TARGET = "6730581fd366f6d1689728c61637520228385cdfc17c0b24f19aa840b00565fb"
EXTRA = PAPER / SEGMENT


def checksum(path):
    tag = path.stat()
    with path.open("rb") as stream:
        value = hashlib.file_digest(stream, "sha256").hexdigest()
    end = path.stat()
    if (
        tag.st_ino != end.st_ino
        or tag.st_dev != end.st_dev
        or tag.st_size != end.st_size
        or tag.st_mtime_ns != end.st_mtime_ns
        or tag.st_ctime_ns != end.st_ctime_ns
    ):
        raise ValueError("Changed during verification")
    return value


def verify_draft(directory):
    path = directory / "export-manifest.json"
    if directory != DRAFT or directory.resolve() != DRAFT or checksum(path) != MANIFEST:
        raise ValueError("Unreviewed Ouro-1.4B export")
    manifest = read(path)
    files = manifest["artifacts"]
    if (
        manifest["full_epoch"] is not True
        or manifest["global_step"] != 13961
        or manifest["consumed_samples"] != manifest["train_rows"]
        or manifest["target_model_path"] != str(TRAIN_TARGET)
        or manifest["total_ut_steps"] != 4
        or manifest["physical_layers"] != 24
        or manifest["target_layer_ids"] != [1, 6, 11, 16, 21]
        or files["model.safetensors"] != WEIGHT
        or "config.json" not in files
        or {p.name for p in directory.glob("*.safetensors")} != {"model.safetensors"}
    ):
        raise ValueError("Incomplete or incompatible export")
    for name, digest in files.items():
        item = directory / name
        if (
            item.parent != directory
            or item.resolve() != item
            or checksum(item) != digest
        ):
            raise ValueError(("Draft artifact mismatch", name))


def verify_targets():
    verify_draft(DRAFT)
    source = model_path(MODEL)
    for name in (
        "model.safetensors",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "merges.txt",
        "vocab.json",
        "configuration_ouro.py",
        "modeling_ouro.py",
    ):
        digest = checksum(source / name)
        if digest != checksum(TRAIN_TARGET / name) or (
            name == "model.safetensors" and digest != TARGET
        ):
            raise ValueError(("Training and serving targets differ", name))


def paired(base, spec, env):
    folder = base / key(spec)
    if not (folder / "binding.json").exists():
        return "", "", "waiting_for_binding"
    binding = read(folder / "binding.json")
    host, uuid = binding["host"], binding["uuid"]
    if (
        binding != {**base_spec(spec), "host": host, "uuid": uuid, "env": env}
        or not approved_device(host, uuid)
        or env["sha"] != SHA
    ):
        raise ValueError("Unapproved pairing")
    batch = spec["batch"]
    tail = DATASETS[spec["datasets"][0]][2] % batch
    for cohort, actual in (("full", batch), ("tail", tail)):
        if not actual:
            continue
        sub = folder / cohort
        if not (sub / "job.json").is_file():
            return host, uuid, "waiting_for_inputs"
        job = read(sub / "job.json")
        if job != {
            **binding,
            "requested_batch": batch,
            "batch": actual,
            "input_sha256": checksum(sub / "cases.json"),
        }:
            raise ValueError("Input or binding drift")
        for method in ("ar", "lcs"):
            done = sub / method / "done.json"
            if not done.is_file():
                return host, uuid, "waiting_for_" + method
            service = read(sub / method / "launch.json")
            if (
                read(done) != {"ok": True}
                or service["uuid"] != uuid
                or service["host"] != host
                or service["command"][1:3] != ["-m", "sglang.launch_server"]
            ):
                raise ValueError("Missing paired service evidence")
    return host, uuid, "base_ready"


def ledger(env):
    for spec in jobs(True):
        if spec["model"] != MODEL:
            continue
        host, uuid, state = paired(PAPER, spec, env)
        yield {
            "group": key(spec),
            "dataset": spec["datasets"][0],
            "batch": spec["batch"],
            "mode": "sampling" if spec["sampling"] else "greedy",
            "host": host,
            "gpu_uuid": uuid,
            "base": state,
            "methods": "|".join(METHODS),
            "draft_sha256": WEIGHT,
            "target_sha256": TARGET,
            "engine_sha": SHA,
        }


def paired_row(row, original):
    fields = (
        "host",
        "uuid",
        "sha",
        "model",
        "stage",
        "mode",
        "dataset",
        "cohort",
        "batch",
        "requested_batch",
        "input_hash",
        "samples",
        "clock",
        "prompt_tokens",
    )
    if (
        row["method"] not in METHODS
        or original["method"] != "ar"
        or row["clock"] != "http-stream"
        or row["sha"] != SHA
        or row["model"] != MODEL
        or not approved_device(row["host"], row["uuid"])
        or any(row[k] != original[k] for k in fields)
        or not (original["whole_decode_tok_s"] > 0 and row["whole_decode_tok_s"] > 0)
    ):
        raise ValueError("Unpaired addendum row")
    return {
        **row,
        "draft_sha256": WEIGHT,
        "ar_whole_decode_tok_s": original["whole_decode_tok_s"],
        "speedup_over_ar": row["whole_decode_tok_s"] / original["whole_decode_tok_s"],
    }


def sync_inputs(source, sub, *, readonly=False, version=None):
    job = read(sub / "job.json")
    expected = dict(methods=list(METHODS)) if version is None else version
    if (
        job != {**read(source / "job.json"), **expected}
        or checksum(source / "cases.json") != job["input_sha256"]
        or checksum(sub / "cases.json") != job["input_sha256"]
    ):
        raise ValueError("Addendum input drift")
    if job["datasets"] == ["MT-Bench"]:
        for i in range(len(read(source / "cases.json"))):
            name = f"history-{i}.json"
            history = read(source / name)
            if not readonly and not (sub / name).exists():
                save(sub / name, history)
            if read(sub / name) != history:
                raise ValueError("Second-turn history changed")
    return job


def measure_method(sub, method, uuid, guards, *, extra=EXTRA, model=MODEL, draft=DRAFT):
    directory = sub / method
    done = directory / "done.json"
    if not done.exists():
        if (
            (PAPER / "pause").exists()
            or (extra / "pause").exists()
            or not guards(PAPER, addendum=True)
            or uuid not in inventory()["idle"]
        ):
            return False
        directory.mkdir(exist_ok=True)
        log = directory / f"{time.time_ns()}.log"
        cmd = [sys.executable, str(HERE / "bench.py"), str(sub), method]
        with log.open("x") as stream:
            child = subprocess.Popen(
                cmd,
                cwd=directory,
                env=fast_env(uuid),
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            meta = dict(
                pid=child.pid,
                cmd=cmd,
                log=str(log),
                uuid=uuid,
                host=HOST,
                start=time.time(),
            )
            save(log.with_suffix(".launch.json"), meta)
            code = child.wait()
            save(
                log.with_suffix(".exit.json"), dict(**meta, exit=code, end=time.time())
            )
        if code or not done.exists():
            notice = log.with_suffix(".launch.yield.json")
            tail = log.read_text(errors="replace").rstrip()[-4096:]
            if (
                code in (-2, 1)
                and notice.is_file()
                and read(notice)["bench"] == child.pid
                and read(notice)["other"]
                and (code == -2 or tail.endswith("KeyboardInterrupt"))
                or code == 1
                and f"GPU {uuid} is unavailable" in tail
            ):
                print("supplement preempted", method, uuid, log, flush=True)
                return False
            raise RuntimeError((method, code, str(log)))
    check_service(directory, method, HOST, uuid, model=model, draft=draft)
    return True


def check_service(directory, method, host, uuid, *, model=MODEL, draft=DRAFT):
    service = read(directory / "launch.json")
    cmd = service["command"]
    algo = "DFLASH" if method == "dflash2" else "LCSH"
    if (
        (service["host"], service["uuid"]) != (host, uuid)
        or cmd[1:3] != ["-m", "sglang.launch_server"]
        or read(directory / "done.json") != {"ok": True}
        or any(
            cmd[cmd.index(flag) + 1] != wanted
            for flag, wanted in (
                ("--model-path", str(model_path(model))),
                ("--speculative-algorithm", algo),
                ("--speculative-draft-model-path", str(draft)),
                ("--ouro-decode-profile", "optimized"),
            )
        )
    ):
        raise ValueError("Unexpected addendum service")


def check_segment(source, original):
    b = original["binding"]
    folder = source.parent / SEGMENT / source.name
    host = b["host"]
    if (
        original["issues"]
        or b != read(source / "binding.json")
        or b != base_spec(b)
        or key(b) != source.name
        or b["env"]["sha"] != SHA
        or b["model"] != MODEL
        or b["stage"] != "main"
        or not approved_device(host, b["uuid"])
        or read(folder / "binding.json") != dict(b, methods=list(METHODS))
        or read(folder.parent / f"verified-{host}.json")
        != dict(env=b["env"], host=host, draft=WEIGHT, target=TARGET, export=MANIFEST)
    ):
        raise ValueError("Unverified v1 binding or checkpoint")
    return folder


def checked_rows(source, original):
    """Read the two immutable segments on any reporting host. Never rewrite either."""
    folder = check_segment(source, original)
    data = read(folder / "result.json")
    b = original["binding"]
    ar = {r["cohort"]: r for r in original["rows"] if r["method"] == "ar"}
    cohorts = {"full"}
    if DATASETS[b["datasets"][0]][2] % b["batch"]:
        cohorts.add("tail")
    expected = {(k, m) for k in cohorts for m in METHODS}
    if (
        data["issues"]
        or data["binding"] != dict(b, methods=list(METHODS))
        or data["source_sha256"] != checksum(source / "result.json")
        or ar.keys() != cohorts
        or len(data["rows"]) != len(expected)
        or {(r["cohort"], r["method"]) for r in data["rows"]} != expected
    ):
        raise ValueError("Incomplete or changed v1 evidence")
    for part, baseline in ar.items():
        job = sync_inputs(source / part, folder / part, readonly=True)
        if (baseline["host"], baseline["uuid"], baseline["input_hash"]) != (
            b["host"],
            b["uuid"],
            job["input_sha256"],
        ):
            raise ValueError("AR and v1 inputs or GPU differ")
    for row in data["rows"]:
        check_service(
            folder / row["cohort"] / row["method"], row["method"], b["host"], b["uuid"]
        )
        if paired_row(row, ar[row["cohort"]]) != row:
            raise ValueError("Incorrect paired v1 speedup or weight")
    return data["rows"]


def refresh(env):
    from report import csv_file

    with (EXTRA / ".summary.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger_rows = list(ledger(env))
        csv_file(EXTRA / "base-eligibility.csv", ledger_rows)
        rows = []
        for item in ledger_rows:
            name = item["group"]
            path = EXTRA / name / "result.json"
            if not path.is_file():
                continue
            original = read(PAPER / name / "result.json")
            if item["base"] != "base_ready":
                raise ValueError("Original AR/LCS incomplete")
            rows.extend(checked_rows(PAPER / name, original))
        if rows:
            csv_file(EXTRA / "summary.csv", rows)


def supplement(base, env, uuid, plan, lease, guards):
    """Finish a seven-method group under the original controller's UUID lease."""
    import report
    from paper_progress import measure

    if (
        HOST not in PAPER_HOSTS
        or not local_device(HOST, uuid)
        or base != PAPER
        or env["sha"] != SHA
        or EXTRA.resolve() != EXTRA
    ):
        raise ValueError("Wrong addendum host or path")
    guard_pid = "guard-add-extra-a10.pid" if A10_EXTRA else f"guard-add-{HOST}.pid"
    if not (PAPER / guard_pid).is_file() or (EXTRA / "pause").exists():
        return False
    for spec in plan:
        if spec["model"] != MODEL or spec["stage"] != "main":
            continue
        name = key(spec)
        source = PAPER / name
        folder = EXTRA / name
        result = source / "result.json"
        if (
            not result.is_file()
            or (source / "failed.json").exists()
            or (base / "locks" / name).exists()
            or (folder / "result.json").exists()
            or (folder / "failed.json").exists()
            or paired(base, spec, env) != (HOST, uuid, "base_ready")
        ):
            continue
        with lease(EXTRA / "locks" / name) as got:
            if (
                not got
                or (folder / "result.json").exists()
                or (folder / "failed.json").exists()
            ):
                continue
            try:
                original = read(result)
                if (
                    original["binding"]
                    != {**base_spec(spec), "host": HOST, "uuid": uuid, "env": env}
                    or original["issues"]
                    or spec not in jobs(True)
                    or read(EXTRA / f"verified-{HOST}.json")
                    != dict(
                        env=env, host=HOST, draft=WEIGHT, target=TARGET, export=MANIFEST
                    )
                    or read(PAPER / "approval.json") != report.require_gate(env)
                ):
                    raise ValueError("Unverified AR or model checkpoint")
                if not guards(PAPER, addendum=True):
                    return True
                print("supplement", name, HOST, uuid, flush=True)
                verify_draft(DRAFT)
                rows = []
                parts = bind(folder, {**spec, "methods": list(METHODS)}, env, uuid)
                for sub in parts:
                    job = sync_inputs(source / sub.name, sub)
                    (ar,) = [
                        r
                        for r in original["rows"]
                        if r["cohort"] == sub.name and r["method"] == "ar"
                    ]
                    for method in METHODS:
                        if not measure_method(sub, method, uuid, guards):
                            return True
                        rows.append(paired_row(measure(sub, job, method, report), ar))
                verify_draft(DRAFT)
                if read(result) != original:
                    raise ValueError("Original evidence changed")
                report.csv_file(folder / "summary.csv", rows)
                save(
                    folder / "result.json",
                    dict(
                        binding=read(folder / "binding.json"),
                        rows=rows,
                        issues=[],
                        source_sha256=checksum(result),
                    ),
                )
                refresh(env)
                print("supplement complete", name, HOST, uuid, flush=True)
            except Exception:
                save(
                    folder / "failed.json",
                    dict(
                        host=HOST,
                        uuid=uuid,
                        time=time.time(),
                        error=traceback.format_exc(),
                    ),
                )
                raise
            return True
    return False


def inspect(write):
    from bench import service_command
    from report import csv_file, require_gate

    env = identity()
    if (
        env["sha"] != SHA
        or run_root(SHA, True) != PAPER
        or EXTRA.resolve() != EXTRA
        or read(PAPER / "approval.json")["env"] != env
    ):
        raise ValueError("Wrong paper campaign")
    require_gate(env)
    verify_targets()
    for batch in (1, 2, 4, 8, 16):
        for method, algorithm in zip(METHODS, ("DFLASH", "LCSH"), strict=True):
            cmd = service_command(MODEL, method, 12345, batch, 768)
            for flag, wanted in (
                ("--model-path", str(model_path(MODEL))),
                ("--speculative-draft-model-path", str(DRAFT)),
                ("--speculative-algorithm", algorithm),
                ("--ouro-decode-profile", "optimized"),
            ):
                if cmd[cmd.index(flag) + 1] != wanted:
                    raise ValueError("Unexpected service command")
    rows = list(ledger(env))
    if len({r["group"] for r in rows}) != len(rows) or len(rows) != 30:
        raise ValueError("Invalid addendum")
    if write:
        save(
            EXTRA / f"verified-{HOST}.json",
            {
                "env": env,
                "host": HOST,
                "draft": WEIGHT,
                "target": TARGET,
                "export": MANIFEST,
            },
        )
        if HOST == "a12":
            csv_file(EXTRA / "base-eligibility.csv", rows)
    print(HOST, len(rows), Counter(r["base"] for r in rows), "draft", WEIGHT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    inspect(parser.parse_args().write)
