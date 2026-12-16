"""Independent LCSH v2 measurements paired to immutable Ouro-2.6B paper groups."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
import traceback
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

from campaign import HERE, bind, jobs, key, read
from paper_ouro14 import checksum, check_service, measure_method, sync_inputs
from paper_schema import (
    OURO26 as MODEL,
    V2_METHOD as METHOD,
    V1_26_WEIGHT,
    V2_WEIGHT,
    V2_SEGMENT,
)
from prompts import DATASETS, ROOT, model_path, save
from safety import HOST, REPO, identity, run_root
from watch_claims import PAPER, SHA, guard_directory

TARGET = model_path(MODEL)
V1 = TARGET.with_name(MODEL + "-DFlash2")
DRAFT = TARGET.with_name(MODEL + "-DFlash2-onpolicy100k")
MANIFEST = "1a5b0318a46c799cbe8bd7a555934928150195608242ca498d8d912892334245"
CONFIG = "defe0d97b7648b5c6440fa4e48816f2e391e86cfaeebfb6c2eadcc5759f35ba0"
TARGET_SHA = "c506a79247dc51fc0400d789365c3d43932f718abce9810f3606ace47d0a3080"
HOSTS = {"a13": 16, "a12": 14}
EXTRA = PAPER / V2_SEGMENT
VERSION = dict(methods=[METHOD], draft_sha256=V2_WEIGHT)
PLAN = [s for s in jobs(True) if s["model"] == MODEL]


def verify_export(*, targets=False):
    path = DRAFT / "export-manifest.json"
    if DRAFT.resolve() != DRAFT or path.resolve() != path or checksum(path) != MANIFEST:
        raise ValueError("Unreviewed export")
    info = read(path)
    files = info["artifacts"]
    expected = dict(
        model_name=MODEL,
        target_model_path=str(TARGET),
        total_ut_steps=4,
        physical_layers=48,
        target_layer_ids=[1, 12, 23, 34, 45],
        full_epochs=True,
        epochs_completed=3,
        global_step=4689,
        consumed_samples=300000,
        train_rows=100000,
        scheduler="cosine",
        epoch1_model_dir=str(V1),
        epoch1_model_safetensors_sha256=V1_26_WEIGHT,
    )
    if (
        any(info[k] != v for k, v in expected.items())
        or info["full_epochs"] is not True
        or files["model.safetensors"] != V2_WEIGHT
        or files["config.json"] != CONFIG
        or set(DRAFT.glob("*.safetensors")) != {DRAFT / "model.safetensors"}
    ):
        raise ValueError("Incompatible export")
    for name, digest in files.items():
        item = DRAFT / name
        if item.parent != DRAFT or item.resolve() != item or checksum(item) != digest:
            raise ValueError(("Artifact changed", name))
    if not targets:
        return
    config, target = read(DRAFT / "config.json"), read(TARGET / "config.json")
    if (
        config["architectures"] != ["DFlash2DraftModel"]
        or config["dflash_config"]["target_layer_ids"] != info["target_layer_ids"]
        or target["architectures"] != ["OuroForCausalLM"]
        or target["total_ut_steps"] != 4
        or target["num_hidden_layers"] != 48
        or any(
            config[k] != target[k]
            for k in ("hidden_size", "vocab_size", "head_dim", "rope_theta")
        )
        or checksum(V1 / "config.json") != CONFIG
        or checksum(V1 / "model.safetensors") != V1_26_WEIGHT
        or checksum(TARGET / "model.safetensors") != TARGET_SHA
        or any(
            checksum(TARGET / n) != sha
            for n, sha in files.items()
            if n not in ("config.json", "model.safetensors")
        )
    ):
        raise ValueError("Serving target, tokenizer or v1 changed")


def proof(env, host):
    return dict(
        env=env,
        host=host,
        draft_sha256=V2_WEIGHT,
        v1_draft_sha256=V1_26_WEIGHT,
        target_sha256=TARGET_SHA,
        manifest_sha256=MANIFEST,
        config_sha256=CONFIG,
    )


def bindings(env):
    if env["sha"] != SHA:
        raise ValueError("Unapproved engine")
    result = []
    for spec in PLAN:
        b = read(PAPER / key(spec) / "binding.json")
        if (
            b["host"] not in HOSTS
            or not b["uuid"].startswith("GPU-")
            or b != dict(spec, env=env, host=b["host"], uuid=b["uuid"])
        ):
            raise ValueError(("Changed original binding", key(spec)))
        result.append(b)
    if (
        Counter(b["host"] for b in result) != HOSTS
        or len({key(b) for b in result}) != 30
    ):
        raise ValueError("Missing original pairs")
    return result


def assigned(env):
    if (
        HOST not in HOSTS
        or guard_directory(PAPER) != EXTRA
        or EXTRA.resolve() != EXTRA
        or read(EXTRA / f"verified-{HOST}.json") != proof(env, HOST)
    ):
        raise ValueError("Unverified v2 host")
    return [b for b in bindings(env) if b["host"] == HOST]


def candidate(plan, gpu):
    """Original groups retain priority even between two attempts on the same card."""
    local = [b for b in plan if b["host"] == HOST and b["uuid"] == gpu]
    if HOST not in HOSTS or not local or (EXTRA / "pause").exists():
        return None
    for b in local:
        src = PAPER / key(b)
        if (
            not (src / "result.json").is_file()
            or (src / "failed.json").exists()
            or (PAPER / "locks" / src.name).exists()
        ):
            return None
    for b in sorted(local, key=lambda b: DATASETS[b["datasets"][0]][2] / b["batch"]):
        dst = EXTRA / key(b)
        if (
            not any((dst / n).exists() for n in ("result.json", "failed.json"))
            and not (EXTRA / "locks" / dst.name).exists()
        ):
            return b
    return None


def cohorts(b):
    n = DATASETS[b["datasets"][0]][2]
    yield "full", b["batch"], n - n % b["batch"]
    if tail := n % b["batch"]:
        yield "tail", tail, tail


def original(b, *, verify_inputs=True):
    src = PAPER / key(b)
    hashes = {}
    for part, actual, _ in cohorts(b):
        sub = src / part
        job = read(sub / "job.json")
        hashes[part] = job["input_sha256"]
        if job != dict(
            b, requested_batch=b["batch"], batch=actual, input_sha256=hashes[part]
        ) or (verify_inputs and checksum(sub / "cases.json") != hashes[part]):
            raise ValueError("Original inputs changed")
    if not (src / "result.json").exists():
        return hashes, {}
    data = read(src / "result.json")
    if data["binding"] != b or data["issues"] or (src / "failed.json").exists():
        raise ValueError("Invalid original")
    pairs = {}
    for part, actual, n in cohorts(b):
        ar, v1 = [
            next(r for r in data["rows"] if r["cohort"] == part and r["method"] == m)
            for m in ("ar", METHOD)
        ]
        expected = dict(
            host=b["host"],
            uuid=b["uuid"],
            sha=SHA,
            stage="main",
            clock="http-stream",
            model=MODEL,
            dataset=b["datasets"][0],
            input_hash=hashes[part],
            batch=actual,
            requested_batch=b["batch"],
            mode="sampling" if b["sampling"] else "greedy",
            samples=n * (2 if b["datasets"] == ["MT-Bench"] else 1),
        )
        if (
            any(r[k] != v for r in (ar, v1) for k, v in expected.items())
            or ar["prompt_tokens"] != v1["prompt_tokens"]
            or v1["speedup_over_ar"]
            != v1["whole_decode_tok_s"] / ar["whole_decode_tok_s"]
        ):
            raise ValueError("Unpaired v1 or AR")
        if verify_inputs:
            check_service(
                src / part / METHOD, METHOD, b["host"], b["uuid"], model=MODEL, draft=V1
            )
            launch = read(src / part / "ar/launch.json")
            if (
                launch["host"] != b["host"]
                or launch["uuid"] != b["uuid"]
                or launch["command"][1:3] != ["-m", "sglang.launch_server"]
                or "--speculative-algorithm" in launch["command"]
                or read(src / part / "ar/done.json") != {"ok": True}
            ):
                raise ValueError("Missing matching AR")
        pairs[part] = ar, v1
    return hashes, pairs


def check_job(sub, job, method):
    src = PAPER / sub.parent.name
    if (
        HOST not in HOSTS
        or guard_directory(PAPER) != EXTRA
        or sub.resolve() != sub
        or sub.parent.parent != EXTRA
        or sub.name not in ("full", "tail")
        or method != METHOD
        or job["model"] != MODEL
        or job["stage"] != "main"
        or job["host"] != HOST
        or job["env"]["sha"] != SHA
        or job.get("draft_sha256") != V2_WEIGHT
        or not (src / "result.json").is_file()
        or (sub.parent / "result.json").exists()
        or read(EXTRA / f"verified-{HOST}.json") != proof(job["env"], HOST)
        or sync_inputs(src / sub.name, sub, readonly=True, version=VERSION) != job
    ):
        raise ValueError("Not an approved v2 job")


def check_command(cmd, sub):
    """Require byte-identical v1 launch arguments except ephemeral port and draft."""
    original_cmd = read(PAPER / sub.parent.name / sub.name / METHOD / "launch.json")[
        "command"
    ]
    expected = list(original_cmd)
    flag = "--speculative-draft-model-path"
    if expected[expected.index(flag) + 1] != str(V1):
        raise ValueError("Wrong v1 service")
    expected[expected.index(flag) + 1] = str(DRAFT)
    expected[expected.index("--port") + 1] = cmd[cmd.index("--port") + 1]
    if cmd != expected or cmd[cmd.index("--speculative-algorithm") + 1] != "LCSH":
        raise ValueError("v2 service differs from v1")


def compare(row, ar, v1):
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
        row["method"] != METHOD
        or v1["method"] != METHOD
        or ar["method"] != "ar"
        or row["host"] not in HOSTS
        or row["model"] != MODEL
        or row["sha"] != SHA
        or row["clock"] != "http-stream"
        or any(row[k] != ar[k] or row[k] != v1[k] for k in fields)
        or not all(r["whole_decode_tok_s"] > 0 for r in (row, ar, v1))
    ):
        raise ValueError("Unpaired v2 cohort")
    rate = ar["whole_decode_tok_s"]
    return dict(
        row,
        draft_sha256=V2_WEIGHT,
        v1_draft_sha256=V1_26_WEIGHT,
        ar_whole_decode_tok_s=rate,
        speedup_over_ar=row["whole_decode_tok_s"] / rate,
        v1_whole_decode_tok_s=v1["whole_decode_tok_s"],
        v1_speedup_over_ar=v1["whole_decode_tok_s"] / rate,
        v1_accept_length=v1["accept_length"],
        v1_accept_rate=v1["accept_rate"],
        speedup_over_v1=row["whole_decode_tok_s"] / v1["whole_decode_tok_s"],
    )


def shutdown_proof(directory, job, finished):
    """Only an interruption in server teardown, strictly after the last output."""
    for notice in directory.glob("*.launch.yield.json"):
        name = notice.name.split(".")[0]
        start = read(directory / (name + ".launch.json"))
        event = read(notice)
        if not start["start"] <= finished < event["time"]:
            continue
        exit_info = read(directory / (name + ".exit.json"))
        log = directory / (name + ".log")
        trace = log.read_text(errors="replace").rstrip()
        if (
            exit_info["exit"] not in (-2, 1)
            or not event["other"]
            or exit_info
            != {**start, "exit": exit_info["exit"], "end": exit_info["end"]}
            or start["pid"] != event["bench"]
            or event["time"] > exit_info["end"]
            or start["log"] != str(log)
            or (start["host"], start["uuid"]) != (HOST, job["uuid"])
            or start["cmd"]
            != [sys.executable, str(HERE / "bench.py"), str(directory.parent), METHOD]
            or not trace.endswith("KeyboardInterrupt")
            or "in server\n    proc.wait(timeout=90)" not in trace
        ):
            continue
        for server in directory.glob("server-*.log"):
            ts = int(server.stem.split("-")[-1]) / 1e9
            if not start["start"] <= ts < finished:
                continue
            with server.open(errors="replace") as stream:
                args = next((s for s in stream if "server_args=" in s), "")
            if all(
                f"'{flag}': '{value}'" in args
                for flag, value in (
                    ("model_path", TARGET),
                    ("speculative_algorithm", "LCSH"),
                    ("speculative_draft_model_path", DRAFT),
                    ("ouro_decode_profile", "optimized"),
                )
            ):
                return dict(
                    bench=start["pid"],
                    exit=exit_info["exit"],
                    last_finished=finished,
                    yield_time=event["time"],
                    server_log=server.name,
                    notice=notice.name,
                )
    raise ValueError("Missing v2 post-measurement shutdown evidence")


def recover(sub, job):
    """Validate persisted, complete HTTP responses without repeating a request."""
    from bench import validate
    from paper_progress import validate as validate_version

    directory = sub / METHOD
    if (directory / "done.json").is_file():
        check_service(directory, METHOD, HOST, job["uuid"], model=MODEL, draft=DRAFT)
        return True
    if not (directory / "launch.json").exists():
        return False
    cases = read(sub / "cases.json")
    turns = 2 if job["datasets"] == ["MT-Bench"] else 1
    expected = {
        (i, t, r): directory / f"{i}-{t}-{r}.json"
        for i in range(len(cases))
        for t in range(turns)
        for r in range(job["repeats"])
    }
    if not expected or not all(path.is_file() for path in expected.values()):
        return False
    check_job(sub, job, METHOD)
    check_command(read(directory / "launch.json")["command"], sub)
    finished = 0
    digests = {}
    for (i, t, r), path in expected.items():
        case = cases[i]
        ids = [
            x["input_ids"]
            for x in (read(sub / f"history-{i}.json") if t else case["rows"])
        ]
        data = read(path)
        validate_version(data, job, METHOD)
        validate(data, ids, set(case["stops"]), job["limit"])
        if (
            (data["index"], data["turn"], data["rep"]) != (i, t, r)
            or data["output_ids"] != [a["output_ids"] for a in data["raw"]]
            or any(
                a["meta"]["prompt_tokens"] != len(seq)
                for a, seq in zip(data["raw"], ids, strict=True)
            )
        ):
            raise ValueError("Changed request during shutdown")
        finished = max(
            finished, max(a["meta"]["request_finished_ts"] for a in data["raw"])
        )
        digests[path.name] = checksum(path)
    audit = dict(
        **shutdown_proof(directory, job, finished),
        host=HOST,
        uuid=job["uuid"],
        draft_sha256=V2_WEIGHT,
        input_hash=job["input_sha256"],
        requests=digests,
    )
    receipt = directory / "shutdown-recovery.json"
    if receipt.exists() and read(receipt) != audit:
        raise ValueError("Changed shutdown proof")
    save(receipt, audit)
    save(directory / "done.json", dict(ok=True))
    print("v2 recovered after shutdown", sub, len(expected), flush=True)
    return True


def run_one(env, uuid, lease, ready, *, recover_only=None):
    import report
    from paper_progress import measure

    plan = assigned(env)
    cpu_only = recover_only is not None
    with nullcontext(True) if cpu_only else lease(ROOT / "locks" / uuid) as acquired:
        if not acquired or (not cpu_only and not ready(PAPER, uuid)):
            return
        b = candidate(plan, uuid)
        if not b or (cpu_only and key(b) != recover_only):
            return
        name = key(b)
        src, dst = PAPER / name, EXTRA / name
        with lease(EXTRA / "locks" / name) as owner:
            if (
                not owner
                or (dst / "result.json").exists()
                or (dst / "failed.json").exists()
            ):
                return
            try:
                print("v2 start", name, HOST, uuid, flush=True)
                digest = checksum(src / "result.json")
                _, pairs = original(b)
                verify_export()
                spec = next(j for j in PLAN if key(j) == name)
                if cpu_only:
                    if read(dst / "binding.json") != dict(b, **VERSION):
                        raise ValueError("Changed v2 binding")
                    parts = [dst / part for part in pairs]
                else:
                    parts = bind(dst, dict(spec, **VERSION), env, uuid)
                rows = []
                for sub in parts:
                    job = sync_inputs(
                        src / sub.name, sub, version=VERSION, readonly=cpu_only
                    )
                    check_job(sub, job, METHOD)
                    complete = recover(sub, job)
                    if not complete and not cpu_only:
                        complete = measure_method(
                            sub,
                            METHOD,
                            uuid,
                            lambda *_a, **_k: ready(PAPER, uuid),
                            extra=EXTRA,
                            model=MODEL,
                            draft=DRAFT,
                        ) or recover(sub, job)
                    if not complete:
                        print("v2 deferred", name, sub.name, flush=True)
                        return
                    check_command(read(sub / METHOD / "launch.json")["command"], sub)
                    rows.append(
                        compare(measure(sub, job, METHOD, report), *pairs[sub.name])
                    )
                verify_export()
                if checksum(src / "result.json") != digest or len(rows) != len(pairs):
                    raise ValueError("Changed original evidence or missing cohort")
                report.csv_file(dst / "summary.csv", rows)
                save(
                    dst / "result.json",
                    dict(
                        binding=read(dst / "binding.json"),
                        rows=rows,
                        issues=[],
                        source_sha256=digest,
                        **proof(env, HOST),
                    ),
                )
                print("v2 complete", name, HOST, uuid, flush=True)
            except Exception:
                save(
                    dst / "failed.json",
                    dict(
                        time=time.time(),
                        host=HOST,
                        uuid=uuid,
                        draft_sha256=V2_WEIGHT,
                        error=traceback.format_exc(),
                    ),
                )
                raise


def snapshot(env):
    from paper_v2_report import STATUS, SUMMARY, table

    status, rows = [], []
    for b in bindings(env):
        name = key(b)
        src, dst = PAPER / name, EXTRA / name
        hashes, pairs = original(b, verify_inputs=False)
        digest = checksum(src / "result.json") if pairs else ""
        state = "queued" if pairs else "waiting_for_v1"
        if (dst / "result.json").is_file():
            result = read(dst / "result.json")
            evidence = proof(env, b["host"])
            if (
                not pairs
                or result["issues"]
                or result["binding"] != dict(b, **VERSION)
                or read(dst / "binding.json") != result["binding"]
                or result["source_sha256"] != digest
                or read(EXTRA / f"verified-{b['host']}.json") != evidence
                or any(result[k] != v for k, v in evidence.items())
                or len(result["rows"]) != len(pairs)
                or {r["cohort"] for r in result["rows"]} != pairs.keys()
            ):
                raise ValueError(("Invalid v2 result", name))
            for row in result["rows"]:
                part = row["cohort"]
                sub = dst / part
                if compare(row, *pairs[part]) != row or read(sub / "job.json") != dict(
                    read(src / part / "job.json"), **VERSION
                ):
                    raise ValueError(("v2 pair changed", name, part))
                check_service(
                    sub / METHOD, METHOD, b["host"], b["uuid"], model=MODEL, draft=DRAFT
                )
                check_command(read(sub / METHOD / "launch.json")["command"], sub)
                rows.append(row)
            state = "complete"
        elif (dst / "failed.json").exists():
            state = "failed"
        elif (EXTRA / "locks" / name / "owner.json").is_file():
            state = "running"
        status.append(
            dict(
                group=name,
                model=MODEL,
                dataset=b["datasets"][0],
                batch=b["batch"],
                decoding_mode="sampling" if b["sampling"] else "greedy",
                method=METHOD,
                host=b["host"],
                gpu_uuid=b["uuid"],
                sha=SHA,
                draft_sha256=V2_WEIGHT,
                v1_draft_sha256=V1_26_WEIGHT,
                input_hash=hashes["full"],
                tail_input_hash=hashes.get("tail", ""),
                source_sha256=digest,
                status=state,
            )
        )
    return {STATUS: table(STATUS, status), SUMMARY: table(SUMMARY, rows)}


def refresh(env):
    from paper_v2_report import FILES, packet, render, validate
    from paper_follow import parse

    # Read the main summary after scanning the version tree. A new settlement
    # can briefly precede the corresponding atomic main CSV publication.
    files = snapshot(env)
    progress = EXTRA / "progress.json"
    item = packet(files)
    old = read(progress) if progress.exists() else None
    if old == item:
        return
    validate(
        item,
        parse((PAPER / "matrix-status.csv").read_text()),
        parse((PAPER / "summary.csv").read_text()),
        old["files"] if old else {n: "" for n in FILES},
    )
    md, state = render(files, remote=True)
    for name, content in {
        **{FILES[n]: v for n, v in files.items()},
        "RESULTS.md": md + "\n",
    }.items():
        path = EXTRA / name
        tmp = path.with_suffix(".tmp-" + str(os.getpid()))
        tmp.write_text(content)
        tmp.replace(path)
    save(progress, item)
    print(time.time(), state, flush=True)


def inspect(write):
    import report
    from dispatch import mailbox
    from bench import service_command

    if (
        HOST not in HOSTS
        or run_root(SHA, True) != PAPER
        or guard_directory(PAPER) != EXTRA
    ):
        raise ValueError("Wrong host or version")
    env = identity()
    if read(PAPER / ("watch-" + HOST) / "env.json") != env or read(
        PAPER / "approval.json"
    ) != report.require_gate(env):
        raise ValueError("Unapproved environment")
    verify_export(targets=True)
    devices = {h: mailbox(PAPER, h)["gpus"] for h in HOSTS}
    counts = Counter()
    for b in bindings(env):
        if b["uuid"] not in devices[b["host"]]:
            raise ValueError("Original card missing")
        if (EXTRA / key(b)).resolve() != EXTRA / key(b):
            raise ValueError("Redirected result path")
        hashes, pairs = original(b)
        counts[b["host"], bool(pairs)] += 1
        for part in pairs:
            sub = EXTRA / key(b) / part
            cmd = read(PAPER / key(b) / part / METHOD / "launch.json")["command"]
            context = int(cmd[cmd.index("--context-length") + 1])
            check_command(
                service_command(
                    MODEL, METHOD, 12345, pairs[part][0]["batch"], context, v2=True
                ),
                sub,
            )
    print(HOST, counts, V2_WEIGHT, flush=True)
    if write:
        path = EXTRA / f"verified-{HOST}.json"
        if path.exists() and read(path) != proof(env, HOST):
            raise ValueError("Prior verification changed")
        save(path, proof(env, HOST))
    return env


def start():
    """Launch only this version's guards and controller, leaving all live PIDs alone."""
    env = inspect(True)
    if (PAPER / "pause").exists() or (EXTRA / "pause").exists():
        raise RuntimeError("Paused")
    with (EXTRA / f".start-{HOST}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        roles = [
            ("guard", "watch_claims", ["--execute"]),
            ("reap", "reap_detokenizer", ["--execute"]),
            ("release", "paper_release", ["--execute"]),
        ]
        if HOST == "a12":
            roles.append(("summary", "paper_ouro26", ["--watch"]))
        roles.append(
            ("controller", "dispatch", ["main", "--finish-ouro26", "--sha", SHA])
        )
        for label, script, args in roles:
            pid = EXTRA / f"{label}-add-{HOST}.pid"
            cmd = [sys.executable, "-u", str(HERE / (script + ".py")), *args]
            if pid.exists():
                proc = Path("/proc") / str(int(pid.read_text()))
                if proc.exists():
                    if (
                        proc.stat().st_uid != os.getuid()
                        or (proc / "cmdline")
                        .read_bytes()
                        .decode()
                        .strip("\0")
                        .split("\0")
                        != cmd
                        or b"LOOPSPEC_OURO26=1"
                        not in (proc / "environ").read_bytes().split(b"\0")
                    ):
                        raise ValueError("Unexpected existing process")
                    print("already active", label, pid.read_text().strip())
                    continue
            if label == "controller":
                from dispatch import guards_live

                if not guards_live(PAPER, addendum=True) or not assigned(env):
                    raise RuntimeError("Missing v2 guards")
            with pid.with_suffix(".log").open("a") as log:
                child = subprocess.Popen(
                    cmd,
                    cwd=REPO,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            time.sleep(0.45)
            if child.poll() is not None:
                raise RuntimeError(("Failed launch", label, child.returncode))
            pid.write_text(str(child.pid) + "\n")
            print("started", label, child.pid, flush=True)


def watch():
    if HOST != "a12" or run_root(SHA, True) != PAPER or guard_directory(PAPER) != EXTRA:
        raise ValueError("Wrong reporter")
    env = read(PAPER / "watch-a12/env.json")
    if not assigned(env):
        raise ValueError("Missing verification")
    with (EXTRA / ".progress.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                refresh(env)
                if all((EXTRA / key(b) / "result.json").is_file() for b in PLAN):
                    break
            except (ValueError, KeyError, OSError):
                traceback.print_exc()
            time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--start", action="store_true")
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--recover", metavar="GROUP")
    args = parser.parse_args()
    if args.start:
        start()
    elif args.watch:
        watch()
    elif args.recover:
        from dispatch import lease

        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            raise ValueError("Recovery requires CPU-only visibility")
        env = inspect(False)
        (binding,) = [b for b in assigned(env) if key(b) == args.recover]
        run_one(env, binding["uuid"], lease, None, recover_only=args.recover)
        print("settled", (EXTRA / args.recover / "result.json").exists())
    else:
        inspect(False)
