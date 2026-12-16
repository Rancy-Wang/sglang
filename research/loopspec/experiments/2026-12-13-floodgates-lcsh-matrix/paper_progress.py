"""Publish a consistent lightweight snapshot while the frozen paper queue runs."""

import argparse
import base64
import csv
import fcntl
import json
import time
import traceback
import zlib
from collections import Counter

from watch_claims import PAPER_HOSTS, approved_device, HOST, PAPER, REPO, SHA, read
from paper_schema import POINTS, SEGMENT, V1_LABEL, split_group, base_spec


def validate(row, job, method):
    if (
        (row["host"], row["uuid"], row["method"], row["dataset"])
        != (job["host"], job["uuid"], method, job["datasets"][0])
        or row["clock"] != "http-stream"
        or row.get("draft_sha256") != job.get("draft_sha256")
        or len(row["output_ids"]) != job["batch"]
        or row.get("prefill_s") is None
    ):
        raise ValueError("Invalid method evidence")


def measure(sub, job, method, report):
    folder = sub / method
    launch = read(folder / "launch.json")
    cmd = launch["command"]
    if (
        launch["host"] != job["host"]
        or launch["uuid"] != job["uuid"]
        or cmd[1:3] != ["-m", "sglang.launch_server"]
        or (method == "ar") != ("--speculative-algorithm" not in cmd)
        or (
            method.startswith("fg-")
            and (
                cmd[cmd.index("--speculative-algorithm") + 1] != "FLOODGATES"
                or cmd[cmd.index("--floodgates-schedule") + 1] != method[3:]
            )
        )
    ):
        raise ValueError("Wrong server")
    items = []
    for dataset, filename in report.files(sub):
        row = read(folder / filename)
        validate(row, job, method)
        if dataset != row["dataset"]:
            raise ValueError("Dataset drift")
        items.append(
            {**{k: row[k] for k in report.SUM}, **{k: row.get(k) for k in report.MED}}
        )
    return dict(
        stage="main",
        model=job["model"],
        dataset=job["datasets"][0],
        mode="sampling" if job["sampling"] else "greedy",
        requested_batch=job["requested_batch"],
        batch=job["batch"],
        method=method,
        cohort=sub.name,
        host=job["host"],
        uuid=job["uuid"],
        sha=SHA,
        input_hash=job["input_sha256"],
        samples=job["batch"] * len(items),
        clock="http-stream",
        **report.reduce_rows(items),
    )


def progress_rows(cell, rows):
    """Count one method point only after all expected requests and turns."""
    full = cell["batch"] * cell["full_batches"]
    counts = {"full": full}
    if cell["tail_rows"]:
        counts["tail"] = cell["tail_rows"]
    seen = set()
    for row in rows:
        cohort, method = row["cohort"], row["method"]
        key = (cohort, method)
        if (
            key in seen
            or cohort not in counts
            or method not in cell["methods"].split("|")
            or (cohort == "tail" and ("full", method) not in seen)
            or row["samples"] != counts[cohort] * cell["turns"]
            or row["batch"]
            != (cell["batch"] if cohort == "full" else cell["tail_rows"])
            or row["requested_batch"] != cell["batch"]
            or row["host"] != cell["host"]
            or row["uuid"] != cell["gpu_uuid"]
            or row["sha"] != SHA
            or row["clock"] != "http-stream"
            or row["model"] != cell["model"]
            or row["dataset"] != cell["dataset"]
            or row["mode"] != cell["decoding_mode"]
        ):
            raise ValueError("Incomplete or unpaired cohort")
        seen.add(key)
    if cell["status"] == "complete" and len(seen) != len(counts) * len(
        cell["methods"].split("|")
    ):
        raise ValueError("Missing rows in a complete group")
    for row in rows:
        ready = all((k, row["method"]) in seen for k in counts)
        result = dict(row)
        result.pop("reference", None)
        result["status"] = "method_complete" if ready else "full_complete_tail_pending"
        yield result


def partial(folder, binding, cache, report, *, source=None, original=None):
    if source is not None:
        from paper_ouro14 import check_segment, paired_row, sync_inputs, check_service

        if folder != check_segment(source, original):
            raise ValueError("Wrong v1 path")
        ar = {r["cohort"]: r for r in original["rows"] if r["method"] == "ar"}
    for part in ("full", "tail"):
        sub = folder / part
        if not (sub / "job.json").is_file():
            continue
        job = read(sub / "job.json")
        if (
            any(job[k] != v for k, v in binding.items() if k != "batch")
            or job["requested_batch"] != binding["batch"]
            or report.digest((sub / "cases.json").read_bytes()) != job["input_sha256"]
        ):
            raise ValueError("Job or input drift")
        baseline = None
        for method in job["methods"]:
            marker = sub / method / "done.json"
            if not marker.is_file():
                break
            if read(marker) != {"ok": True}:
                raise ValueError("Bad completion marker")
            if source is not None:
                sync_inputs(source / part, sub, readonly=True)
                check_service(sub / method, method, binding["host"], binding["uuid"])
            key = (marker, marker.stat().st_mtime_ns, job["input_sha256"], job["uuid"])
            if key not in cache:
                cache[key] = measure(sub, job, method, report)
            row = dict(cache[key])
            if source is not None:
                yield paired_row(row, ar[part])
                continue
            if method == "ar":
                baseline = row["whole_decode_tok_s"]
            row["speedup_over_ar"] = row["whole_decode_tok_s"] / baseline
            yield row


def archive_old_report_error(folder, spec, cell, env, report):
    """The original A12/A13 workers publish a result *before* global aggregation.

    A frozen aggregator rejects any A10 row. Preserve that exception and the
    raw result separately, only after reproducing the complete original group.
    """
    from dispatch import lease
    from campaign import HERE, key

    source = folder / "result.json"
    marker = folder / "failed.json"
    if (
        cell["host"] not in ("a12", "a13")
        or not source.is_file()
        or not marker.is_file()
        or folder.resolve() != PAPER / key(spec)
        or env["sha"] != SHA
    ):
        return False
    frozen = REPO / "research/loopspec/experiments" / HERE.name
    with lease(PAPER / "locks" / folder.name) as owner:
        if not owner or not marker.is_file():
            return False
        error = read(marker)
        trace = error["error"].strip().splitlines()
        stack = [x.strip() for x in trace if x.lstrip().startswith('File "')]
        if (
            stack
            != [
                f'File "{frozen}/dispatch.py", line 175, in launch',
                f'File "{frozen}/report.py", line 544, in aggregate',
                f'File "{frozen}/report.py", line 568, in _aggregate',
            ]
            or trace[-1] != "ValueError: Hardware provenance missing"
            or marker.stat().st_mtime_ns < source.stat().st_mtime_ns
        ):
            return False
        b = read(folder / "binding.json")
        result = read(source)
        if (
            (error["host"], error["uuid"]) != (cell["host"], cell["gpu_uuid"])
            or b
            != dict(base_spec(spec), env=env, host=error["host"], uuid=error["uuid"])
            or not approved_device(b["host"], b["uuid"])
            or result["binding"] != b
            or result["issues"]
            or report.summarize(folder, env, write=False) != result
        ):
            return False
        original = dict(cell, status="complete", methods="|".join(b["methods"]))
        list(progress_rows(original, result["rows"]))
        digest = report.digest(marker.read_bytes())
        archived = folder / f"failure-legacy-report-{digest}.json"
        if archived.exists() or read(marker) != error or read(source) != result:
            return False
        marker.rename(archived)
        print(
            "archived frozen report error",
            archived,
            report.digest(source.read_bytes()),
            flush=True,
        )
        return True


def snapshot(report, env, cache, publish):
    from campaign import jobs, key, matrix
    from prompts import save

    groups = jobs(True)
    ledger = list(matrix(PAPER, approved=True))
    rows, results = [], []
    if (
        len(groups) != len(ledger)
        or len(groups) != 120
        or sum(len(j["methods"]) for j in groups) != POINTS
    ):
        raise ValueError("Matrix changed")
    for spec, cell in zip(groups, ledger):
        if cell["status"] == "queued":
            continue
        folder = PAPER / key(spec)
        if (
            publish
            and cell["status"] == "failed"
            and archive_old_report_error(folder, spec, cell, env, report)
        ):
            # Read a new ledger under the normal rules before any publication.
            return False
        b = read(folder / "binding.json")
        if (
            b["env"] != env
            or not approved_device(b["host"], b["uuid"])
            or any(b[k] != v for k, v in base_spec(spec).items())
        ):
            raise ValueError("Wrong binding")
        if cell["status"] == "needs_review":
            raise ValueError("Pending audit: " + folder.name)
        if (folder / "result.json").is_file():
            data = read(folder / "result.json")
            if data["issues"] or data["binding"] != b:
                raise ValueError("Unapproved result")
            part = list(data["rows"])
            if split_group(spec):
                from paper_ouro14 import checked_rows

                extra = PAPER / SEGMENT / folder.name
                if cell["status"] == "complete":
                    part.extend(checked_rows(folder, data))
                elif (extra / "binding.json").is_file():
                    part.extend(
                        partial(
                            extra,
                            read(extra / "binding.json"),
                            cache,
                            report,
                            source=folder,
                            original=data,
                        )
                    )
            if cell["status"] == "complete":
                results.extend(part)
        else:
            part = list(partial(folder, b, cache, report))
        rows.extend(progress_rows(cell, part))
    n = sum(r["cohort"] == "full" and r["status"] == "method_complete" for r in rows)
    info = {
        "time": time.time(),
        "sha": SHA,
        "groups": Counter(x["status"] for x in ledger),
        "points": n,
        "total_points": POINTS,
        "cohorts": len(rows),
        "summary": len(results),
    }
    if publish:
        # Do not hold the queue lock during raw reads. Retry a concurrent
        # settlement instead of mixing a new ledger with old result rows.
        aggregate = report.aggregate(env, True)
        if aggregate["issues"]:
            raise ValueError("Group audit failed")
        with (PAPER / ".summary.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            now = list(matrix(PAPER, approved=True))
            with (PAPER / "matrix-status.csv").open(newline="") as stream:
                stored = list(csv.DictReader(stream))
            with (PAPER / "summary.csv").open(newline="") as stream:
                paired = list(csv.DictReader(stream))
            if (
                now != ledger
                or stored != [{k: str(v) for k, v in r.items()} for r in ledger]
                or len(paired) != len(results)
            ):
                print("Ledger advanced during scan, retrying", flush=True)
                return False
            for data, rec in zip(paired, results):
                if any(
                    value != ("" if rec.get(k) is None else str(rec[k]))
                    for k, value in data.items()
                ):
                    raise ValueError("Inconsistent summary row")
            report.csv_file(PAPER / "completed-methods.csv", rows)
            files = {
                p: (PAPER / p).read_text()
                for p in ("matrix-status.csv", "summary.csv", "completed-methods.csv")
            }
            packet = {"info": info, "files": files}
            packed = zlib.compress(json.dumps(packet, ensure_ascii=False).encode())
            save(
                PAPER / "progress.json",
                dict(
                    **info,
                    sha256=report.digest(packed),
                    payload=base64.b64encode(packed).decode(),
                ),
            )
    print(info, flush=True)
    return True


def run(watch):
    import report
    import safety

    env = safety.identity()
    if (
        HOST not in PAPER_HOSTS
        or env["sha"] != SHA
        or safety.REPO != REPO
        or safety.run_root(SHA, True) != PAPER
        or read(PAPER / "approval.json") != report.require_gate(env)
    ):
        raise RuntimeError("Unverified paper environment")
    cache = {}
    if not watch:
        snapshot(report, env, cache, False)
        return
    with (PAPER / ".progress.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            running = any((PAPER / ("watch-" + h)).is_dir() for h in PAPER_HOSTS)
            try:
                published = snapshot(report, env, cache, True)
            except (OSError, ValueError, KeyError):
                traceback.print_exc()
                published = False
            if not running:
                return
            # Older, already running workers can still publish their five-method
            # view. Restore the seven-method view promptly without restarting them.
            for _ in range(12 if published else 2):
                time.sleep(5)
                if (
                    published
                    and V1_LABEL not in (PAPER / "matrix-status.csv").read_text()
                ):
                    break


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    run(parser.parse_args().watch)
