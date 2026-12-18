"""Versioned Ouro Greedy LCSH remeasurement. Invoke release only after ablation review."""

import argparse
import csv
import io
import os
import re
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import bench
import report
from campaign import read
from dispatch import lease
from greedy_trial import CONTEXT, VARIANTS, current, prepare, scan, work
from paper_ouro14 import checksum
from paper_repair import evidence, exclusive
from paper_repair_plan import BASE as OLD
from paper_repair_plan import (
    SHA,
    V2,
    check_exports,
    draft,
    environment,
    original,
    parts,
    require,
)
from paper_repair_tables import same_pair
from paper_schema import OURO14, OURO26
from prompts import DATASETS, ROOT, digest, save
from safety import HOST, PAPER, REPO, command, identity
from sampling_guard import protect

HERE = Path(__file__).resolve()
SPECS = work()


def paired(row, ar):
    require(
        row["mode"] == "greedy" and row["tag"] == V2 and ar["sha"] in (row["sha"], SHA),
        "invalid version",
    )
    result = dict(
        row,
        ar_sha=ar["sha"],
        ar_whole_decode_tok_s=ar["whole_decode_tok_s"],
        speedup_over_ar=row["whole_decode_tok_s"] / ar["whole_decode_tok_s"],
    )
    same_pair(ar, result)
    return result


def trials(revision, variant):
    require(
        bool(re.fullmatch("[a-f0-9]{40}", revision)) and variant in VARIANTS,
        "invalid review",
    )
    command("git", "diff", "--quiet", revision, "HEAD", "--", "python/sglang")
    proof = {}
    for model in (OURO26, OURO14):
        scores = []
        for ds in ("GSM8K", "MATH-500"):
            (name,) = (
                n
                for n, s in SPECS.items()
                if s["model"] == model and s["datasets"] == [ds] and s["batch"] == 1
            )
            folder = max((PAPER / revision / "ablation" / name).glob("*/done.json"))
            data = read(folder)
            rows = {r["tag"]: r for r in data["rows"]}
            ar = rows["ar"]
            for t in ("ar", "dflash2", variant):
                r = rows[t]
                require(
                    not r["issues"]
                    and (
                        r["sha"] == revision
                        or (
                            t in ("ar", "dflash2")
                            and (folder.parent / t / "source.json").is_file()
                            and read(folder.parent / t / "result.json") == r
                        )
                    )
                    and r["samples"] >= 32
                    and all(
                        r[k] == ar[k]
                        for k in (
                            "host",
                            "uuid",
                            "input_hash",
                            "samples",
                            "model",
                            "dataset",
                        )
                    )
                    and r["draft_sha256"]
                    == (None if t == "ar" else draft(model, V2)[1]),
                    "ablation mismatch",
                )
            chosen = rows[variant]
            require(
                chosen["head_context"] == VARIANTS[variant], "wrong head configuration"
            )
            scores.append(
                [
                    chosen["accept_length"] - v
                    for v in (
                        rows["dflash2"]["accept_length"],
                        data["reference"]["sampling"],
                        data["reference"]["greedy"],
                    )
                ]
            )
            proof[name] = {"path": str(folder), "hash": checksum(folder)}
        require(
            all(statistics.mean(x) > 0 for x in zip(*scores, strict=True)),
            "length not recovered on " + model,
        )
    return proof


def release(revision, variant):
    env, root = current()
    proof = trials(revision, variant)
    check_exports()
    for s in SPECS.values():
        for part, _, _ in parts(s):
            original(s, part)
    exclusive(
        root / "greedy-release.json",
        {"env": env, "variant": variant, "trial": revision, "proof": proof},
    )
    print("released", root, variant, flush=True)


def reference(name):
    file = OLD / name / "binding.json"
    if file.is_file():
        b = read(file)
        require(
            b["sha"] == SHA
            and b["name"] == name
            and (file.parent / "done.json").is_file(),
            "incomplete prior",
        )
        return b["host"], b["uuid"]
    return None


def history(sub, n):
    return digest(b"".join((sub / f"history-{i}.json").read_bytes() for i in range(n)))


def prior_ar(name, part, sub, job, cases):
    # Rebuild the old AR from its original HTTP evidence before using it.
    src = OLD / name / part
    raw = read(src / "job.json")
    ar = read(src / "ar/result.json")
    binding = read(src.parent / "binding.json")
    check = read(src.parent / "done.json")
    require(
        binding == check["binding"]
        and ar in check["rows"]
        and raw["env"] == environment(SHA)
        and reference(name) == (HOST, job["uuid"])
        and ar["sha"] == SHA
        and ar["tag"] == "ar"
        and checksum(src / "cases.json")
        == raw["input_sha256"]
        == ar["input_hash"]
        == job["input_sha256"]
        and all(
            raw[k] == job[k]
            for k in (
                "model",
                "batch",
                "limit",
                "sampling",
                "datasets",
                "requested_batch",
                "host",
                "uuid",
            )
        ),
        "AR changed",
    )
    metrics = evidence(src / "ar", dict(raw, draft_sha256=None), "ar", cases)
    require(
        all(ar[k] == v for k, v in report.reduce_rows(metrics).items()),
        "AR metrics drift",
    )
    if raw["datasets"] == ["MT-Bench"]:
        for i in range(len(cases)):
            # Reuse the first answer for turn 2, not the LCSH response.
            for f in (f"history-{i}.json", f"ar/{i}-0-0.json"):
                exclusive(sub / f, read(src / f))
        require(history(sub, len(cases)) == ar["history_hash"], "AR turn history drift")
    exclusive(
        sub / "ar-source.json",
        {
            "path": str(src / "ar"),
            "result": ar,
            "sha256": checksum(src / "ar/result.json"),
        },
    )
    return ar, src / "ar"


def run_method(root, binding, sub, part, job, cases, tag):
    out = sub / tag
    method = tag.removesuffix("-v2")
    pure = tag == "dflash2-v2"
    if pure:
        require(job.get("pure26") and job["model"] == OURO26, "invalid pure campaign")
        from paper_ouro26 import DRAFT as path, V2_WEIGHT as sha
    else:
        path, sha = draft(job["model"], tag)
    stamp = dict(job, draft_sha256=sha)
    uuid = job["uuid"]
    idx = binding["index"]
    if not (out / "result.json").exists():
        if path:
            require(checksum(path / "model.safetensors") == sha, "draft changed")
        size = max(len(r["input_ids"]) for c in cases for r in c["rows"])
        context = max(size, 2048) if job["datasets"] == ["MT-Bench"] else size
        cap = max(512, ((context + job["limit"] + 127) // 64) * 64)
        for f in ("preflight.json", "launch.json", "info.json", "listener.json"):
            if (out / f).exists():
                (out / f).rename(out / (str(time.time_ns()) + "-" + f))
        prepare(out, job, idx)
        if tag == V2:
            os.environ[CONTEXT] = VARIANTS[binding["variant"]]
        with (
            protect(out, uuid, idx) as guard,
            bench.server(
                out,
                job,
                method,
                cap,
                size,
                guard=guard,
                paired_draft=path,
                paired_index=idx,
                pure_v2=pure,
            ) as run,
        ):
            launch = read(out / "launch.json")
            cmd = launch["command"]
            require(
                launch["uuid"] == uuid
                and launch["host"] == HOST
                and cmd
                == bench.service_command(
                    job["model"],
                    method,
                    int(cmd[cmd.index("--port") + 1]),
                    job["batch"],
                    cap,
                    size,
                    paired_draft=path,
                    pure_v2=pure,
                ),
                "service mismatch",
            )
            if pure:
                from pure_evidence import pure_service

                pure_service(out, job)
            run([r["input_ids"] for r in cases[0]["rows"]], 32, set())

            def safe_run(*args):
                if (root / "pause").exists():
                    raise InterruptedError("paused")
                return run(*args)

            evidence(out, stamp, tag, cases, guard, safe_run)
            guard.finish()
    items = evidence(out, stamp, tag, cases)
    hist = history(sub, len(cases)) if job["datasets"] == ["MT-Bench"] else ""
    row = dict(
        model=job["model"],
        dataset=job["datasets"][0],
        mode="sampling" if job["sampling"] else "greedy",
        requested_batch=job["requested_batch"],
        batch=job["batch"],
        cohort=part,
        method=method,
        tag=tag,
        host=HOST,
        gpu_index=idx,
        uuid=uuid,
        sha=root.name,
        variant=binding["variant"] if tag == V2 else "",
        draft_sha256=sha,
        input_hash=job["input_sha256"],
        history_hash=hist,
        clock="http-stream",
        samples=job["batch"] * len(items),
        **report.reduce_rows(items),
    )
    exclusive(out / "result.json", row)
    print(
        "measured",
        sub.parent.name,
        part,
        tag,
        row["accept_length"],
        row["whole_decode_tok_s"],
        flush=True,
    )
    return row


def compare(sub, ar, tag=V2):
    events = []
    comparable = stops = 0
    for _, f in report.files(sub):
        a, b = read(ar / f), read(sub / tag / f)
        for i, (x, y) in enumerate(zip(a["output_ids"], b["output_ids"], strict=True)):
            same_stop = (
                len(x) == len(y) and a["stop_reasons"][i] == b["stop_reasons"][i]
            )
            stops += int(not same_stop)
            if x == y and same_stop:
                comparable += len(x)
                continue
            j = next(
                (j for j, t in enumerate(zip(x, y)) if t[0] != t[1]),
                min(len(x), len(y)),
            )
            comparable += min(j + 1, len(x), len(y))
            events.append(
                {
                    "file": f,
                    "row": i,
                    "pos": j,
                    "ar": x[j : j + 1],
                    ("lcsh" if tag == V2 else tag): y[j : j + 1],
                    "same_stop": same_stop,
                }
            )
    exclusive(
        sub / "audit.json",
        {"comparable": comparable, "first_differences": events, "stop_changes": stops},
    )
    return {
        "comparable": comparable,
        "first_differences": len(events),
        "stop_changes": stops,
    }


def worker(root, name, index, uuid, approval):
    group = root / name
    spec = SPECS[name]
    env = approval["env"]
    with lease(ROOT / "locks" / uuid) as device:
        if not device:
            return
        with lease(root / "leases" / name) as lock:
            if (
                not lock
                or (group / "done.json").exists()
                or (group / "failed.json").exists()
            ):
                return
            inv = scan()
            if uuid not in inv["idle"] or inv["gpus"][uuid]["index"] != index:
                return
            if (group / "binding.json").exists() and read(group / "binding.json")[
                "uuid"
            ] != uuid:
                return
            use_old = reference(name) == (HOST, uuid)
            binding = {
                "name": name,
                "host": HOST,
                "uuid": uuid,
                "index": index,
                "sha": root.name,
                "variant": approval["variant"],
                "reuse": use_old,
            }
            exclusive(group / "binding.json", binding)
            print("bound", binding, flush=True)
            try:
                rows = []
                for part, batch, n in parts(spec):
                    sub = group / part
                    src, cases = original(spec, part)
                    job = dict(src, env=env, host=HOST, uuid=uuid, methods=["ar", V2])
                    exclusive(sub / "job.json", job)
                    exclusive(sub / "cases.json", cases)
                    require(
                        checksum(sub / "cases.json") == src["input_sha256"],
                        "input changed",
                    )
                    if use_old:
                        ar, ar_folder = prior_ar(name, part, sub, job, cases)
                    else:
                        ar = run_method(root, binding, sub, part, job, cases, "ar")
                        ar_folder = sub / "ar"
                    measured = run_method(root, binding, sub, part, job, cases, V2)
                    audit = compare(sub, ar_folder)
                    row = dict(paired(measured, ar), **audit, ar_source=str(ar_folder))
                    require(
                        row["samples"]
                        == batch * n * (2 if job["datasets"] == ["MT-Bench"] else 1),
                        "sample count",
                    )
                    exclusive(sub / "paired.json", row)
                    rows.append(row)
                exclusive(group / "done.json", {"binding": binding, "rows": rows})
            except InterruptedError as e:
                print("deferred", e, flush=True)
            except Exception:
                save(
                    group / "failed.json",
                    {
                        "host": HOST,
                        "uuid": uuid,
                        "traceback": traceback.format_exc(),
                        "time": time.time(),
                    },
                )
                raise


def choose(todo, preferred, host, uuid):
    def weight(n):
        s = SPECS[n]
        return DATASETS[s["datasets"][0]][2] / s["batch"]

    return min(
        todo,
        key=lambda n: (
            preferred[n] != (host, uuid),
            preferred[n] is not None,
            -weight(n),
            n,
        ),
        default=None,
    )


def watch(root, approval):
    check_exports()
    require(
        all(
            "A100-SXM4-80GB" in line
            for line in command(
                "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"
            ).splitlines()
        ),
        "wrong GPU",
    )
    preferred = {n: reference(n) for n in SPECS}
    children = {}
    (root / "logs").mkdir(parents=True, exist_ok=True)
    with lease(root / "controllers" / HOST) as mine:
        require(mine, "controller already active")
        while True:
            try:
                for u, (name, p) in list(children.items()):
                    if p.poll() is not None:
                        print("exit", p.pid, name, p.returncode, flush=True)
                        del children[u]
                if not children and all(
                    (root / n / "done.json").exists() for n in SPECS
                ):
                    return
                state = scan()
                save(
                    root / f"pmon-{HOST}.json",
                    dict(
                        **state,
                        running={u: [n, p.pid] for u, (n, p) in children.items()},
                        pid=os.getpid(),
                    ),
                )
                if not (root / "pause").exists():
                    dispatch(root, state, children, preferred)
            except (OSError, ValueError, subprocess.SubprocessError):
                traceback.print_exc()
            time.sleep(2)


def dispatch(root, state, children, preferred):
    used = {n for n, _ in children.values()}
    free = [
        u
        for u in state["idle"]
        if u not in children and not (ROOT / "locks" / u).exists()
    ]
    if not free:
        return
    todo = []
    bound = {}
    for n in SPECS:
        if n in used or any(
            p.exists()
            for p in (
                root / n / "done.json",
                root / n / "failed.json",
                root / "leases" / n,
            )
        ):
            continue
        if (root / n / "binding.json").exists():
            b = read(root / n / "binding.json")
            if b["host"] == HOST:
                bound.setdefault(b["uuid"], []).append(n)
        else:
            todo.append(n)
    # Reserve the preferred AR device first. Other cards take unpaired
    # groups before any remaining shorter jobs that could reuse an AR.
    for preferred_only in (True, False):
        for u in free:
            if u in children:
                continue
            selected = bound.get(u) or [
                n for n in todo if not preferred_only or preferred[n] == (HOST, u)
            ]
            name = choose(selected, preferred, HOST, u)
            if name is None:
                continue
            if name in todo:
                todo.remove(name)
            i = state["gpus"][u]["index"]
            with (root / "logs" / f"{HOST}-{i}-{time.time_ns()}.log").open("x") as out:
                p = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        str(HERE),
                        "worker",
                        name,
                        str(i),
                        u,
                        root.name,
                    ],
                    start_new_session=True,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            children[u] = (name, p)
            print("claim", time.time(), name, i, p.pid, flush=True)


def ledger(root):
    rows = []
    for name, s in SPECS.items():
        group = root / name
        if not (group / "done.json").exists():
            continue
        done = read(group / "done.json")
        b = read(group / "binding.json")
        require(
            b == done["binding"] and b["sha"] == root.name and b["name"] == name,
            "wrong binding",
        )
        for (part, batch, n), row in zip(parts(s), done["rows"], strict=True):
            sub = group / part
            src = Path(row["ar_source"])
            ar = read(src / "result.json")
            same_pair(ar, row)
            require(
                src == (OLD if b["reuse"] else root) / name / part / "ar"
                and row == read(sub / "paired.json")
                and row["sha"] == root.name
                and row["model"] == s["model"]
                and row["dataset"] == s["datasets"][0]
                and row["cohort"] == part
                and row["batch"] == batch
                and row["requested_batch"] == s["batch"]
                and row["samples"]
                == batch * n * (2 if row["dataset"] == "MT-Bench" else 1)
                and row["input_hash"] == checksum(sub / "cases.json")
                and row["uuid"] == b["uuid"]
                and row["host"] == b["host"]
                and row["draft_sha256"] == draft(s["model"], V2)[1],
                "invalid cohort",
            )
            rows.append(dict(group=name, **row))
    return rows


def export(root):
    rows = ledger(root)
    require(
        len(rows) == 38 and len({r["group"] for r in rows}) == 30, "incomplete ledger"
    )
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
        lineterminator="\n",
    )
    writer.writeheader()
    writer.writerows(rows)
    path = root / f"greedy-lcsh-{root.name[:9]}.csv"
    if not path.exists():
        with path.open("x") as f:
            f.write(buf.getvalue())
    require(path.read_text() == buf.getvalue(), "export changed")
    print(path, checksum(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("release", "watch", "worker", "export"))
    parser.add_argument("argv", nargs="*")
    args = parser.parse_args()
    if args.action == "release":
        release(*args.argv)
    else:
        rev = args.argv[-1]
        require(bool(re.fullmatch("[a-f0-9]{40}", rev)), "bad SHA")
        root = PAPER / rev
        approval = read(root / "greedy-release.json")
        env = approval["env"]
        require(
            env["sha"] == rev
            and approval["variant"] in VARIANTS
            and identity(verified=env) == env
            and root.resolve() == root
            and Path.cwd() == REPO,
            "unapproved revision",
        )
        if args.action == "worker":
            worker(root, args.argv[0], int(args.argv[1]), args.argv[2], approval)
        elif args.action == "watch":
            watch(root, approval)
        else:
            export(root)
