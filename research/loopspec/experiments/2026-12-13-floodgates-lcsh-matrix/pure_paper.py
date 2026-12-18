"""Two-mode, single-device Pure DFlash2 v2 campaign. No historical writes."""

import argparse
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import greedy_paper as g
from campaign import read
from dispatch import lease
from greedy_trial import HOSTS, current, scan
from paper_ouro26 import verify_export
from paper_repair import exclusive
from paper_repair_plan import parts, require
from paper_repair_tables import same_pair
from paper_schema import V2_WEIGHT
from prompts import DATASETS, ROOT, save
from pure_evidence import RUNTIME, SPECS, TAG, contract, source_ar, sources, streams
from safety import HOST, PAPER, REPO, command, identity

HERE = Path(__file__).resolve()
PILOTS = {
    name
    for name, s in SPECS.items()
    if (s["datasets"][0], s["batch"], s["sampling"])
    in [("AIME25", 1, False), ("HumanEval", 4, True)]
}


def check_install(env):
    rev = env["sha"]
    command("git", "diff", "--quiet", RUNTIME, rev, "--", "python/sglang")
    package = ROOT / "pure-cli" / rev
    require(
        package.resolve() == package
        and (package / "ouro_pure_alias.py").read_bytes()
        == (HERE.parent / "pure_cli/ouro_pure_alias.py").read_bytes(),
        "missing or mismatched plugin",
    )
    require(
        all(
            "A100-SXM4-80GB" in l
            for l in command(
                "nvidia-smi", "--query-gpu=name", "--format=csv,noheader"
            ).splitlines()
        ),
        "unexpected hardware",
    )


def release():
    env, root = current()
    check_install(env)
    verify_export(targets=True)
    candidates = {}
    for name, s in SPECS.items():
        candidates[name] = sources(name)
        require(candidates[name], "no historical source")
        for part, _, _ in parts(s):
            contract(name, part, candidates[name][0], env)
    require(len(PILOTS) == 2, "pilot scope")
    exclusive(
        root / "release.json",
        {
            "env": env,
            "runtime": RUNTIME,
            "sources": candidates,
            "draft_sha256": V2_WEIGHT,
        },
    )
    print(root, flush=True)
    for n, c in candidates.items():
        print(n, c[0]["host"], c[0]["uuid"][:12], "pilot" if n in PILOTS else "")


def ar_for(group, name, part, job, cases, b, seen, *, attach):
    sub = group / part
    if b["original"]:
        return source_ar(
            name, part, sub, job, cases, Path(b["original"]), seen, attach=attach
        )
    ar = (
        g.run_method(group.parent, b, sub, part, job, cases, "ar")
        if attach
        else read(sub / "ar/result.json")
    )
    streams(sub / "ar", job, cases, ar, seen)
    return ar, sub / "ar"


def pair(group, name, part, b, approval, seen):
    sub = group / part
    job, cases = contract(name, part, b, approval["env"])
    exclusive(sub / "job.json", job)
    exclusive(sub / "cases.json", cases)
    require(g.checksum(sub / "cases.json") == job["input_sha256"], "modified input")
    ar, src = ar_for(group, name, part, job, cases, b, seen, attach=True)
    print("verified AR", part, ar["sha"], src, ar["samples"], flush=True)
    pure = g.run_method(group.parent, b, sub, part, job, cases, TAG)
    streams(sub / TAG, job, cases, pure, seen)
    audit = {} if job["sampling"] else g.compare(sub, src, TAG)
    row = dict(
        pure,
        **audit,
        ar_source=str(src),
        ar_sha=ar["sha"],
        ar_whole_decode_tok_s=ar["whole_decode_tok_s"],
        speedup_over_ar=pure["whole_decode_tok_s"] / ar["whole_decode_tok_s"],
        cli_algorithm="DFLASH2",
        worker_algorithm="DFLASH",
        draft_architecture="DFlash2DraftModel",
        global_step=4689,
        temperature=1.0 if job["sampling"] else 0.0,
        top_k=-1 if job["sampling"] else 1,
        top_p=0.7 if job["sampling"] else 1.0,
        reused_ar=bool(b["original"]),
        runtime_base=RUNTIME,
    )
    same_pair(ar, row)
    exclusive(sub / "paired.json", row)
    return row


def binding(name, state, uuid, approval):
    card = state["gpus"][uuid]
    host = state["host"]
    match = next(
        (
            x["group"]
            for x in approval["sources"][name]
            if (host, uuid) == (x["host"], x["uuid"])
        ),
        None,
    )
    return {
        "name": name,
        "host": host,
        "uuid": uuid,
        "index": card["index"],
        "sha": approval["env"]["sha"],
        "original": match,
        "variant": "pure-onpolicy100k",
        "draft_sha256": V2_WEIGHT,
    }


def worker(root, approval, name, uuid, pilot):
    require(
        name in SPECS
        and (name in PILOTS if pilot else (root / "start.json").is_file()),
        "not released",
    )
    group = root / name
    with lease(ROOT / "locks" / uuid) as held:
        if not held:
            return
        with lease(root / "leases" / name) as owned:
            if not owned or any(
                (group / f).exists() for f in ("done.json", "failed.json")
            ):
                return
            state = scan()
            if uuid not in state["idle"] or (root / "pause").exists():
                return
            b = binding(name, state, uuid, approval)
            if pilot:
                require(b["original"], "pilot needs original AR")
            if (group / "binding.json").exists() and read(group / "binding.json") != b:
                return
            exclusive(group / "binding.json", b)
            print("bound", b, flush=True)
            try:
                seen = set()
                rows = [
                    pair(group, name, part, b, approval, seen)
                    for part, _, _ in parts(SPECS[name])
                ]
                require(
                    len(seen) == 2 * sum(r["samples"] for r in rows),
                    "non-unique streams",
                )
                exclusive(
                    group / "done.json",
                    {"binding": b, "rows": rows, "requests": len(seen)},
                )
                print("settled", name, len(seen), flush=True)
            except InterruptedError as e:
                print("deferred", e, flush=True)
            except Exception:
                exclusive(
                    group / "failed.json",
                    {"traceback": traceback.format_exc(), "time": time.time()},
                )
                raise


def choose(todo, state, uuid, approval, busy_since, now):
    """Use original devices first. A queued sibling on our GPU is not external."""

    def weight(n):
        s = SPECS[n]
        return (-DATASETS[s["datasets"][0]][2] / s["batch"], n)

    owned = [n for n in todo if binding(n, state, uuid, approval)["original"]]
    if owned:
        return min(owned, key=weight)
    fallback = [
        n
        for n in todo
        if all(
            now - busy_since.get(x["uuid"], now) >= 120 for x in approval["sources"][n]
        )
    ]
    return min(fallback, key=weight, default=None)


def external(root, now, previous):
    busy = {}
    for host in HOSTS:
        p = root / f"pmon-{host}.json"
        if not p.exists():
            continue
        v = read(p)
        if not 0 <= now - v["time"] < 18 or v["host"] != host:
            continue
        for u in v["gpus"]:
            if u not in v["idle"] and u not in v["running"]:
                busy[u] = previous.get(u, now)
    return busy


def dispatch(root, approval, state, children, busy):
    todo = []
    bound = {}
    running = {n for n, _ in children.values()}
    for name in SPECS:
        d = root / name
        if name in running or any(
            f.exists()
            for f in (d / "failed.json", d / "done.json", root / "leases" / name)
        ):
            continue
        if (d / "binding.json").exists():
            b = read(d / "binding.json")
            if b["host"] == HOST:
                bound.setdefault(b["uuid"], []).append(name)
        else:
            todo.append(name)
    now = time.time()
    for uuid in state["idle"]:
        if uuid in children or (ROOT / "locks" / uuid).exists():
            continue
        if bound.get(uuid):
            name = bound[uuid][0]
        else:
            name = choose(todo, state, uuid, approval, busy, now)
            if not name:
                continue
            todo.remove(name)
        i = state["gpus"][uuid]["index"]
        with (root / "logs" / f"{HOST}-{i}-{time.time_ns()}.log").open("x") as out:
            p = subprocess.Popen(
                [sys.executable, "-u", str(HERE), "worker", root.name, name, uuid],
                start_new_session=True,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        children[uuid] = (name, p)
        print("claim", name, i, p.pid, flush=True)


def watch(root, approval):
    check_install(approval["env"])
    verify_export(targets=True)
    children = {}
    busy = {}
    (root / "logs").mkdir(exist_ok=True)
    with lease(root / "controllers" / HOST) as held:
        require(held, "duplicate controller")
        while True:
            try:
                for u, (name, p) in list(children.items()):
                    if p.poll() is not None:
                        print("exit", name, p.pid, p.returncode, flush=True)
                        del children[u]
                if not children and all(
                    (root / n / "done.json").is_file() for n in SPECS
                ):
                    return
                state = scan()
                save(
                    root / f"pmon-{HOST}.json",
                    dict(
                        **state,
                        pid=os.getpid(),
                        running={u: [n, p.pid] for u, (n, p) in children.items()},
                    ),
                )
                busy = external(root, time.time(), busy)
                if (root / "start.json").is_file() and not (root / "pause").exists():
                    dispatch(root, approval, state, children, busy)
            except (OSError, ValueError, subprocess.SubprocessError):
                traceback.print_exc()
            time.sleep(2)


def start(root, approval):
    proof = {}
    for n in PILOTS:
        finished = read(root / n / "done.json")
        (row,) = finished["rows"]
        require(
            approval["env"]["sha"] == row["sha"]
            and row["draft_sha256"] == V2_WEIGHT
            and row["reused_ar"]
            and row["cli_algorithm"] == "DFLASH2"
            and row["worker_algorithm"] == "DFLASH"
            and finished["requests"] == 2 * row["samples"]
            and row["speedup_over_ar"] > 0
            and row["accept_length"] > 0,
            "invalid pilot",
        )
        if not SPECS[n]["sampling"]:
            require(
                not row["stop_changes"]
                and row["first_differences"] * 100 <= row["comparable"],
                "check pilot differences",
            )
        proof[n] = g.checksum(root / n / "done.json")
    exclusive(root / "start.json", proof)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["release", "watch", "pilot", "worker", "start"])
    ap.add_argument("params", nargs="*")
    args = ap.parse_args()
    if args.action == "release":
        release()
    else:
        revision, *rest = args.params
        require(
            len(revision) == 40 and all(c in "0123456789abcdef" for c in revision),
            "bad SHA",
        )
        root = PAPER / revision
        approval = read(root / "release.json")
        env = approval["env"]
        require(
            env["sha"] == revision
            and approval["draft_sha256"] == V2_WEIGHT
            and Path.cwd() == REPO
            and root.resolve() == root
            and identity(verified=env) == env,
            "runtime drift",
        )
        if args.action == "watch":
            watch(root, approval)
        elif args.action == "start":
            start(root, approval)
        else:
            worker(root, approval, *rest, pilot=args.action == "pilot")
