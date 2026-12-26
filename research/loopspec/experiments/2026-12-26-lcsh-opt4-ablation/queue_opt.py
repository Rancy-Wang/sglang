"""Split functional checks. Keep every performance group on one physical UUID."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
DRIVER = HERE.parents[3]
REPO = Path(os.environ.get("OPT4_RUNTIME_REPO", DRIVER)).resolve()
sys.path.insert(0, str(HERE.parent / "2026-12-26-paper-motivation-figs"))
from dispatch import census, EXP, HOST, run, save

MODELS = ("ouro26", "dory")
VERSIONS = ("AR", "LCS", "Baseline", "V1", "V2", "V3")
CUDA = "opt-both-cuda-1"
RETRY = 75


def client_env(index, uuid):
    # The HTTP client checks the import path before the second admission.
    # A CUDA import here can itself reserve 4 MiB on an otherwise empty A100.
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", GPU_INDEX=index, OPT4_GPU_UUID=uuid)


def gpu_env(uuid, **overrides):
    if not uuid.startswith("GPU-") or "," in uuid:
        raise ValueError("Expected a single physical GPU UUID")
    return dict(os.environ, **overrides, CUDA_VISIBLE_DEVICES=uuid)


def load(path):
    return json.loads(path.read_bytes())


def tasks(root, sha, models=MODELS):
    def passed(task):
        path = root / task / "pass.json"
        if not path.exists():
            return False
        assert load(path)["sha"] == sha
        return True

    jobs = [CUDA]
    for model in models:
        checks = [f"opt-{model}-check{v}-8" for v in VERSIONS]
        jobs.append(checks[0])
        if not (passed(CUDA) and passed(checks[0])):
            continue
        jobs.extend([checks[-1], *checks[1:-1]])
        gate = root / f"opt-{model}-gate-8"
        if not (gate / "checked.json").exists():
            verdicts = {}
            for v, job in zip(VERSIONS, checks, strict=True):
                if passed(job):
                    verdicts[v] = {"greedy": "passed", "sampling": "passed"}
                elif (root / job / "different.json").exists():
                    result = load(root / job / "different.json")
                    assert (
                        v != "AR"
                        and result["sha"] == sha
                        and result["nucleus_exact"] > 0
                    )
                    verdicts[v] = {"greedy": "different", "sampling": "passed"}
            if len(verdicts) == len(checks):
                gate.mkdir(exist_ok=True)
                save(
                    gate / "checked.json",
                    dict(sha=sha, checks=[CUDA, *checks], verdicts=verdicts),
                )
                if all(r["greedy"] == "passed" for r in verdicts.values()):
                    save(gate / "pass.json", dict(sha=sha, checks=[CUDA, *checks]))
    for b in (16, 8, 4, 2, 1):
        for mode in ("sampling", "greedy"):
            for model in models:
                checked = root / f"opt-{model}-gate-8" / "checked.json"
                if checked.exists():
                    assert load(checked)["sha"] == sha
                    jobs.append(f"opt-{model}-{mode}-{b}")
    return jobs


def status(folder):
    if (folder / "pass.json").exists():
        return "done"
    if (folder / ".active").exists():
        return "active"
    if not (folder / "exit.json").exists():
        return "fresh"
    if load(folder / "exit.json")["returncode"] == RETRY:
        return "retry"
    return "failed"


def ordered(root, jobs, uuid):
    ranked = []
    for task in jobs:
        folder = root / task
        state = status(folder)
        if state not in ("fresh", "retry"):
            continue
        # Preserve work where possible. A full campaign never borrows batches
        # from another card, even across two A100s in the same node.
        rank = 1
        if state == "retry":
            prior = load(folder / "admission.json")
            rank = 0 if prior["uuid"] == uuid else 2
        if "-check" in task or task == CUDA:
            rank -= 4
        ranked.append((rank, task))
    return [j for _, j in sorted(ranked, key=lambda t: t[0])]


def acquire(root, task, info):
    folder = root / task
    folder.mkdir(exist_ok=True)
    try:
        (folder / ".active").mkdir()
    except FileExistsError:
        return None
    # Re-check under the atomic claim, including NFS races with the peer.
    if (folder / "exit.json").exists():
        if load(folder / "exit.json")["returncode"] != RETRY:
            (folder / ".active").rmdir()
            return None
        old = load(folder / "admission.json")
        assert old["sha"] == info["sha"]
        archive = root / "interrupted" / (task + "-" + str(time.time_ns()))
        archive.mkdir(parents=True)
        same = old["uuid"] == info["uuid"] and old["host"] == info["host"]
        for item in folder.iterdir():
            if item.name == ".active":
                continue
            if same and "-check" not in task and item.name in VERSIONS:
                dst = archive / item.name
                dst.mkdir()
                for f in item.iterdir():
                    if not f.match("batch-???.json"):
                        f.rename(dst / f.name)
                if (dst / "launch.json").exists():
                    # Preserve the metadata for already completed methods.
                    save(item / "launch.json", load(dst / "launch.json"))
            else:
                item.rename(archive / item.name)
    elif (folder / "pass.json").exists():
        (folder / ".active").rmdir()
        return None
    save(folder / "admission.json", info)
    return folder


def reserved(root):
    # r6 may be between server processes during a paired comparison.
    if root.name != "r7":
        return set()
    return {
        load(claim.parent / "admission.json")["uuid"]
        for claim in (root.parent / "r6").glob("opt-*/.active")
    }


def main(batch, *models):
    models = models or MODELS
    assert set(models) <= set(MODELS)
    assert HOST in ("a12", "a13")
    root = EXP / HERE.name / batch
    root.mkdir(exist_ok=True, parents=True)
    sha = run("git", "-C", str(REPO), "rev-parse", "HEAD").strip()
    assert sha == os.environ["EXPECTED_SHA"]
    driver_sha = run("git", "-C", str(DRIVER), "rev-parse", "HEAD").strip()
    if REPO != DRIVER:
        assert driver_sha == os.environ["OPT4_DRIVER_SHA"]
        assert not run("git", "-C", str(DRIVER), "status", "--porcelain", "--untracked-files=no")
        assert not run("git", "-C", str(DRIVER), "diff", "--name-only", sha, driver_sha, "--", "python/sglang")
    assert not run(
        "git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"
    )
    assert Path(os.environ["PYTHONPATH"]) == REPO / "python"
    other = "a13" if HOST == "a12" else "a12"
    peer = root / (other + ".json")
    active = {}
    print(HOST, os.getpid(), sha, "driver", driver_sha, time.ctime(), flush=True)
    while True:
        for i, (proc, folder) in list(active.items()):
            if proc.poll() is not None:
                save(
                    folder / "exit.json",
                    dict(returncode=proc.returncode, ts=time.time()),
                )
                print(time.ctime(), i, folder.name, "exit", proc.returncode, flush=True)
                (folder / ".active").rmdir()
                del active[i]
        try:
            live = census()
            live["sha"] = sha
            save(root / (HOST + ".json"), live)
            jobs = tasks(root, sha, models)
            if not active and all(status(root / j) in ("done", "failed") for j in jobs):
                # Re-evaluate dependencies before stopping on a peer's recent pass.
                if jobs == tasks(root, sha, models):
                    print("settled", [(j, status(root / j)) for j in jobs], flush=True)
                    return
            remote = load(peer) if peer.exists() else {}
            if remote.get("host") == other and remote.get("sha") == sha:
                for i, u in live["free"].items():
                    if (
                        i in active
                        or u in reserved(root)
                        or int(live["mem"].splitlines()[1].split()[-1]) < 32000
                    ):
                        continue
                    # TIME_WAIT on one old server must not strand an empty card.
                    for port in range(26800 + int(i) * 100, 26810 + int(i) * 100):
                        try:
                            with socket.socket() as sock:
                                sock.bind(("127.0.0.1", port))
                            break
                        except OSError:
                            continue
                    else:
                        continue
                    for task in ordered(root, jobs, u):
                        if (
                            abs(time.time() - remote["ts"]) > 10
                            or abs(time.time() - live["ts"]) > 5
                        ):
                            break
                        if run(
                            "nvidia-smi",
                            "-i",
                            u,
                            "--query-compute-apps=pid",
                            "--format=csv,noheader",
                        ).strip():
                            break
                        argv = [
                            sys.executable,
                            "-u",
                            str(HERE / "run.py"),
                            *task.split("-")[1:],
                            str(port),
                        ]
                        info = dict(
                            host=HOST,
                            uuid=u,
                            index=i,
                            sha=sha,
                            driver_sha=driver_sha,
                            local=live,
                            peer=remote,
                            command=argv,
                            ts=time.time(),
                        )
                        folder = acquire(root, task, info)
                        if folder is None:
                            continue
                        env = dict(
                            client_env(i, u),
                            OPT4_DRIVER_SHA=driver_sha,
                            JOB_DIR=str(folder),
                            SGLANG_CACHE_DIR=str(root / "cache" / u),
                            SGLANG_DISABLE_LEAN_ATTENTION="1",
                            SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS="1",
                        )
                        with (folder / "job.log").open("w") as log:
                            proc = subprocess.Popen(
                                argv,
                                env=env,
                                stdout=log,
                                stderr=subprocess.STDOUT,
                                cwd=REPO,
                                stdin=subprocess.DEVNULL,
                                start_new_session=True,
                            )
                        active[i] = (proc, folder)
                        save(folder / "pid.json", dict(host=HOST, pid=proc.pid))
                        print(time.ctime(), i, task, proc.pid, flush=True)
                        break
        except Exception:
            traceback.print_exc()
        time.sleep(2)


if __name__ == "__main__":
    main(*sys.argv[1:])
