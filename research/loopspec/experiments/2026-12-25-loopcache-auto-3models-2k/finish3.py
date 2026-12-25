"""Read a pinned NFS snapshot through the live X5 tunnel. Publish only fully sealed pairs."""

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import tarfile
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from campaign3 import METHODS, export
from protocol3 import CARDS, HERE, m, matrix, read, require

REV = "5a2d5395436db342ae17e18a168513fe2c9125c4"
MANIFEST = "35407b227b09ae8f8f755316640c5c435d0296de48f3a5fdf2a0fc9bf86e8186"
ROOT = f"/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-3models-{REV}"
BRANCH = "refs/heads/loopspec-test"
ORIGIN = "git@github.com:Rancy-Wang/sglang.git"
FILES = ("main-summary.csv", "matrix-status.csv", "paper-pairs.csv", "RESULTS.md")
PATHS = (*FILES, "record.md")


def remote(prefix, cmd):
    for host in ("X5", "A12"):
        path = Path(f"{prefix}-{host}")
        require(
            path.is_socket() and path.stat().st_uid == os.getuid(),
            "missing control socket",
        )
        ssh = [
            "ssh",
            "-S",
            str(path),
            "-oControlMaster=no",
            "-oBatchMode=yes",
            "-oProxyCommand=false",
        ]
        subprocess.run(
            [*ssh, "-O", "check", host], check=True, capture_output=True, timeout=10
        )
    check = f'test "$(hostname -f)" = a12.mit.edu && test "$(id -un)" = ruoxi07 && cd {ROOT} || exit 1'
    return subprocess.check_output(
        [*ssh, "-nT", "A12", check + "\nset -e\n" + cmd], timeout=120
    )


def fetch(prefix):
    # Only regular files with known exact names are used, never unpack the tar.
    cmd = (
        """set -- manifest.json gates.json status.json """
        + " ".join(FILES)
        + """
for f in bindings/*.json points/*.json settled/*.json; do
  if test -f "$f"; then set -- "$@" "$f"; fi
done
tar -czf - -- "$@"
"""
    )
    data = {}
    with tarfile.open(fileobj=io.BytesIO(remote(prefix, cmd)), mode="r:gz") as archive:
        for f in archive:
            require(
                f.isfile() and f.name not in data and f.size < 8_000_000, "invalid file"
            )
            data[f.name] = archive.extractfile(f).read()
    return data


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def check_pair(job, seg, ar, lc):
    start, end, b = job["segments"][seg]
    for row in (ar, lc):
        require(
            (row["start"], row["end"], row["actual_batch"]) == (start, end, b), "range"
        )
    if ar["status"] == "capacity":
        require(
            job["model"] == m.HUG
            and seg == "full"
            and b == 16
            and lc["status"] == "blocked_ar"
            and all(
                r.get("whole_decode_tok_s") is None
                and r.get("same_gpu_speedup") is None
                for r in (ar, lc)
            ),
            "capacity",
        )
        return
    requests = (end - start) * (2 if job["dataset"] == "MT-Bench" else 1)
    for r in (ar, lc):
        require(
            r["status"] == "complete"
            and r["requests"] == requests
            and r["max_new_tokens"] == 2048
            and r["clock"] == "http-stream"
            and r["num_retractions"] == 0
            and r["decode_tokens"] == r["output_tokens"] - requests
            and 0 < r["whole_decode_tokens"] <= r["decode_tokens"]
            and r["e2e_s"] >= r["decode_s"] > 0
            and math.isclose(
                r["whole_decode_tok_s"], r["whole_decode_tokens"] / r["decode_s"]
            )
            and 0 <= r["stop_diffs"] <= r["first_diffs"] <= requests
            and len(r["raw_hash"]) == len(r["input_hash"]) == 64,
            "measurements",
        )
    require(
        ar["input_hash"] == lc["input_hash"]
        and ar["whole_decode_tok_s"] == lc["ar_whole_decode_tok_s"]
        and math.isclose(
            lc["same_gpu_speedup"], lc["whole_decode_tok_s"] / ar["whole_decode_tok_s"]
        ),
        "AR pairing",
    )
    depth = 4 if job["model"] == m.DORY_NAME else 32
    method = 2 if job["model"] == m.HUG else 1
    require(
        lc["steps"]
        == lc["graph_steps"]
        == lc["active_row_cycles"]
        == lc["m1_steps"] + lc["m2_steps"]
        > 0
        and lc["steps"] == lc[f"m{method}_steps"]
        and lc["loopcache_method"] == str(method)
        and lc["m3_steps"] == 0
        and lc["emitted"] == lc["decode_tokens"]
        and 0
        <= lc["accepted"]
        == lc["accepted_draft_tokens"]
        <= lc["verified"]
        == lc["verified_draft_tokens"]
        <= lc["emitted"]
        and math.isclose(lc["gamma_per_tick"], lc["emitted"] / lc["steps"])
        and math.isclose(lc["depth_equivalent_gamma"], depth * lc["gamma_per_tick"]),
        "tick accounting",
    )


def validate(data, complete=True):
    manifest = json.loads(data["manifest.json"])
    status = json.loads(data["status.json"])
    require(
        sha(data["manifest.json"]) == MANIFEST
        and sha(data["gates.json"]) == manifest["gates_sha256"]
        and status["runtime_sha"] == manifest["runtime_sha"] == REV
        and manifest["jobs"] == matrix()
        and status["units"] == 42
        and status["expected"] == 108,
        "wrong campaign",
    )
    require(
        not complete or (status["settled"] == 42 and status["method_segments"] == 108),
        "not sealed",
    )
    total = first = stop = bound = 0
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def restore(key):
            path = root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data[key])
            return read(path)

        restore("manifest.json")
        for k, job in manifest["jobs"].items():
            binding = f"bindings/{k}.json"
            if binding not in data:
                require(not complete, "missing binding")
                continue
            card = restore(binding)
            bound += 1
            require(
                card["runtime_sha"] == REV
                and card["index"] in CARDS.get(card["host"], ())
                and card["uuid"].startswith("GPU-"),
                "card",
            )
            seal = f"settled/{k}.json"
            if seal in data:
                restore(seal)
            for seg in job["segments"]:
                pair = []
                for method in METHODS:
                    point = f"points/{k}.{seg}.{method}.json"
                    if point in data:
                        pair.append(restore(point))
                if len(pair) == 2:
                    check_pair(job, seg, *pair)
                    if pair[1]["status"] == "complete":
                        total += pair[1]["requests"]
                        first += pair[1]["first_diffs"]
                        stop += pair[1]["stop_diffs"]
        # Reproduce all four exports from the original sealed point bytes.
        observed = export(root, manifest)
        require(
            all(status[k] == v for k, v in observed.items() if k != "time"),
            "status drift",
        )
        for name in FILES:
            require((root / name).read_bytes() == data[name], f"export drift {name}")
    return {
        **status,
        "bound": bound,
        "paired_requests": total,
        "first_diffs": first,
        "stop_diffs": stop,
    }


def git(*args):
    return subprocess.check_output(
        ["git", *args],
        cwd=HERE,
        text=True,
        timeout=120,
        env=dict(os.environ, GIT_TERMINAL_PROMPT="0"),
    ).strip()


def initial():
    require(
        git("symbolic-ref", "HEAD") == BRANCH
        and git("remote", "get-url", "origin")
        == git("remote", "get-url", "--push", "origin")
        == ORIGIN,
        "branch or remote",
    )
    require(not git("status", "--porcelain", "--", *PATHS), "local changes")
    tracked = set(git("ls-files", "--", *PATHS).splitlines())
    require(
        "record.md" in tracked
        and all(
            not (HERE / f).is_symlink() and ((HERE / f).exists() == (f in tracked))
            for f in PATHS
        ),
        "unowned output",
    )
    return {f: sha((HERE / f).read_bytes()) for f in tracked}


def publish(data, before):
    s = validate(data)
    head = git("rev-parse", "HEAD")
    require(
        git("ls-remote", "origin", BRANCH).split()[0] == head and initial() == before,
        "branch moved or exports changed",
    )
    if all(before.get(f) == sha(data[f]) for f in FILES):
        print("already published", head)
        return
    ts = datetime.fromtimestamp(s["time"], timezone(timedelta(hours=8))).isoformat(
        timespec="seconds"
    )
    note = f"""
### 正式主表封存复核

{ts}，固定运行提交 {REV}。42/42 单元、54 对分段、108 个方法段完成核验。AR 容量不足 {s["capacity"]} 段，受阻 {s["blocked_ar"]} 段均无速度。实测配对请求 {s["paired_requests"]}，首差 {s["first_diffs"]}，停位差 {s["stop_diffs"]}，回退 0。所有实测 LoopCache 请求 tick 均由 CUDA Graph 回放。
"""
    for f in FILES:
        (HERE / f).write_bytes(data[f])
        note += f"\n- {f} SHA256 {sha(data[f])}"
    with (HERE / "record.md").open("a") as out:
        out.write(note + "\n")
    git("add", "-f", "--", *FILES)
    git("diff", "--cached", "--check", "--", *FILES)
    git("diff", "--check", "--", "record.md")
    require(
        git("symbolic-ref", "HEAD") == BRANCH and git("rev-parse", "HEAD") == head,
        "concurrent change",
    )
    git(
        "commit",
        "--only",
        "-m",
        "Seal paired 2K LoopCache results for Huginn, Raven and Dory",
        "--",
        *PATHS,
    )
    new = git("rev-parse", "HEAD")
    require(
        git("rev-parse", new + "^") == head
        and git("symbolic-ref", "HEAD") == BRANCH
        and set(git("diff", "--name-only", "--relative", head, new).splitlines())
        <= set(PATHS)
        and all(
            git("rev-parse", new + ":./" + f) == git("hash-object", f) for f in PATHS
        ),
        "unexpected diff",
    )
    git("push", "origin", new + ":" + BRANCH)
    print("published", new)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--watch", action="store_true")
    mode.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    if args.watch or args.publish:
        original = initial()
        while args.watch:
            status = json.loads(remote(args.prefix, "cat status.json"))
            require(status["runtime_sha"] == REV and status["units"] == 42, "identity")
            print(status, flush=True)
            if status["settled"] == 42:
                break
            time.sleep(300)
        publish(fetch(args.prefix), original)
    else:
        print(validate(fetch(args.prefix), complete=False))
