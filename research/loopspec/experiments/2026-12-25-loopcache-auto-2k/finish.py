"""Check sealed results locally. Only --publish or --watch can write Git files."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
import subprocess
import tarfile
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = "036086449b4e8cc917f63ec78fc726b1868d28ec"
MANIFEST = "82fcb698378bd14642e92671c5b9e346189607ede094af08dd3e2e1c264dda82"
ROOT = f"/homes/ruoxi07/local/lcs/data_for_paper/max2048/loopcache-auto-{REV}"
OUTPUTS = ("main-summary.csv", "matrix-status.csv", "RESULTS.md")
PATHS = (*OUTPUTS, "record.md")
BRANCH = "refs/heads/loopspec-test"
ORIGIN = "git@github.com:Rancy-Wang/sglang.git"
METHODS = ("ar", "loopcache")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def remote(prefix, command):
    # Refuse a dead master. Even if a master dies after -O check, there is
    # no alternate login or direct TCP path.
    for host in ("X5", "A12"):
        sock = f"{prefix}-{host}"
        require(Path(sock).is_socket(), f"missing master {host}")
        ssh = [
            "ssh",
            "-S",
            sock,
            "-oControlMaster=no",
            "-oBatchMode=yes",
            "-oProxyCommand=false",
        ]
        subprocess.run(
            [*ssh, "-O", "check", host], check=True, capture_output=True, timeout=8
        )
    check = (
        'test "$(hostname -f)" = a12.mit.edu && test "$(id -un)" = ruoxi07 && cd '
        + ROOT
        + " || exit 1"
    )
    return subprocess.check_output(
        [*ssh, "-nT", "A12", check + "\nset -e\n" + command], timeout=100
    )


def fetch(prefix):
    names = " ".join(OUTPUTS)
    blob = remote(
        prefix,
        f"""sha256sum {names}
set --
if test -d settled; then set -- settled/*.json; fi
tar -czf - -- {names} status.json manifest.json admission.json bindings/*.json points/*.json "$@"
""",
    )
    *checks, payload = blob.split(b"\n", len(OUTPUTS))
    data = {}
    # No extraction to the filesystem.
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as tf:
        for member in tf:
            require(
                member.isfile() and member.name not in data, "unexpected archive entry"
            )
            data[member.name] = tf.extractfile(member).read()
    for f, line in zip(OUTPUTS, checks, strict=True):
        require(line.decode().split() == [digest(data[f]), f], f"changed export {f}")
    return data


def check_point(point, card, segment, spec, method, ar):
    lo, hi, batch = spec
    require(
        all(point[k] == v for k, v in card.items() if k != "segments"),
        "different binding",
    )
    require(
        (point["start"], point["end"], point["actual_batch"]) == (lo, hi, batch)
        and point["segment"] == segment
        and point["method"] == method
        and point["samples"] == hi - lo
        and point["requests"] == (hi - lo) * (2 if card["dataset"] == "MT-Bench" else 1)
        and point["status"] == "complete"
        and point["clock"] == "http-stream"
        and point["num_retractions"] == 0
        and point["max_new_tokens"] == 2048
        and point["input_hash"] == ar["input_hash"]
        and len(point["input_hash"]) == 64
        and point["ar_whole_decode_tok_s"] == ar["whole_decode_tok_s"] > 0
        and point["whole_decode_tok_s"] > 0
        and point["decode_s"] > 0
        and math.isclose(
            point["whole_decode_tokens"] / point["decode_s"],
            point["whole_decode_tok_s"],
        )
        and math.isclose(
            point["same_gpu_speedup"],
            point["whole_decode_tok_s"] / ar["whole_decode_tok_s"],
        ),
        "unpaired or invalid point",
    )
    if method == "loopcache":
        one, three = point["m1_steps"], point["m3_steps"]
        require(
            point["loopcache_method"]
            == ("1+3" if one and three else ("3" if three else "1"))
            and min(one, three) >= 0
            and one + three
            == point["graph_steps"]
            == point["steps"]
            == point["active_row_cycles"]
            > 0
            and point["decode_tokens"] == point["emitted"] > 0
            and point["gamma_per_tick"] == point["emitted"] / point["steps"]
            and point["depth_equivalent_gamma"] == 4 * point["gamma_per_tick"],
            "invalid telemetry",
        )


def validate(data, *, complete=True):
    def read(path):
        return json.loads(data[path])

    def rows(path):
        return list(csv.DictReader(io.StringIO(data[path].decode())))

    status = read("status.json")
    manifest = read("manifest.json")
    require(
        digest(data["manifest.json"]) == MANIFEST
        and digest(data["admission.json"]) == manifest["gate_sha256"]
        and status["runtime_sha"] == manifest["runtime_sha"] == REV
        and status["units"] == len(manifest["jobs"]) == 28
        and status["expected_method_segments"] == 72
        and status["num_retractions"] == status["bad"] == 0,
        "wrong archive",
    )
    matrix = rows("matrix-status.csv")
    index = {x["key"]: x for x in matrix}
    require(len(matrix) == 28 and index.keys() == manifest["jobs"].keys(), "matrix")
    counts = Counter()
    points = []
    for key, job in manifest["jobs"].items():
        line = index[key]
        binding = f"bindings/{key}.json"
        if binding not in data:
            require(
                not complete
                and line["status"] == "queued"
                and line["complete_points"] == "0",
                "missing binding",
            )
            continue
        card = read(binding)
        host, i = card["host"], card["index"]
        require(
            all(card[k] == v for k, v in job.items())
            and card["runtime_sha"] == REV
            and card["manifest_sha256"] == MANIFEST
            and card["loopcache_policy"] == "auto"
            and card["baseline_sha"] == manifest["parent_sha"]
            and host in ("a10", "a11", "a12", "a13")
            and i in range(int(host in ("a10", "a13")), 8)
            and card["uuid"].startswith("GPU-")
            and card["uuid"] != "GPU-28724466-676c-013c-747a-ae88ed3f11ec"
            and all(
                line[k] == str(card[k])
                for k in (
                    "key",
                    "host",
                    "index",
                    "uuid",
                    "runtime_sha",
                    "model",
                    "dataset",
                    "batch",
                    "mode",
                )
            ),
            "device or job",
        )
        stamps = {}
        for seg, spec in job["segments"].items():
            for method in METHODS:
                name = f"{key}.{seg}.{method}"
                path = f"points/{name}.json"
                if not complete and path not in data:
                    continue
                pt = read(path)
                check_point(
                    pt, card, seg, spec, method, read(f"points/{key}.{seg}.ar.json")
                )
                stamps[name] = digest(data[path])
                points.append(pt)
                counts[pt["model"], method] += pt["requests"]
        n = len(job["segments"]) * 2
        require(
            int(line["complete_points"]) == len(stamps)
            and int(line["expected_points"]) == n,
            "segment count",
        )
        if complete or line["status"] == "settled":
            require(
                line["status"] == "settled"
                and len(stamps) == n
                and read(f"settled/{key}.json") == {"binding": card, "points": stamps},
                "broken seal",
            )
    table = rows("main-summary.csv")
    require(
        len(table) == len(points) == status["method_segments"]
        and len(points) == sum(k.startswith("points/") for k in data),
        "summary size",
    )
    for pt, csvrow in zip(points, table, strict=True):
        require(
            all(csvrow[k] == ("" if v is None else str(v)) for k, v in pt.items()),
            "summary changed",
        )
    pairs = sum(x["method"] == "loopcache" for x in points)
    report = data["RESULTS.md"].decode()
    require(
        status["paired_segments"] == pairs
        and REV in report
        and f"完整配对 {pairs}/36" in report
        and all(
            status[k] == sum(x[k] for x in points)
            for k in ("first_diffs", "stop_diffs")
        ),
        "report mismatch",
    )
    if complete:
        require(
            status["settled"] == status["bound"] == 28
            and len(points) == 72
            and pairs == 36
            and len(counts) == 4
            and set(counts.values()) == {5329},
            "not final",
        )
    return status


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
        and git("remote", "get-url", "origin") == ORIGIN
        and git("remote", "get-url", "--push", "origin") == ORIGIN,
        "branch or destination",
    )
    require(not git("status", "--porcelain", "--", *PATHS), "changed local exports")
    require(
        all((HERE / f).is_file() and not (HERE / f).is_symlink() for f in PATHS),
        "unexpected file",
    )
    git("ls-files", "--error-unmatch", "--", *PATHS)
    return {f: digest((HERE / f).read_bytes()) for f in PATHS}


def publish(data, before):
    s = validate(data)
    head = git("rev-parse", "HEAD")
    require(
        git("ls-remote", "origin", BRANCH).split()[0] == head and initial() == before,
        "local or remote moved",
    )
    if all(before[f] == digest(data[f]) for f in OUTPUTS):
        print("already synchronized", head)
        return
    ts = datetime.fromtimestamp(s["time"], timezone(timedelta(hours=8))).isoformat(
        timespec="seconds"
    )
    note = f"""
### 正式主表完成

{ts}，运行时 {REV}。28/28 单元、36/36 同卡配对、72/72 方法段，每模型每方法 5329 条请求。首差 {s["first_diffs"]}，停止差异 {s["stop_diffs"]}，回退和 bad 均为 0。全部 auto 的 graph_steps 与 steps 相同。完成前记录的非零退出事件 {s["worker_errors"]}，让卡事件 {s["worker_yields"]}。已逐项复核清单、绑定、封存哈希、CSV 和报告。
"""
    for f in OUTPUTS:
        (HERE / f).write_bytes(data[f])
        note += f"\n- {f} SHA256 {digest(data[f])}"
    with (HERE / "record.md").open("a") as out:
        out.write(note + "\n")
    git("diff", "--check", "--", *PATHS)
    require(
        git("symbolic-ref", "HEAD") == BRANCH and git("rev-parse", "HEAD") == head,
        "changed checkout",
    )
    git(
        "commit",
        "--only",
        "-m",
        "Seal all 36 paired Ouro LoopCache auto segments at 2048",
        "--",
        *PATHS,
    )
    new = git("rev-parse", "HEAD")
    require(
        git("rev-parse", f"{new}^") == head
        and set(git("diff", "--name-only", "--relative", head, new).splitlines())
        == set(PATHS)
        and all(
            git("rev-parse", f"{new}:./{f}") == git("hash-object", f) for f in PATHS
        ),
        "unexpected commit",
    )
    git("push", "origin", f"{new}:{BRANCH}")
    print("published", new, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "prefix", help="ControlMaster socket prefix ending before -X5 / -A12"
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--publish", action="store_true")
    mode.add_argument("--watch", action="store_true")
    opt = ap.parse_args()
    if not (opt.publish or opt.watch):
        print(validate(fetch(opt.prefix), complete=False))
        return
    before = initial()
    if opt.watch:
        while True:
            status = json.loads(remote(opt.prefix, "cat status.json"))
            print(datetime.now().isoformat(timespec="seconds"), status, flush=True)
            require(status["runtime_sha"] == REV and not status["bad"], "archive")
            if status["settled"] == 28:
                break
            time.sleep(300)
    publish(fetch(opt.prefix), before)


if __name__ == "__main__":
    main()
