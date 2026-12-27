"""Read the pinned cluster exports via live SSH masters. Publish only a closed matrix."""

import argparse
import csv
import fcntl
import hashlib
import io
import json
import math
import os
import re
import shlex
import subprocess
import tarfile
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import protocol as p
from protocol import HERE, REPO, m, require

RUNTIME = "5fd83a2299127e577f016b9c98b0ea5bdf2f6d46"
MANIFEST = "33972516b6913dab79e470f67ad0a4811ff5666faafca3a3940e2259f497e71b"
ROOT = p.BASE.parent / (p.PREFIX + RUNTIME)
REMOTE = m.HOME / "repo/sglang-raven-huginn-lcsh-2k"
REF = "refs/heads/loopspec-test"
FORK = "git@github.com:Rancy-Wang/sglang.git"
CSVS = ("matrix-status.csv", "main-summary.csv", "excluded-units.csv")
DOCS = ("RESULTS.md", "record.md")
BASE_FILES = ("status.json", "manifest.json", *CSVS)
ACCEPTED = ("complete", "complete", "complete")
CAPACITY = ("capacity", "blocked_ar", "blocked_ar")


def mux(folder, command):
    """Never fall back to a fresh login. X5 and A* use this conversation's sockets."""

    def check(host):
        sock = folder / host
        if not sock.is_socket():
            return False
        return (
            subprocess.run(
                ["ssh", "-S", str(sock), "-O", "check", host],
                capture_output=True,
                check=False,
                timeout=10,
            ).returncode
            == 0
        )

    if not check("X5"):
        raise ConnectionError("X5 master unavailable")
    for host in ("A13", "A12"):
        if check(host):
            return subprocess.check_output(
                [
                    "ssh",
                    "-S",
                    str(folder / host),
                    "-T",
                    "-o",
                    "ControlMaster=no",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ProxyCommand=false",
                    host,
                    f'test "$(git -C {REMOTE} rev-parse HEAD)" = {RUNTIME} && cd {ROOT} && '
                    + command,
                ],
                timeout=150,
            )
    raise ConnectionError("No live target master")


def status_ok(data):
    require(
        data["runtime_sha"] == RUNTIME
        and data["baseline_sha"] == m.BASE_SHA
        and data["units"] == 56
        and data["expected_method_segments"] == 216
        and data["excluded_units"] == 64
        and data["excluded_datasets"] == ["BBH"]
        and data["excluded_settled_units"] == 0
        and 0 <= data["settled_units"] <= 56,
        "wrong campaign",
    )
    return data["settled_units"] == 56


def progress(folder):
    # Small, read-only observations. No scheduler, GPU, or model imports remotely.
    query = """
import json,pathlib
def read(p):
 return json.loads(pathlib.Path(p).read_bytes())
state=read('status.json')
beats={h:read('heartbeat-'+h+'.json') for h in ('a12','a13')}
pending={}
for f in pathlib.Path('current').glob('*.json'):
 if (pathlib.Path('settled')/f.name).exists():continue
 r=read(f)
 g=pathlib.Path('jobs')/f.stem/r['segment']/r['method']/'progress.json'
 pending[f.stem]=[r['segment'],r['method'],read(g) if g.exists() else None]
print(json.dumps([state,beats,pending]))
"""
    data, beats, pending = json.loads(mux(folder, "python3 -c " + shlex.quote(query)))
    closed = status_ok(data)
    require(
        all(b["runtime_sha"] == RUNTIME for b in beats.values()), "controller drift"
    )
    now = time.time()
    p.save(
        folder / "progress.json",
        {"time": now, "state": data, "controllers": beats, "pending": pending},
    )
    print(
        datetime.now(UTC).isoformat(),
        data["settled_units"],
        data["physical_points"],
        {
            h: [round(now - b["time"]), list(b["active"]), b["failures"]]
            for h, b in beats.items()
        },
        {k: (s, v, z["sent"] if z else 0) for k, (s, v, z) in pending.items()},
        flush=True,
    )
    return closed


def snapshot(folder):
    # No extraction or transfer of model files, raw events, or command logs.
    blob = mux(
        folder,
        """for f in bindings/*.json settled/*.json points/*.json jobs/*/*/*/result.json jobs/*/*/*/failure.json; do
        if test -f "$f"; then printf '%s\\0' "$f"; fi
    done | tar -czf - """
        + " ".join(BASE_FILES)
        + " gates/gate[012]/*/pass.json --null -T -",
    )
    files = {}
    size = 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as bundle:
        for info in bundle:
            size += info.size
            require(
                info.isfile() and info.name not in files and size < 16 * 1024 * 1024,
                "invalid snapshot",
            )
            files[info.name] = bundle.extractfile(info).read()
    require(
        hashlib.sha256(files["manifest.json"]).hexdigest() == MANIFEST,
        "manifest changed",
    )
    for n in range(3):
        for k in ("raven", "huginn"):
            proof = HERE / "evidence" / f"r3-gate{n}-{k}.json"
            require(
                proof.read_bytes() == files[f"gates/gate{n}/{k}/pass.json"],
                "gate drift",
            )
    return files


def indexed(files, name, keys):
    table = {}
    for r in csv.DictReader(io.StringIO(files[name].decode())):
        k = tuple(r[j] for j in keys)
        require(k not in table and None not in r, "duplicate or malformed row")
        table[k] = r
    return table


def csv_equal(record, point):
    return all(
        record[k] == ("" if value is None else str(value)) for k, value in point.items()
    )


def verify(files):
    """Verify the group/segment/method cross-product and recompute reported ratios."""
    report = json.loads(files["status.json"])
    require(status_ok(report), "open units")
    jobs = p.active()
    keys = ("key", "segment", "method")
    matrix = indexed(files, CSVS[0], keys)
    measured = indexed(files, CSVS[1], keys)
    excluded = indexed(files, CSVS[2], ("key",))
    require(
        len(matrix) == 216
        and len(measured) == report["method_segments"]
        and set(excluded) == {(k,) for k in p.matrix().keys() - jobs.keys()}
        and all(
            row["dataset"] == "BBH"
            and row["status"] == "excluded"
            and row["historically_settled"] == "False"
            for row in excluded.values()
        ),
        "coverage",
    )
    for sub in ("settled", "bindings"):
        require(
            {f for f in files if f.startswith(sub + "/")}
            == {f"{sub}/{k}.json" for k in jobs},
            sub,
        )
    require(
        {f for f in files if f.startswith("points/")}
        == {"points/" + ".".join(k) + ".json" for k in matrix},
        "orphan point",
    )
    ident = {}
    points = {}
    for key, job in jobs.items():
        bind = json.loads(files["bindings/" + key + ".json"])
        card = {k: bind[k] for k in ("host", "index", "uuid")}
        uuid = card["uuid"]
        expect = dict(**job, **card, runtime_sha=RUNTIME, manifest_sha256=MANIFEST)
        require(
            bind == expect == json.loads(files["settled/" + key + ".json"])
            and m.allowed(card)
            and re.fullmatch(r"GPU-[0-9a-f-]{36}", uuid)
            and ident.setdefault(uuid, card) == card,
            ("binding", key),
        )
        for segment, (start, end, b) in job["segments"].items():
            group = [(key, segment, method) for method in p.METHODS]
            states = tuple(matrix[k]["status"] for k in group)
            require(
                states == ACCEPTED
                or (
                    states == CAPACITY
                    and job["model"] == m.HUG
                    and job["batch"] == b == 16
                    and segment == "full"
                ),
                ("bad capacity", group),
            )
            for k in group:
                method = k[2]
                row = matrix[k]
                pt = json.loads(files["points/" + ".".join(k) + ".json"])
                draft = p.DRAFTS[job["model"]] if method != "ar" else None
                require(
                    csv_equal(
                        row,
                        dict(
                            **card,
                            runtime_sha=RUNTIME,
                            actual_batch=b,
                            draft_sha256=draft,
                        ),
                    )
                    and (pt["key"], pt["segment"], pt["method"]) == k
                    and pt["status"] == row["status"]
                    and pt["uuid"] == uuid
                    and pt["runtime_sha"] == RUNTIME,
                    ("point binding", k),
                )
                folder = f"jobs/{key}/{segment}/{method}/"
                if states == CAPACITY:
                    require(
                        k not in measured
                        and (
                            method != "ar"
                            or (
                                pt["reason"]
                                and pt == json.loads(files[folder + "failure.json"])
                            )
                        ),
                        ("capacity evidence", k),
                    )
                    continue
                result = json.loads(files[folder + "result.json"])
                require(
                    pt == dict(status="complete", **result)
                    and csv_equal(measured[k], pt)
                    and all(pt[j] == v for j, v in expect.items() if j != "segments")
                    and pt["draft_sha256"] == draft
                    and pt["num_retractions"] == 0
                    and pt["clock"] == "http-stream"
                    and pt["max_new_tokens"] == 2048
                    and (pt["start"], pt["end"], pt["actual_batch"]) == (start, end, b)
                    and pt["samples"] == end - start
                    and pt["requests"]
                    == (end - start) * (2 if job["dataset"] == "MT-Bench" else 1)
                    and all(
                        re.fullmatch("[0-9a-f]{64}", pt[j])
                        for j in ("input_hash", "raw_hash")
                    ),
                    ("audit", k),
                )
                points[k] = pt
                ar = points[group[0]]
                require(
                    pt["input_hash"] == ar["input_hash"]
                    and pt["prompt_tokens"] == ar["prompt_tokens"]
                    and pt["ar_whole_decode_tok_s"] == ar["whole_decode_tok_s"]
                    and pt["prefill_s"] >= 0
                    and pt["e2e_s"] >= pt["decode_s"] > 0
                    and pt["whole_decode_tokens"] > 0
                    and pt["output_tokens"] == pt["decode_tokens"] + pt["requests"]
                    and pt["active_row_cycles"] > 0
                    and 0 <= pt["accepted_draft_tokens"] <= pt["verified_draft_tokens"]
                    and math.isclose(
                        pt["whole_decode_tok_s"],
                        pt["whole_decode_tokens"] / pt["decode_s"],
                    )
                    and math.isclose(
                        pt["same_gpu_speedup"],
                        pt["whole_decode_tok_s"] / ar["whole_decode_tok_s"],
                    )
                    and math.isclose(
                        pt["accept_length"],
                        pt["decode_tokens"] / pt["active_row_cycles"],
                    ),
                    ("timing", k),
                )
                if job["mode"] == "greedy":
                    require(
                        0 <= pt["stop_diffs"] <= pt["first_diffs"] <= pt["requests"],
                        ("greedy", k),
                    )
    require(
        set(points) == set(measured)
        and Counter(row["status"] for row in matrix.values())
        == report["physical_points"],
        "state counts",
    )
    return points


def summary(points):
    jobs = p.active()
    requests = sum(r["requests"] for r in points.values())
    caps = (216 - len(points)) // 3
    return f"56/56 个单元已结算，216 个方法段中 {len(points)} 个有效，共 {requests:,} 个有效请求，零回撤。Huginn B16 整批中有 {caps} 个 AR 容量不足，对应 {2 * caps} 个加速测点缺配对基线。{sum('tail' in job['segments'] for job in jobs.values())} 个 B4 尾段单独列出。"


def render(points, template):
    title = template.splitlines()[0]
    require(
        "56 单元主表进行中" in template and "运行提交" in template,
        "unexpected template",
    )
    detail = template[template.index("运行提交") :].replace(
        "主表将对每个 full 段实际运行 AR 后独立判定",
        "主表对每个 full 段实际运行 AR 后独立判定",
    )
    lines = [
        title,
        "",
        "**" + summary(points) + "**",
        "",
        "[同卡汇总](main-summary.csv) · [分段状态](matrix-status.csv) · [排除清单](excluded-units.csv) · [记录](record.md)",
        "",
        "按同一 UUID 上的整段 decode tokens/s 计算每行倍速。AL 为每活跃行验证周期的输出 token 数，去掉预填充首 token。上限 2,048，按停止符结束，MT-Bench 第二轮共用 AR 历史并遵守上下文预算。BBH 全部排除。各行的 GPU UUID、接受率、prefill、decode、端到端时间及 token 数见汇总 CSV。",
        "",
    ]
    for model in p.MODELS:
        lines += ["## " + model, ""]
        for method in p.METHODS[1:]:
            rows = [
                r
                for r in points.values()
                if r["model"] == model
                and r["method"] == method
                and r["mode"] == "greedy"
            ]
            lines.append(
                f"- {method} 的 greedy 对比共 {sum(r['requests'] for r in rows):,} 条，有 {sum(r['first_diffs'] for r in rows):,} 条输出或停止状态与 AR 存在差异，含 {sum(r['stop_diffs'] for r in rows):,} 条停止位置或原因不同。"
            )
        lines += [
            "",
            "| 数据集 | 策略 | B / 分段 | GPU | AR tok/s | Pure 倍速 | AL | LCSH 倍速 | AL |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for key, j in p.active().items():
            if j["model"] != model:
                continue
            for seg in j["segments"]:
                b = str(j["batch"]) if seg == "full" else f"{j['batch']} 尾批 4"
                start = f"| {j['dataset']} | {j['mode']} | {b} | "
                if (key, seg, "ar") not in points:
                    lines.append(
                        start
                        + "见状态表 | capacity | blocked_ar | — | blocked_ar | — |"
                    )
                    continue
                ar, d, l = (points[key, seg, k] for k in p.METHODS)
                lines.append(
                    start
                    + f"{ar['host'].upper()}:{ar['index']} | {ar['whole_decode_tok_s']:.2f} | "
                    + f"{d['same_gpu_speedup']:.2f}× | {d['accept_length']:.2f} | "
                    + f"{l['same_gpu_speedup']:.2f}× | {l['accept_length']:.2f} |"
                )
        lines.append("")
    lines += [
        "完整主表只记录 greedy 首差和停止差异，未逐条采集 logits。下方门禁中的同分分析只适用于复验过的样例。",
        "",
        detail,
    ]
    return "\n".join(lines)


def git(*args):
    return subprocess.check_output(
        ["git", *args], cwd=REPO, text=True, timeout=120
    ).strip()


def upstream():
    require(
        git("remote", "get-url", "--push", "origin") == FORK
        and git("remote", "get-url", "origin") == FORK,
        "wrong fork",
    )
    return git("ls-remote", "--exit-code", "origin", REF).split()[0]


def precheck():
    require(
        git("symbolic-ref", "HEAD") == REF
        and not git("status", "--porcelain", "--", str(HERE)),
        "branch or local task files changed",
    )
    require(
        not any(
            (Path(git("rev-parse", "--absolute-git-dir")) / k).exists()
            for k in ("MERGE_HEAD", "CHERRY_PICK_HEAD", "rebase-merge", "rebase-apply")
        ),
        "operation in progress",
    )
    head = git("rev-parse", "HEAD")
    require(
        git("merge-base", RUNTIME, head) == RUNTIME and upstream() == head,
        "unpublished commit or branch moved",
    )
    return head


def publish(files, points, baseline):
    head = precheck()
    require(
        git("diff", "--name-only", baseline, head, "--", str(HERE)) == ""
        and all(not (HERE / n).exists() and not (HERE / n).is_symlink() for n in CSVS),
        "task changed",
    )
    body = render(points, (HERE / DOCS[0]).read_text())
    hashes = "，".join(n + " " + hashlib.sha256(files[n]).hexdigest() for n in CSVS)
    entry = (
        f"\n## 正式结算\n\n- {datetime.now(UTC).isoformat()} 运行提交 {RUNTIME}。"
        f"finalize.py 对状态、门禁和 CSV 的核验 rc=0。{summary(points)}\n"
        f"- 归档前核对每个测点与绑定、result.json 或容量证据、草稿权重哈希、请求数、输入配对、时间、倍速和 AL。CSV SHA256 为 {hashes}。\n"
    )
    paths = [str((HERE / n).relative_to(REPO)) for n in (*DOCS, *CSVS)]
    require(all(len(files[n]) < 2_000_000 for n in CSVS), "oversized CSV")
    for n in CSVS:
        with (HERE / n).open("xb") as f:
            f.write(files[n])
    (HERE / DOCS[0]).write_text(body)
    with (HERE / DOCS[1]).open("a") as f:
        f.write(entry)
    git("add", "--", *paths[: len(DOCS)])
    # Root .gitignore excludes CSV. Only the three explicitly requested exports.
    git("add", "-f", "--", *paths[len(DOCS) :])
    git("diff", "--cached", "--check", "--", *paths)
    print(git("diff", "--cached", "--stat", "--", *paths), flush=True)
    require(
        git("symbolic-ref", "HEAD") == REF and git("rev-parse", "HEAD") == head,
        "HEAD moved",
    )
    git(
        "commit",
        "--only",
        "-m",
        "Archive all 56 paired Raven and Huginn 2K units",
        "--",
        *paths,
    )
    commit = git("rev-parse", "HEAD")
    require(
        git("rev-parse", "HEAD^") == head
        and git("symbolic-ref", "HEAD") == REF
        and set(git("diff", "--name-only", head, commit).splitlines()) == set(paths),
        "commit scope",
    )
    for attempt in range(6):
        try:
            current = upstream()
            if current != commit:
                require(current == head, "upstream advanced")
                git("push", "origin", commit + ":" + REF)
            require(upstream() == commit, "push not confirmed")
            return commit
        except subprocess.SubprocessError:
            if attempt == 5:
                raise
            time.sleep(120)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder",
        type=Path,
        help="current conversation's dedicated ControlMaster directory",
    )
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    folder = args.folder.resolve()
    require(folder.is_dir() and folder.stat().st_uid == os.getuid(), "socket directory")
    baseline = git("rev-parse", "HEAD")
    with (folder / "archive.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                closed = progress(folder)
                if closed or not args.watch:
                    files = snapshot(folder)
                    if not closed:
                        print("Not settled. Verified manifest and six gates only.")
                        return
                    break
            except (ConnectionError, subprocess.SubprocessError) as exc:
                print("Transfer unavailable", str(exc)[:240], flush=True)
                if not args.watch:
                    raise
            time.sleep(600)
        points = verify(files)
        print(summary(points), flush=True)
        if args.publish:
            commit = publish(files, points, baseline)
            p.save(
                folder / "published.json",
                {"commit": commit, "runtime": RUNTIME, "time": time.time()},
            )
            print("Published", commit, flush=True)


if __name__ == "__main__":
    main()
