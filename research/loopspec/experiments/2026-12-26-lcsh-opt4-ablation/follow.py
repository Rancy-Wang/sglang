"""Bounded, task-specific CPU follow-up. No GPU dispatch or SSH login."""

import csv
import gzip
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import traceback

HERE = Path(__file__).resolve().parent
RUNS = {
    "ouro26": ("r6", "4504ba1be6ab68070619081391eb0582352a48ed"),
    "dory": ("r7", "9389e8d4017c41386f543e7d82e514216c240901"),
}
FILES = (
    "ablation.csv",
    "ablation.md",
    "gates.csv",
    "gate_diffs.json",
    "greedy_pairs.csv",
)
BRANCH = "loopspec-test"
BUNDLE = "paired-r67.json.gz"
SHAPES = {
    (m, mode, str(b))
    for m in RUNS
    for mode in ("greedy", "sampling")
    for b in (1, 2, 4, 8, 16)
}
VERSIONS = ("AR", "LCS", "Baseline", "V1", "V2", "V3")


def validate(files):
    assert set(files) == set(FILES)
    rows = list(csv.DictReader(io.StringIO(files["ablation.csv"])))
    assert len(rows) == 120
    measured = {}
    for r in rows:
        k = r["model"], r["mode"], r["batch"]
        assert k in SHAPES and r["run"] == RUNS[k[0]][0]
        if r["sha"]:
            assert r["sha"] == RUNS[k[0]][1]
        if not r["decode_tok_s"]:
            continue
        assert r["num_retractions"] == "0" and r["prompts"] == "164"
        assert r["state"] in ("complete", "different") and r["sha"] and r["uuid"]
        assert (r["host"], r["gpu"]) not in (("a12", "1"), ("a13", "0"))
        assert r["host"] in ("a12", "a13")
        measured.setdefault(k, []).append(r)
    for k, g in measured.items():
        assert tuple(r["version"] for r in g) == VERSIONS
        assert len({(r["uuid"], r["host"], r["gpu"]) for r in g}) == 1
        for r in g:
            for field, base in zip(("raw_vs_ar", "raw_vs_lcs"), g[:2]):
                assert (
                    abs(
                        float(r[field])
                        - float(r["decode_tok_s"]) / float(base["decode_tok_s"])
                    )
                    < 1e-10
                )
            if r["state"] == "different":
                assert not r["speedup_vs_ar"] and not r["speedup_vs_lcs"]
    pairs = list(csv.DictReader(io.StringIO(files["greedy_pairs.csv"])))
    assert len(pairs) == 820 * sum(k[1] == "greedy" for k in measured)
    for key, column in [("different", "greedy_diffs"), ("stop_diff", "stop_diffs")]:
        assert sum(int(p[key]) for p in pairs) == sum(int(r[column] or 0) for r in rows)
    assert isinstance(json.loads(files["gate_diffs.json"]), list)
    return measured


def read_files(folder):
    return {name: (folder / name).read_text() for name in FILES}


def collect(root):
    from snapshot import snapshot

    roots = {m: root / run for m, (run, _) in RUNS.items()}
    last = None
    for _ in range(48 * 60):
        try:
            # Only publish after both short checks have a complete verdict.
            ready = all(
                (base / f"opt-{m}-gate-8/checked.json").is_file()
                for m, base in roots.items()
            )
            sig = tuple(
                sorted(
                    str(p)
                    for m, base in roots.items()
                    for mode in ("sampling", "greedy")
                    for p in base.glob(f"opt-{m}-{mode}-*/exit.json")
                    if json.loads(p.read_text())["returncode"] in (0, 2)
                )
            )
            if ready and sig != last:
                with TemporaryDirectory(dir=root) as tmp:
                    snapshot(roots, Path(tmp))
                    files = read_files(Path(tmp))
                    result = validate(files)
                    assert len(result) == len(sig)
                    new = Path(tmp) / BUNDLE
                    new.write_bytes(
                        gzip.compress(json.dumps(files, ensure_ascii=False).encode())
                    )
                    new.replace(root / BUNDLE)
                    last = sig
                    print(time.ctime(), "published", len(result), flush=True)
                    if len(result) == 20:
                        return
        except Exception:
            traceback.print_exc()
        time.sleep(60)
    raise TimeoutError("incomplete after 48h")


def run(*args):
    return subprocess.check_output(
        args,
        cwd=HERE,
        text=True,
        timeout=120,
        env=dict(
            os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND="ssh -o BatchMode=yes"
        ),
    ).strip()


def receive(sockets):
    for alias in ("X5", "A13"):
        run("ssh", "-S", sockets / alias, "-O", "check", alias)
    with TemporaryDirectory() as tmp:
        f = Path(tmp) / BUNDLE
        run(
            "scp",
            "-q",
            "-o",
            f"ControlPath={sockets / 'A13'}",
            "-o",
            "ControlMaster=no",
            "-o",
            "ProxyCommand=false",
            "-o",
            "BatchMode=yes",
            f"A13:/homes/ruoxi07/experiments/loopspec/{HERE.name}/{BUNDLE}",
            f,
        )
        assert f.stat().st_size < 4_000_000
        with gzip.open(f) as inp:
            return json.loads(inp.read(12_000_000))


def advance(git, original, ref):
    """Follow published changes outside this task in its dedicated sparse clone."""
    remote = git("ls-remote", "origin", ref).split()[0]
    if remote == original:
        return original
    assert ref == "refs/heads/" + BRANCH and git("branch", "--show-current") == BRANCH
    prefix = git("rev-parse", "--show-prefix")
    assert prefix and git("sparse-checkout", "list") == "/" + prefix
    assert not git("status", "--porcelain")
    git("fetch", "--quiet", "origin", ref)
    assert git("rev-parse", "FETCH_HEAD") == remote
    base = git("merge-base", original, remote)
    if base == remote:
        # No local commit can be published here. sync checks for a pending
        # report with an exact message, parent, content and path allowlist.
        return original
    assert base == original
    assert not git("log", "-1", "--format=%H", original + ".." + remote, "--", ".")
    assert not git("diff", "--name-only", original, remote, "--", ".")
    assert git("rev-parse", "HEAD") == original and not git("status", "--porcelain")
    assert git("branch", "--show-current") == BRANCH
    git("merge", "--ff-only", "--no-edit", remote)
    assert git("rev-parse", "HEAD") == remote and not git("status", "--porcelain")
    return remote


def sync(files):
    def git(*args):
        return run("git", *args)

    def head():
        assert git("branch", "--show-current") == BRANCH
        assert (
            git("remote", "get-url", "origin") == "git@github.com:Rancy-Wang/sglang.git"
        )
        return git("rev-parse", "HEAD")

    result = validate(files)
    ref = "refs/heads/" + BRANCH
    original = advance(git, head(), ref)
    assert head() == original
    current = read_files(HERE)
    prev = validate(current)
    assert all(result[k] == g for k, g in prev.items())
    title = f"Refresh paired HumanEval results ({len(result)}/20, r6 and r7)"
    if current != files:
        assert not git("status", "--porcelain", "--", *FILES)
        assert git("ls-remote", "origin", ref).split()[0] == original == head()
        for name in FILES:
            assert (HERE / name).read_text() == current[name] and not (
                HERE / name
            ).is_symlink()
            (HERE / name).write_text(files[name])
        git("diff", "--check", "--", *FILES)
        assert original == head()
        git("commit", "--only", "-m", title, "--", *FILES)
    sha = head()
    remote = git("ls-remote", "origin", ref).split()[0]
    if sha != remote:
        # Allow retry after our own push failed, never publish other pending commits.
        assert (
            git("log", "-1", "--format=%s") == title
            and git("rev-parse", "HEAD^") == remote
        )
        paths = set(git("diff", "--name-only", remote, sha).splitlines())
        assert paths and paths <= {
            str((HERE / name).relative_to(HERE.parents[3])) for name in FILES
        }
        assert sha == head() and read_files(HERE) == files
        git("push", "origin", sha + ":" + ref)
        assert git("ls-remote", "origin", ref).split()[0] == sha
    print(time.ctime(), "verified", sha, len(result), flush=True)
    return len(result)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks required")
    cmd, arg = sys.argv[1:]
    if cmd == "collect":
        collect(Path(arg))
    elif cmd == "validate":
        print(len(validate(read_files(Path(arg)))))
    elif cmd == "sync":
        for _ in range(48 * 12):
            try:
                if sync(receive(Path(arg))) == 20:
                    break
            except Exception:
                traceback.print_exc()
            time.sleep(300)
        else:
            raise TimeoutError("incomplete after 48h")
    else:
        raise ValueError(cmd)
