"""Mirror verified loopspec-test reports to NFS. Never check out fetched code."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import re
import subprocess
import tarfile
import tempfile
import time
import traceback

from dispatch import lease
import paper_repair_follow as f
from paper_repair_plan import BASE, OPS, require
from safety import HOST, NFS, command

ROOT = BASE / "reports"
SHA = re.compile("[0-9a-f]{40}")
REF = "refs/heads/loopspec-test"
SOURCE = "https://github.com/Rancy-Wang/sglang.git"


def files(md):
    from paper_repair_export import EXPECTED

    links = sorted(set(re.findall(r"\]\(([A-Za-z0-9._-]+\.csv)\)", md)))
    final = set(links).intersection(EXPECTED)
    require(
        (not final or final == set(EXPECTED))
        and len(links) == 23 + len(final)
        and {f.STATUS, f.SUMMARY, f.MATRIX} <= set(links),
        "report links changed",
    )
    return ["RESULTS.md", "record.md", *links]


def manifest(data):
    return b"".join(
        f"{hashlib.sha256(blob).hexdigest()}  {name}\n".encode()
        for name, blob in data.items()
    )


def checked(path, names):
    require(not path.is_symlink() and path.is_dir(), "unexpected report folder")
    require(
        {p.name for p in path.iterdir()} == {*names, "SHA256SUMS"},
        "unexpected file set",
    )
    require(
        all(p.is_file() and not p.is_symlink() for p in path.iterdir()), "unsafe entry"
    )
    data = {name: (path / name).read_bytes() for name in names}
    require((path / "SHA256SUMS").read_bytes() == manifest(data), "digest mismatch")
    return data


def git(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", "-C", str(OPS), *args],
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        timeout=60,
    )


def read_commit(rev, names):
    directory = f.p.DIR.relative_to(OPS)
    body = git("archive", "--format=tar", f"{rev}:{directory}", "--", *names)
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:") as archive:
        members = archive.getmembers()
        require(
            len(members) == len(names)
            and {m.name for m in members} == set(names)
            and all(m.isfile() for m in members),
            "unexpected Git entries",
        )
        return {n: archive.extractfile(n).read() for n in names}


def parsed(data):
    return {n: data[n].decode() for n in (f.STATUS, f.SUMMARY)}


def verify(previous, data, live):
    current = parsed(data)
    status, rows = f.p.parse(current[f.STATUS]), f.p.parse(current[f.SUMMARY])
    old = f.read_old()
    ledger, seen = f.validate(status, rows, old, parsed(previous))
    expected = f.csv_text(f.coverage(ledger, seen, old))
    require(data[f.MATRIX] == expected.encode(), "coverage differs")
    # A published snapshot may lag the NFS workers, never the reverse.
    f.validate(f.p.parse(live["status"]), f.p.parse(live["summary"]), old, current)
    return all(r["status"] == "complete" for r in status)


def install(root, prior, rev, data):
    require(SHA.fullmatch(rev) and SHA.fullmatch(prior), "invalid revision")
    dest = root / rev
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=root, prefix=".archive-") as scratch:
            staging = Path(scratch)
            for name, blob in data.items():
                (staging / name).write_bytes(blob)
            (staging / "SHA256SUMS").write_bytes(manifest(data))
            staging.rename(dest)
    require(checked(dest, list(data)) == data, "published content drift")
    require(os.readlink(root / "current") == prior, "concurrent mirror")
    link = root / f".current-{os.getpid()}-{time.time_ns()}"
    link.symlink_to(rev)
    link.replace(root / "current")


def sync():
    require(
        HOST == "a12"
        and ROOT.resolve() == ROOT
        and command("findmnt", "-n", "-T", str(ROOT), "-o", "SOURCE,FSTYPE").split()
        == [NFS, "nfs4"]
        and os.readlink(BASE / "record.md") == "reports/current/record.md",
        "wrong NFS or host",
    )
    require(
        git("symbolic-ref", "HEAD").decode().strip() == REF
        and git("remote", "get-url", "origin").decode().strip() == SOURCE
        and not git("status", "--porcelain"),
        "unexpected report checkout",
    )
    prior = os.readlink(ROOT / "current")
    require(SHA.fullmatch(prior), "invalid prior")
    names = files((f.p.DIR / "RESULTS.md").read_text())
    before = checked(ROOT / prior, names)
    if all(
        before[n] == (BASE / source).read_bytes()
        for n, source in (
            (f.SUMMARY, "paired-summary.csv"),
            (f.STATUS, "paired-status.csv"),
        )
    ):
        if not all(
            r["status"] == "complete" for r in f.p.parse(before[f.STATUS].decode())
        ):
            return False
    rev, ref = git("ls-remote", "--exit-code", "origin", REF).decode().split()
    require(ref == REF and SHA.fullmatch(rev), "invalid remote")
    if rev != prior:
        git(
            "fetch",
            "--no-tags",
            "--no-recurse-submodules",
            "--no-write-fetch-head",
            "--refmap=",
            "origin",
            REF,
        )
        git("merge-base", "--is-ancestor", prior, rev)
        git("diff", "--quiet", prior, rev, "--", "python/sglang")
    data = read_commit(rev, names)
    require(files(data["RESULTS.md"].decode()) == names, "unexpected new links")
    finished = verify(before, data, f.collect())
    if prior != rev:
        install(ROOT, prior, rev, data)
    print(
        time.time(),
        "verified",
        rev,
        hashlib.sha256(manifest(data)).hexdigest(),
        flush=True,
    )
    return finished


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--follow", action="store_true")
    opts = parser.parse_args()
    with lease(BASE / "controllers" / "reports-mirror") as held:
        require(held, "another report mirror is active")
        if not opts.follow:
            sync()
        else:
            while True:
                try:
                    if sync():
                        break
                    print(
                        time.time(),
                        "waiting",
                        os.readlink(ROOT / "current"),
                        flush=True,
                    )
                except Exception:
                    traceback.print_exc()
                time.sleep(180)
