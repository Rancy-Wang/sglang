"""In-memory seals and a temporary local Git remote. No SSH, NFS or GPUs."""

import csv
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import finish as f
import paper


def encode(x):
    return json.dumps(x).encode()


def table(rows):
    s = io.StringIO()
    writer = csv.DictWriter(s, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return s.getvalue().encode()


def fixture():
    jobs = paper.matrix()
    status = {
        "runtime_sha": f.REV,
        "units": 28,
        "bound": 28,
        "settled": 28,
        "method_segments": 72,
        "expected_method_segments": 72,
        "paired_segments": 36,
        "first_diffs": 0,
        "stop_diffs": 0,
        "num_retractions": 0,
        "bad": 0,
        "time": 1,
        "worker_errors": 0,
        "worker_yields": 0,
    }
    manifest = encode(
        {
            "runtime_sha": f.REV,
            "jobs": jobs,
            "gate_sha256": f.digest(b"{}"),
            "parent_sha": "parent",
        }
    )
    data = {
        "status.json": encode(status),
        "manifest.json": manifest,
        "admission.json": b"{}",
        "RESULTS.md": (f.REV + " 完整配对 36/36\n").encode(),
    }
    matrix, rows = [], []
    for k, job in jobs.items():
        card = dict(
            job,
            runtime_sha=f.REV,
            baseline_sha="parent",
            manifest_sha256=f.digest(manifest),
            loopcache_policy="auto",
            host="a10",
            index=1,
            uuid="GPU-fixture",
        )
        data[f"bindings/{k}.json"] = encode(card)
        fields = {n: v for n, v in card.items() if n != "segments"}
        stamps = {}
        for seg, (lo, hi, b) in job["segments"].items():
            for method in f.METHODS:
                pt = dict(
                    fields,
                    method=method,
                    segment=seg,
                    start=lo,
                    end=hi,
                    actual_batch=b,
                    samples=hi - lo,
                    requests=(hi - lo) * (2 if job["dataset"] == "MT-Bench" else 1),
                    clock="http-stream",
                    max_new_tokens=2048,
                    status="complete",
                    num_retractions=0,
                    whole_decode_tok_s=2.0,
                    whole_decode_tokens=4,
                    decode_s=2.0,
                    input_hash="a" * 64,
                    ar_whole_decode_tok_s=2.0,
                    same_gpu_speedup=1.0,
                    first_diffs=0,
                    stop_diffs=0,
                    m1_steps=1,
                    m3_steps=1,
                    loopcache_method="1+3",
                    steps=2,
                    graph_steps=2,
                    active_row_cycles=2,
                    emitted=4,
                    decode_tokens=4,
                    gamma_per_tick=2.0,
                    depth_equivalent_gamma=8.0,
                )
                rows.append(pt)
                name = f"{k}.{seg}.{method}"
                data[f"points/{name}.json"] = encode(pt)
                stamps[name] = f.digest(encode(pt))
        data[f"settled/{k}.json"] = encode({"binding": card, "points": stamps})
        matrix.append(
            dict(
                fields,
                status="settled",
                complete_points=len(stamps),
                expected_points=len(stamps),
            )
        )
    data["matrix-status.csv"] = table(matrix)
    data["main-summary.csv"] = table(rows)
    return data


class SealTest(unittest.TestCase):
    def setUp(self):
        self.data = fixture()
        mock = patch.object(f, "MANIFEST", f.digest(self.data["manifest.json"]))
        mock.start()
        self.addCleanup(mock.stop)

    def test_final(self):
        self.assertEqual(f.validate(self.data)["settled"], 28)

    def test_broken(self):
        for name in (
            "settled/ouro26-greedy-AIME25-b1.json",
            "admission.json",
            "RESULTS.md",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                f.validate(
                    {**self.data, name: b"{}"}
                    if name != "admission.json"
                    else {**self.data, name: b"x"}
                )
        for name, items in [
            (
                "bindings/ouro14-greedy-HumanEval-b8.json",
                [("index", 0), ("host", "a20")],
            ),
            (
                "points/ouro14-greedy-HumanEval-b8.tail.loopcache.json",
                [
                    ("input_hash", "b" * 64),
                    ("uuid", "GPU-other"),
                    ("graph_steps", 1),
                    ("gamma_per_tick", 0.0),
                    ("num_retractions", 1),
                    ("actual_batch", 8),
                ],
            ),
        ]:
            for k, v in items:
                broken = json.loads(self.data[name])
                broken[k] = v
                with self.subTest(field=k), self.assertRaises(ValueError):
                    f.validate({**self.data, name: encode(broken)})

    def test_publish_only_scoped_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin = str(root / "origin.git")
            subprocess.run(
                ["git", "init", "-q", "--bare", "-b", "loopspec-test", origin],
                check=True,
            )
            here = root / "local/task"
            here.mkdir(parents=True)
            with patch.object(f, "HERE", here), patch.object(f, "ORIGIN", origin):
                f.git("init", "-q", "-b", "loopspec-test", "..")
                f.git("config", "user.name", "local test")
                f.git("config", "user.email", "unit@example.invalid")
                f.git("config", "commit.gpgSign", "false")
                f.git("remote", "add", "origin", origin)
                for path in f.PATHS:
                    (here / path).write_text("previous\n")
                f.git("add", ".")
                f.git("commit", "-qm", "test start")
                f.git("push", "-q", "origin", f.BRANCH)
                before = f.initial()
                (here.parent / "other").write_text("keep\n")
                f.git("add", "../other")
                with self.assertRaises(ValueError):
                    f.publish(self.data, {})
                f.publish(self.data, before)
                self.assertEqual(
                    f.git("rev-parse", "HEAD"),
                    f.git("ls-remote", "origin", f.BRANCH).split()[0],
                )
                self.assertEqual(f.git("diff", "--cached", "--name-only"), "other")
                for filename in f.OUTPUTS:
                    self.assertEqual(
                        (here / filename).read_bytes(), self.data[filename]
                    )


if __name__ == "__main__":
    unittest.main()
