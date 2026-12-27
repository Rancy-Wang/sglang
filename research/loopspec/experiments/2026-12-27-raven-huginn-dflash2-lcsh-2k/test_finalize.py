"""Synthetic data only. Exercise the real CSV writer and a disposable local Git fork."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controller
import finalize as f
import protocol as p


def fixture(root):
    p.save(root / "manifest.json", {})
    card = {
        "host": "a13",
        "index": 2,
        "uuid": "GPU-1264edf7-8c15-8b2e-b454-a4c38b2f1978",
    }
    for key, job in p.active().items():
        bind = p.bind(root, job, card)
        for name in ("bindings", "settled"):
            p.save(root / name / (key + ".json"), bind)
        for segment, (a, b, n) in bind["segments"].items():
            for method in p.METHODS:
                values = {k: v for k, v in bind.items() if k != "segments"}
                values.update(method=method, segment=segment)
                path = root / "jobs" / key / segment / method
                ar = method == "ar"
                if job["model"] == p.m.HUG and n == 16:
                    values.update(
                        status="capacity" if ar else "blocked_ar", reason="test only"
                    )
                    if ar:
                        p.save(path / "failure.json", values)
                else:
                    count = (b - a) * (2 if job["dataset"] == "MT-Bench" else 1)
                    values.update(
                        actual_batch=n,
                        draft_sha256=None if ar else p.DRAFTS[job["model"]],
                        samples=b - a,
                        requests=count,
                        clock="http-stream",
                        start=a,
                        end=b,
                        input_hash="e" * 64,
                        raw_hash="f" * 64,
                        max_new_tokens=2048,
                        num_retractions=0,
                        whole_decode_tok_s=10 if ar else 20,
                        ar_whole_decode_tok_s=10,
                        same_gpu_speedup=1 if ar else 2,
                        whole_decode_tokens=count * 10,
                        output_tokens=count * 11,
                        decode_tokens=count * 10,
                        prompt_tokens=count * 20,
                        active_row_cycles=count * (10 if ar else 2),
                        accept_length=1 if ar else 5,
                        accepted_draft_tokens=0,
                        verified_draft_tokens=0,
                        prefill_s=0.1,
                        decode_s=count if ar else count / 2,
                        e2e_s=count + 1,
                        first_diffs=0,
                        stop_diffs=0,
                    )
                    p.save(path / "result.json", values)
                    values["status"] = "complete"
                p.save(root / "points" / f"{key}.{segment}.{method}.json", values)
    controller.export(root)
    return {
        str(n.relative_to(root)): n.read_bytes() for n in root.rglob("*") if n.is_file()
    }


class FinalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.files = fixture(Path(tmp) / (p.PREFIX + f.RUNTIME))

    def setUp(self):
        context = patch.object(
            f, "MANIFEST", f.hashlib.sha256(self.files["manifest.json"]).hexdigest()
        )
        context.start()
        self.addCleanup(context.stop)

    def test_refuse_incomplete_or_unpaired(self):
        for name, old, new in (
            ("status.json", b'"settled_units": 56', b'"settled_units": 55'),
            ("matrix-status.csv", b"GPU-1264", b"GPU-5264"),
            ("matrix-status.csv", b",complete,", b",capacity,"),
            ("main-summary.csv", b"e" * 64, b"d" * 64),
            ("main-summary.csv", b"f" * 64, b"a" * 64),
        ):
            broken = dict(self.files)
            self.assertIn(old, broken[name])
            broken[name] = broken[name].replace(old, new, 1)
            with self.assertRaises(ValueError):
                f.verify(broken)
        missing = dict(self.files)
        del missing[next(n for n in missing if n.endswith("failure.json"))]
        with self.assertRaises(KeyError):
            f.verify(missing)

    def test_recompute(self):
        for field, value in (
            ("num_retractions", 1),
            ("same_gpu_speedup", 6),
            ("accept_length", 4),
            ("draft_sha256", "c" * 64),
        ):
            broken = dict(self.files)
            key = "huginn-greedy-MATH-500-b1"
            path = "points/" + key + ".full.dflash2.json"
            item = json.loads(broken[path])
            item[field] = value
            broken[path] = json.dumps(item).encode()
            del item["status"]
            broken[f"jobs/{key}/full/dflash2/result.json"] = json.dumps(item).encode()
            rows = broken["main-summary.csv"].decode().splitlines()
            index = rows[0].split(",").index(field)
            for i, line in enumerate(rows):
                if key + "," in line and ",dflash2," in line:
                    row = line.split(",")
                    row[index] = str(value)
                    rows[i] = ",".join(row)
                    break
            broken["main-summary.csv"] = "\n".join(rows).encode()
            with self.assertRaises(ValueError):
                f.verify(broken)

    def test_publish_local_fork(self):
        points = f.verify(self.files)
        self.assertEqual(len(points), 204)
        template = (f.HERE / "RESULTS.md").read_text()
        # Remain runnable after the live report has replaced its placeholder.
        template = (
            "# 2K\n\n56 单元主表进行中\n\n" + template[template.index("运行提交") :]
        )
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp).resolve()
            folder = repo / "task"
            folder.mkdir()
            with (
                tempfile.TemporaryDirectory() as bare,
                patch.multiple(f, REPO=repo, HERE=folder, FORK=bare, RUNTIME=None),
            ):
                f.git("init", "-b", "loopspec-test")
                f.git("config", "user.name", "Fixture")
                f.git("config", "user.email", "test@example.invalid")
                f.git("config", "commit.gpgsign", "false")
                f.git("init", "--bare", "-b", "loopspec-test", bare)
                f.git("remote", "add", "origin", bare)
                (repo / ".gitignore").write_text("*.csv\n")
                (folder / "RESULTS.md").write_text(template)
                (folder / "record.md").write_text("fixture\n")
                f.git("add", "task")
                f.git("commit", "-m", "test")
                f.git("push", "origin", "HEAD:" + f.REF)
                head = f.git("rev-parse", "HEAD")
                f.RUNTIME = head
                (repo / "unrelated").write_text("existing")
                f.git("add", "unrelated")
                commit = f.publish(self.files, points, head)
                self.assertEqual(f.upstream(), commit)
                self.assertEqual(f.git("diff", "--cached", "--name-only"), "unrelated")
                self.assertIn("204 个有效", (folder / "RESULTS.md").read_text())
                with self.assertRaises(ValueError):
                    f.publish(self.files, points, head)


if __name__ == "__main__":
    unittest.main()
