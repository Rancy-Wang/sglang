"""No GPU access or job launch. Test scheduling and paired accounting."""

import os
from pathlib import Path
import tempfile
from unittest.mock import patch
import unittest
import threading
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("ROOT", tempfile.gettempdir())
os.environ.setdefault("REPO", str(Path(__file__).resolve().parents[4]))
from campaign import MODELS, jobs, key, bind, split, read, run, matrix, spec
from safety import run_root, NFS
from dispatch import lease, pair_valid, eligible, mailbox
from report import (
    audit_greedy,
    classify_first,
    distribution,
    reduce_rows,
    require_gate,
    table,
    paper_report,
    aggregate,
)
from prompts import save


class Queue(unittest.TestCase):
    def test_grid(self):
        plan = jobs(True)
        self.assertEqual(len(set(map(key, plan))), 120)
        self.assertEqual(len(plan), 120)
        self.assertEqual(sum(len(j["methods"]) for j in plan), 660)
        self.assertEqual(len(jobs()), 22)
        for j in plan:
            self.assertEqual(j["methods"][0], "ar")
            self.assertEqual("lcsh-dflash2" in j["methods"], j["model"] == MODELS[0])
        sizes = [
            x["batch"]
            for x in plan
            if x["model"] == MODELS[0]
            and x["datasets"] == ["MATH-500"]
            and not x["sampling"]
        ]
        self.assertEqual(sizes, [1, 2, 4, 8, 16])
        self.assertTrue(
            all(
                j["datasets"] == ["2K", "MATH-500", "HumanEval"]
                for j in jobs()
                if j["stage"] == "align"
            )
        )
        for row in matrix():
            self.assertEqual(
                row["full_batches"] * row["batch"] + row["tail_rows"],
                row["source_rows"],
            )
            if row["dataset"] not in ("MATH-500", "HumanEval"):
                self.assertEqual(row["batch"], 1)
        with self.assertRaises(ValueError):
            spec("main", MODELS[0], ["AIME25"], 2, "sampling")

    def test_paper_directory(self):
        sha = "a" * 40
        with (
            tempfile.TemporaryDirectory() as root,
            patch("safety.PAPER", Path(root).resolve()),
            patch("safety.HOST", "a12"),
            patch("safety.command", return_value=NFS + " nfs4") as remote,
        ):
            path = run_root(sha, True)
            self.assertEqual(path, Path(root).resolve() / sha)
            paper_report(path, [], approved=False)
            self.assertEqual(
                len((path / "matrix-status.csv").read_text().splitlines()), 121
            )
            self.assertIn("0/120", (path / "RESULTS.md").read_text())
            with self.assertRaises(RuntimeError):
                run_root("../other", True)
            with self.assertRaises(FileNotFoundError), patch("report.ROOT", Path(root)):
                aggregate(dict(sha=sha), True)
            with patch("report.require_gate", return_value={}):
                aggregate(dict(sha=sha), True)
            self.assertIn("queued", (path / "matrix-status.csv").read_text())
            remote.return_value = "/dev/nvme0n1 ext4"
            with self.assertRaises(RuntimeError):
                run_root(sha, True)

    def test_tail_binding(self):
        j = next(
            j for j in jobs(True) if j["datasets"] == ["MATH-500"] and j["batch"] == 16
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch("campaign.inputs", return_value=list(range(500))),
        ):
            folder = Path(root)
            self.assertEqual(list(split(j)), [16, 4])
            self.assertEqual(len(split(j)[16]), 31)
            paths = bind(folder, j, {}, "GPU-a")
            self.assertEqual(paths, bind(folder, j, {}, "GPU-a"))
            self.assertEqual([read(s / "job.json")["batch"] for s in paths], [16, 4])
            with self.assertRaises(ValueError):
                bind(folder, j, {}, "GPU-b")
            with self.assertRaises(ValueError):
                bind(folder, j, {"sha": "different"}, "GPU-a")
            (paths[1] / "cases.json").write_text("[]")
            with self.assertRaises(ValueError):
                bind(folder, j, {}, "GPU-a")

    def test_contention(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "queue"
            barrier = threading.Barrier(8)

            def race(i):
                with lease(path) as acquired:
                    barrier.wait(timeout=8)
                    return acquired

            with ThreadPoolExecutor(max_workers=8) as pool:
                self.assertEqual(sum(pool.map(race, range(8))), 1)
            self.assertFalse(path.exists())

    def test_mailbox(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)
            self.assertIsNone(mailbox(p, "a13"))
            mailbox(p, "a13", {"host": "a13", "time": 101.2})
            self.assertEqual(mailbox(p, "a13")["host"], "a13")
            mailbox(p, "a13", {"t": 2})
            self.assertEqual(mailbox(p, "a13"), {"t": 2})

    def test_pair(self):
        states = [dict(host=h, gpus=list(range(8)), time=101.2) for h in ("a12", "a13")]
        self.assertTrue(pair_valid(states, 10, 102.0))
        self.assertFalse(pair_valid(states[:1], 10, 102.0))
        self.assertFalse(pair_valid(states, 10, 108.0))
        self.assertFalse(pair_valid(states, 11, 102.0))
        states[0]["gpus"].pop()
        self.assertFalse(pair_valid(states, 10, 102.0))

    def test_gate(self):
        with tempfile.TemporaryDirectory() as root, patch("report.ROOT", Path(root)):
            env = {"sha": "test"}
            with self.assertRaises(FileNotFoundError):
                require_gate(env)
            save(
                Path(root) / "stage1/test/reviewed.json",
                dict(env=env, issues=[], evidence={}),
            )
            with self.assertRaises(RuntimeError):
                require_gate(env)
            self.assertTrue(eligible(Path(root), jobs()[0], "GPU-a"))
            self.assertFalse(eligible(Path(root), jobs()[1], "GPU-a"))
            self.assertFalse(eligible(Path(root), jobs()[-1], "GPU-a"))
            self.assertTrue(eligible(Path(root), jobs()[-2], "GPU-a"))
            save(Path(root) / key(jobs()[0]) / "result.json", dict(issues=[]))
            self.assertFalse(eligible(Path(root), jobs()[0], "GPU-a"))
            self.assertTrue(eligible(Path(root), jobs()[1], "GPU-a"))

    def test_replay_gate(self):
        step = dict(
            ids=list(range(8)),
            values=[16.0, 15.875, 15.874, 12.0, 10.0, 9.0, 8.0, 7.0],
            winner=0,
        )
        trace = dict(output_ids=[3, 0], steps=[None, step], rid="audit-example")
        a = dict(output_ids=[[3, 0]], stop_reasons=["length"], ar_replay=[trace])
        b = dict(output_ids=[[3, 1]], stop_reasons=["length"])
        self.assertTrue(classify_first(a, b, 0, 1)["near_tie"])
        for token in (2, 8):
            c = dict(b, output_ids=[[3, token]])
            self.assertFalse(classify_first(a, c, 0, 1)["near_tie"])
        self.assertFalse(
            classify_first(a, dict(b, stop_reasons=["stop"]), 0, 1)["near_tie"]
        )
        self.assertFalse(classify_first(dict(a, ar_replay=[]), b, 0, 1)["near_tie"])
        self.assertFalse(
            classify_first(
                dict(a, ar_replay=[dict(trace, output_ids=[1, 0])]), b, 0, 1
            )["near_tie"]
        )
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            sub = folder / "full"
            spec = dict(jobs()[0], methods=["ar", "fg-fixed"])
            a["replay_stops"] = ["length"]
            save(sub / "job.json", spec)
            save(sub / "cases.json", [dict(dataset="GSM8K")])
            for method, row in (("ar", a), ("fg-fixed", b)):
                save(sub / method / "done.json", dict(ok=True))
                save(sub / method / "0-0-0.json", row)
            self.assertTrue(audit_greedy(sub, "fg-fixed")[1])
            tied = dict(step, values=[16.0, 16.0, *step["values"][2:]])
            save(
                sub / "ar" / "0-0-0.json",
                dict(a, ar_replay=[dict(trace, steps=[None, tied])]),
            )
            evidence, errors = audit_greedy(sub, "fg-fixed")
            self.assertEqual(
                (evidence["exact_ties"], evidence["charged"], errors), (1, 0, [])
            )
            save(sub / "ar" / "0-0-0.json", dict(a, output_ids=b["output_ids"]))
            with (
                patch("campaign.bind", return_value=[sub]),
                self.assertRaisesRegex(RuntimeError, "Unresolved"),
            ):
                run(folder, spec, {}, "GPU-a")
            for method, row in (("ar", a), ("fg-fixed", b)):
                row["output_ids"].append([5] * 98)
                row["stop_reasons"].append("length")
                save(sub / method / "0-0-0.json", row)
            self.assertEqual(audit_greedy(sub, "fg-fixed")[1], [])

    def test_statistics(self):
        a = [[1, 2]] * 128
        self.assertEqual(min(distribution(a, a).values()), 1.0)
        self.assertLess(distribution(a, [[1, 0]] * 128)["token1_p"], 0.001)

    def test_aggregate(self):
        x = dict(
            prompt_tokens=3,
            output_tokens=4,
            decode_tokens=3,
            whole_decode_tokens=3,
            live_B_tokens=3,
            prefill_s=0.1,
            decode_s=0.2,
            unaligned_decode_s=0.2,
            live_B_seconds=0.2,
            e2e_s=0.3,
            accepted_draft_tokens=1,
            verified_draft_tokens=2,
            active_row_cycles=2,
            verify_cycles=None,
        )
        y = {
            **x,
            "decode_s": 0.4,
            "accepted_draft_tokens": 0,
            "verified_draft_tokens": 1,
        }
        result = reduce_rows([x, y])
        self.assertAlmostEqual(result["whole_decode_tok_s"], 10)
        self.assertAlmostEqual(result["emit_per_row"], 1.5)
        self.assertEqual(result["accept_length"], result["emit_per_row"])
        self.assertIsNone(result["verify_cycles"])
        self.assertAlmostEqual(result["accept_rate"], 1 / 3)
        with (
            tempfile.TemporaryDirectory() as root,
            patch("campaign.inputs", return_value=[{"input_ids": [4, 5, 6]}]),
        ):
            j = {**jobs(True)[0], "methods": ["ar"]}
            folder = Path(root)
            sub = bind(folder, j, {"sha": "test"}, "GPU-a")[0]
            meta = read(folder / "binding.json")
            save(sub / "ar/done.json", dict(ok=True))
            save(
                sub / "ar/0-0-0.json",
                dict(
                    **x,
                    host=meta["host"],
                    uuid="GPU-b",
                    dataset=j["datasets"][0],
                    method="ar",
                    output_ids=[[1, 2, 3, 4]],
                    clock="http-stream",
                ),
            )
            with self.assertRaisesRegex(ValueError, "drift"):
                table(sub, meta)


if __name__ == "__main__":
    unittest.main()
