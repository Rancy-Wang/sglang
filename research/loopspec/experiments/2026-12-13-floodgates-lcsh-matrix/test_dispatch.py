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
    def test_frozen_release(self):
        from campaign import release_jobs

        plan = release_jobs()
        self.assertEqual(len({key(j) for j in plan}), 5)
        self.assertEqual({j["model"] for j in plan}, set(MODELS))
        self.assertEqual(
            {j["sampling"] for j in plan if "dflash2" in j["methods"]}, {True, False}
        )
        self.assertEqual(len(jobs(True)), 120)
        self.assertEqual(sum(len(j["methods"]) for j in jobs(True)), 720)
        with tempfile.TemporaryDirectory() as root, patch("report.ROOT", Path(root)):
            for job in plan:
                self.assertTrue(eligible(Path(root), job, "card"))
                self.assertFalse(eligible(Path(root), dict(job, limit=256), "card"))
            env = {"sha": "test"}
            from prompts import digest

            base = Path(root) / "stage1/test"
            evidence = {}
            for job in plan:
                file = base / key(job) / "result.json"
                save(
                    file,
                    dict(
                        binding=dict(job, env=env),
                        issues=[],
                        rows=[{}] * (len(job["methods"]) * len(job["datasets"])),
                    ),
                )
                evidence[key(job)] = digest(file.read_bytes())
            save(base / "reviewed.json", dict(env=env, issues=[], evidence=evidence))
            self.assertEqual(require_gate(env)["evidence"], evidence)
            file.write_text("{}")
            with self.assertRaises(RuntimeError):
                require_gate(env)

    def test_profile_independent(self):
        from campaign import profile_jobs

        self.assertEqual([j["batch"] for j in profile_jobs()], [1, 16])
        self.assertEqual((len(jobs()), len(jobs(True))), (22, 120))
        with tempfile.TemporaryDirectory() as d:
            for j in profile_jobs():
                self.assertTrue(eligible(Path(d), j, "GPU-a"))
                self.assertNotIn(key(j), {key(g) for g in jobs() + jobs(True)})
                self.assertEqual(j["datasets"], ["MATH-500"])
                self.assertEqual(j["methods"][:2], ["ar", "fg-fixed"])
                self.assertFalse(
                    eligible(Path(d), dict(j, methods=["fg-fixed"]), "GPU-a")
                )

    def test_nucleus_does_not_sign_evidence(self):
        from campaign import nucleus_job

        job = nucleus_job()
        self.assertEqual(
            (job["model"], job["datasets"], job["batch"], job["sampling"]),
            (MODELS[1], ["GSM8K"], 1, True),
        )
        self.assertEqual(
            job["methods"], ["ar", "loopspec", "lcs", "fg-fixed", "fg-cost"]
        )
        for plan in [jobs(), jobs(True)]:
            self.assertNotIn(key(job), {key(s) for s in plan})
        with tempfile.TemporaryDirectory() as root:
            self.assertTrue(eligible(Path(root), job, "card"))
            self.assertFalse(eligible(Path(root), dict(job, limit=64), "card"))

    def test_grid(self):
        plan = jobs(True)
        self.assertEqual(len(set(map(key, plan))), 120)
        self.assertEqual(len(plan), 120)
        self.assertEqual(sum(len(j["methods"]) for j in plan), 720)
        self.assertEqual(len(jobs()), 22)
        for j in plan:
            self.assertEqual(j["methods"][0], "ar")
            self.assertEqual("lcsh-dflash2" in j["methods"], j["model"] in MODELS[:2])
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
                j["datasets"] == ["MATH-500", "HumanEval"]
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

    def test_alignment_dependencies(self):
        job = jobs()[-1]
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            self.assertEqual((job["stage"], job["sampling"]), ("align", True))
            deps = [
                j
                for j in jobs()
                if j["model"] == job["model"] and j["stage"] in ("law", "smoke")
            ]
            self.assertEqual(len(deps), 3)
            for dep in deps:
                self.assertFalse(eligible(base, job, "GPU-a"))
                save(base / key(dep) / "result.json", dict(issues=[]))
            self.assertTrue(eligible(base, job, "GPU-a"))
            save(base / key(deps[-1]) / "result.json", dict(issues=["failed law"]))
            self.assertFalse(eligible(base, job, "GPU-a"))

    def test_replay_gate(self):
        step = dict(
            ids=list(range(8)),
            values=[16.0, 15.875, 15.874, 12.0, 10.0, 9.0, 8.0, 7.0],
            winner=0,
        )

        def observed(first, ids=None, independent=None):
            ids = ids or [3, 0]
            trace = dict(
                rid="meter-x",
                output_ids=ids,
                steps=[dict(winner=3), first] + [dict(winner=k) for k in ids[2:]],
            )
            return dict(
                output_ids=[ids],
                stop_reasons=["length"],
                replay_stops=["length"],
                raw=[dict(rid="meter-x", output_ids=ids)],
                ar_original=[trace],
                ar_replay=[dict(trace, rid="audit-y", output_ids=independent or ids)],
            )

        a = observed(step)
        b = dict(output_ids=[[3, 1]], stop_reasons=["length"])
        self.assertTrue(classify_first(a, b, 0, 1)["near_tie"])
        for token in (2, 8):
            self.assertFalse(
                classify_first(a, dict(b, output_ids=[[3, token]]), 0, 1)["near_tie"]
            )
        self.assertFalse(
            classify_first(a, dict(b, stop_reasons=["stop"]), 0, 1)["near_tie"]
        )
        self.assertFalse(classify_first(dict(a, ar_original=[]), b, 0, 1)["near_tie"])
        self.assertFalse(
            classify_first(dict(a, raw=[dict(rid="meter-z")]), b, 0, 1)["near_tie"]
        )
        self.assertFalse(
            classify_first(observed(dict(step, winner=1)), b, 0, 1)["near_tie"]
        )
        self.assertFalse(
            classify_first(a, dict(b, output_ids=[[7, 1]]), 0, 1)["near_tie"]
        )
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            sub = folder / "full"
            job = dict(jobs()[0], methods=["ar", "fg-fixed"])
            save(sub / "job.json", job)
            save(sub / "cases.json", [dict(dataset="GSM8K")])
            for method, row in (("ar", a), ("fg-fixed", b)):
                save(sub / method / "done.json", dict(ok=True))
                save(sub / method / "0-0-0.json", row)
            self.assertTrue(audit_greedy(sub, "fg-fixed")[1])
            tied = dict(step, values=[16.0, 16.0, *step["values"][2:]])
            # An independently decoded winner may differ. Only the original
            # timed trace may exempt a tie, including for AR-vs-AR.
            save(sub / "ar/0-0-0.json", observed(tied, independent=[3, 1]))
            for method in job["methods"]:
                ev, errors = audit_greedy(sub, method)
                self.assertEqual((ev["exact_ties"], ev["charged"], errors), (1, 0, []))
            save(sub / "ar/0-0-0.json", observed(step, independent=[3, 1]))
            with (
                patch("campaign.bind", return_value=[sub]),
                self.assertRaisesRegex(RuntimeError, "Unresolved"),
            ):
                run(folder, job, {}, "GPU-a")
            save(
                sub / "ar/0-0-0.json",
                dict(a, raw=[dict(rid="meter-z", output_ids=[3, 0])]),
            )
            with self.assertRaisesRegex(ValueError, "Timed AR"):
                audit_greedy(sub, "fg-fixed")
            for method, row in (("ar", a), ("fg-fixed", b)):
                row["output_ids"].append([5] * 98)
                row["stop_reasons"].append("length")
                save(sub / method / "0-0-0.json", row)
            extra = dict(
                rid="meter-b", output_ids=[5] * 98, steps=[dict(winner=5)] * 98
            )
            for field in ("raw", "ar_original", "ar_replay"):
                a[field].append(extra)
            a["replay_stops"].append("length")
            save(sub / "ar/0-0-0.json", a)
            self.assertEqual(audit_greedy(sub, "fg-fixed")[1], [])
            for score, blocked in [(15.75, False), (15.50, True)]:
                a["ar_original"][0]["steps"][1]["values"][1] = score
                save(sub / "ar/0-0-0.json", a)
                audit, issues = audit_greedy(sub, "fg-fixed")
                self.assertEqual(audit["charged"], 1)
                self.assertFalse(audit["differences"][0]["near_tie"])
                self.assertEqual(bool(issues), blocked)

    def test_alignment_coverage(self):
        def rows(model, ds):
            return [dict(input_ids=[i]) for i in range(24)]

        with patch("campaign.inputs", side_effect=rows):
            for job in jobs():
                if job["stage"] != "align":
                    continue
                batch = job["batch"]
                groups = split(job)
                self.assertEqual(list(groups), [batch])
                for ds in job["datasets"]:
                    indices = [
                        r["input_ids"][0]
                        for x in groups[batch]
                        if x["dataset"] == ds
                        for r in x["rows"]
                    ]
                    self.assertEqual(indices, list(range(16)))
                    self.assertTrue(all(x["stops"] for x in groups[batch]))

    def test_stage_one_inputs(self):
        seven = {"GSM8K", "MATH-500", "AIME25", "HumanEval", "MBPP", "BBH", "MT-Bench"}
        for job in jobs():
            self.assertLessEqual(set(job["datasets"]), seven)
            if job["stage"] == "smoke":
                self.assertEqual(set(job["datasets"]), seven)
                self.assertEqual(job["batch"], 1)
            if job["stage"] == "law":
                self.assertEqual((job["datasets"], job["batch"]), (["GSM8K"], 1))
        for datasets in (["outside", "MATH-500", "HumanEval"], ["AIME25"], []):
            with self.assertRaises(ValueError):
                spec("align", MODELS[0], datasets, 1, "greedy")
        with self.assertRaises(ValueError):
            spec("smoke", MODELS[0], sorted(seven), 2, "greedy")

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
        control = reduce_rows([dict(x, whole_decode_tok_s=15, ar_control_tok_s=16), y])
        self.assertEqual(control["ar_meter_over_control"], 15 / 16)
        self.assertEqual(control["ar_control_tok_s_median"], 16)
        self.assertAlmostEqual(control["whole_decode_tok_s"], 10)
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
