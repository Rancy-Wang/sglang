import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import campaign2k as c
import matrix2k as m
import measure2k as run

# isort: split
import bench
import serve


class Protocol(unittest.TestCase):
    def test_matrix(self):
        jobs = m.matrix()
        self.assertEqual(len(jobs), 300)
        core = {j["group"]: j for j in jobs.values()}
        self.assertEqual(len(core), 150)
        self.assertEqual(sum(len(j["segments"]) for j in core.values()), 190)
        self.assertEqual(
            sum(len(j["segments"]) * len(m.methods(j["model"])) for j in core.values()),
            722,
        )
        self.assertEqual(
            sum(
                b * len(m.methods(j["model"]))
                for j in jobs.values()
                for s in j["segments"]
                for _, _, b in m.batches(j, s)
            ),
            449920,
        )
        self.assertEqual(
            sum(len(m.methods(j["model"])) * len(j["segments"]) for j in jobs.values()),
            1292,
        )
        for j in jobs.values():
            self.assertFalse(any(x.startswith("fg") for x in m.methods(j["model"])))
            if j["dataset"] != "BBH":
                self.assertEqual(
                    sum(
                        b for s in j["segments"] for _, t, b in m.batches(j, s) if not t
                    ),
                    m.COUNTS[j["dataset"]],
                )
                if j["batch"] > 4:
                    self.assertEqual(j["segments"]["tail"][2], 4)

    def test_budget(self):
        for model in m.MODELS:
            self.assertEqual(m.budget(model, "MT-Bench", 0, 2800), 2048)
            self.assertEqual(
                m.budget(model, "MT-Bench", 1, 2800), 1280 if model == m.HUG else 2048
            )
            self.assertEqual(m.budget(model, "GSM8K", 0, 1200), 2048)
            self.assertGreaterEqual(
                m.context(model, "MT-Bench", 900), 4096 if model == m.HUG else 6144
            )
        self.assertEqual(m.budget(m.HUG, "MT-Bench", 1, 4096), 1)
        self.assertEqual(
            bench.params(True, 2048, {2}),
            {
                "temperature": 1.0,
                "top_k": -1,
                "top_p": 0.7,
                "max_new_tokens": 2048,
                "stop_token_ids": [2],
                "ignore_eos": False,
                "no_stop_trim": True,
            },
        )
        self.assertTrue(bench.params(False, 32, set())["ignore_eos"])
        self.assertEqual(bench.params(False, 2048, {2, 11})["top_k"], 1)
        args = serve.cli("lcs", 18000, 16, 8192, 65536)
        self.assertIn("65536", args)
        self.assertIn(
            '"n_recurrent_loops": 4', args[args.index("--json-model-override-args") + 1]
        )

    def test_both_drafts(self):
        for model in m.DRAFTS:
            job = {
                "host": "a12",
                "uuid": "gpu",
                "dataset": "GSM8K",
                "model": model,
                "mode": "sampling",
            }
            meta = {"sha256": m.DRAFTS[model]}
            data = {
                "models": {
                    model: {
                        "draft": meta,
                        "path": str(
                            m.prompts.model_path(model)
                            if model == m.O14
                            else m.HOME / "models" / model
                        ),
                    }
                }
            }
            with (
                patch.object(m, "manifest", return_value=data),
                patch.object(m, "verify_draft", return_value=meta),
                patch.object(Path, "is_file", return_value=True),
                patch.object(Path, "home", return_value=m.HOME),
            ):
                for method in m.EXTRA:
                    args, env, ctx, weight = run.launch(
                        Path("/tmp"), job, method, 16, 21000, 420
                    )
                    self.assertEqual(weight, m.DRAFTS[model])
                    self.assertGreater(ctx, 2468)
                    self.assertIn(str(m.draft(model)), args)
                    self.assertIn(run.ALGO[method], args)
                    self.assertEqual(
                        env["SGLANG_LCS_PRECAPTURE_SAMPLING"],
                        str(int(method == "lcsh-dflash2")),
                    )

    def test_exclusion_precedes_binding_and_resume(self):
        jobs = m.matrix()
        first = next(iter(jobs))
        card = {"host": "a13", "index": 1, "uuid": "x"}
        nonbbh = {k for k, j in jobs.items() if j["dataset"] != "BBH"}
        left = nonbbh - {first}
        self.assertIsNone(c.choose(jobs, {}, left, card, {first}))
        self.assertEqual(c.choose(jobs, {first: card}, left, card, set()), first)
        self.assertIsNone(
            c.choose(jobs, {first: dict(card, host="a12")}, left, card, set())
        )
        self.assertIsNone(c.choose(jobs, {}, nonbbh, card, set()))
        shard = next(k for k in jobs if k not in nonbbh)
        self.assertIsNone(c.choose(jobs, {shard: card}, nonbbh, card, set()))
        with self.assertRaisesRegex(ValueError, "excluded dataset"):
            m.bind(Path("/tmp"), jobs[shard], card)
        with self.assertRaises(ValueError):
            m.bind(Path("/tmp"), jobs[first], dict(card, index=0))
        with tempfile.TemporaryDirectory() as path:
            f = Path(path) / "binding.json"
            self.assertTrue(m.claim(f, card))
            self.assertFalse(m.claim(f, dict(card, uuid="y")))
            self.assertEqual(m.read(f), card)

    def test_bound_backlog_and_four_host_export(self):
        jobs = m.matrix()
        early = [k for k, j in jobs.items() if j["dataset"] != "BBH"]
        bindings = {
            k: {"host": "a12", "index": 2, "uuid": "GPU-old"} for k in early[-2:]
        }
        card = {"host": "a10", "index": 1, "uuid": "GPU-new"}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            m.once(root / "manifest.json", {})
            self.assertFalse(m.allowed(dict(card, uuid=m.RESERVED_UUID)))
            for host, index in (("a10", 0), ("a13", 0), ("a11", 8), ("bad", 1)):
                with self.assertRaises(ValueError):
                    m.bind(root, jobs[early[0]], dict(card, host=host, index=index))
            settled = set(early[:-2])
            self.assertIsNone(c.choose(jobs, bindings, settled, card, set()))
            for key, host, index in ((early[0], "a10", 1), (early[1], "a11", 0)):
                card = {"host": host, "index": index, "uuid": "GPU-" + host}
                bindings[key] = m.bind(root, jobs[key], card)
                m.once(root / "bindings" / (key + ".json"), bindings[key])
            shard = next(k for k in jobs if k not in early)
            for name in ("bindings", "settled"):
                m.once(root / name / (shard + ".json"), {"legacy": True})
            prior = root / "points" / f"{shard}.full.ar.json"
            m.once(prior, {"key": shard, "status": "complete"})
            before = m.sha(prior)
            c.export(root, jobs)
            state = m.read(root / "status.json")
            self.assertEqual(state["bound_units_by_host"], {"a10": 1, "a11": 1})
            self.assertEqual(state["physical_points"]["bound"], 10)
            self.assertEqual(state["manifest_units"], 300)
            self.assertEqual(state["units"], 140)
            self.assertEqual(state["settled_units"], 0)
            self.assertEqual(state["expected_method_segments"], 684)
            self.assertEqual(state["excluded_datasets"], ["BBH"])
            self.assertEqual(state["excluded_units"], 160)
            self.assertEqual(state["excluded_settled_units"], 1)
            self.assertEqual(m.sha(prior), before)
            self.assertIn(shard, (root / "excluded-units.csv").read_text())
            for file in ("matrix-status.csv", "method-points.csv", "main-summary.csv"):
                self.assertNotIn("BBH", (root / file).read_text())

    def test_only_existing_a12_bindings_can_resume(self):
        with tempfile.TemporaryDirectory() as d, patch.object(m, "HOST", "a12"):
            root = Path(d)
            key = "dory-sampling-MATH-500-b16"
            shard = "dory-sampling-BBH-b1-s00"
            jobs = {k: m.matrix()[k] for k in (key, shard)}
            b = dict(jobs[key], host="a12", index=2, uuid="GPU-2")
            with self.assertRaises(FileNotFoundError):
                c.resume_bindings(root, jobs, {2})
            m.once(root / "bindings" / (key + ".json"), b)
            self.assertEqual(c.resume_bindings(root, jobs, {2}), {key: b})
            self.assertTrue(c.still_pending(root, b))
            with self.assertRaises(ValueError):
                c.resume_bindings(root, jobs, {1, 5})
            with patch.object(m, "HOST", "a11"), self.assertRaises(ValueError):
                c.resume_bindings(root, jobs, {2})
            m.once(root / "settled" / (key + ".json"), b)
            self.assertEqual(c.resume_bindings(root, jobs, {2}), {})
            self.assertFalse(c.still_pending(root, b))
            with self.assertRaisesRegex(ValueError, "settlement drift"):
                c.still_pending(root, dict(b, uuid="GPU-other"))

    def test_worker_settles_during_admission(self):
        key = "dory-sampling-MATH-500-b16"
        job = m.matrix()[key]
        card = {"host": "a12", "index": 2, "uuid": "GPU-2"}
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(m, "HOST", "a12"),
            patch.object(m, "manifest", return_value={"jobs": {key: job}}),
            patch.object(m, "environment"),
            patch.object(c, "gates"),
            patch.object(c, "workers", return_value=({}, {})),
            patch.object(c, "admit") as admit,
            patch.object(c, "spawn", side_effect=AssertionError("already settled")),
            patch.object(c.time, "sleep", side_effect=[None]),
        ):
            root = Path(folder)
            m.once(root / "manifest.json", {})
            bound = m.bind(root, job, card)
            m.once(root / "bindings" / (key + ".json"), bound)

            def complete(index):
                self.assertEqual(index, 2)
                m.once(root / "settled" / (key + ".json"), bound)
                return card

            admit.side_effect = complete
            c.control(root)
            admit.assert_called_once_with(2)
            self.assertEqual(m.read(root / "status.json")["settled_units"], 1)

    def test_drained_controller_ignores_archived_work(self):
        jobs = m.matrix()
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(m, "HOST", "a12"),
            patch.object(m, "manifest", return_value={"jobs": jobs}),
            patch.object(m, "environment"),
            patch.object(c, "gates"),
            patch.object(c, "workers", return_value=({}, {})),
            patch.object(
                c, "admit", side_effect=AssertionError("unexpected GPU probe")
            ),
            patch.object(c.time, "sleep", side_effect=AssertionError("did not exit")),
        ):
            root = Path(folder)
            for key in m.active_jobs(jobs):
                m.once(root / "settled" / (key + ".json"), {})
            m.once(root / "settled/dory-sampling-BBH-b1-s00.json", {})
            c.control(root)
            self.assertEqual(m.read(root / "status.json")["settled_units"], 140)
            self.assertEqual(m.read(root / "heartbeat-a12.json")["pending_indices"], [])

    def test_inherited_reservation_and_service_lock(self):
        card = {"host": "a10", "index": 1, "uuid": "GPU-new"}
        with tempfile.TemporaryDirectory() as folder, patch.object(m, "HOST", "a10"):
            root = Path(folder)
            with c.reservation(root, card) as fd:
                proc = subprocess.Popen(
                    [sys.executable, "-c", "input()"],
                    stdin=subprocess.PIPE,
                    pass_fds=(fd,),
                )
            try:
                with self.assertRaises(BlockingIOError), c.reservation(root, card):
                    self.fail("second controller admitted")
            finally:
                proc.communicate(b"done\n", timeout=5)
            with c.reservation(root, card):
                self.assertEqual(proc.returncode, 0)
            (root / "locks" / card["uuid"]).mkdir()
            with self.assertRaises(BlockingIOError), c.reservation(root, card):
                self.fail("ignored existing GPU lease")

    def test_admission(self):
        for host in ["a10", "a11", "a12", "a13"]:
            limit = 32 if host == "a13" else 4

            def parse(used=limit, util=0, apps="", pmon="1 - -", host=host):
                return m.devices.parse(
                    f"1, A100, GPU-test, {used}, {util}", apps, pmon, host, 1
                )

            self.assertEqual(parse(), "GPU-test")
            for args in (
                {"used": limit + 1},
                {"util": 1},
                {"apps": "GPU-test, 444"},
                {"pmon": "1 444 G"},
                {"pmon": ""},
            ):
                with self.assertRaises(BlockingIOError):
                    parse(**args)

    def test_history(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)
            src = [{"turns": ["u", "u2"]}]
            job = {"model": m.HUG, "dataset": "MT-Bench"}
            m.once(p / "ar/raw/00000-0.json", {"output_ids": [[77]]})
            m.once(p / "history/00000-1.json", {"turns": ["u", "u2"], "history": [88]})
            with self.assertRaises(ValueError):
                run.batch_rows(p, src, job, 0, 1, 1)

    def test_checkout_separates_driver_and_runtime(self):
        def command(*args):
            if args[0] == "hostname":
                return "a10.mit.edu"
            if args[0] == "findmnt":
                return "s1-ib:/data_raid5/NFS/home nfs4"
            return {
                "HEAD": "driver" if args[2] == str(m.DRIVER) else m.BASE_SHA,
                "--show-current": "loopspec-test",
                "--porcelain": "",
            }[args[-1]]

        with (
            patch.object(m, "HOST", "a10"),
            patch.object(m, "DRIVER_SHA", "driver"),
            patch.object(m.devices, "command", side_effect=command),
            patch.object(Path, "cwd", return_value=m.REPO),
            patch.dict(
                m.os.environ, REPO=str(m.REPO), PYTHONPATH=str(m.REPO / "python")
            ),
        ):
            m.verify_checkout(m.REPO, m.BASE_SHA)
            with self.assertRaises(ValueError):
                m.verify_checkout(m.REPO, m.DORY_SHA)
            with self.assertRaises(ValueError):
                m.verify_checkout(m.DRIVER, "driver")

    def test_comparison(self):
        ar = {
            "binding": {"mode": "greedy", "uuid": "x"},
            "position": 1,
            "turn": 0,
            "segment": "full",
            "method": "ar",
            "input_ids": [[1]],
            "input_hash": "x",
            "actual_batch": 1,
            "sampling_params": {},
            "output_ids": [[3, 2]],
            "stop_reasons": ["stop"],
        }
        r = dict(ar, method="lcs", output_ids=[[3, 7, 2]])
        diff = run.compare(ar, r)[0]
        self.assertEqual(diff["first"], 1)
        self.assertTrue(diff["stop_diff"])
        with self.assertRaises(ValueError):
            run.compare(ar, dict(r, binding={"mode": "greedy", "uuid": "y"}))

    def test_bbh(self):
        parts = []
        for i in range(16):
            a, b = 6511 * i // 16, 6511 * (i + 1) // 16
            totals = dict.fromkeys(run.SUM, 1)
            totals.update(whole_decode_tokens=b - a, decode_s=i + 1)
            parts.append(
                dict(
                    **totals,
                    requests=b - a,
                    samples=b - a,
                    start=a,
                    end=b,
                    host="a12",
                    uuid=str(i),
                    group="bbh",
                    runtime_sha="v",
                    manifest_sha256="m",
                    model="m",
                    dataset="BBH",
                    mode="greedy",
                    batch=1,
                    actual_batch=1,
                    method="ar",
                    segment="full",
                    draft_sha256=None,
                    status="complete",
                    clock="http-stream",
                    max_new_tokens=2048,
                    num_retractions=0,
                    first_diffs=0,
                    stop_diffs=0,
                    input_hash="h",
                    raw_hash="r",
                )
            )
        self.assertAlmostEqual(
            c.group_bbh(parts)["whole_decode_tok_s"], 6511 / sum(range(1, 17))
        )
        for invalid in [parts[:-1], parts[1:] + [parts[-1]]]:
            with self.assertRaises(ValueError):
                c.group_bbh(invalid)


if __name__ == "__main__":
    unittest.main()
