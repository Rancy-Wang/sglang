import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paper_ouro14 as p
from bench import service_command
from prompts import save


class Supplemental(unittest.TestCase):
    def test_addendum_original_card_and_no_repeats(self):
        import campaign
        from dispatch import lease
        from watch_claims import A10_CARDS

        spec = next(
            s
            for s in p.jobs(True)
            if s["model"] == p.MODEL and s["datasets"] == ["AIME25"]
        )
        folder = self.root / p.key(spec)
        extra = self.root / p.EXTRA.name
        uuid = A10_CARDS[0]
        env = self.env
        save(self.root / "approval.json", dict(env=env))
        save(
            extra / "verified-a10.json",
            dict(
                env=env, host="a10", draft=p.WEIGHT, target=p.TARGET, export=p.MANIFEST
            ),
        )
        (self.root / "guard-add-a10.pid").touch()
        with (
            patch.object(p, "PAPER", self.root),
            patch.object(p, "EXTRA", extra),
            patch.object(p, "HOST", "a10"),
            patch.object(campaign, "HOST", "a10"),
            patch.object(campaign, "inputs", return_value=[{"input_ids": [1]}] * 30),
            patch("report.require_gate", return_value=dict(env=env)),
            patch.object(p, "verify_draft"),
            patch.object(p, "measure_method", return_value=True) as run,
            patch("paper_progress.measure") as measure,
        ):
            (sub,) = campaign.bind(folder, p.base_spec(spec), env, uuid)
            ar = dict(
                host="a10",
                uuid=uuid,
                sha=p.SHA,
                model=p.MODEL,
                stage="main",
                mode="greedy",
                dataset="AIME25",
                cohort="full",
                batch=1,
                requested_batch=1,
                input_hash=p.checksum(sub / "cases.json"),
                samples=30,
                clock="http-stream",
                prompt_tokens=30,
                method="ar",
                whole_decode_tok_s=42,
            )
            for method in ("ar", "lcs"):
                save(sub / method / "done.json", {"ok": True})
                save(
                    sub / method / "launch.json",
                    dict(
                        command=["python", "-m", "sglang.launch_server"],
                        host="a10",
                        uuid=uuid,
                    ),
                )
            original = folder / "result.json"
            save(
                original,
                dict(binding=p.read(folder / "binding.json"), rows=[ar], issues=[]),
            )
            digest = p.checksum(original)

            def take(card):
                return p.supplement(
                    self.root, env, card, [spec], lease, lambda *a, **kw: True
                )

            self.assertFalse(take(A10_CARDS[1]))
            run.assert_not_called()
            measure.side_effect = [
                dict(ar, method=m, whole_decode_tok_s=84) for m in p.METHODS
            ]

            def service(sub, method, gpu, guards):
                save(sub / method / "done.json", {"ok": True})
                save(
                    sub / method / "launch.json",
                    dict(
                        host="a10",
                        uuid=gpu,
                        command=service_command(p.MODEL, method, 12345, 1, 768),
                    ),
                )
                return True

            run.side_effect = service
            self.assertTrue(take(uuid))
            self.assertFalse(take(uuid))
            self.assertEqual(run.call_count, 2)
            rows = p.read(extra / folder.name / "result.json")["rows"]
            self.assertEqual([r["speedup_over_ar"] for r in rows], [2, 2])
            self.assertEqual(p.checksum(original), digest)
            with patch.object(p, "HOST", "a12"):
                self.assertEqual(p.checked_rows(folder, p.read(original)), rows)
            path = extra / folder.name / "result.json"
            data = p.read(path)
            for invalid in (
                dict(data, source_sha256="0" * 64),
                dict(data, rows=rows[:1]),
                dict(data, rows=[dict(rows[0], draft_sha256="v2"), rows[1]]),
            ):
                save(path, invalid)
                with self.assertRaises(ValueError):
                    p.checked_rows(folder, p.read(original))
            save(path, data)
            for k in (
                "uuid",
                "host",
                "cohort",
                "input_hash",
                "sha",
                "clock",
                "samples",
            ):
                with self.assertRaises(ValueError):
                    p.paired_row(rows[0], dict(ar, **{k: "wrong"}))

    def test_history_is_from_original_ar(self):
        source, sub = self.root / "original", self.root / "add"
        for path, methods in ((source, ["ar", "lcs"]), (sub, list(p.METHODS))):
            save(path / "cases.json", [{}])
            save(
                path / "job.json",
                dict(
                    datasets=["MT-Bench"],
                    methods=methods,
                    input_sha256=p.checksum(path / "cases.json"),
                ),
            )
        save(source / "history-0.json", [{"input_ids": [5]}])
        p.sync_inputs(source, sub)
        self.assertEqual(
            p.read(sub / "history-0.json"), p.read(source / "history-0.json")
        )
        save(sub / "history-0.json", [{}])
        with self.assertRaises(ValueError):
            p.sync_inputs(source, sub)

    def test_do_not_start_busy_or_unguarded(self):
        with (
            patch.object(p, "PAPER", self.root),
            patch.object(p, "inventory", return_value={"idle": []}),
            patch.object(p.subprocess, "Popen") as child,
        ):
            for flag in (False, True):
                self.assertFalse(
                    p.measure_method(
                        self.root, "dflash2", "GPU-a", lambda *a, **kw: flag
                    )
                )
            child.assert_not_called()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.env = {"sha": p.SHA}

    def test_matrix(self):
        with patch.object(p, "PAPER", self.root):
            rows = list(p.ledger(self.env))
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({r["group"] for r in rows}), 30)
        self.assertTrue(all(r["base"] == "waiting_for_binding" for r in rows))
        self.assertEqual(
            {r["dataset"] for r in rows if r["batch"] != 1},
            {"MATH-500", "HumanEval"},
        )
        self.assertEqual(sum(len(r["methods"].split("|")) for r in rows), 60)
        self.assertEqual(sum(len(r["methods"]) for r in p.jobs(True)), 720)
        self.assertEqual(sum(len(p.base_spec(r)["methods"]) for r in p.jobs(True)), 660)
        self.assertFalse(
            any("dflash2" in j["methods"] for j in p.jobs() if j["model"] == p.MODEL)
        )

    def test_resume_only_the_original_card(self):
        import dispatch
        import campaign

        spec = next(j for j in p.jobs(True) if j["model"] == p.MODEL)
        base = self.root / p.SHA
        path = base / p.key(spec)
        extra = base / p.SEGMENT / path.name
        b = dict(p.base_spec(spec), host="a13", uuid="GPU-first", env=self.env)
        save(path / "binding.json", b)
        save(path / "result.json", dict(binding=b, rows=[], issues=[]))
        row = next(
            r for r in campaign.matrix(base, approved=True) if r["model"] == p.MODEL
        )
        self.assertEqual(row["status"], "running")
        self.assertEqual(row["methods"].split("|"), spec["methods"])
        self.assertIn(p.WEIGHT, row["dflash2"])
        self.assertFalse(dispatch.completed(base, [spec]))
        with patch.object(dispatch, "HOST", "a12"):
            self.assertFalse(dispatch.eligible(base, spec, "GPU-first"))
        with patch.object(dispatch, "HOST", "a13"):
            self.assertFalse(dispatch.eligible(base, spec, "GPU-other"))
            self.assertTrue(dispatch.eligible(base, spec, "GPU-first"))
            with dispatch.lease(base / "locks" / path.name):
                self.assertFalse(dispatch.eligible(base, spec, "GPU-first"))
            with (
                patch.object(dispatch, "ROOT", self.root),
                patch.object(
                    dispatch, "inventory", return_value={"idle": ["GPU-first"]}
                ),
                patch.object(dispatch, "finish_ready", return_value=False),
                patch.object(dispatch, "run") as run,
            ):
                dispatch.launch(base, self.env, [spec], "GPU-first", finish_only=True)
                run.assert_not_called()
            save(extra / "result.json", {})
            self.assertFalse(dispatch.eligible(base, spec, "GPU-first"))
            self.assertTrue(dispatch.completed(base, [spec]))

    def test_pinned_checkpoint(self):
        d = self.root / "draft"
        save(d / "config.json", {})
        weights = d / "model.safetensors"
        weights.write_bytes(b"reviewed")
        manifest = d / "export-manifest.json"
        sha = p.checksum(weights)
        save(
            manifest,
            {
                "full_epoch": True,
                "global_step": 13961,
                "consumed_samples": 5,
                "train_rows": 5,
                "target_model_path": str(p.TRAIN_TARGET),
                "total_ut_steps": 4,
                "physical_layers": 24,
                "target_layer_ids": [1, 6, 11, 16, 21],
                "artifacts": {
                    "config.json": p.checksum(d / "config.json"),
                    "model.safetensors": sha,
                },
            },
        )
        with (
            patch.object(p, "DRAFT", d),
            patch.object(p, "MANIFEST", p.checksum(manifest)),
            patch.object(p, "WEIGHT", sha),
        ):
            p.verify_draft(d)
            weights.write_bytes(b"replaced")
            with self.assertRaises(ValueError):
                p.verify_draft(d)
            weights.write_bytes(b"reviewed")
            manifest.write_text("{}")
            with self.assertRaises(ValueError):
                p.verify_draft(d)

    def test_pairing(self):
        spec = next(
            j
            for j in p.jobs(True)
            if j["model"] == p.MODEL
            and j["datasets"] == ["MATH-500"]
            and j["batch"] == 8
        )
        folder = self.root / p.key(spec)
        binding = {
            **p.base_spec(spec),
            "host": "a13",
            "uuid": "GPU-one",
            "env": self.env,
        }
        save(folder / "binding.json", binding)

        def state():
            return p.paired(self.root, spec, self.env)[2]

        for cohort, b in [("full", 8), ("tail", 4)]:
            self.assertEqual(state(), "waiting_for_inputs")
            sub = folder / cohort
            save(sub / "cases.json", [])
            save(
                sub / "job.json",
                {
                    **binding,
                    "requested_batch": 8,
                    "batch": b,
                    "input_sha256": p.checksum(sub / "cases.json"),
                },
            )
            for method in ("ar", "lcs"):
                self.assertEqual(state(), "waiting_for_" + method)
                save(sub / method / "done.json", {"ok": True})
                save(
                    sub / method / "launch.json",
                    {
                        "command": ["python", "-m", "sglang.launch_server"],
                        "host": "a13",
                        "uuid": "GPU-one",
                    },
                )
        self.assertEqual(state(), "base_ready")
        save(folder / "tail/ar/launch.json", {"host": "a13", "uuid": "GPU-two"})
        with self.assertRaises(ValueError):
            state()
        save(folder / "full/cases.json", ["changed"])
        with self.assertRaises(ValueError):
            state()

    def test_server_uses_new_draft_only_for_matching_target(self):
        with patch.object(p, "verify_draft") as pin:
            for method, algo in zip(p.METHODS, ("DFLASH", "LCSH"), strict=True):
                cmd = service_command(p.MODEL, method, 12345, 8, 768)
                pin.assert_called_with(p.DRAFT)
                self.assertEqual(cmd[cmd.index("--speculative-algorithm") + 1], algo)
                self.assertEqual(
                    cmd[cmd.index("--speculative-draft-model-path") + 1], str(p.DRAFT)
                )
                self.assertIn("optimized", cmd)
                with self.assertRaises(RuntimeError):
                    service_command(p.MODELS[2], method, 12345, 8, 768)


if __name__ == "__main__":
    unittest.main()
