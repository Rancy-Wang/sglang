import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paper_ouro14 as p
from bench import service_command
from prompts import save


class Supplemental(unittest.TestCase):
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
        self.assertEqual(sum(len(r["methods"]) for r in p.jobs(True)), 660)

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
        binding = {**spec, "host": "a13", "uuid": "GPU-one", "env": self.env}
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
