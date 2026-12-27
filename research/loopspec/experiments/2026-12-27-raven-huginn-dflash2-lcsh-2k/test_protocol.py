import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import controller
import protocol as p
import runner


class ProtocolTest(unittest.TestCase):
    def test_scope_and_admission(self):
        self.assertEqual(p.CARDS, {"a12": range(8), "a13": range(1, 8)})
        for host, idx in (("a13", 0), ("a10", 2), ("a11", 1), ("a12", 8)):
            with (
                patch.object(p, "HOST", host),
                patch.object(p.m.devices, "command") as cmd,
            ):
                with self.assertRaises(PermissionError):
                    p.inventory(idx)
                cmd.assert_not_called()
        with (
            patch.object(p, "HOST", "a13"),
            patch.object(p.m.devices, "command", return_value="pid") as cmd,
        ):
            with self.assertRaises(BlockingIOError):
                p.inventory(5)
            self.assertEqual(cmd.call_args.args[1:3], ("-i", "5"))

    def test_serving(self):
        for model in p.MODELS:
            for b in (1, 2, 4, 8, 16):
                for method in p.METHODS:
                    argv = runner.cli(model, method, b, 20000, 4096)
                    self.assertEqual("--trust-remote-code" in argv, model == p.m.HUG)
                    self.assertIn('{"recurrent_init_mode": "position"}', argv)
                    if method != "ar":
                        flag = (
                            "--lcsh-verify-width"
                            if method == "lcsh-dflash2"
                            else "--speculative-dflash-block-size"
                        )
                        self.assertEqual(argv[argv.index(flag) + 1], "8")
                        self.assertIn(str(p.draft(model)), argv)
        self.assertEqual(p.m.STOPS[p.m.RAVEN], [128001, 128009])
        self.assertEqual(p.m.budget(p.m.HUG, "MT-Bench", 1, 4000), 80)
        self.assertEqual(p.m.budget(p.m.HUG, "MT-Bench", 1, 4095), 1)

    def test_queue_resume_and_export(self):
        self.assertEqual(len(p.active()), 56)
        self.assertEqual(sum(len(j["segments"]) for j in p.active().values()), 72)
        self.assertFalse(any(j["dataset"] == "BBH" for j in p.active().values()))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p.save(root / "manifest.json", {})
            one = {"host": "a13", "index": 1, "uuid": "GPU-1"}
            two = {"host": "a12", "index": 0, "uuid": "GPU-2"}
            a = runner.claim_unit(root, one)
            self.assertEqual(a, runner.claim_unit(root, one))
            self.assertNotEqual(a["key"], runner.claim_unit(root, two)["key"])
            with self.assertRaises(FileNotFoundError):
                runner.gated(root)
            controller.export(root)
            self.assertEqual(
                p.read(root / "status.json")["expected_method_segments"], 216
            )
            self.assertEqual(p.read(root / "status.json")["excluded_units"], 64)
            broken = dict(
                a, uuid="GPU-2", method="ar", segment="full", status="complete"
            )
            p.save(root / "points" / (a["key"] + ".full.ar.json"), broken)
            with self.assertRaises(ValueError):
                controller.export(root)


if __name__ == "__main__":
    unittest.main()
