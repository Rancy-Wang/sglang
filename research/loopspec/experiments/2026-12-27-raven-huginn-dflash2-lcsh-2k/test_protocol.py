import json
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
    def test_positions_and_margins(self):
        def row(winner, second, score):
            return {
                "input_ids": [[1, 2]],
                "sampling_params": {},
                "output_ids": [[4, winner]],
                "stop_reasons": ["length"],
                "scores": [None, [[winner, second], [12.0, score]]],
            }

        ref = row(5, 6, 11.9375)
        self.assertFalse(runner.greedy_diffs([ref], [ref]))
        for second, score, near in (
            (5, 12.0, True),
            (5, 11.9375, True),
            (5, 11.875, False),
            (7, 12.0, False),
        ):
            obs = row(6, second, score)
            self.assertIs(runner.greedy_diffs([ref], [obs])[0]["both_near"], near)
        shorter = dict(ref, output_ids=[[4]])
        self.assertFalse(runner.greedy_diffs([ref], [shorter])[0]["both_near"])
        self.assertFalse(
            runner.greedy_diffs([ref], [dict(ref, stop_reasons=["stop"])])[0][
                "both_near"
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dflash2"
            trace = Path(f"{path}.active.1.jsonl")
            trace.write_text(json.dumps([2, [5], [[5, 6]], [[12.0, 11.9375]]]))
            self.assertEqual(
                runner.parse_scores(path, "dflash2", 0, "a", [1, 2], [4, 5]),
                ref["scores"],
            )
            for prompt, out in (([1], [4, 5]), ([1, 2], [4, 6])):
                with self.assertRaises(ValueError):
                    runner.parse_scores(path, "dflash2", 0, "a", prompt, out)

    def test_gate_checkpoint(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(runner, "measure_probe") as measure,
        ):
            root = Path(tmp)
            path = root / "run"
            p.save(path / "exit.json", {"contested": None})
            measure.return_value = [{"service": str(path)}, []]
            job = {
                "model": p.m.HUG,
                "uuid": "GPU-1",
                "runtime_sha": "one",
                "mode": "greedy",
            }
            for j in (
                job,
                job,
                dict(job, uuid="GPU-2"),
                dict(job, runtime_sha="two"),
                dict(job, mode="sampling"),
            ):
                runner.probe(root, j, path, "ar", [{"input_ids": [3]}], 128, audit=True)
            self.assertEqual(measure.call_count, 4)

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
