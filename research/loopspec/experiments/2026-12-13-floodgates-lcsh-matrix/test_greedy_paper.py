"""CPU invariants of the independent 38-cohort Greedy campaign."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import greedy_paper as g
import greedy_trial as trial
from dispatch import lease


class Pairing(unittest.TestCase):
    def test_scope(self):
        for model in (g.OURO14, g.OURO26):
            specs = [s for s in g.SPECS.values() if s["model"] == model]
            self.assertEqual(len(specs), 15)
            self.assertTrue(all(not s["sampling"] for s in specs))
            tails = sorted(
                (s["datasets"][0], s["batch"], b)
                for s in specs
                for part, b, _ in g.parts(s)
                if part == "tail"
            )
            self.assertEqual(
                tails, [(ds, b, 4) for ds in ("HumanEval", "MATH-500") for b in (8, 16)]
            )

    def test_source(self):
        ar = {
            "model": g.OURO14,
            "dataset": "HumanEval",
            "mode": "greedy",
            "method": "ar",
            "tag": "ar",
            "requested_batch": 16,
            "batch": 4,
            "host": "a10",
            "uuid": "GPU-1",
            "input_hash": "abcd",
            "history_hash": "",
            "clock": "http-stream",
            "samples": 4,
            "cohort": "tail",
            "prompt_tokens": 500,
            "sha": g.SHA,
            "whole_decode_tok_s": 100,
        }
        row = dict(
            ar, method="lcsh-dflash2", tag=g.V2, sha="candidate", whole_decode_tok_s=240
        )
        self.assertEqual(g.paired(row, ar)["speedup_over_ar"], 2.4)
        for k in (
            "uuid",
            "host",
            "input_hash",
            "history_hash",
            "batch",
            "cohort",
            "model",
            "sha",
            "method",
        ):
            with self.subTest(k=k), self.assertRaises(ValueError):
                g.paired(row, dict(ar, **{k: "foreign"}))

    def test_lease(self):
        with TemporaryDirectory() as d:
            gpu = Path(d) / "GPU-test"
            with lease(gpu) as a, lease(gpu) as b:
                self.assertTrue(a)
                self.assertFalse(b)
            self.assertFalse(gpu.exists())

    def test_priority(self):
        free, busy, new = list(g.SPECS)[:3]
        preferred = {free: ("a10", "idle"), busy: ("a11", "foreign"), new: None}
        self.assertEqual(g.choose(list(preferred), preferred, "a10", "idle"), free)
        self.assertEqual(g.choose(list(preferred), preferred, "a11", "other"), new)

    def test_skip_busy(self):
        with (
            TemporaryDirectory() as d,
            patch.object(trial, "scan", return_value={"idle": []}),
            patch.object(trial.time, "sleep"),
            patch.object(trial, "identity", return_value={"sha": "example"}),
            patch.object(trial, "PAPER", Path(d).resolve()),
            patch.object(trial, "command", return_value=""),
            self.assertRaises(InterruptedError),
        ):
            trial.prepare(
                Path(d) / "example" / "lcsh",
                {"env": {"sha": "example"}, "uuid": "GPU-0"},
                0,
            )

    def test_incomplete_export(self):
        with TemporaryDirectory() as d, self.assertRaises(ValueError):
            g.export(Path(d))
