"""CPU-only protocol tests with synthetic records in a temporary directory."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

for key in ("ROOT", "M", "REPO"):
    os.environ.setdefault(key, str(Path(__file__).absolute().parent))

from greedy_witness import WIDTHS, validate_projection
from mq_ab import profile
from paper import choose, export
from paper_jobs import compare, filename, promote, reduce_method
from paper_matrix import batches, binding, digest, matrix, once, read, save
from phase2 import greedy_errors
from serve import STOPS, bench


class Protocol(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "sha" / "dory"
        self.dest.mkdir(parents=True)
        self.groups = matrix()
        self.card = {"index": 6, "uuid": "GPU-verified", "host": "a13"}
        self.manifest = {
            "runtime_sha": "sha",
            "matrix": self.groups,
            "datasets": {"HumanEval": {"sha256": "data"}},
        }
        self.g = self.groups["greedy-HumanEval-b16"]

    def test_greedy_gate(self):
        detail = {
            "gap": 0.125,
            "bf16_ulp": 0.125,
            "near_tie": True,
            "audit_rid": "meter-test",
            "stop_diff": False,
            "exact_tie": False,
        }

        def errors(tokens=100, **kw):
            return greedy_errors(
                [{"method": "lcs", "tokens": tokens, "diffs": [{**detail, **kw}]}]
            )

        self.assertFalse(errors())
        self.assertFalse(errors(10, gap=0, exact_tie=True))
        self.assertTrue(errors(99))
        self.assertTrue(errors(stop_diff=True))
        self.assertTrue(errors(near_tie=False))
        self.assertTrue(errors(gap=0.126))
        self.assertTrue(errors(audit_rid=None))

    def test_projection_witness(self):
        d = {
            "ar": [3],
            "other": [2],
            "stop_diff": False,
            "ar_max": 24.0,
            "gap": 0.15,
            "position": 41,
        }
        first = {
            "scores": [24.0, 23.85],
            "gain": [75.0, 75.0],
            "bits": [12345, 12344],
            "winner": 3,
            "top": [3, 2],
            "prefix_length": 41,
            "natural_prefix": True,
        }
        rows = [dict(first, width=b) for b in WIDTHS]
        with self.assertRaises(ValueError):
            validate_projection(d, rows)
        rows[1] = dict(
            rows[1], top=[2, 3], winner=2, scores=[23.85, 24.0], bits=[12344, 12345]
        )
        validate_projection(d, rows)
        rows[1] = dict(rows[1], top=[3, 2], scores=[24.0, 24.0], bits=[12345, 12345])
        validate_projection(d, rows)
        for mismatch in (
            {"top": [3, 4]},
            {"natural_prefix": False},
            {"winner": 3},
            {"scores": [24.0, 23.85]},
            {"bits": [12347, 12347]},
            {"scores": [24.0, 23.85], "bits": [12345, 12344]},
        ):
            with self.assertRaises(ValueError):
                validate_projection(d, [rows[0], {**rows[1], **mismatch}, *rows[2:]])
        for change in (
            {"gain": [75.0, 74.0]},
            {"bits": [12346, 12344]},
            {"scores": [24.0, 23.75]},
            {"prefix_length": 42},
        ):
            with self.assertRaises(ValueError):
                validate_projection(d, [{**rows[0], **change}, *rows[1:]])

    def test_profile_timing(self):
        def line(phase, n=4):
            return "LCS_GPU_PROFILE " + json.dumps(
                {
                    "phase": phase,
                    "batch": 4,
                    "active_rows": n,
                    "ms": {"model": 2.0, "replay": 2.5, "verify_commit": 0.125},
                }
            )

        logs = "\n".join([line(i) for i in range(4)] + [line(0, n=3)])
        self.assertEqual(profile(logs, 4)["model_ms"], 8)
        self.assertEqual(profile(logs, 4)["counts"], [1] * 4)
        self.assertEqual(profile(line(None), 4)["phase_mode"], "mixed")
        with self.assertRaises(ValueError):
            profile(line(0), 4)

    def test_scope(self):
        requests = 0
        tails = 0
        for g in self.groups.values():
            for seg in g["segments"]:
                requests += sum(b for i, t, b in batches(g, seg))
                if seg == "tail":
                    tails += 1
                    self.assertIn(g["batch"], (8, 16))
                    self.assertEqual(len(list(batches(g, seg))), 1)
        self.assertEqual(tails, 8)
        self.assertEqual(requests * 3, 71040)
        self.assertEqual(
            len(list(batches(self.groups["greedy-MT-Bench-b1"], "full"))), 160
        )
        self.assertEqual(export(self.dest)["segments"], 0)
        with self.assertRaises(ValueError):
            export(self.dest, strict=True)

    def test_exclusive(self):
        key = self.g["key"]
        for card in ({**self.card, "index": 0}, {**self.card, "host": "a11"}):
            with self.assertRaises(ValueError):
                binding(self.dest, self.g, card, self.manifest)
            self.assertIsNone(choose(self.groups, {}, {}, {}, card, {}))
        bindings = {key: self.card}
        self.assertEqual(choose(self.groups, bindings, {}, {}, self.card, {}), key)
        self.assertNotEqual(
            choose(
                self.groups, bindings, {}, {}, {**self.card, "uuid": "GPU-wrong"}, {}
            ),
            key,
        )
        self.assertNotEqual(
            choose(self.groups, bindings, {}, {key}, self.card, {}), key
        )
        path = self.dest / "immutable.json"
        once(path, self.card)
        once(path, self.card)
        with self.assertRaises(ValueError):
            once(path, {**self.card, "index": 2})
        self.assertEqual(read(path), self.card)

    def test_unverified(self):
        p = self.dest / "stage" / "x.json"
        save(p, {"a": 1})
        guard = SimpleNamespace(safe=0, ready=lambda: None)
        pending = [(1, p)]
        promote(pending, guard, self.dest)
        self.assertTrue(p.exists())
        self.assertFalse((self.dest / p.name).exists())
        guard.safe = 1
        promote(pending, guard, self.dest)
        self.assertFalse(p.exists())
        self.assertEqual(read(self.dest / p.name), {"a": 1})

    def test_tail_and_audit(self):
        bound = binding(self.dest, self.g, self.card, self.manifest)
        root = self.dest / "groups" / self.g["key"]
        once(root / "binding.json", bound)
        seg = root / "tail"
        logs = self.dest / "service"
        save(logs / "command.json", [])
        save(logs / "preflight.json", {**self.card, "revision": "sha"})
        rows = [{"input_ids": [i]} for i in range(164)]
        trace = [
            {
                "sent": 1,
                "rid": str(i),
                "output_ids": [1, 2],
                "events": [[2, 1], [3, 2]],
                "meta": {
                    "forward_entry_time": 1,
                    "prefill_finished_time": 2,
                    "completion_tokens": 2,
                    "prompt_tokens": 1,
                    "finish_reason": {"type": "stop"},
                },
            }
            for i in range(4)
        ]
        for method in ("ar", "loopspec", "lcs"):
            row = bench.http_metrics(trace, 4, method, (4, 0, 4), STOPS)
            row.update(
                binding=bound,
                method=method,
                segment="tail",
                position=160,
                turn=0,
                sampling_params=bench.params(False, 128, STOPS),
                input_hash=digest(rows[160:]),
                input_ids=[r["input_ids"] for r in rows[160:]],
                service=str(logs),
            )
            if method == "lcs":
                row["output_ids"][0][0] = 3
            once(seg / method / "raw" / filename(160, 0), row)
            result = reduce_method(seg, bound, "tail", method, rows)
            self.assertEqual(result["same_gpu_speedup"], 1.0)
            self.assertEqual(result, reduce_method(seg, bound, "tail", method, rows))
        self.assertEqual(
            export(self.dest), {"segments": 3, "requests": 12, "first_diffs": 1}
        )
        ar = read(seg / "ar" / "raw" / filename(160, 0))
        with self.assertRaises(ValueError):
            compare(ar, {**row, "binding": {**bound, "uuid": "GPU-other"}})
        with self.assertRaises(ValueError):
            compare(ar, {**row, "input_ids": [[0]] * 4})


if __name__ == "__main__":
    unittest.main()
