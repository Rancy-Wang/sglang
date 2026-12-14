import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("ROOT", tempfile.gettempdir())
os.environ.setdefault("REPO", str(Path(__file__).resolve().parents[4]))
from bench import counts, http_metrics, params, replay, validate
from reference import Reference, check_reference, official_rows, clip
from safety import inventory


class Contract(unittest.TestCase):
    def test_decode_profile(self):
        import json
        import gzip
        from kernel_trace import breakdown, read_trace

        def event(name, ts):
            return dict(cat="kernel", name=name, dur=2.5, ts=ts)

        events = [
            event("prefill", 1),
            event("_bsplit_kernel", 2),
            event("gemm", 6),
            event("_bsplit_kernel", 9),
            event("ignored", 15),
        ]
        with self.assertRaises(ValueError):
            breakdown(events, "ar")
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            with gzip.open(out / "test.trace.json.gz", "wt") as stream:
                json.dump(dict(traceEvents=events[::-1]), stream)
            v = read_trace(out, "fg-fixed")
            self.assertEqual((v["markers"], v["events"]), (2, 3))
            self.assertAlmostEqual(v["group_ms"]["gemm"], 0.0025)
            self.assertAlmostEqual(v["sum_ms"], 0.0075)
            self.assertAlmostEqual(v["span_ms"], 0.0095)

    def test_service_precision_and_calibration(self):
        from bench import MODELS, service_command
        from types import SimpleNamespace

        target = Path("/model")
        assets = SimpleNamespace(paths=lambda _: (target, "/adapter"))
        with (
            patch("bench.model_path", return_value=target),
            patch.dict(sys.modules, {"check_assets": assets}),
            patch.object(Path, "exists", return_value=True),
        ):
            for model in MODELS:
                for method in ["ar", "loopspec", "lcs", "fg-fixed", "fg-cost"]:
                    cmd = service_command(model, method, 12345, 4, 768, 323)
                    assert ("--enable-fp32-lm-head" in cmd) == model.startswith("Ouro")
                    assert ("--ouro-fused-sandwich" in cmd) == model.startswith("Ouro")
                    if method.startswith("fg-"):
                        self.assertEqual(
                            cmd[cmd.index("--floodgates-calibration-length") + 1], "323"
                        )
                    self.assertIn("sglang.launch_server", cmd)
                    self.assertEqual(cmd[cmd.index("--dtype") + 1], "bfloat16")
            for b in (1, 2, 4, 8, 16):
                cmd = service_command(MODELS[0], "lcsh-dflash2", 12345, b, 768, 323)
                self.assertEqual(
                    cmd[cmd.index("--lcsh-verify-width") + 1], "7" if b >= 8 else "8"
                )
            with self.assertRaises(ValueError):
                service_command(MODELS[0], "fg-cost", 12345, 1, 768, 0)

    def test_trace_tied_cutoff(self):
        import json
        import torch
        import importlib.util

        path = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/speculative/nucleus_audit.py"
        )
        spec = importlib.util.spec_from_file_location("nucleus_audit", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as root:
            mod.TRACE = Path(root) / "trace"
            logits = torch.tensor([[20.5, 19.75, 19.75]])
            p = torch.tensor([[0.68, 0.0, 0.32]])
            mod.record("warm", "ar", logits, p)
            self.assertFalse(mod.TRACE.exists())
            mod.record("nucleus-id", "lcs", logits, p)
            event = json.loads(mod.TRACE.read_text())
            self.assertEqual(event["support"], 2)
            rows = {i: values for i, *values in event["top"]}
            self.assertEqual(rows[1][:2], rows[2][:2])
            self.assertEqual(rows[1][2], 0.0)
            self.assertGreater(rows[2][2], 0.0)

    def test_single_engine_live(self):
        from types import SimpleNamespace

        e = Reference.__new__(Reference)
        e.single = True
        e.batch = 1
        e.last = []
        e.engine = SimpleNamespace(
            k=8, generate_spec=lambda *a: ([0, 1, 2, 3, 4, 5], [2, 3], 0.2)
        )
        e.prefill = 0.01
        e.label = "official-native"
        e.timing = {"draft_ms": 1.0, "verify_ms": 2.0}
        with patch("torch.cuda.synchronize"):
            r = e.generate([[3, 4]], 5, set())
        self.assertEqual(r["live_B_seconds"], r["decode_s"])
        self.assertEqual(r["live_B_tokens"], 4)
        self.assertEqual(r["accepted_draft_tokens"], 3)
        self.assertEqual(r["verify_cycles"], 2)
        self.assertEqual(r["live_B_tok_s"], r["whole_decode_tok_s"])

    def test_replay(self):
        rows = [
            dict(rid="audit-a", output_ids=[1, 3]),
            dict(rid="audit-b", output_ids=[2]),
        ]
        lines = [
            '[["audit-b","audit-a"],[2,1],[[2],[1]],[[9],[8]]]',
            '[["audit-a"],[3],[[3]],[[7]]]',
        ]
        self.assertEqual(replay(rows, lines)[0]["steps"][1]["values"], [7])
        with self.assertRaises(ValueError):
            replay(rows, lines[:1])
        with self.assertRaises(ValueError):
            replay(rows, lines[::-1])

    def test_flattened_timed_rows(self):
        rows = [
            dict(rid="meter-x", output_ids=[2, 1]),
            dict(rid="meter-z", output_ids=[4]),
        ]
        lines = [
            '[["meter-x","meter-z","meter-x"],[2,4,1],[[2],[4],[1]],[[25],[23],[21]]]'
        ]
        self.assertEqual(replay(rows, lines)[0]["steps"][1]["values"], [21])
        for bad in (rows[:1], rows + rows):
            with self.assertRaises(ValueError):
                replay(bad, lines)

    def test_counts(self):
        rows = [
            dict(
                rid="X",
                output_ids=[0, 1, 2, 3],
                meta=dict(
                    spec_verify_ct=2,
                    spec_num_correct_drafts=1,
                    spec_num_proposed_drafts=14,
                ),
            )
        ]
        self.assertEqual(counts("ar", rows, ""), (3, 0, 0))
        self.assertEqual(
            counts(
                "lcs",
                rows,
                "LCS-v2 rid=X cycles=2 emitted=3 gamma=1.500000 accepted=2 verified=3",
            ),
            (2, 2, 3),
        )
        self.assertEqual(
            counts(
                "loopspec",
                rows,
                "LoopSpec rid=X cycles=4 reused=1 restarts=0 accepted=[2, 1] rejected=1 proposed=[5, 1] tested=[4, 1]",
            ),
            (4, 3, 5),
        )
        self.assertEqual(counts("dflash2", rows, ""), (2, 1, 14))
        with self.assertRaises(ValueError):
            counts(
                "lcsh-dflash2",
                rows,
                "LCS-v2 rid=X cycles=2 emitted=3 gamma=1.5 accepted=2 verified=1",
            )

    def test_windows(self):
        rows = [
            dict(
                events=[(1.0, 1), (2.0, 2), (4.0, 3)],
                sent=0,
                output_ids=[3, 4, 2],
                meta=dict(prompt_tokens=2),
            ),
            dict(
                events=[(3.0, 1), (3.5, 2), (5.0, 3), (6.0, 4)],
                sent=0,
                output_ids=[3, 4, 5, 6],
                meta=dict(prompt_tokens=1),
            ),
        ]
        r = http_metrics(rows, 2, "ar", (5, 0, 0), {2})
        validate(r, [[4, 5], [6]], {2}, 4)
        self.assertEqual(r["whole_decode_tokens"], 4)
        self.assertEqual(r["live_B_tokens"], 2)
        self.assertEqual(r["live_B_seconds"], 1)
        self.assertEqual(r["decode_tokens"], 5)
        self.assertEqual(r["accept_length"], 1.0)
        self.assertEqual(r["unaligned_decode_tok_s"], 1.0)
        self.assertIsNone(r["prefill_s"])
        self.assertEqual(clip([1, 2, 3], {2}, 8), [1, 2])
        self.assertEqual(params(True, 128, {2})["top_p"], 0.7)
        self.assertEqual(params(False, 128, set())["top_k"], 1)

    def test_native_floodgates_cycles(self):
        rows = [
            dict(
                rid="X",
                output_ids=[3, 4, 5],
                events=[(1.0, 1), (3.0, 3)],
                sent=0.0,
                meta=dict(prompt_tokens=1),
            ),
            dict(
                rid="Y",
                output_ids=[6, 7],
                events=[(1.0, 1), (2.0, 2)],
                sent=0.0,
                meta=dict(prompt_tokens=1),
            ),
        ]
        logs = (
            'FLOODGATES rid=X stats={"emitted":2,"accepted":0,"verified":16,"cycles":[[1,1,2],[2,3,4]]}\n'
            'FLOODGATES rid=Y stats={"emitted":1,"accepted":0,"verified":8,"cycles":[[1,1,2]]}\n'
        )
        stats = counts("fg-cost", rows, logs)
        self.assertEqual(stats, (3, 0, 24))
        out = http_metrics(rows, 2, "fg-cost", stats, set())
        self.assertEqual(
            (out["clock"], out["verify_cycles"], out["draft_ms"], out["verify_ms"]),
            ("http-stream", 2, 2.0, 3.0),
        )

    def test_idle(self):
        g = "0, GPU-0, 0, 0\n1, GPU-1, 4, 0\n2, GPU-2, 10, 0\n3, GPU-3, 0, 1"
        g += "\n4, GPU-4, 32, 0\n5, GPU-5, 33, 0\n6, GPU-6, 9, 0\n7, GPU-7, 9, 0"
        pmon = "# gpu pid type\n1 - -\n2 - -\n3 - -\n4 - -\n5 - -\n6 33 G\n7 - -"
        with (
            patch("safety.HOST", "test"),
            patch(
                "safety.command", side_effect=[g, "GPU-0, 16, 0\nGPU-7, 17, 1", pmon]
            ),
        ):
            self.assertEqual(inventory()["idle"], ["GPU-1", "GPU-2", "GPU-4"])

    @unittest.skipUnless(
        "--official" in sys.argv or os.environ.get("CHECK_REFERENCE"),
        "only on the pinned remote",
    )
    def test_official(self):
        import torch

        ops = check_reference()
        # Width 0 and short rows force a p-only bonus. Last row rejects
        # at slot 0. Verify that no next row can leak past its prefix.
        d = torch.zeros((5, 3), dtype=torch.long)
        q = torch.nn.functional.one_hot(d, 3).float()
        p = torch.nn.functional.one_hot(
            torch.tensor(
                [[1, 0, 0, 0], [0, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2], [1, 0, 0, 0]]
            ),
            3,
        ).float()
        n, y = official_rows(
            ops, p, d, q, torch.tensor([0, 1, 2, 3, 3]), torch.full((5, 3), 0.4)
        )
        self.assertEqual(n.tolist(), [0, 1, 2, 3, 0])
        self.assertEqual(y.tolist(), [1, 2, 1, 2, 1])
        from sglang.srt.speculative.floodgates.sampling import nucleus

        logits = torch.randn(64, 512).bfloat16()
        torch.testing.assert_close(
            nucleus(logits), ops.probs_cand(logits, 1.0, 0.7, 0)[0]
        )
        self.assertEqual(check_reference().__file__, ops.__file__)


if __name__ == "__main__":
    unittest.main(argv=[x for x in sys.argv if x != "--official"])
