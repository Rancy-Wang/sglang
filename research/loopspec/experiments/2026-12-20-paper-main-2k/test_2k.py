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

    def test_binding_and_barrier(self):
        jobs = m.matrix()
        first = next(iter(jobs))
        card = {"host": "a13", "index": 1, "uuid": "x"}
        nonbbh = {k for k, j in jobs.items() if j["dataset"] != "BBH"}
        self.assertIsNone(
            c.choose(
                jobs, {first: dict(card, host="a12")}, nonbbh - {first}, card, set()
            )
        )
        self.assertIn("BBH", c.choose(jobs, {}, nonbbh, card, set()))
        with self.assertRaises(ValueError):
            m.bind(Path("/tmp"), jobs[first], dict(card, index=0))
        with tempfile.TemporaryDirectory() as path:
            f = Path(path) / "binding.json"
            self.assertTrue(m.claim(f, card))
            self.assertFalse(m.claim(f, dict(card, uuid="y")))
            self.assertEqual(m.read(f), card)

    def test_history(self):
        with tempfile.TemporaryDirectory() as path:
            p = Path(path)
            src = [{"turns": ["u", "u2"]}]
            job = {"model": m.HUG, "dataset": "MT-Bench"}
            m.once(p / "ar/raw/00000-0.json", {"output_ids": [[77]]})
            m.once(p / "history/00000-1.json", {"turns": ["u", "u2"], "history": [88]})
            with self.assertRaises(ValueError):
                run.batch_rows(p, src, job, 0, 1, 1)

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
