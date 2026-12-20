import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import controller
import protocol as p
import runner
from protocol import legacy, m


class Increment(unittest.TestCase):
    def test_schedule(self):
        jobs = p.matrix()
        self.assertEqual(len(jobs), 60)
        self.assertEqual(len({j["group"] for j in jobs.values()}), 30)
        self.assertEqual(sum(len(j["segments"]) for j in jobs.values()), 68)
        self.assertEqual(
            sum(
                b * 2
                for j in jobs.values()
                for s in j["segments"]
                for _, _, b in m.batches(j, s)
            ),
            47360,
        )
        for model in p.MODELS:
            self.assertEqual(
                [
                    i
                    for j in jobs.values()
                    if j["model"] == model and j["dataset"] == "BBH"
                    for i, t, b in m.batches(j, "full")
                ],
                list(range(6511)),
            )
        self.assertEqual({j["mode"] for j in jobs.values()}, {"greedy"})
        self.assertEqual({j["model"] for j in jobs.values()}, set(p.MODELS))
        card = {"host": "a12", "uuid": "new", "index": 1}
        first = next(iter(jobs))
        early = {k for k, j in jobs.items() if j["dataset"] != "BBH"}
        self.assertIsNone(
            legacy.choose(
                jobs, {first: dict(card, uuid="other")}, early - {first}, card, set()
            )
        )
        self.assertIn("BBH", legacy.choose(jobs, {}, early, card, set()))

    def test_launch(self):
        for model in p.MODELS:
            args = runner.command(model, "ar", 19002, 16, 3072)
            lc = runner.command(model, "loopcache", 19002, 16, 3072)
            self.assertEqual(
                lc,
                args
                + ["--speculative-algorithm", "LOOPCACHE", "--loopcache-method", "1"],
            )
        with self.assertRaises(ValueError):
            runner.command(m.HUG, "loopcache", 19002, 1, 4096)
        self.assertEqual(
            runner.bench.params(False, 2048, {2}),
            {
                "max_new_tokens": 2048,
                "ignore_eos": False,
                "no_stop_trim": True,
                "stop_token_ids": [2],
                "top_k": 1,
                "top_p": 1.0,
                "temperature": 0.0,
            },
        )

    def test_ticks(self):
        line = "LoopCache rid=a method=1 steps=5 emitted=2 accepted=1 verified=2 graph_steps=5 peak_batch=1"
        rows = [{"rid": "a", "output_ids": [3, 4, 5]}]
        self.assertEqual(runner.ticks(rows, line), (5, 1, 2))
        self.assertEqual(rows[0]["loopcache"]["gamma_per_tick"], 0.4)
        self.assertEqual(rows[0]["loopcache"]["depth_equivalent_gamma"], 1.6)
        self.assertEqual(rows[0]["loopcache"]["peak_batch"], 1)
        for bad in (
            line + "\n" + line,
            line.replace("peak_batch=1", "peak_batch=2"),
            line.replace("peak_batch=1", "peak_batch=0"),
            line.replace("method=1", "method=2"),
            line.replace("graph_steps=5", "graph_steps=4"),
            line.replace("emitted=2", "emitted=3"),
            line.replace("rid=a", "rid=x"),
        ):
            with self.assertRaises(ValueError):
                runner.ticks(rows, bad)
        with self.assertRaises(LookupError):
            runner.ticks(rows, "")

    def test_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp).resolve() / "a"
            b = Path(tmp).resolve() / "b"
            a.write_bytes(b"hello")
            p.copy_input(a, b, m.sha(a))
            self.assertFalse(a.samefile(b))
            b.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                p.copy_input(a, b, m.sha(a))

    def test_lease(self):
        card = {"host": "a13", "index": 2, "uuid": "GPU-abc"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "BASE", Path(tmp)),
            patch.object(p, "HOST", "a13"),
            patch.object(m.devices, "HOST", "a13"),
            patch.object(m.devices, "inventory", return_value=card) as inv,
        ):
            root = Path(tmp) / "new"
            state = Path(tmp) / "heartbeat-a13.json"
            m.save(
                state,
                {"runtime_sha": p.BASE_SHA, "active": {"2": {"key": "incumbent"}}},
            )
            with self.assertRaises(BlockingIOError), p.device(root, card):
                self.fail("method gap")
            inv.assert_not_called()
            m.once(Path(tmp) / "settled/incumbent.json", {})
            with p.device(root, card):
                inv.assert_called_once_with(2)
                p.owns(card)
                with (
                    self.assertRaises(FileExistsError),
                    m.devices.lease(p.shared_path(card)),
                ):
                    self.fail("old worker entered")
            with (
                m.devices.lease(p.shared_path(card)),
                self.assertRaises(BlockingIOError),
                p.device(root, card),
            ):
                self.fail("new worker entered")
            inv.side_effect = BlockingIOError("busy after lock")
            with self.assertRaises(BlockingIOError), p.device(root, card):
                self.fail("post admission")
            self.assertFalse(p.shared_path(card).exists())
            with self.assertRaises(ValueError):
                p.shared_path(dict(card, index=0))

    def test_gates_and_na(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(p, "BASE", Path(tmp)):
            root = Path(tmp) / "new"
            self.assertFalse(runner.gated(root))
            dest = runner.pass_file(root, m.O26)
            with runner.candidate(dest) as first, runner.candidate(dest) as second:
                self.assertTrue(first)
                self.assertFalse(second)
            (Path(tmp) / "main-summary.csv").write_text("")
            table = controller.comparison([])
            self.assertEqual(len(table), 190)
            self.assertEqual(sum(x["loopcache_status"] == "pending" for x in table), 38)
            self.assertEqual(
                sum(x["loopcache_status"] == "N/A (greedy-only)" for x in table), 38
            )


if __name__ == "__main__":
    unittest.main()
