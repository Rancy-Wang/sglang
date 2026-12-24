"""Offline checks for the Dory Stage 2 paired queue."""

import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import controller
import protocol as p
import runner


class QueueTest(unittest.TestCase):
    def test_exact_kernel_selection(self):
        from tile_probe import LAYOUTS, winner

        rows = [
            {
                "batch": b,
                "layouts": {k: {"ms": 1.0, "identical": True} for k in LAYOUTS},
            }
            for b in (1, 16)
        ]
        self.assertIsNone(winner(rows))
        rows[1]["layouts"]["16x4"]["ms"] = 0.3
        self.assertEqual(winner(rows), "16x4")
        rows[0]["layouts"]["16x4"]["identical"] = False
        self.assertIsNone(winner(rows))
        rows[1]["layouts"]["32x4"]["ms"] = 0.5
        self.assertEqual(winner(rows), "32x4")

    def test_ordered_probe(self):
        def http(url, route, data):
            self.assertEqual(route, "/generate")
            events = []
            for n in (1, 2):
                for i in (1, 0):
                    meta = {
                        "id": data["rid"][i],
                        "completion_tokens": n,
                        "prompt_tokens": 1,
                        "num_retractions": 0,
                        "finish_reason": {"type": "length"} if n == 2 else None,
                    }
                    part = {"index": i, "meta_info": meta, "output_ids": [i]}
                    events.append("data: " + json.dumps(part))
            return io.BytesIO(("\n".join(events) + "\ndata: [DONE]\n").encode())

        with patch.object(runner.bench, "http", http):
            from unittest.mock import Mock

            probe = runner.ordered_probe(
                "unused", [[1], [2]], 2, Mock(), io.StringIO(), "ar"
            )
        self.assertEqual(probe["output_ids"], [[0, 0], [1, 1]])
        self.assertEqual(probe["num_retractions"], 0)

    def test_scope_and_totals(self):
        self.assertEqual(
            {h: list(c) for h, c in p.CARDS.items()},
            {
                "a10": list(range(1, 8)),
                "a11": list(range(8)),
                "a12": list(range(8)),
                "a13": list(range(1, 8)),
            },
        )
        jobs = p.matrix()
        self.assertEqual(len(jobs), 60)
        self.assertEqual(len({j["group"] for j in jobs.values()}), 30)
        self.assertEqual(sum(len(j["segments"]) for j in jobs.values()), 68)
        self.assertEqual(sum(1 for j in jobs.values() if "tail" in j["segments"]), 8)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            controller.export(root)
            state = p.read(root / "status.json")
            self.assertEqual(state["expected_method_segments"], 114)
            self.assertEqual(state["physical_points"], {"queued": 204})
            with self.assertRaises(ValueError):
                p.bind(root, next(iter(jobs.values())), {"host": "a13", "index": 0})
            with self.assertRaises(ValueError):
                p.bind(root, next(iter(jobs.values())), {"host": "a10", "index": 0})
            p.m.once(root / "manifest.json", {})
            for j, host, index in zip(
                list(jobs.values())[-2:], ["a10", "a11"], [7, 0], strict=True
            ):
                card = {"host": host, "index": index, "uuid": "GPU-" + host}
                p.m.once(
                    root / "bindings" / (j["key"] + ".json"), p.bind(root, j, card)
                )
            controller.export(root)
            self.assertEqual(
                p.read(root / "status.json")["bound_units_by_host"],
                {"a10": 1, "a11": 1},
            )

    def test_busy_after_parent_restart(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(p, "BASE", Path(d)),
            patch.object(p, "HOST", "a12"),
        ):
            p.m.once(
                Path(d) / "bindings/demo.json",
                {"index": 3, "host": "a12", "runtime_sha": p.BASE_SHA},
            )
            with patch.object(
                p.legacy.subprocess,
                "check_output",
                return_value=f"111 111 python -u {p.PRIMARY} worker demo\n222 222 python -u {p.HERE}/runner.py 2 GPU-2\n",
            ) as ps:
                self.assertEqual(p.detached_workers(), {3: {"pid": 111, "key": "demo"}})
                self.assertEqual(
                    p.legacy.workers(p.BASE, p.HOST)[1],
                    {2: {"pid": 222, "uuid": "GPU-2"}},
                )
                ps.return_value = f"111 111 python -u {p.m.HERE}/measure2k.py worker demo\n222 222 python -u {p.REPO / p.HERE.relative_to(p.m.DRIVER)}/runner.py 3 GPU-3\n"
                with self.assertRaises(ValueError):
                    p.legacy.workers(p.BASE, p.HOST)

    def test_guard_fork_is_not_another_worker(self):
        prior = p.m.HOME / "repo/sglang-2k-driver-d9bf2276ec"
        main = prior / p.m.HERE.relative_to(p.m.DRIVER) / "measure2k.py"
        runner_path = prior / p.HERE.relative_to(p.m.DRIVER) / "runner.py"
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            p.m.once(
                root / "bindings/demo.json",
                {"host": "a10", "index": 1, "runtime_sha": p.BASE_SHA},
            )
            lines = (
                f"111 111 python -u {main} worker demo\n"
                f"333 111 python -u {main} worker demo\n"
                f"444 222 python -u {runner_path} 7 GPU-test\n"
                f"222 222 python -u {runner_path} 7 GPU-test\n"
            )
            with patch.object(
                p.legacy.subprocess, "check_output", return_value=lines
            ) as ps:
                primary, dory = p.legacy.workers(root, "a10")
                self.assertEqual(ps.call_args.args[0][-1], "pid=,sid=,args=")
                self.assertEqual(primary, {1: {"pid": 111, "key": "demo"}})
                self.assertEqual(dory, {7: {"pid": 222, "uuid": "GPU-test"}})
                ps.return_value += f"555 555 python -u {runner_path} 7 GPU-test\n"
                with self.assertRaises(ValueError):
                    p.legacy.workers(root, "a10")

    def test_same_device_resume_and_priority(self):
        card = {"host": "a12", "index": 3, "uuid": "GPU-test"}
        jobs = {"a": {"dataset": "AIME25"}, "b": {"dataset": "BBH"}}
        self.assertEqual(runner.choose(jobs, {}, set(), card, set()), "a")
        self.assertEqual(runner.choose(jobs, {"a": card}, set(), card, set()), "a")
        self.assertEqual(
            runner.choose(
                jobs, {"a": card}, set(), dict(card, uuid="GPU-other"), set()
            ),
            "b",
        )
        self.assertIsNone(
            runner.choose(
                jobs, {"a": card, "b": card}, set(), dict(card, host="a13"), set()
            )
        )

    def test_verify_tile_requires_identical_outputs_and_faster_rates(self):
        base = {
            "input_ids": [[1]],
            "sampling_params": {},
            "output_ids": [[3]],
            "stop_reasons": ["length"],
            "whole_decode_tok_s": 50.0,
            "live_B_tok_s": 60.0,
        }
        trial = dict(base, whole_decode_tok_s=55.0, live_B_tok_s=70.0)
        self.assertTrue(runner.prefer_narrow(base, trial))
        self.assertFalse(runner.prefer_narrow(base, dict(trial, output_ids=[[4]])))
        self.assertFalse(runner.prefer_narrow(base, dict(trial, live_B_tok_s=59.0)))
        with self.assertRaises(ValueError):
            runner.prefer_narrow(base, dict(trial, input_ids=[[2]]))


if __name__ == "__main__":
    unittest.main()
