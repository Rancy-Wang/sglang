"""Offline checks of event pairing with a mock CUDA frontend."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch


class TestHooks(unittest.TestCase):
    def test_pairs(self):
        spec = importlib.util.spec_from_file_location(
            "audit_hooks", Path(__file__).parent / "hooks/sitecustomize.py"
        )
        observer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(observer)
        callbacks = {}
        records = []

        def noop(*args):
            pass

        def event(**kwargs):
            return NS(record=lambda: records.append(1))

        observer.m = NS(
            events=NS(PY_START=1, PY_RETURN=2, LINE=4),
            use_tool_id=noop,
            register_callback=lambda _id, key, cb: callbacks.update({key: cb}),
            set_local_events=noop,
        )
        fake = NS(
            __file__="fake",
            __name__="mock.dory",
            DoryLogitsProcessor=NS(_compute_lm_head=noop),
        )
        with patch.dict(sys.modules, {"torch": NS(cuda=NS(Event=event))}):
            observer.instrument(fake)
        observer.graph = NS(timing=NS(events={}))
        observer.hooks[None] = "publish"
        callbacks[2](None, None, None)
        self.assertEqual(observer.graph.timing.events, {})
        callbacks[4](None, 1404)
        callbacks[4](None, 1404)
        callbacks[2](None, None, None)
        callbacks[2](None, None, None)
        self.assertEqual(len(records), 2)
        self.assertEqual(set(observer.graph.timing.events), {"proposal_write"})
        self.assertEqual(
            set(observer.marks), {("proposal_write", True), ("proposal_write", False)}
        )

    def test_reachable(self):
        from summarize import trace

        cases = [
            ["r", 0, 1, 3, 1, 3, 2, 1, [1, 0, 1, 0.75, 0, 0.1, 0.5, 0.7, 0.5]],
            ["r", 1, 3, 1, 2, 3, 3, 2, [0, -1, 0, 0.5, 1, 0, 0.5, 0.7, 0.6]],
        ]
        res = []
        slots = []
        trace({"mode": "sampling", "probe": "detail"}, cases, res, slots)
        self.assertEqual(res[0]["al"], 2.5)
        self.assertEqual(res[0]["head_accept_per_cycle"], 1)
        self.assertEqual(res[0]["tail_accept_per_cycle"], 0.5)
        third = next(r for r in slots if r["position"] == "absolute" and r["slot"] == 3)
        self.assertEqual(
            (third["offered"], third["reached"], third["p0_given_reached"]), (2, 1, 1)
        )

    def test_merge_cycle(self):
        from summarize import phases

        base = {"model": "dory", "method": "lcs", "b": 1}
        usage = [
            {
                "graph": "R32CycleGraph",
                "phase": n,
                "active_rows": 1,
                "batch": 1,
                "ms": {"model": 1.5, "replay": 2.0},
            }
            for n in range(4)
        ]
        cycle = (
            [],
            usage,
            [["rid", 1, None, None, 0, 0, 1, 0, []]],
            {"bs": 1, "total_ms": 9},
        )
        table = []
        result = phases(base, [cycle], table, {})
        self.assertEqual(result["model_ms"], 6)
        self.assertEqual(result["gpu_total"], 8)
        self.assertEqual(result["steady_cycles"], 1)
        self.assertTrue(all(row["model"] == "dory" for row in [result, *table]))


if __name__ == "__main__":
    unittest.main()
