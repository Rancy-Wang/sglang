import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dispatch
import safety
from campaign import MODELS, jobs, key
from watch_claims import A10_CARDS, approved_device


class A10(unittest.TestCase):
    def test_compiler_environment(self):
        with patch.object(safety, "HOST", "a10"):
            env = safety.fast_env(A10_CARDS[0])
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], A10_CARDS[0])
            self.assertTrue(
                env["PATH"].split(":")[1].endswith("tp2-20261106/environment/venv/bin")
            )
            self.assertTrue(env["TRITON_CACHE_DIR"].endswith("/triton/a10"))
            with self.assertRaises(RuntimeError):
                safety.fast_env("GPU-other")

    def test_local_proof_only(self):
        devices = {
            u: {"index": i} for i, u in enumerate([*A10_CARDS, "x", "y", "z", "w"])
        }
        state = {"host": "a10", "time": 101.1, "gpus": devices, "idle": list(A10_CARDS)}
        self.assertTrue(dispatch.poll_valid("a10", [state], 10, 102))
        self.assertFalse(dispatch.poll_valid("a12", [state], 10, 102))
        self.assertFalse(dispatch.poll_valid("a10", [state], 10, 110))
        self.assertFalse(dispatch.poll_valid("a10", [dict(state, idle=["x"])], 10, 102))
        self.assertFalse(approved_device("a10", "GPU-other"))
        self.assertFalse(approved_device("a11", A10_CARDS[0]))
        self.assertTrue(approved_device("a10", A10_CARDS[0]))

    def test_all_four_vetoes_and_excluded_devices(self):
        devices = [*A10_CARDS, *[f"GPU-other{i}" for i in range(4)]]

        def query(*args):
            if "pmon" in args:
                return "\n".join(f"{i} - -" for i in range(8)) + "\n3 91 G"
            if args[1].startswith("--query-compute-apps"):
                return f"{devices[2]},6,2"
            return "\n".join(
                f"{i},{u},{33 if i == 0 else 0},{int(i == 1)}"
                for i, u in enumerate(devices)
            )

        with (
            patch.object(safety, "HOST", "a10"),
            patch.object(safety, "command", side_effect=query),
        ):
            self.assertEqual(safety.inventory()["idle"], [])

    def test_short_jobs_and_original_affinity(self):
        with tempfile.TemporaryDirectory() as d, patch.object(dispatch, "HOST", "a10"):
            path = Path(d)
            plan = jobs(True)
            first = [dispatch.ordered_plan(path, plan, u)[0] for u in A10_CARDS]
            self.assertEqual({r["model"] for r in first}, set(MODELS[1:]))
            self.assertEqual(len(set(map(key, first))), 4)
            self.assertTrue(all(r["datasets"] == ["AIME25"] for r in first))
            bound = path / key(plan[-1])
            bound.mkdir()
            (bound / "binding.json").write_text('{"host":"a13","uuid":"GPU-y"}')
            self.assertFalse(dispatch.eligible(path, plan[-1], A10_CARDS[0]))
            self.assertEqual(
                dispatch.ordered_plan(path, plan, A10_CARDS[0])[0], plan[-1]
            )
            with self.assertRaises(RuntimeError):
                dispatch.launch(path, {}, plan, "GPU-unapproved")
