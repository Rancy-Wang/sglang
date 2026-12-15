import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dispatch
import safety
from campaign import MODELS, jobs, key
from watch_claims import A10_CARDS, approved_device


class A10(unittest.TestCase):
    def test_quick_proof_and_path_match(self):
        from prompts import save
        from watch_claims import SHA

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(safety, "HOST", "a13"),
            patch.dict(safety.os.environ, {"LOOPSPEC_QUICK": "1"}),
            patch.object(safety, "PAPER", Path(d)),
        ):
            base = Path(d) / SHA
            env = dict(sha=SHA, python="frozen", sglang="/exact")
            save(base / "approval.json", dict(env=env))
            save(base / "watch-a13" / "env.json", env)
            save(base / "quick" / "last-a13", {})
            self.assertEqual(safety.quick_environment(base, env), env)
            with self.assertRaises(RuntimeError):
                safety.quick_environment(base, dict(env, sglang="/other"))
            with patch.object(safety, "HOST", "a10"):
                self.assertIsNone(safety.quick_environment(base, env))
            with (
                patch.object(
                    safety,
                    "command",
                    side_effect=[
                        "loopspec-test",
                        "",
                        "git@github.com:Rancy-Wang/sglang.git",
                    ],
                ),
                patch.object(
                    safety.subprocess, "check_output", return_value="/other"
                ) as probe,
            ):
                with self.assertRaises(RuntimeError):
                    safety.identity(verified=env)
                self.assertIn("find_spec", probe.call_args.args[0][-1])

    def test_fresh_pair_required(self):
        def poll(host, t):
            return dict(host=host, time=t, gpus=dict.fromkeys(range(8)))

        a, b = poll("a12", 20.1), poll("a13", 20.5)
        self.assertTrue(dispatch.fresh_pair([a, b], 10, 21))
        for states, now in (
            ([a, b], 25),
            ([a], 21),
            ([a, a], 21),
            ([a, poll("a13", 19.9)], 21),
            ([a, dict(b, gpus={})], 21),
        ):
            self.assertFalse(dispatch.fresh_pair(states, 10, now))

    def test_a13_one_unstarted_group_per_card(self):
        from prompts import save

        with tempfile.TemporaryDirectory() as d, patch.object(dispatch, "HOST", "a13"):
            root = Path(d)
            plan = jobs(True)
            old = plan[0]
            save(root / key(old) / "binding.json", dict(host="a13", uuid="GPU-a"))
            pending = dispatch.fresh_plan(root, plan, "GPU-a")
            self.assertNotIn(old, pending)
            new = pending[0]
            save(root / "quick" / "GPU-a.json", dict(group=key(new)))
            save(root / key(new) / "binding.json", dict(host="a13", uuid="GPU-a"))
            self.assertEqual(dispatch.fresh_plan(root, plan, "GPU-a"), [new])
            self.assertNotIn(new, dispatch.fresh_plan(root, plan, "GPU-b"))
            save(root / key(new) / "failed.json", {})
            self.assertEqual(dispatch.fresh_plan(root, plan, "GPU-a"), [])
            save(root / key(new) / "result.json", {})
            self.assertEqual(dispatch.fresh_plan(root, plan, "GPU-a"), pending[1:])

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
