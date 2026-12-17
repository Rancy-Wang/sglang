import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dispatch
import safety
import watch_claims
from campaign import MODELS, jobs, key
from watch_claims import A10_CARDS, approved_device, local_device


class A10(unittest.TestCase):
    def test_telemetry_merges_only_fresh_disjoint_polls(self):
        import paper_follow as follow
        from prompts import save

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(follow, "PAPER", Path(d)),
            patch.object(follow, "PAPER_HOSTS", ("a10",)),
        ):
            root = Path(d)
            devices = {
                u: dict(index=i, memory=4, util=0) for i, u in enumerate(A10_CARDS)
            }
            for target, suffix, pool in (
                (root, "", A10_CARDS[:4]),
                (root / "extra-a10", "extra-", A10_CARDS[4:]),
            ):
                (target / "watch-a10").mkdir(parents=True)
                save(target / "last-a10", {})
                save(
                    target / "polls/0/10-a10-paired.json",
                    [dict(time=101.0, host="a10", gpus=devices, idle=pool)],
                )
                save(
                    root / f"pmon-{suffix}a10.json",
                    dict(time=101.0, host="a10", blocked=[pool[1]], error=""),
                )
                for role, text in (
                    ("controller", "10 poll\ndispatch 10\n"),
                    ("guard", "contested x\n"),
                    ("reap", ""),
                ):
                    (root / f"{role}-{suffix}a10.log").write_text(text)
            sample = follow.telemetry(102.0)["hosts"]["a10"]
            self.assertEqual(
                (sample["idle"], sample["dispatch"], sample["yield"]), (6, 2, 2)
            )
            with self.assertRaises(ValueError):
                follow.telemetry(117.0)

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

    def test_quick_pin_survives_v1_handoff(self):
        from prompts import save

        plan = jobs(True)
        job = next(j for j in plan if dispatch.split_group(j))
        name, uuid = key(job), "GPU-original"
        with tempfile.TemporaryDirectory() as d, patch.object(dispatch, "HOST", "a13"):
            root = Path(d)
            source, extra = root / name, root / dispatch.SEGMENT / name
            save(root / "quick" / (uuid + ".json"), dict(group=name, uuid=uuid))
            save(source / "binding.json", dict(host="a13", uuid=uuid))
            save(source / "result.json", {})
            self.assertEqual(dispatch.fresh_plan(root, plan, uuid), [job])
            save(extra / "full/dflash2/done.json", dict(ok=True))
            self.assertEqual(dispatch.fresh_plan(root, plan, uuid), [job])
            with patch.object(dispatch, "HOST", "a12"):
                self.assertEqual(dispatch.fresh_plan(root, plan, uuid), [])
            save(root / "quick/GPU-other.json", dict(group=name, uuid=uuid))
            self.assertEqual(dispatch.fresh_plan(root, plan, "GPU-other"), [])
            for parent in (root, extra.parent):
                with dispatch.lease(parent / "locks" / name):
                    self.assertEqual(dispatch.fresh_plan(root, plan, uuid), [])
            for marker in (
                source / "failed.json",
                extra / "failed.json",
                extra.parent / "pause",
            ):
                save(marker, {})
                self.assertEqual(dispatch.fresh_plan(root, plan, uuid), [])
                marker.unlink()
            save(extra / "result.json", {})
            pending = dispatch.fresh_plan(root, plan, uuid)
            self.assertTrue(pending)
            self.assertNotIn(job, pending)

    def test_resume_bound_ouro14_only_after_complete_pin(self):
        import os
        from prompts import save
        from watch_claims import SHA

        env = {"sha": SHA}
        uuid = "GPU-original"
        plan = jobs(True)
        job = next(j for j in plan if dispatch.split_group(j))
        old = plan[-1]
        with (
            tempfile.TemporaryDirectory() as d,
            patch.dict(os.environ, LOOPSPEC_QUICK="1"),
            patch.object(dispatch, "HOST", "a13"),
            patch.object(dispatch, "guards_live", return_value=True) as guard,
            patch.object(dispatch.subprocess, "Popen") as launch,
        ):
            root = Path(d).resolve()
            for host in dispatch.PAIR:
                save(root / ("watch-" + host) / "env.json", env)
            folder = root / key(job)
            sub = folder / "full"
            binding = dict(dispatch.base_spec(job), env=env, host="a13", uuid=uuid)
            save(folder / "binding.json", binding)
            save(sub / "cases.json", [{}])
            save(
                sub / "job.json",
                dict(
                    binding,
                    requested_batch=1,
                    input_sha256=dispatch.digest((sub / "cases.json").read_bytes()),
                ),
            )
            pin = root / "quick" / (uuid + ".json")
            original = dict(group=key(old), uuid=uuid, time=1)
            save(pin, original)

            def queue():
                dispatch.queue_bound_ouro14(root, env, key(job))

            with self.assertRaises(RuntimeError):
                queue()
            prev = root / key(old)
            proof = dict(old, host="a13", uuid=uuid, env=env)
            for j in plan:
                if j != job:
                    save(
                        root / key(j) / "binding.json",
                        dict(dispatch.base_spec(j), host="a13", uuid=uuid, env=env),
                    )
            with self.assertRaises(RuntimeError):
                queue()
            save(
                prev / "result.json",
                dict(binding=dict(proof, uuid="GPU-wrong"), issues=[]),
            )
            with self.assertRaises(RuntimeError):
                queue()
            save(prev / "result.json", dict(binding=proof, issues=[]))
            with (
                dispatch.lease(root / "locks" / key(job)),
                self.assertRaises(RuntimeError),
            ):
                queue()
            guard.return_value = False
            with self.assertRaises(RuntimeError):
                queue()
            guard.return_value = True
            for filename in ("failed.json", "result.json"):
                save(folder / filename, {})
                with self.assertRaises(RuntimeError):
                    queue()
                (folder / filename).unlink()
            self.assertEqual(dispatch.read(pin), original)
            queue()
            first = pin.read_bytes()
            queue()
            self.assertEqual(pin.read_bytes(), first)
            self.assertEqual(
                dispatch.read(next((pin.parent / "previous").glob("*.json"))), original
            )
            self.assertEqual(dispatch.fresh_plan(root, plan, uuid), [job])
            self.assertEqual(dispatch.fresh_plan(root, plan, "GPU-wrong"), [])
            self.assertEqual(dispatch.read(folder / "binding.json"), binding)
            launch.assert_not_called()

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
        devices = {u: {"index": i} for i, u in enumerate(A10_CARDS)}
        state = {
            "host": "a10",
            "time": 101.1,
            "gpus": devices,
            "idle": list(A10_CARDS[:4]),
        }
        self.assertTrue(dispatch.poll_valid("a10", [state], 10, 102))
        self.assertFalse(dispatch.poll_valid("a12", [state], 10, 102))
        self.assertFalse(dispatch.poll_valid("a10", [state], 10, 110))
        self.assertFalse(dispatch.poll_valid("a10", [dict(state, idle=["x"])], 10, 102))
        self.assertFalse(approved_device("a10", "GPU-other"))
        self.assertFalse(approved_device("a11", A10_CARDS[0]))
        self.assertTrue(approved_device("a10", A10_CARDS[0]))
        self.assertFalse(
            dispatch.poll_valid("a10", [dict(state, idle=[A10_CARDS[4]])], 10, 102)
        )
        with patch.object(watch_claims, "A10_EXTRA", True):
            new = dict(state, idle=list(A10_CARDS[4:]))
            self.assertTrue(dispatch.poll_valid("a10", [new], 10, 102))
            self.assertFalse(dispatch.poll_valid("a10", [state], 10, 102))
            devices[A10_CARDS[6]]["index"] = 7
            self.assertFalse(dispatch.poll_valid("a10", [new], 10, 102))

    def test_extra_guard_and_lease_scope(self):
        from prompts import save

        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(watch_claims, "A10_EXTRA", True),
            patch.object(dispatch, "A10_EXTRA", True),
            patch.object(dispatch, "HOST", "a10"),
        ):
            base = Path(folder)
            self.assertEqual(dispatch.poll_root(base), base / "extra-a10")
            self.assertEqual(
                [u for u in A10_CARDS if local_device("a10", u)], list(A10_CARDS[4:])
            )
            self.assertTrue(all(approved_device("a10", u) for u in A10_CARDS))
            with self.assertRaises(RuntimeError):
                dispatch.launch(base, {}, [], A10_CARDS[1])
            (base / "pmon-extra-a10.pid").write_text("12")
            self.assertFalse(dispatch.extra_ready(base, {"pid": 12}))
            with patch.object(dispatch, "guards_live", return_value=True) as live:
                self.assertTrue(dispatch.extra_ready(base, {"pid": 12}))
                self.assertFalse(dispatch.extra_ready(base, {"pid": 11}))
                self.assertEqual(live.call_count, 2)
            plan = jobs(True)
            save(
                base / key(plan[-1]) / "binding.json",
                dict(host="a10", uuid=A10_CARDS[2]),
            )
            self.assertFalse(dispatch.eligible(base, plan[-1], A10_CARDS[5]))

    def test_extra_poll_with_veto_and_stale_monitor(self):
        from prompts import save

        gpu = A10_CARDS[6]
        state = dict(
            host="a10",
            time=101.0,
            gpus={u: dict(index=i) for i, u in enumerate(A10_CARDS)},
            idle=list(A10_CARDS),
        )
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(watch_claims, "A10_EXTRA", True),
            patch.object(dispatch, "A10_EXTRA", True),
            patch.object(dispatch, "HOST", "a10"),
            patch.object(dispatch, "inventory", side_effect=lambda: dict(state)),
            patch.object(dispatch.time, "time", return_value=102.0),
            patch.object(dispatch, "extra_ready", return_value=True),
        ):
            base = Path(folder)
            check = base / "pmon-extra-a10.json"
            save(check, dict(host="a10", time=92.0, blocked=[], error=""))
            self.assertIsNone(dispatch.paired(base, 10))
            save(check, dict(host="a10", time=101.0, blocked=[gpu], error=""))
            self.assertEqual(
                dispatch.paired(base, 10)["idle"],
                [u for u in A10_CARDS[4:] if u != gpu],
            )
            self.assertFalse((base / "last-a10").exists())
            self.assertFalse((base / "polls").exists())

    def test_all_four_vetoes_and_excluded_devices(self):
        devices = list(A10_CARDS)

        def query(*args):
            if "pmon" in args:
                return "\n".join(f"{i} - -" for i in range(8)) + "\n3 91 G\n7 95 G"
            if args[1].startswith("--query-compute-apps"):
                return f"{devices[2]},6,2\n{devices[6]},7,2"
            return "\n".join(
                f"{i},{u},{33 if i % 4 == 0 else 0},{int(i % 4 == 1)}"
                for i, u in enumerate(devices)
            )

        with (
            patch.object(safety, "HOST", "a10"),
            patch.object(safety, "command", side_effect=query),
        ):
            self.assertEqual(safety.inventory()["idle"], [])
        with (
            patch.object(safety, "HOST", "a10"),
            patch.object(
                safety,
                "command",
                side_effect=[
                    "\n".join(
                        f"{i},{u if i != 4 else 'GPU-other'},4,0"
                        for i, u in enumerate(devices)
                    ),
                    "",
                    "\n".join(f"{i} - -" for i in range(7)),
                ],
            ),
        ):
            self.assertEqual(safety.inventory()["idle"], devices[:4] + devices[5:7])

    def test_short_jobs_and_original_affinity(self):
        with tempfile.TemporaryDirectory() as d, patch.object(dispatch, "HOST", "a10"):
            path = Path(d)
            plan = jobs(True)
            first = [dispatch.ordered_plan(path, plan, u)[0] for u in A10_CARDS]
            self.assertEqual({r["model"] for r in first[:4]}, set(MODELS[1:]))
            self.assertEqual(len(set(map(key, first[:4]))), 4)
            self.assertEqual(len(set(map(key, first))), 8)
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
