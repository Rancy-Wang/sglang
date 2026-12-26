"""No CUDA, subprocess launch or admission needed for state machine tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import queue_opt as q
import report


class QueueTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_only_server_and_cuda_gate_see_the_admitted_uuid(self):
        uuid = "GPU-70859fd0-1839-71a2-2ad4-76f495f0d055"
        with patch.dict(q.os.environ, CUDA_VISIBLE_DEVICES="0,1", PYTHONPATH="/pinned"):
            client = q.client_env("2", uuid)
            self.assertEqual(client["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(client["OPT4_GPU_UUID"], uuid)
            self.assertEqual(client["GPU_INDEX"], "2")
            with patch.dict(q.os.environ, client, clear=True):
                for flags in ({}, {"SGLANG_LCSH_P0_PIVOT": "1"}):
                    server = q.gpu_env(uuid, **flags)
                    self.assertEqual(server["CUDA_VISIBLE_DEVICES"], uuid)
                    self.assertEqual(server["PYTHONPATH"], "/pinned")
                    self.assertEqual({k: server[k] for k in flags}, flags)
                self.assertEqual(q.os.environ["CUDA_VISIBLE_DEVICES"], "")
                for bad in ("", "0", uuid + ",1"):
                    with self.assertRaises(ValueError):
                        q.gpu_env(bad)

    def test_dory_only_and_other_round_reservation(self):
        root = self.root / "r7"
        root.mkdir()
        deps = q.tasks(root, "abc", ("dory",))
        self.assertEqual(deps, [q.CUDA, "opt-dory-checkAR-8"])
        for dep in deps:
            (root / dep).mkdir()
            q.save(root / dep / "pass.json", dict(sha="abc"))
        jobs = q.tasks(root, "abc", ("dory",))
        self.assertEqual(jobs[2], "opt-dory-checkV3-8")
        self.assertFalse(any("ouro26" in job for job in jobs))
        old = self.root / "r6/opt-ouro26-greedy-1"
        (old / ".active").mkdir(parents=True)
        q.save(old / "admission.json", dict(uuid="protected"))
        self.assertEqual(q.reserved(root), {"protected"})
        (old / ".active").rmdir()
        self.assertEqual(q.reserved(root), set())

    def test_schedule(self):
        jobs = q.tasks(self.root, "abc")
        self.assertEqual(len(jobs), 3)
        self.assertIn(q.CUDA, jobs)
        for n in (3, 13):
            self.assertEqual(len(jobs), n)
            for job in jobs:
                folder = self.root / job
                folder.mkdir(exist_ok=True)
                q.save(folder / "pass.json", dict(sha="abc"))
            jobs = q.tasks(self.root, "abc")
        self.assertEqual(len(jobs), 33)
        self.assertEqual(len(set(jobs)), 33)
        with self.assertRaises(AssertionError):
            q.tasks(self.root, "wrong")

    def test_do_not_promote_a_greedy_difference(self):
        for task in [q.CUDA, *[f"opt-ouro26-check{v}-8" for v in q.VERSIONS]]:
            folder = self.root / task
            folder.mkdir()
            if "checkLCS" in task:
                q.save(folder / "different.json", dict(sha="abc", nucleus_exact=63))
                q.save(folder / "exit.json", dict(returncode=2))
            else:
                q.save(folder / "pass.json", dict(sha="abc"))
        jobs = q.tasks(self.root, "abc")
        self.assertFalse((self.root / "opt-ouro26-gate-8" / "pass.json").exists())
        self.assertEqual(report.gate(self.root, "ouro26", "greedy", "LCS"), "different")
        self.assertEqual(report.gate(self.root, "ouro26", "sampling", "LCS"), "passed")
        self.assertIn("opt-ouro26-greedy-16", jobs)
        self.assertNotIn("opt-dory-sampling-16", jobs)

    def test_lease_and_resume(self):
        job = "opt-dory-sampling-16"
        for uuid, keep in [("x", False), ("x", True), ("y", False)]:
            info = dict(host="a13", uuid=uuid, sha="abc")
            path = q.acquire(self.root, job, info)
            self.assertIsNotNone(path)
            self.assertIsNone(q.acquire(self.root, job, info))
            self.assertEqual(q.status(path), "active")
            item = path / "AR" / "batch-000.json"
            self.assertEqual(item.exists(), keep)
            item.parent.mkdir(exist_ok=True)
            q.save(item, {})
            q.save(path / "exit.json", dict(returncode=q.RETRY))
            (path / ".active").rmdir()
            self.assertEqual(q.status(path), "retry")
        q.save(path / "exit.json", dict(returncode=1))
        self.assertEqual(q.status(path), "failed")
        self.assertEqual(q.ordered(self.root, [job], "x"), [])
        self.assertIsNone(q.acquire(self.root, job, info))


if __name__ == "__main__":
    unittest.main()
