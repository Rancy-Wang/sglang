"""No CUDA, subprocess launch or admission needed for state machine tests."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import queue_opt as q


class QueueTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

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
