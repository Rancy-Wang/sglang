import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path

from paper_monitor import occupied, reconcile
from paper_progress import SHA, progress_rows, validate


class PaperTests(unittest.TestCase):
    def test_samples(self):
        devices = {"0": "a", "1": "b", "2": "c", "3": "d"}
        self.assertEqual(
            occupied("# gpu pid\n0 - -\n1 99 G\n1 - -\n2 88 C", devices),
            {"b", "c", "d"},
        )
        self.assertEqual(occupied("", devices), set(devices.values()))
        with self.assertRaises(ValueError):
            occupied("N/A", devices)

    def test_only_own_leases(self):
        @contextmanager
        def lease(p):
            try:
                p.mkdir()
            except FileExistsError:
                yield False
                return
            try:
                yield True
            finally:
                p.rmdir()

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            foreign = root / "locks/b"
            foreign.mkdir(parents=True)
            held = {}
            reconcile({"a", "b"}, held, root, lease)
            self.assertEqual(list(held), ["a"])
            reconcile(set(), held, root, lease)
            self.assertTrue(foreign.exists())
            self.assertFalse((root / "locks/a").exists())

    def test_provenance(self):
        job = {"host": "a12", "uuid": "GPU-x", "datasets": ["HumanEval"], "batch": 1}
        row = {
            "host": "a12",
            "uuid": "GPU-x",
            "method": "ar",
            "dataset": "HumanEval",
            "output_ids": [[0]],
            "clock": "http-stream",
            "prefill_s": 0.2,
        }
        validate(row, job, "ar")
        for change in [
            {"host": "a13"},
            {"uuid": "GPU-y"},
            {"output_ids": []},
            {"prefill_s": None},
            {"clock": "engine"},
        ]:
            with self.assertRaises(ValueError):
                validate({**row, **change}, job, "ar")

    def test_tail_and_turns(self):
        c = {
            "batch": 8,
            "full_batches": 20,
            "tail_rows": 4,
            "turns": 1,
            "methods": "ar",
            "status": "running",
            "model": "O",
            "dataset": "HumanEval",
            "decoding_mode": "greedy",
            "host": "a12",
            "gpu_uuid": "GPU-x",
        }
        r = {
            "model": "O",
            "dataset": "HumanEval",
            "mode": "greedy",
            "host": "a12",
            "uuid": "GPU-x",
            "method": "ar",
            "sha": SHA,
            "clock": "http-stream",
            "requested_batch": 8,
            "batch": 8,
            "samples": 160,
            "cohort": "full",
        }
        t = dict(r, cohort="tail", batch=4, samples=4)
        self.assertEqual(
            next(iter(progress_rows(c, [r])))["status"], "full_complete_tail_pending"
        )
        c["status"] = "complete"
        self.assertEqual(
            [p["status"] for p in progress_rows(c, [r, t])], ["method_complete"] * 2
        )
        for rows in [
            [r],
            [r, r],
            [t],
            [r, dict(t, host="a13")],
            [r, dict(t, samples=3)],
        ]:
            with self.assertRaises(ValueError):
                list(progress_rows(c, rows))
        c.update(dataset="MT-Bench", batch=1, full_batches=80, tail_rows=0, turns=2)
        turns = dict(r, dataset="MT-Bench", batch=1, requested_batch=1)
        self.assertEqual(len(list(progress_rows(c, [turns]))), 1)
        with self.assertRaises(ValueError):
            list(progress_rows(c, [dict(turns, samples=80)]))


if __name__ == "__main__":
    unittest.main()
