"""Dry-run, refusal and exact cutover on an isolated fixture."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import handover as h

m = h.m


class Handover(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.root = root
        self.env = {"runtime_sha": "rev"}
        self.jobs = h.p.matrix()
        for mock in (
            patch.object(h.p.d, "BASE", root / "base"),
            patch.object(h.p, "manifest", return_value={"jobs": self.jobs}),
        ):
            mock.start()
            self.addCleanup(mock.stop)
        m.once(root / "manifest.json", self.env)
        self.keys = list(self.jobs)[:11]
        active = {}
        for i, k in enumerate(self.keys):
            card = h.p.binding(
                root,
                self.jobs[k],
                {"host": "a11", "index": i % 8, "uuid": f"GPU-{i % 8}"},
            )
            m.once(root / "bindings" / (k + ".json"), card)
            if i >= 8:
                m.once(root / "settled" / (k + ".json"), {"binding": card})
                continue
            log = root / "controllers" / f"a11-{h.STOPPED['a11']}" / f"gpu{i}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            log.write_text("KeyboardInterrupt\n")
            pid = h.OLD_WORKERS[i]
            active[str(i)] = {"uuid": card["uuid"], "pid": pid, "log": str(log)}
            method = "loopcache" if i < 5 else "ar"
            svc = root / "services" / k / "full" / method / "run"
            m.once(
                root / "current" / (k + ".json"),
                {"service": str(svc), "segment": "full", "method": method},
            )
            m.once(
                svc / "preflight.json",
                dict(card, pid=pid, revision=card["runtime_sha"]),
            )
            m.once(svc / "exit.json", {"rc": 0})
            m.once(
                root / "jobs" / k / "full" / "ar" / "raw" / "batch.json",
                {"binding": card},
            )
            if i < 5:
                m.once(
                    root / "points" / (k + ".full.ar.json"),
                    dict(card, status="complete"),
                )
        for host, pid in h.STOPPED.items():
            m.once(
                root / f"heartbeat-{host}.json",
                dict(
                    self.env,
                    host=host,
                    pid=pid,
                    time=1,
                    active=active if host == "a11" else {},
                ),
            )

    def test_exact_release(self):
        r = self.root
        with patch("builtins.print"):
            h.transfer(r, self.env, False)
            self.assertEqual(len(list((r / "bindings").glob("*.json"))), 11)
            h.transfer(r, self.env, True)
        dest = r / "incidents" / f"a11-{h.STOPPED['a11']}"
        self.assertEqual(
            {x.stem for x in (r / "bindings").glob("*.json")}, set(self.keys[8:])
        )
        self.assertEqual(len(list((dest / "attempts").glob("*/hashes.json"))), 8)
        self.assertEqual(len(list((dest / "interrupted").glob("*/*.full.ar.json"))), 5)
        self.assertFalse(list((r / "points").glob("*.json")))

    def test_refuse_active_and_rollback(self):
        r = self.root
        lock = r / "locks" / "GPU-0"
        lock.mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "lease"):
            h.transfer(r, self.env, True)
        lock.rmdir()
        with h.exclusive(r / "locks" / "a11.lock"), self.assertRaises(BlockingIOError):
            h.transfer(r, self.env, True)
        card = h.read(r / "bindings" / (self.keys[0] + ".json"))
        point = next((r / "points").glob(self.keys[0] + ".*"))
        with self.assertRaisesRegex(ValueError, "hash drift"):
            h.move_attempt(
                r,
                card,
                r / "rollback",
                {"full/ar/raw/batch.json": "bad"},
                {point.name: m.sha(point)},
            )
        self.assertTrue(point.exists())
        self.assertEqual(h.read(r / "bindings" / (self.keys[0] + ".json")), card)
        self.assertTrue((r / "jobs" / self.keys[0]).exists())


if __name__ == "__main__":
    unittest.main()
