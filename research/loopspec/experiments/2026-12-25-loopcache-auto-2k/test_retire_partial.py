import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import retire_partial as retire

m = retire.m


class PartialTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.proc = self.root / "proc"
        (self.proc / str(os.getpid())).mkdir(parents=True)
        self.inc = self.root / "incidents/a10-50"
        self.card = {
            "uuid": "GPU-unit",
            "host": "a10",
            "index": 1,
            "key": "case",
            "runtime_sha": "sha",
        }
        self.owner = {"pid": 30000001, "host": "a10", "uuid": "GPU-unit"}
        for k in ("shared", "service"):
            m.once(self.inc / f"{k}-GPU-unit" / "owner.json", self.owner)
        self.service = self.root / "services/case/full/ar/test"
        m.once(
            self.service / "preflight.json",
            {**self.card, "revision": "sha", "pid": self.owner["pid"]},
        )
        m.once(self.service / "options.json", {"pid": 30000002})
        (self.service / "service.log").write_text("SIGTERM received")
        self.work = self.root / "jobs/case"
        m.once(self.work / "full/ar/raw/a.json", {"binding": self.card})
        m.once(self.root / "bindings/case.json", self.card)
        m.once(
            self.root / "current/case.json",
            {"service": str(self.service), "method": "ar", "segment": "full"},
        )
        m.once(self.root / "heartbeat-a10.json", {"active": {}})
        for mock in (
            patch.object(m, "HOST", "a10"),
            patch.object(retire, "PROC", self.proc),
            patch.object(retire.p, "shared_path", return_value=self.root / "base"),
            patch.object(retire, "occupied", return_value=True),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def verify(self):
        return retire.validate(self.root, self.card, self.inc, self.owner)

    def test_refuse_busy_or_complete(self):
        for rel in (
            "points/case.full.ar.json",
            "settled/case.json",
            "locks/GPU-unit",
            "base",
            "jobs/case/full/ar/result.json",
        ):
            f = self.root / rel
            m.once(f, {})
            with self.assertRaises(ValueError):
                self.verify()
            f.unlink()
        with (
            patch.object(retire, "occupied", return_value=False),
            self.assertRaises(ValueError),
        ):
            self.verify()
        m.save(self.service / "options.json", {"pid": os.getpid()})
        with self.assertRaises(ValueError):
            self.verify()

    def test_no_proc(self):
        with (
            patch.object(retire, "PROC", self.root / "nonexistent"),
            self.assertRaises(ValueError),
        ):
            self.verify()

    def test_archive(self):
        hashes = self.verify()
        retire.archive(self.root, "case", self.inc, hashes)
        dest = self.inc / "attempts/case"
        self.assertFalse((self.root / "bindings/case.json").exists())
        self.assertEqual(m.read(dest / "bindings/case.json"), self.card)
        self.assertEqual(m.read(dest / "hashes.json"), hashes)
        self.assertTrue((self.service / "service.log").is_file())

    def test_rollback(self):
        with self.assertRaisesRegex(ValueError, "hash drift"):
            retire.archive(self.root, "case", self.inc, {"full/ar/raw/a.json": "wrong"})
        self.assertEqual(m.read(self.root / "bindings/case.json"), self.card)
        self.assertEqual(len(self.verify()), 1)


if __name__ == "__main__":
    unittest.main()
