import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import reap_detokenizer as r
from prompts import save


class Orphan(unittest.TestCase):
    def test_full_provenance(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(r, "PAPER", Path(d).resolve()),
            patch.object(r, "PROC", Path(d) / "proc"),
        ):
            proc = r.PROC / "99"
            proc.mkdir(parents=True)
            (proc / "cwd").symlink_to(r.REPO)
            (proc / "cmdline").write_bytes(b"sglang::detokenizer\0")
            (proc / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=GPU-mine\0")
            log = r.PAPER / "main__example/full/ar/server-2000000000.log"
            job = dict(stage="main", env=dict(sha=r.SHA), host=r.HOST, uuid="GPU-mine")
            save(log.parents[1] / "job.json", job)
            save(
                log.parent / "launch.json",
                dict(
                    host=r.HOST,
                    uuid=job["uuid"],
                    pid=101,
                    command=["python", "-m", "sglang.launch_server"],
                ),
            )
            save(
                log.parent / "1.launch.json",
                dict(host=r.HOST, uuid=job["uuid"], start=1, pid=88),
            )
            log.touch()
            info = dict(group=101, session=101, uid=os.getuid())
            self.assertFalse(r.matches(proc, log, **info))
            save(log.parent / "1.launch.yield.json", dict(bench=88, time=3))
            self.assertTrue(r.matches(proc, log, **info))
            for change in [dict(group=9), dict(session=7), dict(uid=-1)]:
                self.assertFalse(r.matches(proc, log, **dict(info, **change)))
            (proc / "cmdline").write_bytes(b"sglang::scheduler\0")
            self.assertFalse(r.matches(proc, log, **info))
            (proc / "cmdline").write_bytes(b"sglang::detokenizer\0")
            (proc / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=GPU-other\0")
            self.assertFalse(r.matches(proc, log, **info))


if __name__ == "__main__":
    unittest.main()
