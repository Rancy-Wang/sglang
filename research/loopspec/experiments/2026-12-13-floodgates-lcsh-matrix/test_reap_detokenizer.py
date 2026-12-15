import os
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import reap_detokenizer as r
from prompts import save


class Orphan(unittest.TestCase):
    def test_proven_release_after_launch_rotation(self):
        import prompts
        import watch_claims

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(r, "HOST", "a13"),
            patch.object(r, "PAPER", Path(d).resolve()),
            patch.object(r, "PROC", Path(d) / "proc"),
            patch.dict(os.environ, {"LOOPSPEC_QUICK": "1"}),
        ):
            proc = r.PROC / "99"
            proc.mkdir(parents=True)
            log = r.PAPER / "main__test/full/ar/server-2000000000.log"
            job = dict(
                stage="main",
                host="a13",
                uuid="GPU-ours",
                env=dict(sha=r.SHA, python=sys.executable),
                batch=1,
            )
            save(log.parents[2] / "binding.json", job)
            save(log.parents[1] / "job.json", dict(job, requested_batch=1))
            log.parent.mkdir()
            log.touch()
            (proc / "fd").mkdir()
            for n in ("1", "2"):
                (proc / "fd" / n).symlink_to(log)
            (proc / "exe").symlink_to(sys.executable)
            (proc / "cwd").symlink_to(r.REPO)
            (proc / "cmdline").write_bytes(b"sglang::detokenizer\0")
            env = f"SGLANG_CACHE_DIR={prompts.ROOT}/cache/a13/GPU-ours".encode()
            (proc / "environ").write_bytes(env)
            (r.PROC / "stat").write_text("btime 2\n")
            (proc / "stat").write_text("99 (sglang::detoken) S 1 " + "0 " * 18)
            launch = log.parent / "1.launch.json"
            b = dict(
                host="a13",
                uuid="GPU-ours",
                pid=11,
                start=1,
                cmd=[
                    sys.executable,
                    str(watch_claims.HERE / "bench.py"),
                    str(log.parents[1]),
                    "ar",
                ],
            )
            save(launch, b)
            save(log.parent / "1.exit.json", dict(b, exit=-2, end=5))
            save(log.parent / "1.launch.yield.json", dict(bench=11, time=4, other=[33]))
            proof = ("GPU-ours", 101, str(log), str(launch), 11, 5)
            status = r.PAPER / "release-quick-a13.log"
            status.write_text(f"19 verified a13 98 {proof!r} execute True\n")

            def check(group=101):
                return r.matches(
                    proc,
                    log,
                    group=group,
                    session=group,
                    uid=os.getuid(),
                    historical=True,
                )

            self.assertFalse(check())
            status.write_text(status.read_text() + "19 sent TERM 98\n")
            self.assertTrue(check())
            self.assertFalse(check(102))
            (proc / "environ").write_bytes(env + b"\0CUDA_VISIBLE_DEVICES=GPU-other")
            self.assertFalse(check())
            (proc / "environ").write_bytes(env)
            source = log.parent / "1.log"
            source.write_text("KeyboardInterrupt")
            b["log"] = str(source)
            save(launch, b)
            save(log.parent / "1.exit.json", dict(b, exit=-2, end=5))
            with patch.object(
                r.subprocess, "check_output", return_value="99 101"
            ) as peers:

                def failed():
                    return r.matches(
                        proc,
                        log,
                        group=101,
                        session=101,
                        uid=os.getuid(),
                        historical="startup",
                    )

                self.assertFalse(failed())
                log.write_text(
                    "Scheduler hit an exception: Traceback\nparent_process.send_signal(signal.SIGQUIT)\npsutil.AccessDenied: (pid=1)\n"
                )
                self.assertTrue(failed())
                peers.return_value = "99 101\n100 101"
                self.assertFalse(failed())
                tracker = r.PROC / "100"
                (tracker / "fd").mkdir(parents=True)
                for n in ("1", "2"):
                    (tracker / "fd" / n).symlink_to(log)
                (tracker / "exe").symlink_to(sys.executable)
                (tracker / "cwd").symlink_to(r.REPO)
                (tracker / "stat").write_text("100 (python) S 1 101 101")
                (tracker / "cmdline").write_bytes(
                    b"\0".join(
                        [
                            sys.executable.encode(),
                            b"-B",
                            b"-c",
                            b"from multiprocessing.resource_tracker import main;main(50)",
                        ]
                    )
                )
                with (
                    patch.object(r.os, "getpgid", return_value=101),
                    patch.object(r.os, "getsid", return_value=101),
                ):
                    (tracker / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=GPU-other")
                    self.assertFalse(failed())
                    (tracker / "environ").write_bytes(b"CUDA_VISIBLE_DEVICES=GPU-ours")
                    self.assertTrue(failed())
                    (tracker / "cmdline").write_bytes(b"training")
                    self.assertFalse(failed())
            save(log.parent / "1.exit.json", dict(b, exit=0, end=5))
            self.assertFalse(check())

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
