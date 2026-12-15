import json
import signal
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paper_release as r


class Release(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        self.enterContext(patch.object(r, "PROC", root / "proc"))
        self.enterContext(patch.object(r, "PAPER", root / "paper"))
        self.proc = r.PROC / "55"
        self.folder = r.PAPER / "main__case"
        self.d = self.folder / "full" / "lcs"
        self.d.mkdir(parents=True)
        self.log = self.d / "server-2000000000.log"
        self.log.touch()
        (self.proc / "fd").mkdir(parents=True)
        for fd in ("1", "2"):
            (self.proc / "fd" / fd).symlink_to(self.log)
        (self.proc / "stat").write_text("55 (sglang::schedul) S 1 22 22")
        (self.proc / "cwd").symlink_to(r.REPO)
        (self.proc / "exe").symlink_to(sys.executable)
        (self.proc / "cmdline").write_bytes(b"sglang::scheduler\0")
        self.uuid = "GPU-00000000-0000-0000-0000-000000000001"
        (self.proc / "environ").write_bytes(
            ("CUDA_VISIBLE_DEVICES=" + self.uuid).encode()
        )
        for f in ("getpgid", "getsid"):
            self.enterContext(patch.object(r.os, f, return_value=22))
        self.job = {
            "host": r.HOST,
            "stage": "main",
            "uuid": self.uuid,
            "model": "x",
            "datasets": ["set"],
            "batch": 8,
            "methods": ["lcs"],
            "env": {"sha": r.SHA, "python": sys.executable},
            "sampling": True,
        }
        self.write(self.folder / "binding.json", self.job)
        self.write(self.d.parent / "job.json", dict(self.job, requested_batch=8))
        self.write(
            self.d / "launch.json",
            {
                "host": r.HOST,
                "uuid": self.uuid,
                "pid": 22,
                "command": [sys.executable, "-m", "sglang.launch_server"],
            },
        )
        self.bench = {
            "start": 1,
            "pid": 11,
            "cmd": [
                sys.executable,
                str(r.HERE / "bench.py"),
                str(self.d.parent),
                "lcs",
            ],
            "log": str(self.d / "10.log"),
            "host": r.HOST,
            "uuid": self.uuid,
        }
        self.write(self.d / "10.launch.json", self.bench)
        self.write(self.d / "10.exit.json", dict(self.bench, exit=1, end=4))
        self.write(
            self.d / "10.launch.yield.json", {"bench": 11, "time": 3, "other": [99]}
        )
        (self.d / "10.log").write_text(
            f'File "{r.HERE}/bench.py", line 416, in server\nKeyboardInterrupt\n'
        )

    def test_only_owned_child_of_this_lease(self):
        from prompts import ROOT

        with (
            patch.dict(r.os.environ, {"LOOPSPEC_QUICK": "1"}),
            patch.object(r, "HOST", "a13"),
        ):
            lock = r.PAPER / "locks" / self.folder.name / "owner.json"
            lock.parent.mkdir(parents=True)
            for p in (
                self.folder / "binding.json",
                self.d.parent / "job.json",
                self.d / "launch.json",
                self.d / "10.launch.json",
                self.d / "10.exit.json",
            ):
                self.write(p, dict(r.read(p), host="a13"))

            def owner(pid, start):
                self.write(lock, dict(pid=pid, start=start))

            def check():
                return r.adopted_child(55, self.folder, self.uuid)

            env = f"SGLANG_CACHE_DIR={ROOT}/cache/a13/{self.uuid}".encode()
            (self.proc / "environ").write_bytes(env)
            me = r.os.getpid()
            owner(me, 0.5)
            self.assertIsNone(check())
            (self.proc / "stat").write_text(f"55 (sglang::schedul) S {me} 22 22")
            self.assertTrue(check())
            owner(me + 1, 0.5)
            self.assertIsNone(check())
            owner(me, 1.5)
            self.assertIsNone(check())
            owner(me, 0.5)
            (self.proc / "cmdline").write_bytes(b"train\0")
            self.assertIsNone(check())
            spawn = "from multiprocessing.spawn import spawn_main; spawn_main(tracker_fd=51, pipe_handle=53)"
            for flags in ([], ["-B"]):
                for stmt, tail, expected in (
                    (spawn, "--multiprocessing-fork", True),
                    (spawn, "--other", False),
                    (spawn + ";extra()", "--multiprocessing-fork", False),
                    (
                        "from multiprocessing.resource_tracker import main;main(50)",
                        "--multiprocessing-fork",
                        False,
                    ),
                ):
                    command = [sys.executable, *flags, "-c", stmt, tail]
                    (self.proc / "cmdline").write_bytes("\0".join(command).encode())
                    self.assertEqual(bool(check()), expected)
            (self.proc / "cmdline").write_bytes(b"sglang::detokenizer\0")
            self.assertTrue(check())
            (self.proc / "environ").write_bytes(
                env + b"\0CUDA_VISIBLE_DEVICES=GPU-another"
            )
            self.assertIsNone(check())
            (self.proc / "environ").write_bytes(env)
            self.write(
                self.d / "10.launch.yield.json", dict(bench=11, time=3, other=[])
            )
            self.assertIsNone(check())

    @staticmethod
    def write(path, obj):
        path.write_text(json.dumps(obj))

    def test_live_process_and_binding_vetoes(self):
        self.assertEqual(r.orphan(55)[:2], (self.uuid, 22))
        for path in (
            r.PROC / "11",
            r.PROC / "22",
            self.d / "done.json",
            self.folder / "result.json",
            r.PAPER / "locks" / self.folder.name,
        ):
            path.parent.mkdir(exist_ok=True)
            path.touch()
            self.assertIsNone(r.orphan(55))
            path.unlink()
        with patch.object(r.os, "getsid", return_value=67):
            self.assertIsNone(r.orphan(55))
        with patch.object(r.os, "getuid", return_value=-1):
            self.assertIsNone(r.orphan(55))
        for field, content in [
            ("stat", "55 (sglang::schedul) S 22"),
            ("cmdline", "train"),
            ("environ", "CUDA_VISIBLE_DEVICES=2"),
        ]:
            p = self.proc / field
            prior = p.read_bytes()
            p.write_text(content)
            self.assertIsNone(r.orphan(55))
            p.write_bytes(prior)
        for change in (
            {"host": "other"},
            {"uuid": "GPU-else"},
            {"batch": 2},
            {"stage": "smoke"},
            {"env": {"sha": "stale"}},
        ):
            self.write(self.folder / "binding.json", dict(self.job, **change))
            self.assertIsNone(r.orphan(55))

    def test_interrupt_required(self):
        for event in [
            {"bench": 10, "time": 3, "other": [99]},
            {"bench": 11, "time": 3, "other": []},
            {"bench": 11, "time": 1.1, "other": [99]},
        ]:
            self.write(self.d / "10.launch.yield.json", event)
            self.assertIsNone(r.orphan(55))
        self.write(
            self.d / "10.launch.yield.json", {"bench": 11, "time": 3, "other": [99]}
        )
        with patch.object(r.time, "time", return_value=9):
            self.assertIsNone(r.orphan(55))
        self.write(self.d / "10.exit.json", dict(self.bench, exit=0, end=4))
        self.assertIsNone(r.orphan(55))
        self.write(self.d / "10.exit.json", dict(self.bench, exit=-2, end=4))
        self.assertTrue(r.orphan(55))
        (self.d / "10.log").write_text("RuntimeError")
        self.assertIsNone(r.orphan(55))

    def test_pidfd_recheck_and_single_signal(self):
        sent = set()
        with (
            patch.object(r.os, "pidfd_open", create=True, return_value=321),
            patch.object(r.os, "close"),
            patch.object(r.signal, "pidfd_send_signal", create=True) as send,
            patch.object(
                r.subprocess, "check_output", return_value=f"{self.uuid}, 99\n"
            ) as inventory,
            patch("builtins.print"),
        ):
            r.check(55, sent, True)
            inventory.return_value = f"{self.uuid}, 55\n"
            r.check(55, sent, False)
            with patch.object(r, "orphan", side_effect=[r.orphan(55), None]):
                r.check(55, sent, True)
            send.assert_not_called()
            r.check(55, sent, True)
            r.check(55, sent, True)
            send.assert_called_once_with(321, signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
