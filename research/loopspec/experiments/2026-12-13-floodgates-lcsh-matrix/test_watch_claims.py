import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import sys
import watch_claims as w


class Safety(unittest.TestCase):
    def test_block_foreign(self):
        path = w.PAPER / "main__group" / "full" / "ar"
        cmd = [sys.executable, str(w.HERE / "bench.py"), str(path.parent), "ar"]
        parent = [
            sys.executable,
            str(w.HERE / "dispatch.py"),
            "main",
            "--worker",
            "GPU-x",
            "--sha",
            w.SHA,
        ]
        job = dict(stage="main", host=w.HOST, uuid="GPU-x", env=dict(sha=w.SHA))
        launch = dict(host=w.HOST, uuid="GPU-x", cmd=cmd)
        self.assertTrue(w.valid_worker(cmd, parent, job, launch, path))
        self.assertFalse(
            w.valid_worker(cmd, parent, job, dict(launch, uuid="GPU-y"), path)
        )
        self.assertFalse(
            w.valid_worker(cmd, parent[:-1] + ["other"], job, launch, path)
        )
        self.assertFalse(
            w.valid_worker(cmd[:-1] + ["another"], parent, job, launch, path)
        )

    def test_process_race(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "launch.json").write_text('{"pid":14}')
            self.assertFalse(w.competition(d, []))
            with patch("os.getpgid", return_value=4):
                self.assertTrue(w.competition(d, [88]))
            with patch("os.getpgid", side_effect=ProcessLookupError):
                self.assertFalse(w.competition(d, [88]))
            path = d / "1.launch.json"
            path.write_text('{"pid":22}')
            with (
                patch("watch_claims.live", return_value=False),
                patch("os.pidfd_open", create=True) as opened,
            ):
                w.check(d, path, [88], True)
                opened.assert_not_called()

    def test_only_retry_known_collision(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "full" / "ar"
            d.mkdir(parents=True)
            log = d / "1.log"
            failure = dict(error=str(log), host=w.HOST, uuid="GPU-x")
            (d / "1.exit.json").write_text(
                json.dumps(dict(log=str(log), exit=1, uuid="GPU-x", host=w.HOST))
            )
            log.write_text("assertion failed")
            self.assertFalse(w.lost_card(Path(tmp), failure))
            log.write_text("RuntimeError: GPU GPU-x is unavailable")
            self.assertTrue(w.lost_card(Path(tmp), failure))
            self.assertFalse(w.lost_card(Path(tmp), dict(failure, uuid="GPU-y")))


if __name__ == "__main__":
    unittest.main()
