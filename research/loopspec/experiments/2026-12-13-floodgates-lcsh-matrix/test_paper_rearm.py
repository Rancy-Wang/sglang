import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import paper_rearm as p


def write(path, data):
    path.write_text(json.dumps(data))


class RearmTest(unittest.TestCase):
    def test_provenance_and_vetoes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            group = root / "main__test"
            sub = group / "full"
            folder = sub / "fg-fixed"
            folder.mkdir(parents=True)
            log = folder / "100.log"
            trace = f'File "{p.HERE}/bench.py", line 416, in server\n    time.sleep(1)\nKeyboardInterrupt\n'
            log.write_text(trace)
            failure = {
                "host": p.HOST,
                "uuid": "GPU-x",
                "time": 5,
                "error": "RuntimeError: "
                + repr((group.name, folder.name, 1, str(log)))
                + "\n",
            }
            binding = {
                "env": {"sha": p.SHA},
                "host": p.HOST,
                "uuid": "GPU-x",
                "stage": "main",
                "methods": [folder.name],
            }
            launch = {
                "log": str(log),
                "cmd": [
                    sys.executable,
                    str(p.HERE / "bench.py"),
                    str(sub),
                    folder.name,
                ],
                "start": 1,
                "pid": 7,
                "host": p.HOST,
                "uuid": "GPU-x",
            }
            notice = log.with_suffix(".launch.yield.json")
            event = {"bench": 7, "time": 3, "other": [9]}
            write(group / "binding.json", binding)
            write(group / "failed.json", failure)
            write(log.with_suffix(".launch.json"), launch)
            write(log.with_suffix(".exit.json"), {**launch, "exit": 1, "end": 4})
            with patch.object(p, "PAPER", root):
                self.assertFalse(list(p.candidates()))
                write(notice, event)
                self.assertEqual(list(p.candidates()), [(group.name, log)])
                for path in [
                    root / "locks" / group.name,
                    group / "result.json",
                    folder / "done.json",
                ]:
                    path.parent.mkdir(exist_ok=True)
                    path.touch()
                    self.assertFalse(list(p.candidates()))
                    path.unlink()
                for change in [{"uuid": "GPU-y"}, {"host": "foreign"}, {"time": 2}]:
                    self.assertIsNone(p.evidence(group, {**failure, **change}))
                for change in [{"bench": 51}, {"time": 0}, {"time": 6}, {"other": []}]:
                    write(notice, {**event, **change})
                    self.assertFalse(list(p.candidates()))
                write(notice, event)
                for message in [
                    "assertion failed",
                    "KeyboardInterrupt\n",
                    trace + "worker crash",
                    trace.replace("in server", "in verify"),
                ]:
                    log.write_text(message)
                    self.assertFalse(list(p.candidates()))
                log.write_text(trace)
                write(log.with_suffix(".exit.json"), {**launch, "exit": -2, "end": 4})
                self.assertFalse(list(p.candidates()))


if __name__ == "__main__":
    unittest.main()
