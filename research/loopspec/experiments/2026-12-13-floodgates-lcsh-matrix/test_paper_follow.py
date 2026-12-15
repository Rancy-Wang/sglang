import copy
import hashlib
import io
import json
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import paper_follow as p


def example():
    old = {f: (p.DIR / v).read_text() for f, v in p.FILES.items()}
    ledger, main, methods = (p.parse(old[f]) for f in (p.MATRIX, p.MAIN, p.METHODS))
    points = sum(
        r["status"] == "method_complete" and r["cohort"] == "full" for r in methods
    )
    info = {
        "sha": p.SHA,
        "groups": p.Counter(r["status"] for r in ledger),
        "time": 50,
        "points": points,
        "summary": len(main),
        "cohorts": len(methods),
    }
    hosts = {
        h: {
            "dispatch": 1,
            "yield": 0,
            "retry": 0,
            "reap": 0,
            "census": 49,
            "pmon": 49,
            "idle": 0,
        }
        for h in p.PAPER_HOSTS
    }
    survey = {"time": 50, "hosts": hosts}
    packed = zlib.compress(json.dumps({"info": info, "files": old}).encode())
    return {
        **info,
        "sha256": hashlib.sha256(packed).hexdigest(),
        "payload": p.base64.b64encode(packed).decode(),
        "survey": survey,
    }


class TestFeed(unittest.TestCase):
    def test_empty_live_interval_only_for_zero_over_zero(self):
        def check(seconds, tokens, rate):
            return p.check_live_interval(
                dict(live_B_seconds=seconds, live_B_tokens=tokens, live_B_tok_s=rate)
            )

        check("0.0", "0", "")
        check("0.5", "5", "10")
        check("0.5", "0", "0.0")
        for values in (
            ("0.0", "1", ""),
            ("0.0", "0", "0"),
            ("1", "0", ""),
            ("1", "2", "3"),
            ("", "0", ""),
            ("0", "", ""),
            ("inf", "0", "0"),
            ("-1", "0", "0"),
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                check(*values)

    def test_checks(self):
        frame = example()
        info, files, _ = p.unpack(frame)
        p.verify(info, files, files)
        if any(row["host"] == "a10" for row in p.parse(files[p.MATRIX])):
            incomplete = copy.deepcopy(frame)
            del incomplete["survey"]["hosts"]["a10"]
            with self.assertRaises(ValueError):
                p.unpack(incomplete)
        with (
            patch("sys.stdin", io.StringIO(json.dumps(frame) + "\n")),
            patch("paper_follow.publish") as fn,
        ):
            p.receive(False)
            fn.assert_not_called()
        with self.assertRaises(ValueError):
            p.unpack({**frame, "sha256": "0" * 64})
        frame["survey"]["hosts"]["a13"]["pmon"] = 1
        with self.assertRaises(ValueError):
            p.unpack(frame)
        rows = p.parse(files[p.MATRIX])
        index = next(i for i, r in enumerate(rows) if r["status"] == "complete")
        for k, v in (
            ("gpu_uuid", "GPU-test"),
            ("status", "queued"),
            ("host", "unknown"),
            ("batch", "21"),
        ):
            changed = copy.deepcopy(rows)
            changed[index][k] = v
            with self.assertRaises((ValueError, KeyError)):
                p.check_ledger(rows, changed)

    def test_wrong_branch_or_remote(self):
        for values in (
            ["refs/heads/loopspec"],
            [p.REF, "wrong", p.ORIGIN],
            [p.REF, p.ORIGIN, p.ORIGIN, " M busy.py"],
            [p.REF, p.ORIGIN, p.ORIGIN, "", "a", "b " + p.REF],
        ):
            with (
                patch("paper_follow.git", side_effect=values),
                self.assertRaises(ValueError),
            ):
                p.safe_head()

    def test_isolated_publisher(self):
        # The only push in this test is to a fresh local bare repository.
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp).resolve() / "client"
            remote = Path(tmp).resolve() / "local.git"
            subprocess.run(["git", "init", "-q", "--bare", str(remote)], check=True)
            subprocess.run(
                ["git", "init", "-q", "-b", "loopspec-test", str(work)], check=True
            )
            folder = work / "reports"
            folder.mkdir()
            old = {x: "hello\n" for x in p.NAMES}
            for path, contents in old.items():
                (folder / path).write_text(contents)
            with patch.multiple(p, DIR=folder, REPO=work, ORIGIN=str(remote)):
                p.git("config", "user.email", "test@example.invalid")
                p.git("config", "user.name", "test")
                p.git("config", "commit.gpgsign", "false")
                p.git("remote", "add", "origin", str(remote))
                p.git("add", "reports")
                p.git("commit", "-qm", "initial")
                p.git("push", "-q", "origin", "HEAD:" + p.REF)
                with self.assertRaises(ValueError):
                    p.publish({**old, "other.py": "bad"}, old)
                updates = {**old, "record.md": "ok\n"}
                p.publish(updates, old)
                head = p.safe_head()
                self.assertEqual(p.git("show", head + ":reports/record.md"), "ok")
                self.assertEqual(
                    p.git("ls-remote", "origin", "refs/heads/loopspec"), ""
                )
                (folder / "record.md").write_text("manual\n")
                with self.assertRaises(ValueError):
                    p.publish(old, updates)
                self.assertEqual((folder / "record.md").read_text(), "manual\n")


if __name__ == "__main__":
    unittest.main()
