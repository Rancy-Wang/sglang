import copy
import csv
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


def csv_text(rows):
    out = io.StringIO()
    writer = csv.DictWriter(
        out, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
    )
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def example():
    old = {f: (p.DIR / v).read_text() for f, v in p.FILES.items()}
    ledger, main, methods = (p.parse(old[f]) for f in (p.MATRIX, p.MAIN, p.METHODS))
    if sum(len(r["methods"].split("|")) for r in ledger) == 660:
        v1 = p.parse((p.DIR / "ouro14-dflash2-summary-f4df24412.csv").read_text())
        done = {p.group(r) for r in v1}
        for row in ledger:
            if row["model"] == p.OURO14:
                row.update(
                    methods="|".join(p.BASE_METHODS + p.V1_METHODS), dflash2=p.V1_LABEL
                )
                if row["status"] == "complete" and p.group(row) not in done:
                    row["status"] = "running"
        main = [r for r in main if r["model"] != p.OURO14 or p.group(r) in done] + v1
        methods += [dict(r, status="method_complete") for r in v1]
        old = dict(
            zip((p.MATRIX, p.MAIN, p.METHODS), map(csv_text, (ledger, main, methods)))
        )
    points = sum(
        r["status"] == "method_complete" and r["cohort"] == "full" for r in methods
    )
    info = {
        "sha": p.SHA,
        "groups": p.Counter(r["status"] for r in ledger),
        "time": 50,
        "points": points,
        "total_points": p.POINTS,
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
    def test_send_uses_csv_contents_and_hourly_refresh(self):
        files = {k: "initial" for k in p.FILES}

        def packet(t, change=None, complete=105):
            if change:
                files[change] = "changed"
            info = dict(sha=p.SHA, time=t, groups={"complete": complete}, points=658)
            packed = zlib.compress(json.dumps(dict(info=info, files=files)).encode())
            return dict(
                **info,
                sha256=hashlib.sha256(packed).hexdigest(),
                payload=p.base64.b64encode(packed).decode(),
            )

        packets = [
            packet(10),
            packet(70),
            packet(130, p.MATRIX),
            packet(190, p.METHODS),
            packet(250, p.MAIN),
            packet(3849),
            packet(3850),
            packet(3910, complete=120),
        ]
        surveys = [
            dict(
                time=r["time"],
                hosts={
                    h: dict(pmon=r["time"], census=r["time"]) for h in p.PAPER_HOSTS
                },
            )
            for r in packets
        ]
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(p, "PAPER", Path(tmp).resolve()),
            patch.object(p, "HOST", "a12"),
            patch.object(p.time, "sleep"),
            patch("sys.stdout", new_callable=io.StringIO) as output,
        ):
            for h in ("a12", "a13"):
                (p.PAPER / ("watch-" + h)).mkdir()
            approval = {"env": {"sha": p.SHA}}
            with (
                patch.object(p, "read", side_effect=[approval, *packets]),
                patch.object(p, "telemetry", side_effect=surveys),
            ):
                p.send(False)
            received = [
                p.unpack(json.loads(s))[0] for s in output.getvalue().splitlines()
            ]
            self.assertEqual(
                [f["time"] for f in received], [10, 130, 190, 250, 3850, 3910]
            )
            broken = dict(packets[-1], sha256="0" * 64)
            with (
                patch.object(p, "read", side_effect=[approval, broken]),
                patch.object(p, "telemetry", return_value=surveys[-1]),
                self.assertRaisesRegex(ValueError, "broken packet"),
            ):
                p.send(True)

    def test_promote_only_paired_v1(self):
        info, files, survey = p.unpack(example())
        old = {f: (p.DIR / v).read_text() for f, v in p.FILES.items()}
        ledger, main, full = p.verify(info, files, old)
        md, _ = p.render(
            info,
            survey,
            ledger,
            main,
            full,
            old,
            files,
            (p.DIR / "RESULTS.md").read_text(),
        )
        self.assertIn(p.WEIGHT, md)
        self.assertNotIn("pending DFlash2 training", md)
        self.assertIn("/720", md)
        table = md.split("### 已结算组的整批吞吐")[1].split("### 完整方法点")[0]
        rows = [
            line.split("|")[1:-1]
            for line in table.splitlines()
            if line.startswith("|" + p.OURO14 + "|")
        ]
        self.assertGreaterEqual(len(rows), 22)
        for row in rows:
            rates = [float(v) for v in row[5:12]]
            self.assertAlmostEqual(
                float(row[-1].rstrip("×")), max(rates) / rates[0], delta=0.01
            )
        points = p.parse(files[p.METHODS])
        hit = next(
            r for r in points if r["model"] == p.OURO14 and r["method"] == "dflash2"
        )
        hit["draft_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            p.verify(info, {**files, p.METHODS: csv_text(points)}, old)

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
