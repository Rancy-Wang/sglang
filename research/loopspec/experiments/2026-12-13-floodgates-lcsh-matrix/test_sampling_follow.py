import io
import unittest
from unittest.mock import patch
import sampling_follow as s
from test_paper_follow import csv_text


class Sync(unittest.TestCase):
    def setUp(self):
        self.ledger = s.parse((s.DIR / "matrix-status.csv").read_text())
        self.cells = []
        for item, cell in s.expected(self.ledger).items():
            model, ds, b, mode, part, method = item
            tail = part == "tail"
            self.cells.append(
                dict(
                    model=model,
                    dataset=ds,
                    requested_batch=b,
                    mode=mode,
                    cohort=part,
                    method=method,
                    uuid=cell["gpu_uuid"],
                    host=cell["host"],
                    input_hash="c" * 64,
                    batch=cell["tail_rows"] if tail else b,
                    sha=s.ENGINE,
                    source_sha=s.SHA,
                    draft_sha256=s.V2_WEIGHT if method == s.V2_METHOD else "",
                    requests=0,
                    total_requests=int(cell["turns"])
                    * (1 if tail else int(cell["full_batches"])),
                    status="ready",
                )
            )

    def verify(self, rows):
        return s.validate(
            {s.STATUS: csv_text(rows), s.SUMMARY: ""}, self.ledger, [], {s.SUMMARY: ""}
        )

    def test_matrix(self):
        self.assertEqual(len(self.verify(self.cells)[0]), 95)
        self.assertRaises(
            ValueError, self.verify, [r for r in self.cells if r["cohort"] != "tail"]
        )
        for change in (
            dict(method="ar"),
            dict(sha=s.SHA),
            dict(host="a11"),
            dict(uuid="bad"),
            dict(input_hash="short"),
            dict(draft_sha256=s.V1_26_WEIGHT),
            dict(status="complete"),
        ):
            self.assertRaises(
                ValueError, self.verify, [{**self.cells[0], **change}, *self.cells[1:]]
            )

    def test_cli(self):
        def verify_live(frame, prior):
            self.assertEqual(frame, {"ok": True})
            self.assertEqual(len(s.expected(self.ledger)), 95)
            return prior

        with (
            patch("sys.argv", ["sampling_follow.py", "--once"]),
            patch("sys.stdin", io.StringIO('{"ok":true}\n')),
            patch.object(s, "receive", side_effect=verify_live) as receiver,
        ):
            s.main()
        receiver.assert_called_once()

    def test_pair(self):
        r = dict(
            clock="http-stream",
            stage="main",
            whole_decode_tok_s=40,
            whole_decode_tokens=80,
            decode_s=2,
            live_B_tok_s=41,
            live_B_tokens=82,
            live_B_seconds=2,
            decode_tokens=82,
            active_row_cycles=20,
            accept_length=4.1,
            emit_per_row=4.1,
            accepted_draft_tokens=6,
            verified_draft_tokens=10,
            accept_rate=0.6,
            host="a13",
            uuid="orig",
            input_hash="a",
            samples=4,
            prompt_tokens=100,
            batch=4,
            ar_sha=s.SHA,
            ar_whole_decode_tok_s=20,
            speedup_over_ar=2,
            old_sha="",
            new_over_old="",
        )
        ar = dict(r, sha=s.SHA, whole_decode_tok_s=20)
        s.check_pair(r, ar, None)
        stopped = dict(r, live_B_tokens=0, live_B_seconds=0, live_B_tok_s="")
        s.check_pair(stopped, ar, None)
        for bad in (
            dict(live_B_tokens=1),
            dict(live_B_tok_s=0),
            dict(live_B_seconds=1),
        ):
            self.assertRaises(ValueError, s.check_pair, {**stopped, **bad}, ar, None)
        for change in (
            dict(uuid="wrong"),
            dict(input_hash="b"),
            dict(speedup_over_ar=1),
            dict(accept_length=2),
            dict(ar_sha=s.ENGINE),
            dict(clock="engine"),
        ):
            self.assertRaises(ValueError, s.check_pair, {**r, **change}, ar, None)

    def test_v2_split_coverage(self):
        old = s.parse((s.DIR / s.v2.STATUS).read_text())
        for row in old:
            # Even a complete historical Sampling result must not be credited.
            row["status"] = "complete"
            row["input_hash"] = "c" * 64
            if row["tail_input_hash"]:
                row["tail_input_hash"] = "c" * 64
        new = [r for r in self.cells if r["method"] == s.V2_METHOD]
        self.assertIn("15/30", s.v2_coverage(old, self.cells))
        for cell in new:
            cell["status"] = "complete"
        tail = next(r for r in new if r["cohort"] == "tail")
        for status in ("ready", "running", "measured_without_ar", "await_ar"):
            tail["status"] = status
            self.assertIn("29/30", s.v2_coverage(old, self.cells))
        tail["status"] = "complete"
        coverage = s.v2_coverage(old, self.cells)
        self.assertIn("30/30", coverage)
        md, _ = s.render(s.START + s.END, self.cells, [], "test", coverage=coverage)
        self.assertEqual(md.count(coverage), 1)
        for rows in (new + [tail], [r for r in new if r is not tail]):
            self.assertRaises(ValueError, s.v2_coverage, old, rows)
        for change in (
            dict(uuid="other"),
            dict(host="other"),
            dict(input_hash="b" * 64),
            dict(sha=s.SHA),
            dict(draft_sha256=s.V1_26_WEIGHT),
        ):
            self.assertRaises(
                ValueError, s.v2_coverage, old, [{**new[0], **change}, *new[1:]]
            )
        self.assertRaises(ValueError, s.v2_coverage, [*old[1:], old[1]], new)

    def test_no_tail_credit(self):
        for cell in self.cells:
            if cell["cohort"] == "full" and cell["requested_batch"] == "16":
                cell["status"] = "complete"
        md, state = s.render(s.START + s.END, self.cells, [], "test")
        self.assertIn("0/75", state)
        self.assertIn("0/60", md)
