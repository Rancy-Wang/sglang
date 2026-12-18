"""Test strict Pure v2 coverage and immutable, device-aware comparisons on CPU."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pure_report as r


class PureReport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.refs = r.references(False)
        cls.rows = []
        for refs in cls.refs.values():
            old = refs["dflash2"]
            row = dict(old, tag=r.TAG, sha=r.REV, draft_sha256=r.V2_WEIGHT)
            row.update(
                {k: int(row[k]) for k in ("requested_batch", "batch", "samples")}
            )
            row.update(
                {k: float(row[k]) for k in ("whole_decode_tok_s", "accept_length")}
            )
            cls.rows.append(row)

    def test_all_comparators(self):
        r.coverage(self.rows, True)
        self.assertEqual(len(self.rows), 38)
        for row in self.rows:
            refs = self.refs[row["group"], row["cohort"]]
            self.assertEqual(tuple(refs), r.REFS)
            for ref in refs.values():
                pair = r.compare(row, ref)
                self.assertEqual(
                    "throughput_ratio" in pair,
                    bool(pair["same_history"] and pair["same_device"]),
                )
        self.assertEqual(
            sum(not x["dflash2"]["draft_sha256"] for x in self.refs.values()), 26
        )

    def test_coverage_rejects_omissions_duplicates_and_tail_mixing(self):
        with self.assertRaises(ValueError):
            r.coverage(self.rows[:-1], True)
        with self.assertRaises(ValueError):
            r.coverage(self.rows + self.rows[:1], False)
        missing = next(row for row in self.rows if row["cohort"] == "tail")
        with self.assertRaises(ValueError):
            r.coverage([row for row in self.rows if row != missing], False)
        with self.assertRaises(ValueError):
            r.coverage(
                [dict(row, batch=8) if row == missing else row for row in self.rows],
                True,
            )
        with self.assertRaises(ValueError):
            r.generate(final=True)

    def test_device_input_history(self):
        row = next(
            x
            for x in self.rows
            if x["dataset"] == "MT-Bench" and x["mode"] == "sampling"
        )
        ref = self.refs[row["group"], "full"]["dflash2"]
        self.assertEqual(r.compare(row, ref)["throughput_ratio"], 1.0)
        for key in ("uuid", "host"):
            different = r.compare(dict(row, **{key: "different"}), ref)
            self.assertNotIn("throughput_ratio", different)
            self.assertEqual(different["length_delta"], 0)
        for val in ("", "drift"):
            different = r.compare(dict(row, history_hash=val), ref)
            self.assertNotIn("throughput_ratio", different)
            self.assertNotIn("length_delta", different)
        with self.assertRaises(ValueError):
            r.compare(dict(row, input_hash="drift"), ref)

    def test_first_prefix_and_stop(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(r, "files", return_value=[("x", "0.json")]),
        ):
            sub = Path(d)
            for t, ids in (("ar", [[1, 2], [5, 6], [7]]), (r.TAG, [[1, 4], [5], [7]])):
                (sub / t).mkdir()
                (sub / t / "0.json").write_text(
                    json.dumps({"output_ids": ids, "stop_reasons": ["length"] * 3})
                )
            events = [
                {
                    "file": "0.json",
                    "row": i,
                    "pos": 1,
                    "ar": [token],
                    r.TAG: other,
                    "same_stop": not i,
                }
                for i, token, other in ((0, 2, [4]), (1, 6, []))
            ]
            audit = {"comparable": 4, "first_differences": events, "stop_changes": 1}
            (sub / "audit.json").write_text(json.dumps(audit))
            actual = r.differences(sub, sub / "ar")
            self.assertEqual([x["pure_length"] for x in actual], [2, 1])
            (sub / "audit.json").write_text(json.dumps(dict(audit, stop_changes=0)))
            with self.assertRaises(ValueError):
                r.differences(sub, sub / "ar")

    def test_export_is_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d).resolve() / "summary"
            for _ in range(2):
                r.publish(dest, {"table.csv": "first"})
            with self.assertRaises(ValueError):
                r.publish(dest, {"table.csv": "different"})
            self.assertEqual((dest / "table.csv").read_text(), "first")
