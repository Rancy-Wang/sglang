import csv
import unittest

import greedy_report as r


class GreedyReportTest(unittest.TestCase):
    def setUp(self):
        with r.ORIGINAL.open() as f:
            self.old = r.index(csv.DictReader(f))
        self.rows = []
        for (group, _, tag), x in self.old.items():
            if x["mode"] == "greedy" and tag == r.g.V2:
                self.rows.append(
                    dict(
                        x,
                        group=group,
                        sha=r.REV,
                        variant="context",
                        batch=int(x["batch"]),
                        accept_length=float(x["accept_length"]),
                    )
                )

    def test_full_and_tails(self):
        out = r.generate(self.rows, True)
        self.assertEqual(len(out[r.SUMMARY].splitlines()), 39)
        for omit in ("full", "tail"):
            bad = [x for x in self.rows if x["cohort"] != omit]
            with self.assertRaises(ValueError):
                r.generate(bad, True)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            r.comparison(self.rows + self.rows, self.old)

    def test_distinct_history_and_gpu(self):
        mt = next(x for x in self.rows if x["dataset"] == "MT-Bench")
        changed = dict(mt, uuid="different", history_hash="other")
        (row,) = r.comparison([changed], self.old)
        self.assertEqual(row["old_same_device"], 0)
        self.assertEqual(row["old_same_history"], 0)
        self.assertNotIn("old_length_delta", row)
        self.assertEqual(row["speedup_over_ar"], mt["speedup_over_ar"])

    def test_different_input_or_draft(self):
        for k in ("draft_sha256", "input_hash", "sha", "variant"):
            with self.assertRaises(ValueError):
                r.comparison([dict(self.rows[0], **{k: "wrong"})], self.old)
