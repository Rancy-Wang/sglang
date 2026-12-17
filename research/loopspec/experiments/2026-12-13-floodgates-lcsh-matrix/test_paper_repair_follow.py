from unittest import TestCase
from unittest.mock import call, patch

import paper_repair_follow as f
from paper_repair_plan import OURO14, OURO26, V2, engine, methods, parts, plan


def empty():
    return [
        {
            "group": k,
            "model": s["model"],
            "dataset": s["datasets"][0],
            "requested_batch": str(s["batch"]),
            "mode": "sampling" if s["sampling"] else "greedy",
            "host": "",
            "gpu_index": "",
            "uuid": "",
            "sha": engine(s),
            "methods": "|".join(methods(s)),
            "status": "queued",
            "segments": "0",
            "total_segments": str(len(list(parts(s))) * len(methods(s))),
        }
        for k, s in plan().items()
    ]


class PaperRepairPublication(TestCase):
    def test_repaired_tables(self):
        old = f.read_old()
        rows = f.p.parse((f.p.DIR / f.SUMMARY).read_text())
        states = f.p.parse((f.p.DIR / f.STATUS).read_text())
        ledger, seen = f.validate(states, rows, old, {})
        matrix = f.coverage(ledger, seen, old)
        lines = f.tables.tables(f.group, matrix, old, rows)

        def active(k):
            return sum(r[k] in ("archive", "paired") for r in matrix)

        totals = [
            active("primary"),
            sum(
                r["primary"] == "archive" and r["repair_state"] == "complete"
                for r in matrix
            ),
            active("lcs_sampling")
            + sum(
                r["mode"] == "sampling" and r["ouro26_lcsh_v2"] in ("archive", "paired")
                for r in matrix
            ),
        ]
        offsets = [i for i, x in enumerate(lines) if x.startswith("### ")]
        self.assertEqual(len(offsets), 3)
        for i, n in zip(offsets, totals, strict=True):
            block = lines[i + 4 : i + 4 + n]
            self.assertEqual(len(block), n)
            self.assertTrue(
                all(
                    row.startswith("|") and row.count("|") == lines[i + 2].count("|")
                    for row in block
                )
            )
            self.assertFalse(lines[i + 4 + n].startswith("|"))

    def test_report_pair_boundaries(self):
        old = f.read_old()
        ar = next(
            r
            for r in old[f.p.FILES[f.p.MAIN]]
            if r["method"] == "ar" and r["cohort"] == "full"
        )
        for field in (
            "uuid",
            "host",
            "input_hash",
            "sha",
            "cohort",
            "history_hash",
            "prompt_tokens",
            "speedup_over_ar",
        ):
            with self.assertRaises(ValueError):
                f.tables.same_pair(ar, {**ar, field: "different"})

    @patch.object(f.time, "sleep")
    @patch.object(f, "collect")
    def test_snapshot_transient(self, collect, sleep):
        packet = {"status": "checked"}
        collect.side_effect = [
            ValueError("incomplete settlement"),
            FileNotFoundError(),
            packet,
        ]
        self.assertIs(f.read_snapshot(), packet)
        self.assertEqual(sleep.call_args_list, [call(5), call(15)])

    @patch.object(f.time, "sleep")
    @patch.object(f, "collect")
    def test_snapshot_rejects_unverified(self, collect, sleep):
        collect.side_effect = ValueError("incomplete settlement")
        with self.assertRaisesRegex(ValueError, "incomplete settlement"):
            f.read_snapshot()
        self.assertEqual(collect.call_count, 4)
        for reason in ("evidence mismatch", "changed receipt"):
            collect.reset_mock()
            collect.side_effect = ValueError(reason)
            with self.assertRaisesRegex(ValueError, reason):
                f.read_snapshot()
            self.assertEqual(collect.call_count, 1)

    def test_mixed_fields(self):
        self.assertEqual(
            f.csv_text([{"tag": "ar"}, {"tag": "lcs", "draft_ms": 1}]),
            "tag,draft_ms\nar,\nlcs,1\n",
        )

    def test_archive_and_new_coverage(self):
        old = f.read_old()
        state = empty()
        ledger, seen = f.validate(state, [], old, {})
        self.assertEqual(sum(int(x["total_segments"]) for x in state), 238)

        def counts():
            m = f.coverage(ledger, seen, old)
            return tuple(
                sum(r[k] in ("archive", "paired") for r in m)
                for k in (
                    "primary",
                    "lcs_sampling",
                    "ouro26_lcsh_v2",
                    "ouro14_lcsh_v2",
                    "ouro14_pure_v2",
                )
            )

        self.assertEqual(counts(), (108, 50, 15, 0, 0))
        work = plan()
        for name, s in work.items():
            for t in methods(s):
                for c, _, _ in parts(s):
                    seen.add((name, c, t))
            ledger[name]["status"] = "complete"
        self.assertEqual(counts(), (120, 60, 30, 30, 30))

    def test_tail_and_v1_do_not_count(self):
        old = f.read_old()
        ledger, _ = f.validate(empty(), [], old, {})
        name = next(
            n for n, s in plan().items() if s["model"] == OURO14 and s["batch"] == 16
        )
        g = next(
            n for n, s in plan().items() if s["model"] == OURO26 and not s["sampling"]
        )
        rows = {
            r["group"]: r
            for r in f.coverage(
                ledger, {(name, "full", V2), (g, "full", "lcsh-dflash2")}, old
            )
        }
        self.assertEqual(rows[name]["ouro14_lcsh_v2"], "pending")
        self.assertEqual(rows[g]["ouro26_lcsh_v2"], "pending")

    def test_no_missing_rows(self):
        with self.assertRaises(ValueError):
            f.validate(empty()[1:], [], f.read_old(), {})
        state = empty()
        state[0]["status"] = "complete"
        with self.assertRaises(ValueError):
            f.validate(state, [], f.read_old(), {})

    def test_totals(self):
        a = dict.fromkeys(
            (
                "host",
                "gpu_index",
                "uuid",
                "input_hash",
                "history_hash",
                "sha",
                "cohort",
                "model",
                "dataset",
                "mode",
                "requested_batch",
                "batch",
                "samples",
                "prompt_tokens",
            ),
            "paired",
        )
        a.update(
            clock="http-stream",
            tag="ar",
            whole_decode_tokens=100,
            decode_s=2,
            whole_decode_tok_s=50,
            live_B_tokens=80,
            live_B_seconds=1,
            live_B_tok_s=80,
            decode_tokens=100,
            unaligned_decode_s=2,
            unaligned_decode_tok_s=50,
            output_tokens=101,
            e2e_s=4,
            e2e_tok_s=25.25,
            accept_length=1,
            emit_per_row=1,
            active_row_cycles=100,
            accepted_draft_tokens=0,
            verified_draft_tokens=0,
            accept_rate="",
            speedup_over_ar=1,
            ar_whole_decode_tok_s=50,
        )
        f.check_counts(a, a)
        for key in (
            "speedup_over_ar",
            "input_hash",
            "host",
            "uuid",
            "accept_length",
            "history_hash",
            "whole_decode_tok_s",
        ):
            with self.assertRaises(ValueError):
                f.check_counts(dict(a, **{key: 2}), a)
