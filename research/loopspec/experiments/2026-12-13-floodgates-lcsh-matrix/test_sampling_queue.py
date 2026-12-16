import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import sampling_queue as queue


class Retest(unittest.TestCase):
    def test_plan(self):
        plan = list(queue.plan())
        self.assertEqual(Counter(m for s, m in plan), {"lcs": 60, queue.HYBRID: 15})
        self.assertEqual(len({(queue.key(s), m) for s, m in plan}), 75)
        self.assertTrue(all(s["sampling"] for s, m in plan))
        self.assertEqual(sum(len(list(queue.cohorts(s))) for s, m in plan), 95)
        for s, m in plan:
            self.assertTrue(
                queue.permitted(
                    dict(
                        s,
                        host="a12",
                        method=m,
                        methods=[m],
                        draft_sha256=queue.V2_WEIGHT if m == queue.HYBRID else None,
                    )
                )
            )

    def test_scope(self):
        t = dict(
            model=queue.OURO26,
            method=queue.HYBRID,
            methods=[queue.HYBRID],
            host="a13",
            sampling=True,
            draft_sha256=queue.V2_WEIGHT,
        )
        for d in (
            dict(host="a10"),
            dict(host="a11"),
            dict(model=queue.MODELS[1]),
            dict(sampling=False),
            dict(draft_sha256=queue.V1_26_WEIGHT),
            dict(method="ar", methods=["ar"]),
            dict(method="dflash2", methods=["dflash2"]),
            dict(methods=["ar", queue.HYBRID]),
        ):
            self.assertFalse(queue.permitted({**t, **d}))

    def test_pair(self):
        ar = dict(
            method="ar",
            host="a13",
            uuid="GPU-x",
            input_hash="a",
            model=queue.OURO26,
            dataset="MBPP",
            mode="sampling",
            batch=1,
            requested_batch=1,
            prompt_tokens=128,
            clock="http-stream",
            samples=500,
            cohort="full",
            sha=queue.SHA,
            whole_decode_tok_s=10,
        )
        old = dict(
            ar, method="lcs", whole_decode_tok_s=20, accept_length=2.2, accept_rate=0.5
        )
        new = dict(old, whole_decode_tok_s=30, sha=queue.ENGINE)
        r = queue.compare(new, ar, old)
        self.assertEqual((r["speedup_over_ar"], r["new_over_old"]), (3, 1.5))
        self.assertEqual((r["sha"], r["ar_sha"]), (queue.ENGINE, queue.SHA))
        self.assertIsNone(queue.compare(new, None, None)["speedup_over_ar"])
        for k in (
            "host",
            "uuid",
            "mode",
            "cohort",
            "input_hash",
            "prompt_tokens",
            "batch",
            "sha",
            "clock",
            "samples",
        ):
            with self.assertRaises(ValueError):
                queue.compare(new, dict(ar, **{k: "bad"}), old)

    def test_release(self):
        with tempfile.TemporaryDirectory() as d, patch.object(queue, "BASE", Path(d)):
            with self.assertRaises(FileNotFoundError):
                queue.require({})
            p = Path(d) / "sampling-approval.json"
            queue.same_or_write(
                p,
                dict(
                    env={},
                    old_sha=queue.SHA,
                    points=75,
                    sha256=[],
                    draft_sha256=queue.V2_WEIGHT,
                ),
            )
            with self.assertRaises(ValueError):
                queue.require({})
            with self.assertRaises(ValueError):
                queue.same_or_write(p, {})

    def test_resume(self):
        job = dict(
            method="lcs",
            host=queue.HOST,
            uuid="GPU-x",
            input_sha256="a",
            draft_sha256=None,
            batch=1,
            datasets=["MBPP"],
            limit=2,
            repeats=1,
        )
        case = dict(dataset="MBPP", rows=[dict(input_ids=[45])], stops=[1])

        def run(ids, limit, stops):
            return dict(
                clock="http-stream",
                output_tokens=2,
                decode_tokens=1,
                output_ids=[[2, 1]],
                prompt_tokens=1,
                prefill_s=1,
                decode_s=1,
                active_row_cycles=1,
                accepted_draft_tokens=0,
                verified_draft_tokens=0,
            )

        with tempfile.TemporaryDirectory() as d:
            sub = Path(d)
            self.assertEqual(queue.requests(sub, job, [case]), 1)
            queue.requests(sub, job, [case], run)
            self.assertEqual(
                queue.requests(
                    sub, job, [case], lambda *a: self.fail("duplicate request")
                ),
                0,
            )
            with self.assertRaises(ValueError):
                queue.requests(sub, dict(job, uuid="GPU-y"), [case], run)

    def test_tail_separate(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(queue, "PAPER", Path(d) / "source"),
            patch.object(queue, "BASE", Path(d) / "new"),
        ):
            name = "lcs/orig/tail"
            task = dict(cohort="tail")
            self.assertEqual(queue.state(name, task), "await_ar")
            queue.save(queue.PAPER / "orig/full/ar/done.json", {"ok": True})
            self.assertEqual(queue.state(name, task), "ready")
            queue.save(queue.BASE / name / "result.json", dict(ar_sha=None))
            self.assertEqual(queue.state(name, task), "measured_without_ar")


if __name__ == "__main__":
    unittest.main()
