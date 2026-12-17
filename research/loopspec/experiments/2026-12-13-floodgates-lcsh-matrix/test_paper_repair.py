import tempfile
from collections import Counter
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import bench
import paper_repair as run
import paper_repair_plan as p


class Repair(TestCase):
    def test_scope(self):
        work = p.plan()
        self.assertEqual(
            Counter((s["model"], s["sampling"]) for s in work.values()),
            {
                (p.OURO26, False): 7,
                (p.OURO26, True): 9,
                (p.RAVEN, True): 2,
                (p.OURO14, False): 15,
                (p.OURO14, True): 15,
            },
        )
        for s in work.values():
            self.assertEqual(p.methods(s)[0], "ar")
            self.assertEqual(p.engine(s), p.ENGINE if s["sampling"] else p.SHA)
            if s["model"] == p.OURO14:
                self.assertEqual(p.methods(s), ("ar", "dflash2-v2", p.V2))
            if s["model"] == p.RAVEN:
                self.assertEqual(p.methods(s), p.COMMON)
                self.assertEqual(list(p.parts(s))[-1], ("tail", 4, 1))
            if s["model"] == p.OURO26:
                self.assertIn(p.V2, p.methods(s))
                if s["sampling"]:
                    self.assertIn("lcs", p.methods(s))

    def test_no_cross_pairing(self):
        row = dict(
            method="ar",
            clock="http-stream",
            whole_decode_tok_s=3,
            host="a11",
            uuid="u",
            sha=p.ENGINE,
            model=p.OURO26,
            dataset="GSM8K",
            requested_batch=1,
            batch=1,
            mode="sampling",
            cohort="full",
            input_hash="x",
            history_hash="",
            samples=10,
            prompt_tokens=20,
        )
        fast = dict(row, method="lcs", whole_decode_tok_s=6)
        self.assertEqual(run.paired(fast, row)["speedup_over_ar"], 2)
        for k in (
            "uuid",
            "host",
            "input_hash",
            "history_hash",
            "cohort",
            "mode",
            "clock",
            "sha",
            "samples",
            "prompt_tokens",
        ):
            with self.assertRaises(ValueError):
                run.paired({**fast, k: "bad"}, row)

    def test_four_checks(self):
        u = p.A11[0]
        state = dict(
            host="a11",
            time=10,
            gpus={k: dict(index=i, memory=4, util=0) for i, k in enumerate(p.A11)},
            idle=list(p.A11),
            apps=[],
            pmon=[[str(i), "-", "-"] for i in range(8)],
        )
        with patch.object(run.time, "time", return_value=12):
            self.assertEqual(run.available(state, "a11"), list(p.A11))
            for change in (
                dict(apps=[[u, "7", "0"]]),
                dict(pmon=state["pmon"][1:]),
                dict(pmon=state["pmon"] + [["0", "123", "G"]]),
                dict(gpus={**state["gpus"], u: dict(index=0, memory=5, util=0)}),
                dict(gpus={**state["gpus"], u: dict(index=0, memory=0, util=1)}),
            ):
                self.assertNotIn(u, run.available({**state, **change}, "a11"))
            with self.assertRaises(ValueError):
                run.available({**state, "time": 1}, "a11")

    def test_immutable_binding(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "b.json"
            run.exclusive(f, {"uuid": "a"})
            run.exclusive(f, {"uuid": "a"})
            with self.assertRaises(ValueError):
                run.exclusive(f, {"uuid": "b"})

    def test_draft_routes(self):
        with patch.object(Path, "is_file", return_value=True):
            for model, tag, expected in [
                (p.OURO14, p.V2, p.D14),
                (p.OURO14, "dflash2-v2", p.D14),
                (p.OURO26, p.V2, p.V2_WEIGHT),
            ]:
                path, sha = p.draft(model, tag)
                self.assertEqual(sha, expected)
                cmd = bench.service_command(
                    model, tag.removesuffix("-v2"), 21000, 16, 512, paired_draft=path
                )
                self.assertEqual(
                    cmd[cmd.index("--speculative-draft-model-path") + 1], str(path)
                )
                self.assertEqual(cmd[cmd.index("--mem-fraction-static") + 1], "0.88")
                with self.assertRaises(ValueError):
                    bench.service_command(
                        model, "ar", 21000, 16, 512, paired_draft=path
                    )
        with self.assertRaises(ValueError):
            p.draft(p.OURO26, "dflash2-v2")
