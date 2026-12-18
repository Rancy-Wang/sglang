"""CPU coverage for the independent Pure v2 launch, scheduler and evidence."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import bench
import pure_paper as p
from paper_repair_plan import parts
from pure_cli import ouro_pure_alias as alias
from pure_evidence import DRAFT, MODEL, TAG, V2_WEIGHT, inspect_item, options


class Pure(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(p.PILOTS), 2)
        for sampling in (True, False):
            specs = [s for s in p.SPECS.values() if s["sampling"] == sampling]
            self.assertEqual(len(specs), 15)
            self.assertEqual(
                sorted(
                    (s["datasets"][0], s["batch"], b)
                    for s in specs
                    for part, b, _ in parts(s)
                    if part == "tail"
                ),
                [(ds, i, 4) for ds in ("HumanEval", "MATH-500") for i in (8, 16)],
            )
            self.assertEqual({s["datasets"][0] for s in specs}, set(bench.DATASETS))

    def test_cli_restriction(self):
        self.assertEqual(DRAFT, alias.DRAFT)
        self.assertEqual(V2_WEIGHT, alias.WEIGHT)
        with patch.object(Path, "is_file", return_value=True):
            cmd = bench.service_command(
                MODEL, "dflash2", 11342, 16, 1024, paired_draft=DRAFT, pure_v2=True
            )
            self.assertEqual(cmd[cmd.index("--speculative-algorithm") + 1], "DFLASH2")
            self.assertNotIn("LCSH", cmd)
            for method, path in (
                ("ar", DRAFT),
                ("dflash2", None),
                ("dflash2", DRAFT.parent / "other"),
                ("lcsh-dflash2", DRAFT),
            ):
                with self.assertRaises(ValueError):
                    bench.service_command(
                        MODEL, method, 11342, 1, 512, paired_draft=path, pure_v2=True
                    )
            with self.assertRaises(ValueError):
                bench.service_command(
                    MODEL, "dflash2", 11342, 1, 512, paired_draft=DRAFT
                )
        self.assertIsNone(alias.resolve("LCSH", str(DRAFT)))
        with self.assertRaises(ValueError):
            alias.resolve("DFLASH2", "/other")
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(alias, "DRAFT", Path(d).resolve()),
        ):
            (Path(d) / "config.json").write_text("{}")
            (Path(d) / "export-manifest.json").write_text("{}")
            with self.assertRaises(ValueError):
                alias.resolve("DFLASH2", str(alias.DRAFT))

    def test_original_card_wins(self):
        name = next(iter(p.SPECS))
        state = {"host": "a10", "gpus": {"new": {"index": 2}, "old": {"index": 4}}}
        approval = {
            "env": {"sha": "test"},
            "sources": {name: [{"host": "a10", "uuid": "old", "group": "source"}]},
        }
        self.assertEqual(p.choose([name], state, "old", approval, {}, 400), name)
        self.assertIsNone(p.choose([name], state, "new", approval, {}, 400))
        self.assertIsNone(p.choose([name], state, "new", approval, {"old": 300}, 400))
        self.assertEqual(
            p.choose([name], state, "new", approval, {"old": 280}, 400), name
        )
        self.assertIsNone(p.binding(name, state, "new", approval)["original"])
        self.assertEqual(p.binding(name, state, "old", approval)["original"], "source")

    def test_stream_integrity(self):
        job = {
            "env": {"sha": "s"},
            "pure26": True,
            "sampling": True,
            "batch": 1,
            "limit": 2,
            "input_sha256": "i",
        }
        row = {
            "host": "a11",
            "uuid": "gpu",
            "method": "dflash2",
            "sha": "s",
            "dataset": "BBH",
            "input_hash": "i",
        }
        raw = [
            {
                "sent": 0,
                "events": [[1, 1], [2, 2]],
                "output_ids": [8, 9],
                "rid": "x",
                "meta": {
                    "id": "x",
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "finish_reason": {"type": "length"},
                    "spec_verify_ct": 1,
                    "spec_num_correct_drafts": 0,
                    "spec_num_proposed_drafts": 7,
                },
            }
        ]
        item = bench.http_metrics(raw, 1, "dflash2", (1, 0, 7), {2})
        item.update(
            row, tag=TAG, draft_sha256=V2_WEIGHT, sampling_params=options(job, {2})
        )

        def inspect(x, seen):
            inspect_item(x, [[5]], {2}, job, row, seen)

        seen = set()
        inspect(item, seen)
        self.assertEqual(item["sampling_params"]["top_p"], 0.7)
        with self.assertRaises(ValueError):
            inspect(item, seen)
        for k, v in [
            ("uuid", "wrong"),
            ("input_hash", "bad"),
            ("sampling_params", {}),
            ("draft_sha256", "wrong"),
            ("decode_s", 2.5),
        ]:
            with self.assertRaises(ValueError):
                inspect(dict(item, **{k: v}), set())
