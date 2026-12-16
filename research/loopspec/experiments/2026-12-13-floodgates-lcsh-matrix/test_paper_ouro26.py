import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import bench
import campaign
import dispatch
import paper_ouro26 as p
import paper_v2_report as v
import watch_claims as guards
from prompts import save


class Version(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.extra = self.base / p.V2_SEGMENT
        self.enterContext(
            patch.multiple(
                p,
                HOST="a13",
                PAPER=self.base,
                EXTRA=self.extra,
                ROOT=self.base / "scratch",
            )
        )
        self.enterContext(patch.multiple(guards, HOST="a13", PAPER=self.base))
        self.enterContext(
            patch.dict(os.environ, LOOPSPEC_ADDENDUM="1", LOOPSPEC_OURO26="1")
        )
        self.env = {"sha": p.SHA}
        self.uuid = "GPU-test"
        self.spec = next(
            j for j in p.PLAN if j["datasets"] == ["AIME25"] and not j["sampling"]
        )
        self.b = dict(self.spec, host="a13", uuid=self.uuid, env=self.env)
        self.name = p.key(self.spec)
        self.source = self.base / self.name
        self.dest = self.extra / self.name

    def test_only_coalesce_lease_flips(self):
        from paper_follow import change_key

        initial = {v.STATUS: "row,queued\n", v.SUMMARY: "first"}
        self.assertEqual(
            change_key(initial), change_key({**initial, v.STATUS: "row,running\n"})
        )
        for change in (
            {v.STATUS: "row,failed\n"},
            {v.STATUS: "row,complete\n"},
            {v.SUMMARY: "next"},
        ):
            self.assertNotEqual(change_key(initial), change_key({**initial, **change}))

    def test_shutdown_after_all_requests(self):
        sub = self.dest / "full"
        directory = sub / p.METHOD
        first, second = self.commands()
        save(self.source / "full" / p.METHOD / "launch.json", dict(command=first))
        save(directory / "launch.json", dict(command=second))
        save(sub / "cases.json", [dict(stops=[2], rows=[dict(input_ids=[1])])])
        job = dict(self.b, **p.VERSION, input_sha256=p.checksum(sub / "cases.json"))
        self.assertFalse(p.recover(sub, job))
        log = directory / "3.log"
        meta = dict(
            pid=12,
            start=2,
            host="a13",
            uuid=self.uuid,
            log=str(log),
            cmd=[sys.executable, str(p.HERE / "bench.py"), str(sub), p.METHOD],
        )
        save(directory / "3.launch.json", meta)
        save(directory / "3.exit.json", dict(meta, exit=-2, end=6))
        save(directory / "3.launch.yield.json", dict(bench=12, other=[42], time=5))
        args = dict(
            model_path=str(p.TARGET),
            speculative_algorithm="LCSH",
            speculative_draft_model_path=str(p.DRAFT),
            ouro_decode_profile="optimized",
        )
        (directory / "server-3000000000.log").write_text(f"server_args={args}\n")
        row = dict(
            host="a13",
            uuid=self.uuid,
            method=p.METHOD,
            clock="http-stream",
            dataset="AIME25",
            draft_sha256=p.V2_WEIGHT,
            output_ids=[[5, 2]],
            prompt_tokens=1,
            output_tokens=2,
            index=0,
            turn=0,
            rep=0,
            raw=[
                dict(
                    output_ids=[5, 2], meta=dict(prompt_tokens=1, request_finished_ts=4)
                )
            ],
            accepted_draft_tokens=1,
            verified_draft_tokens=2,
            decode_tokens=1,
            active_row_cycles=1,
            decode_s=1,
            prefill_s=0.1,
        )
        path = directory / "0-0-0.json"
        with patch.object(p, "check_job"):
            log.write_text("Interrupted before completion")
            save(path, row)
            with self.assertRaises(ValueError):
                p.recover(sub, job)
            log.write_text("in server\n    proc.wait(timeout=90)\nKeyboardInterrupt")
            for field in ("host", "uuid", "draft_sha256", "turn"):
                save(path, dict(row, **{field: "wrong"}))
                with self.assertRaises(ValueError):
                    p.recover(sub, job)
                self.assertFalse((directory / "done.json").exists())
            save(path, row)
            with self.assertRaises(ValueError):
                p.shutdown_proof(directory, job, 5.1)
            self.assertTrue(p.recover(sub, job))
            self.assertEqual(
                p.read(directory / "shutdown-recovery.json")["requests"][path.name],
                p.checksum(path),
            )
            self.assertEqual(p.read(path), row)

    def test_matrix(self):
        self.assertEqual(len(p.PLAN), 30)
        self.assertEqual(sum(len(list(p.cohorts(b))) for b in p.PLAN), 38)
        self.assertEqual(
            {b["datasets"][0] for b in p.PLAN if b["batch"] > 1},
            {"MATH-500", "HumanEval"},
        )
        self.assertEqual(
            p.VERSION, dict(methods=["lcsh-dflash2"], draft_sha256=p.V2_WEIGHT)
        )
        for b in p.PLAN:
            self.assertEqual(b["methods"][-2:], ["dflash2", "lcsh-dflash2"])

    def test_only_first_party_idle_card_and_no_repeats(self):
        save(self.source / "result.json", {})
        self.assertEqual(p.candidate([self.b], self.uuid), self.b)
        self.assertIsNone(p.candidate([self.b], "other"))
        for host in ("a10", "a11", "a12"):
            self.assertIsNone(p.candidate([dict(self.b, host=host)], self.uuid))
        self.assertIsNone(p.candidate([self.b, dict(self.b, sampling=True)], self.uuid))
        for path in (
            self.extra / "pause",
            self.base / "locks" / self.name,
            self.extra / "locks" / self.name,
            self.dest / "result.json",
            self.dest / "failed.json",
            self.source / "failed.json",
        ):
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
            self.assertIsNone(p.candidate([self.b], self.uuid))
            path.unlink()

    def commands(self, batch=1):
        with patch.object(Path, "exists", return_value=True):
            first = bench.service_command(p.MODEL, p.METHOD, 1111, batch, 640)
            second = bench.service_command(p.MODEL, p.METHOD, 2222, batch, 640, v2=True)
        return first, second

    def test_service_accepts_only_v2_lcsh_and_exact_arguments(self):
        for batch in (1, 2, 4, 8, 16):
            first, second = self.commands(batch)
            save(self.source / "full" / p.METHOD / "launch.json", dict(command=first))
            p.check_command(second, self.dest / "full")
            self.assertIn(str(p.V1), first)
            self.assertIn(str(p.DRAFT), second)
            for change in (
                dict(zip(["0.88"], ["0.70"])),
                {str(p.DRAFT): str(p.V1)},
                {"LCSH": "DFLASH"},
            ):
                with self.assertRaises(ValueError):
                    p.check_command(
                        [change.get(k, k) for k in second], self.dest / "full"
                    )
        for method in ("dflash2", "ar", "lcs"):
            with self.assertRaises(ValueError):
                bench.service_command(p.MODEL, method, 1111, 1, 640, v2=True)

    def test_guard_scope(self):
        self.assertEqual(guards.guard_directory(self.base), self.extra)
        d = self.dest / "full" / p.METHOD
        job = dict(self.b, **p.VERSION)
        cmd = [sys.executable, str(guards.HERE / "bench.py"), str(d.parent), d.name]
        parent = [
            sys.executable,
            str(guards.HERE / "dispatch.py"),
            "main",
            "--finish-ouro26",
            "--worker",
            self.uuid,
            "--sha",
            p.SHA,
        ]
        meta = dict(cmd=cmd, uuid=self.uuid, host="a13")
        self.assertTrue(guards.valid_worker(cmd, parent, job, meta, d))
        self.assertFalse(
            guards.valid_worker(
                cmd, parent, dict(job, draft_sha256=p.V1_26_WEIGHT), meta, d
            )
        )
        self.assertFalse(
            guards.valid_worker(cmd, parent, job, meta, self.source / "full" / p.METHOD)
        )
        with patch.object(guards, "HOST", "a10"), self.assertRaises(RuntimeError):
            guards.guard_directory(self.base)

    def test_pairing(self):
        row = dict(
            model=p.MODEL,
            stage="main",
            method=p.METHOD,
            sha=p.SHA,
            host="a13",
            uuid=self.uuid,
            cohort="tail",
            requested_batch=8,
            batch=4,
            samples=4,
            clock="http-stream",
            input_hash="a" * 64,
            dataset="MATH-500",
            mode="greedy",
            prompt_tokens=44,
            whole_decode_tok_s=120,
            accept_length=3,
            accept_rate=0.5,
        )
        ar = dict(row, method="ar", whole_decode_tok_s=60)
        v1 = dict(row, whole_decode_tok_s=100)
        result = p.compare(row, ar, v1)
        self.assertEqual(
            (result["speedup_over_ar"], result["speedup_over_v1"]), (2, 1.2)
        )
        for field in (
            "uuid",
            "host",
            "clock",
            "sha",
            "samples",
            "cohort",
            "input_hash",
            "prompt_tokens",
            "requested_batch",
            "batch",
        ):
            with self.assertRaises(ValueError):
                p.compare(row, dict(ar, **{field: "other"}), v1)

    def test_original_never_rewritten(self):
        first, second = self.commands()
        save(self.extra / "verified-a13.json", p.proof(self.env, "a13"))
        source = self.source / "full"
        save(source / "cases.json", [{}])
        digest = p.checksum(source / "cases.json")
        save(source / "job.json", dict(self.b, requested_batch=1, input_sha256=digest))
        for method, cmd in (
            ("ar", first[: first.index("--speculative-algorithm")]),
            (p.METHOD, first),
        ):
            save(
                source / method / "launch.json",
                dict(command=cmd, host="a13", uuid=self.uuid),
            )
            save(source / method / "done.json", dict(ok=True))
        row = dict(
            model=p.MODEL,
            stage="main",
            method=p.METHOD,
            sha=p.SHA,
            host="a13",
            uuid=self.uuid,
            cohort="full",
            requested_batch=1,
            batch=1,
            samples=30,
            clock="http-stream",
            input_hash=digest,
            dataset="AIME25",
            mode="greedy",
            prompt_tokens=44,
            whole_decode_tok_s=120,
            accept_length=3,
            accept_rate=0.5,
        )
        ar = dict(row, method="ar", whole_decode_tok_s=60)
        v1 = dict(row, whole_decode_tok_s=100, speedup_over_ar=100 / 60)
        save(
            self.source / "result.json", dict(binding=self.b, issues=[], rows=[ar, v1])
        )
        before = p.checksum(self.source / "result.json")

        def run(sub, method, uuid, guards, **kwargs):
            self.assertEqual(method, p.METHOD)
            save(
                sub / method / "launch.json",
                dict(command=second, host="a13", uuid=uuid),
            )
            save(sub / method / "done.json", dict(ok=True))
            return True

        with (
            patch.object(p, "assigned", return_value=[self.b]),
            patch.object(campaign, "HOST", "a13"),
            patch.object(campaign, "split", return_value={1: [{}]}),
            patch.object(p, "verify_export"),
            patch.object(p, "measure_method", side_effect=run) as launched,
            patch("paper_progress.measure", return_value=row),
        ):
            for _ in range(2):
                p.run_one(self.env, self.uuid, dispatch.lease, lambda *_: True)
            launched.assert_called_once()
        self.assertEqual(p.checksum(self.source / "result.json"), before)
        self.assertEqual(p.read(self.dest / "result.json")["source_sha256"], before)
        with patch.object(p, "bindings", return_value=[self.b]):
            data = p.snapshot(self.env)
        self.assertEqual(v.parse(data[v.SUMMARY])[0]["draft_sha256"], p.V2_WEIGHT)
        self.assertIn("1/30", v.render(data)[1])

    def test_full_ledger_and_report(self):
        directory = Path(__file__).resolve().parent
        ledger = v.parse((directory / "matrix-status.csv").read_text())
        main = v.parse((directory / "main-summary-f4df24412.csv").read_text())
        refs = {
            (v.index(r), r["cohort"], r["method"]): r
            for r in main
            if r["model"] == p.MODEL
        }
        rows = []
        test_rows = []
        for cell in ledger:
            if cell["model"] != p.MODEL:
                continue
            k = v.index(cell)
            parts = ["full"] + (["tail"] if int(cell["tail_rows"]) else [])
            complete = cell["status"] == "complete"
            hashes = {}
            for part in parts:
                hashes[part] = "a" * 64
                if complete:
                    ar, r = refs[k, part, "ar"], refs[k, part, p.METHOD]
                    hashes[part] = r["input_hash"]
                    # Offline fixture only, exercise the exact v1 denominator and tail.
                    new = {f: r[f] for f in v.HEADERS[v.SUMMARY] if f in r}
                    new.update(
                        draft_sha256=p.V2_WEIGHT,
                        v1_draft_sha256=p.V1_26_WEIGHT,
                        ar_whole_decode_tok_s=ar["whole_decode_tok_s"],
                        speedup_over_v1="1.0",
                        **{
                            "v1_" + f: r[f]
                            for f in (
                                "whole_decode_tok_s",
                                "accept_length",
                                "accept_rate",
                                "speedup_over_ar",
                            )
                        },
                    )
                    test_rows.append(new)
            rows.append(
                dict(
                    group="__".join(("main", p.MODEL, *k)),
                    model=p.MODEL,
                    dataset=k[0],
                    batch=k[1],
                    decoding_mode=k[2],
                    method=p.METHOD,
                    host=cell["host"],
                    gpu_uuid=cell["gpu_uuid"],
                    sha=p.SHA,
                    draft_sha256=p.V2_WEIGHT,
                    v1_draft_sha256=p.V1_26_WEIGHT,
                    input_hash=hashes["full"],
                    tail_input_hash=hashes.get("tail", ""),
                    status="complete" if complete else "waiting_for_v1",
                    source_sha256="f" * 64 if complete else "",
                )
            )
        files = {
            v.STATUS: v.table(v.STATUS, rows),
            v.SUMMARY: v.table(v.SUMMARY, test_rows),
        }
        self.assertEqual(v.validate(v.packet(files), ledger, main, files), files)
        md, _ = v.merge("## 正式队列", files)
        self.assertEqual(v.merge(md, files)[0], md)
        for r in (
            test_rows[:-1],
            test_rows + [test_rows[0]],
            [dict(test_rows[0], speedup_over_ar=0), *test_rows[1:]],
        ):
            with self.assertRaises(ValueError):
                v.validate(
                    v.packet({**files, v.SUMMARY: v.table(v.SUMMARY, r)}),
                    ledger,
                    main,
                    {k: "" for k in files},
                )
