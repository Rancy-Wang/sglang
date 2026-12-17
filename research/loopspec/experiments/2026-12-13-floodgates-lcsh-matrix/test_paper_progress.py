import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from paper_monitor import occupied, reconcile
from paper_progress import SHA, progress_rows, validate


class PaperTests(unittest.TestCase):
    def test_monitor_and_summary_reject_old_idle_candidates(self):
        import safety
        import paper_monitor as monitor
        import paper_follow as follow

        devices = {str(i): f"GPU-{i}" for i in range(8)}
        mem = [0, 4, 5, 9, 32, 4, 0, 0]
        inv = "\n".join(f"{i},GPU-{i},{v},{int(i == 5)}" for i, v in enumerate(mem))
        pmon = "\n".join(f"{i} - -" for i in range(8)) + "\n7 123 G"
        with (
            patch.object(monitor, "HOST", "a12"),
            patch.object(safety, "HOST", "a12"),
            patch.object(safety, "command", side_effect=[inv, "GPU-6,111,0", pmon]),
        ):
            state = safety.inventory()
            self.assertEqual(state["idle"], ["GPU-0", "GPU-1"])
            veto = monitor.blocked_devices(devices, state)
            self.assertEqual(veto, {f"GPU-{i}" for i in range(2, 8)})
            legacy = dict(state, idle=list(devices.values()))
            self.assertEqual(
                follow.idle_candidates(legacy, {"blocked": ["GPU-6", "GPU-7"]}),
                {"GPU-0", "GPU-1"},
            )
            for wrong in (dict(state, host="a13"), dict(state, gpus={})):
                self.assertRaises(ValueError, monitor.blocked_devices, devices, wrong)

    def test_veto_handover_rejects_bad_pid_or_active_client(self):
        import paper_monitor as monitor

        with (
            patch.object(monitor.os, "pidfd_open", create=True) as open_fd,
            patch.object(monitor.signal, "pidfd_send_signal", create=True) as send,
        ):
            token = ("789", "123", "boot")
            for state in (
                dict(apps=[("GPU-0", "789", "0")], pmon=[]),
                dict(apps=[], pmon=[("1", "789", "G")]),
            ):
                self.assertRaises(
                    RuntimeError, monitor.replace_previous, token, True, state
                )
            open_fd.assert_not_called()
            with (
                patch.object(monitor, "read", return_value={}),
                patch.object(monitor, "verify_previous", side_effect=RuntimeError),
                patch.object(monitor.os, "close"),
            ):
                self.assertRaises(
                    RuntimeError,
                    monitor.replace_previous,
                    token,
                    True,
                    dict(apps=[], pmon=[]),
                )
            send.assert_not_called()

    def test_idle_requires_positive_pmon_even_at_zero_mib(self):
        import safety

        census = "\n".join(f"{i},GPU-{i},0,0" for i in range(8))
        with (
            patch.object(safety, "HOST", "a13"),
            patch.object(
                safety, "command", side_effect=[census, "", "0 - -\n0 99 C\n1 - -"]
            ),
        ):
            self.assertEqual(safety.inventory()["idle"], ["GPU-1"])
        for invalid in ("0 -", "8 - -", "unknown"):
            with patch.object(safety, "command", side_effect=[census, "", invalid]):
                self.assertRaises(ValueError, safety.inventory)

    def test_only_archive_the_frozen_global_report_failure(self):
        import campaign
        import dispatch
        import paper_progress as pp
        import report
        from prompts import save
        from paper_schema import base_spec, OURO14

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(pp, "PAPER", Path(temp).resolve()),
        ):
            job = next(
                j
                for j in campaign.jobs(True)
                if j["model"] == OURO14 and j["datasets"] == ["AIME25"]
            )
            folder = pp.PAPER / campaign.key(job)
            env = {"sha": SHA}
            b = dict(base_spec(job), env=env, host="a13", uuid="GPU-one")
            save(folder / "binding.json", b)
            rows = [
                dict(
                    model=OURO14,
                    dataset="AIME25",
                    mode="greedy",
                    batch=1,
                    requested_batch=1,
                    clock="http-stream",
                    samples=30,
                    cohort="full",
                    host=b["host"],
                    uuid=b["uuid"],
                    sha=SHA,
                    method=m,
                )
                for m in b["methods"]
            ]
            result = dict(binding=b, rows=rows, issues=[])
            source, marker = folder / "result.json", folder / "failed.json"
            save(source, result)
            digest = report.digest(source.read_bytes())
            root = pp.REPO / "research/loopspec/experiments" / campaign.HERE.name
            error = dict(
                host="a13",
                uuid=b["uuid"],
                error=(
                    f'  File "{root}/dispatch.py", line 175, in launch\n'
                    f'  File "{root}/report.py", line 544, in aggregate\n'
                    f'  File "{root}/report.py", line 568, in _aggregate\n'
                    "ValueError: Hardware provenance missing\n"
                ),
            )

            def recover():
                cell = next(
                    c
                    for c in campaign.matrix()
                    if c["model"] == OURO14 and c["dataset"] == "AIME25"
                )
                return pp.archive_old_report_error(
                    folder,
                    job,
                    dict(cell, status="failed", host="a13", gpu_uuid="GPU-one"),
                    env,
                    report,
                )

            with patch.object(report, "summarize", return_value=result) as reduce:
                for bad in [
                    dict(error, error="OutOfMemoryError"),
                    dict(error, uuid="GPU-two"),
                    dict(error, error=error["error"].replace("launch", "run")),
                ]:
                    save(marker, bad)
                    self.assertFalse(recover())
                    self.assertEqual(pp.read(marker), bad)
                save(marker, error)
                with dispatch.lease(pp.PAPER / "locks" / folder.name):
                    self.assertFalse(recover())
                reduce.assert_not_called()
                reduce.return_value = dict(result, rows=rows[:-1])
                self.assertFalse(recover())
                reduce.return_value = result
                self.assertTrue(recover())
                reduce.assert_called_with(folder, env, write=False)
                self.assertFalse(recover())
                self.assertEqual(
                    pp.read(next(folder.glob("failure-legacy-report-*.json"))), error
                )
                self.assertEqual(report.digest(source.read_bytes()), digest)

    def test_samples(self):
        devices = {"0": "a", "1": "b", "2": "c", "3": "d"}
        self.assertEqual(
            occupied("# gpu pid\n0 - -\n1 99 G\n1 - -\n2 88 C", devices),
            {"b", "c", "d"},
        )
        self.assertEqual(occupied("", devices), set(devices.values()))
        with self.assertRaises(ValueError):
            occupied("N/A", devices)

    def test_only_own_leases(self):
        @contextmanager
        def lease(p):
            try:
                p.mkdir()
            except FileExistsError:
                yield False
                return
            try:
                yield True
            finally:
                p.rmdir()

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            foreign = root / "locks/b"
            foreign.mkdir(parents=True)
            held = {}
            reconcile({"a", "b"}, held, root, lease)
            self.assertEqual(list(held), ["a"])
            reconcile(set(), held, root, lease)
            self.assertTrue(foreign.exists())
            self.assertFalse((root / "locks/a").exists())

    def test_provenance(self):
        job = {"host": "a12", "uuid": "GPU-x", "datasets": ["HumanEval"], "batch": 1}
        row = {
            "host": "a12",
            "uuid": "GPU-x",
            "method": "ar",
            "dataset": "HumanEval",
            "output_ids": [[0]],
            "clock": "http-stream",
            "prefill_s": 0.2,
        }
        validate(row, job, "ar")
        for change in [
            {"host": "a13"},
            {"uuid": "GPU-y"},
            {"output_ids": []},
            {"prefill_s": None},
            {"clock": "engine"},
        ]:
            with self.assertRaises(ValueError):
                validate({**row, **change}, job, "ar")

    def test_tail_and_turns(self):
        c = {
            "batch": 8,
            "full_batches": 20,
            "tail_rows": 4,
            "turns": 1,
            "methods": "ar",
            "status": "running",
            "model": "O",
            "dataset": "HumanEval",
            "decoding_mode": "greedy",
            "host": "a12",
            "gpu_uuid": "GPU-x",
        }
        r = {
            "model": "O",
            "dataset": "HumanEval",
            "mode": "greedy",
            "host": "a12",
            "uuid": "GPU-x",
            "method": "ar",
            "sha": SHA,
            "clock": "http-stream",
            "requested_batch": 8,
            "batch": 8,
            "samples": 160,
            "cohort": "full",
        }
        t = dict(r, cohort="tail", batch=4, samples=4)
        self.assertEqual(
            next(iter(progress_rows(c, [r])))["status"], "full_complete_tail_pending"
        )
        c["status"] = "complete"
        self.assertEqual(
            [p["status"] for p in progress_rows(c, [r, t])], ["method_complete"] * 2
        )
        for rows in [
            [r],
            [r, r],
            [t],
            [r, dict(t, host="a13")],
            [r, dict(t, samples=3)],
        ]:
            with self.assertRaises(ValueError):
                list(progress_rows(c, rows))
        c.update(dataset="MT-Bench", batch=1, full_batches=80, tail_rows=0, turns=2)
        turns = dict(r, dataset="MT-Bench", batch=1, requested_batch=1)
        self.assertEqual(len(list(progress_rows(c, [turns]))), 1)
        with self.assertRaises(ValueError):
            list(progress_rows(c, [dict(turns, samples=80)]))


if __name__ == "__main__":
    unittest.main()
