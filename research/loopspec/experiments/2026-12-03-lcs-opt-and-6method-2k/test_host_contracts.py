"""CPU contracts for phase ownership, bounded admission and acquisition.

Native runtime tests require the project environment; no CUDA device is needed.
The standalone stream tests also run on the local machine without Torch.
"""
from contextlib import contextmanager
from importlib.util import find_spec
import importlib.util
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import bench_sglang_4methods as bench
import profile_service as acquire
import bench_official_references as official

os.environ.setdefault("SGLANG_RECURRENT_TRACE", "1")
HAS_TORCH = find_spec("torch") is not None
VALIDATE_PATH = Path(__file__).resolve().parent.parent / "2026-12-02-lcs-lcsh-engineering/validate_service.py"
validate_spec = importlib.util.spec_from_file_location("quality_service", VALIDATE_PATH)
quality = importlib.util.module_from_spec(validate_spec)
validate_spec.loader.exec_module(quality)


class Request:
    def __init__(self, rid):
        self.rid, self.done = rid, False
        self.kv = SimpleNamespace(kv_allocated_len=2048)

    def finished(self):
        return self.done


@unittest.skipUnless(HAS_TORCH, "native CPU contracts require the project Torch environment")
class TestPhaseOwnership(unittest.TestCase):
    def setUp(self):
        import torch
        from sglang.srt.speculative.lcs_worker import LCSWorker
        self.torch = torch
        self.worker = object.__new__(LCSWorker)
        self.worker.contexts = {}
        self.worker.policy = SimpleNamespace(loops_per_stage=1, private_kv=False)

    def batch(self, prefix, phases):
        reqs = [Request(f"{prefix}-{i}") for i in range(len(phases))]
        for req, phase in zip(reqs, phases):
            self.worker.contexts[req.rid] = SimpleNamespace(
                req=req, phase=phase, length=2048, cycles=0, generated=0)
        return SimpleNamespace(reqs=reqs, sampling_info=object(), spec_info=object())

    def test_homogeneous_work_keeps_identity_through_forward_and_trace(self):
        from sglang.srt.utils import recurrent_trace
        batch = self.batch("same", [0, 0, 0])
        sampling, spec = batch.sampling_info, batch.spec_info
        self.worker._forward_group = Mock(return_value=[])
        with patch("sglang.srt.speculative.lcs_worker.split_batch", side_effect=AssertionError("unnecessary split")):
            recurrent_trace.start()
            try:
                self.worker.forward_recurrent([batch], coalesce=True)
                self.assertTrue(any(r.get("input", {}).get("coalesce") is True
                                    for r in recurrent_trace._records))
            finally:
                recurrent_trace._active = False
                recurrent_trace._records.clear()
        self.worker._forward_group.assert_called_once_with([batch], None, coalesce=True)
        self.assertIs(batch.sampling_info, sampling)
        self.assertIs(batch.spec_info, spec)

    def test_mixed_admission_splits_but_existing_phase_cohorts_share_one_forward(self):
        mixed = self.batch("mixed", [0, 2])
        left, right = [SimpleNamespace(reqs=[r]) for r in mixed.reqs]
        with patch("sglang.srt.speculative.lcs_worker.split_batch", return_value=[left, right]) as split:
            self.assertEqual(self.worker.split_recurrent_batch(mixed), [left, right])
            split.assert_called_once_with(mixed)
        self.worker._forward_group = Mock(return_value=[])
        with patch("sglang.srt.speculative.lcs_worker.split_batch", side_effect=AssertionError("cohort identity lost")):
            self.worker.forward_recurrent([left, right], coalesce=False)
        self.worker._forward_group.assert_called_once_with([left, right], None, coalesce=False)

    def test_publish_preserves_rows_with_different_acceptance_and_partial_cohort(self):
        torch, worker = self.torch, self.worker
        complete = self.batch("complete", [3, 3])
        partial = self.batch("partial", [1, 1])
        planned = [(batch, worker.contexts[req.rid]) for batch in (complete, partial) for req in batch.reqs]
        worker.block_width, worker.stages, worker.hybrid, worker.use_graphs = 4, 4, None, True
        worker.reservations = torch.arange(8)
        worker.allocator = Mock()
        host = torch.arange(24, dtype=torch.int64)
        host[20:24] = torch.tensor([2, 3, 0, 0])
        graph = SimpleNamespace(batch=4, relay=torch.tensor([[90, 91, 92, 93], [2050, 2051, 2048, 2048]]))
        outputs = worker._publish_cycle(planned, graph, [2, 3, 0, 0], host, None)
        self.assertEqual(len(outputs), 1)
        batch, result = outputs[0]
        self.assertIs(batch, complete)
        self.assertEqual(result.next_token_ids.tolist(), list(range(8)))
        self.assertEqual(result.accept_lens.tolist(), [2, 3])
        self.assertEqual(result.new_seq_lens.tolist(), [2050, 2051])
        self.assertEqual([c.length for _, c in planned], [2050, 2051, 2048, 2048])
        self.assertEqual([c.cycles for _, c in planned], [1, 1, 0, 0])
        self.assertEqual(worker.allocator.free_unmodified.call_args.args[0].tolist(), [5, 6, 7])
        self.assertIsNone(worker.reservations)


@unittest.skipUnless(HAS_TORCH, "native CPU contracts require the project Torch environment")
class TestInitialAdmission(unittest.TestCase):
    def setUp(self):
        from sglang.srt.managers.schedule_batch import NextBatchPlan
        from sglang.srt.managers.scheduler_components.recurrent import RecurrentScheduler
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        self.mode, self.plan_type = ForwardMode, NextBatchPlan
        policy = SimpleNamespace(stages=4, uses_recurrent_future_map=False,
                                 recurrent_decode_steps=1, split_recurrent_batch=lambda b: [b])
        self.scheduler = SimpleNamespace(
            model_worker=SimpleNamespace(recurrent_policy=policy), enable_overlap=False,
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(recurrent_runner=object(),
                model=SimpleNamespace(config=SimpleNamespace(total_ut_steps=4)))),
            waiting_queue=[], chunked_req=None,
            update_running_batch=Mock(side_effect=lambda b: b), stash_chunked_request=Mock())
        self.component = RecurrentScheduler(self.scheduler)
        self.scheduler.get_new_batch_prefill = Mock(side_effect=self.admit)
        self.schedule_time = patch("sglang.srt.managers.scheduler_components.recurrent.set_schedule_time_batch")
        self.schedule_time.start()
        self.addCleanup(self.schedule_time.stop)

    def batch(self, reqs, mode=None):
        mode = self.mode.DECODE if mode is None else mode

        class Batch:
            def __init__(self):
                self.reqs, self.forward_mode = list(reqs), mode
                self.chunked_req, self.is_prefill_only, self.batch_is_full = None, False, False
                self.extend_num_tokens = 0

            def is_empty(self):
                return not self.reqs

            def filter_batch(self, reqs_to_exclude=None):
                self.reqs = [r for r in self.reqs if not r.finished() and r not in (reqs_to_exclude or [])]

            def merge_batch(self, other):
                self.reqs += other.reqs

        return Batch()

    def admit(self, view):
        req = self.scheduler.chunked_req
        if req is None and self.scheduler.waiting_queue:
            req = self.scheduler.waiting_queue.pop(0)
        return self.plan_type(batch_to_run=self.batch([req], self.mode.EXTEND) if req else None,
                              running_batch=view)

    def complete_prefill(self, plan):
        work = plan.batch_to_run.recurrent_plan[0]
        self.component.pending.remove(work)
        self.component.completed.append(work.batch)

    def test_initial_cohort_drains_without_waiting_for_a_later_request(self):
        a, b, c, late = [Request(x) for x in ("a", "b", "c", "late")]
        self.scheduler.waiting_queue[:] = [b, c]
        first = self.component.next_batch(self.batch([a]))
        self.scheduler.update_running_batch.assert_not_called()
        self.assertEqual(self.component.initial_prefill_cohort, {b, c})
        self.complete_prefill(first)
        self.scheduler.waiting_queue.append(late)
        second = self.component.next_batch(first.running_batch)
        self.scheduler.update_running_batch.assert_not_called()
        self.assertEqual(self.component.initial_prefill_cohort, {b, c})
        self.complete_prefill(second)
        third = self.component.next_batch(second.running_batch)
        self.assertEqual(third.batch_to_run.reqs, [a, b, c])
        self.assertTrue(third.batch_to_run.forward_mode.is_decode())
        self.assertTrue(self.component.decode_started)
        self.assertTrue(any(late in w.batch.reqs and w.batch.forward_mode.is_extend()
                            for w in self.component.pending))

    def test_capacity_blocked_prefill_allows_decode_to_release_resources(self):
        a, b = Request("a"), Request("b")
        self.scheduler.waiting_queue[:] = [b]
        self.scheduler.get_new_batch_prefill.side_effect = lambda view: self.plan_type(batch_to_run=None, running_batch=view)
        result = self.component.next_batch(self.batch([a]))
        self.assertTrue(result.batch_to_run.forward_mode.is_decode())
        self.assertEqual(result.batch_to_run.reqs, [a])
        self.assertTrue(self.component.decode_started)

    def test_chunked_initial_request_is_kept_in_prefill_cohort(self):
        a, chunk = Request("a"), Request("chunk")
        self.component.chunks.append(chunk)
        result = self.component.next_batch(self.batch([a]))
        self.assertEqual(result.batch_to_run.reqs, [chunk])
        self.assertTrue(result.batch_to_run.forward_mode.is_extend())
        self.scheduler.update_running_batch.assert_not_called()
        self.assertIn(chunk, self.component.initial_prefill_cohort)

    def test_late_admission_and_idle_reset(self):
        a, late = Request("a"), Request("late")
        self.component.decode_started = True
        self.scheduler.waiting_queue[:] = [late]
        self.component.next_batch(self.batch([a]))
        self.scheduler.update_running_batch.assert_called_once()
        self.assertIsNone(self.component.initial_prefill_cohort)
        self.component.pending.clear()
        self.component._capture_initial_cohort(self.batch([]))
        self.assertFalse(self.component.decode_started)
        self.assertIsNone(self.component.initial_prefill_cohort)


class TestAcquisition(unittest.TestCase):
    def test_official_replay_statistics_exclude_other_callers_and_restore(self):
        class Graph:
            def replay(self):
                return 7

        original = Graph.replay
        namespace = {"__name__": "loopcache.batching"}
        exec("def generate_batch(graph):\n    return graph.replay()\n", namespace)
        torch = SimpleNamespace(cuda=SimpleNamespace(CUDAGraph=Graph))
        with self.assertRaisesRegex(ValueError, "intentional"):
            with official.replay_statistics(torch) as stats:
                self.assertEqual(Graph().replay(), 7)
                self.assertEqual(stats["graph_replays"], 0)
                self.assertEqual(namespace["generate_batch"](Graph()), 7)
                self.assertEqual(stats["graph_replays"], 1)
                raise ValueError("intentional")
        self.assertIs(Graph.replay, original)

    def test_quality_stream_signals_decode_after_prefill(self):
        import threading
        ready = threading.Event()

        @contextmanager
        def http(url, route, payload):
            def events():
                for count in (1, 2):
                    self.assertFalse(ready.is_set())
                    data = {"output_ids": [count], "meta_info": {"completion_tokens": count,
                            "finish_reason": {"type": "length"} if count == 2 else None}}
                    yield b"data: " + json.dumps(data).encode()
                    self.assertEqual(ready.is_set(), count > 1)
            yield events()

        case = {"rid": "dynamic-0", "input_ids": [1], "sampling_params": {"max_new_tokens": 2}}
        with patch.object(quality, "http", http):
            row = quality.generate("unused", case, decode_ready=ready)
        self.assertEqual(row["output_ids"], [1, 2])
        self.assertTrue(ready.is_set())

    def test_quality_dynamic_wave_requires_an_actual_decode_trigger(self):
        triggered = []

        def generate(url, case, delay=0, decode_ready=None):
            import time
            if case["rid"] == "dynamic-0":
                self.assertIsNotNone(decode_ready)
                triggered.append(case["rid"])
                decode_ready.set()
            elif case["rid"].startswith("dynamic-"):
                self.assertEqual(triggered, ["dynamic-0"])
            count = case["sampling_params"]["max_new_tokens"]
            now = time.perf_counter()
            return {**case, "sent": now, "output_ids": [1]*count,
                    "events": [{"time": now+.01, "tokens": 1}, {"time": now+.02, "tokens": count}],
                    "meta": {"finish_reason": {"type": "length"}}}

        with TemporaryDirectory() as temporary, patch.object(quality, "generate", generate):
            directory = Path(temporary)
            rows = quality.workload("unused", {"prompts": [{"input_ids": [1]}]*8}, directory)
            proof = json.loads((directory / "dynamic-arrival.json").read_text())
        self.assertEqual(len(rows), 21)
        self.assertEqual(len(proof["later_rids"]), 7)
        self.assertEqual([len(r["output_ids"]) for r in rows if r["mode"] == "dynamic"],
                         [128, 16, 96, 8, 64, 32, 128, 24])

    def test_late_wave_waits_for_decode_tokens_and_retains_complete_streams(self):
        ready = set()

        @contextmanager
        def http(url, route, payload):
            index = int(payload["rid"].rsplit("-", 1)[1])
            if index >= 2:
                self.assertEqual(ready, {0, 1})

            def events():
                for n in (1, 2, 3):
                    if n == 2 and index < 2:
                        ready.add(index)
                    data = {"output_ids": [100+n], "meta_info": {"id": payload["rid"],
                            "completion_tokens": n, "finish_reason": {"type": "length"} if n == 3 else None}}
                    yield b"data: " + json.dumps(data).encode() + b"\n"
                yield b"data: [DONE]\n"
            yield events()

        with patch.object(bench, "http", http):
            _, rows = acquire.run_batch("unused", [[1]]*4, "B4-rep0", 3, late_wave_size=2)
        self.assertEqual([r["output_ids"] for r in rows], [[101, 102, 103]]*4)
        self.assertEqual({r["rid"] for r in rows}, {f"B4-rep0-{i}" for i in range(4)})

    def test_incomplete_stream_is_saved_without_weakening_length_assertion(self):
        @contextmanager
        def http(url, route, payload):
            data = {"output_ids": [99], "meta_info": {"id": payload["rid"],
                    "completion_tokens": 1, "finish_reason": {"type": "abort"}}}
            yield [b"data: " + json.dumps(data).encode(), b"data: [DONE]"]

        with TemporaryDirectory() as temporary, patch.object(bench, "http", http):
            path = Path(temporary) / "failed.json"
            with self.assertRaises(AssertionError):
                acquire.run_batch("unused", [[1]], "B1-warmup", 3, failure_path=path)
            data = json.loads(path.read_text())
            self.assertEqual(data["rows"][0]["output_ids"], [99])
            self.assertEqual(data["rows"][0]["meta"]["finish_reason"]["type"], "abort")

    def test_cleanup_waits_through_transient_residual_memory(self):
        with patch.object(bench, "require_idle", side_effect=[RuntimeError("1 MiB"), "0 MiB"]) as probe:
            with patch.object(bench.time, "sleep") as sleep:
                self.assertEqual(bench.wait_idle("6"), "0 MiB")
        self.assertEqual(probe.call_count, 2)
        sleep.assert_called_once_with(1)


if __name__ == "__main__":
    unittest.main()
