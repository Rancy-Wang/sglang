"""Loop-boundary scheduling on native SGLang request and allocation ownership.

Corresponds to vllm-rlt's phase queues, take_phases and update_from_output.
There is no private serving loop: the ordinary/overlap event loops call one
step, receive zero or more completed native batches, and ingest again.
"""

import copy
from collections import deque
from dataclasses import dataclass

import torch

from sglang.srt.managers.schedule_batch import NextBatchPlan, ScheduleBatch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.recurrent_runner import RecurrentState
from sglang.srt.observability.req_time_stats import set_schedule_time_batch
from sglang.srt.utils.recurrent_trace import span


@dataclass(eq=False)
class RecurrentWork:
    batch: ScheduleBatch
    depth: int = 0
    forward: ForwardBatch | None = None
    state: RecurrentState | None = None
    token_rows: torch.Tensor | None = None


class RecurrentScheduler:
    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.runner = scheduler.tp_worker.model_runner
        self.executor = self.runner.recurrent_runner
        self.total = self.runner.model.config.total_ut_steps
        self.policy = getattr(scheduler.model_worker, "recurrent_policy", None)
        self.use_future_map = getattr(self.policy, "uses_recurrent_future_map", True)
        if not self.use_future_map:
            assert not scheduler.enable_overlap
        self.pending = []
        self.completed = []
        self.chunks = deque()
        self.prefill_steps = 0
        self.decode_steps = getattr(self.policy, "recurrent_decode_steps", 1)
        self.lcs_policy = getattr(self.policy, "stages", 0) > 1
        self.decode_started = False
        self.initial_prefill_cohort = None

    def _capture_initial_cohort(self, running):
        if not self.lcs_policy:
            return
        owned = running.reqs + list(self.chunks) + [
            req for work in self.pending for req in work.batch.reqs
        ]
        if not any(not req.finished() for req in owned):
            self.decode_started = False
            self.initial_prefill_cohort = None
        if (not self.decode_started and self.initial_prefill_cohort is None
                and not running.is_empty()):
            # Freeze the requests visible before the first decode admission.
            # Later arrivals must not keep extending a prefill barrier.
            self.initial_prefill_cohort = set(self.scheduler.waiting_queue) | set(self.chunks) | {
                req for work in self.pending if work.batch.forward_mode.is_extend()
                for req in work.batch.reqs
            }

    def _hold_initial_decode(self):
        if self.decode_started or not self.initial_prefill_cohort:
            return False
        # Hold only while an admitted member can advance. If the remaining
        # cohort cannot be admitted (e.g. KV capacity), decode must make progress
        # and release resources. Late requests retain ordinary loop-boundary CDB.
        return any(
            req in self.initial_prefill_cohort and not req.finished()
            for work in self.pending if work.batch.forward_mode.is_extend()
            for req in work.batch.reqs
        )

    def inflight_batches(self):
        return ([w.batch for w in self.pending] + self.completed
                + ([ScheduleBatch(reqs=list(self.chunks))] if self.chunks else []))

    def next_batch(self, running):
        s = self.scheduler
        # Publish only completed full-depth spans to normal decode admission.
        for batch in self.completed:
            chunk = batch.chunked_req
            if chunk is not None and not chunk.finished():
                s.stash_chunked_request(chunk)
                self.chunks.append(chunk)
            batch.filter_batch(reqs_to_exclude=[chunk] if chunk else None)
            batch.chunked_req = None
            if not batch.is_empty():
                if running.is_empty():
                    running = batch
                else:
                    running.merge_batch(batch)
        self.completed.clear()
        self.chunks = deque(req for req in self.chunks if not req.finished())
        self._capture_initial_cohort(running)

        # Pending rows count against the SAME native request/KV admission
        # budget. They cannot be prepared_for_decode a second time mid-token.
        view = copy.copy(running)
        view.reqs = list(dict.fromkeys(
            running.reqs + [r for w in self.pending for r in w.batch.reqs]
        ))
        view.batch_is_full = False
        if not (self.lcs_policy and any(w.batch.forward_mode.is_extend() for w in self.pending)):
            if self.chunks:
                s.chunked_req = self.chunks.popleft()
            plan = s.get_new_batch_prefill(view)
            if plan.batch_to_run is not None:
                self.pending.append(RecurrentWork(plan.batch_to_run))
            elif s.chunked_req is not None:
                self.chunks.appendleft(s.chunked_req)
        # A partial chunk belongs to its work item until every depth is done.
        # This permits another request to enter at the next loop boundary.
        s.chunked_req = None

        if (not running.is_empty() and not running.is_prefill_only
                and not self._hold_initial_decode()):
            decode = s.update_running_batch(running)
            if decode is not None and not decode.is_empty():
                batches = self.policy.split_recurrent_batch(decode) if self.policy else [decode]
                self.pending.extend(RecurrentWork(batch) for batch in batches)
                running = ScheduleBatch(reqs=[], batch_is_full=False)
        else:
            running.filter_batch()

        # Native overlap can have submitted the next token's first loop when
        # the previous result discovers EOS. Its KV was freed by that result
        # behind the WAR fence; do not advance those rows again.
        for work in self.pending:
            if work.batch.forward_mode.is_decode():
                if self.policy:
                    work.batch.filter_batch()
                elif work.forward is not None:
                    self._filter_finished(work)
        self.pending = [w for w in self.pending if w.batch.reqs]
        prefills = [w for w in self.pending if w.batch.forward_mode.is_extend()]
        decodes = [w for w in self.pending if w.batch.forward_mode.is_decode()]
        if self.lcs_policy and (not prefills or not decodes):
            self.prefill_steps = self.decode_steps
        # Balance core work, not dispatch calls: an LCS dispatch contains four
        # complete recurrent steps. Give pending prefills the same four steps
        # between decode cycles, retaining the one-step default for AR/LoopSpec.
        if prefills and (not decodes or self.prefill_steps < self.decode_steps):
            selected = [prefills[0]]
            self.prefill_steps += 1
        else:
            selected = decodes
            self.prefill_steps = 0
        if not selected:
            return NextBatchPlan(batch_to_run=None, running_batch=running)
        if selected[0].batch.forward_mode.is_decode():
            self.decode_started = True
            self.initial_prefill_cohort = None
        # Rotate partial prefill work to avoid monopolizing all R loops.
        for work in selected:
            self.pending.remove(work)
            self.pending.append(work)
        carrier = copy.copy(selected[0].batch)
        carrier.reqs = [r for w in selected for r in w.batch.reqs]
        carrier.recurrent_plan = selected
        # Only initial spans count as new prefill input, not each loop.
        if selected[0].depth:
            carrier.extend_num_tokens = 0
        set_schedule_time_batch(carrier)
        return NextBatchPlan(batch_to_run=carrier, running_batch=running)

    def _filter_finished(self, work):
        keep = [i for i, req in enumerate(work.batch.reqs) if not req.finished()]
        if len(keep) == len(work.batch.reqs):
            return
        if not keep:
            work.batch.reqs = []
            return
        indices = torch.tensor(keep, device=self.runner.device)
        work.state = RecurrentState(work.state.hidden[indices],
            work.state.injected[indices] if work.state.injected is not None else None)
        out_cache_loc = work.batch.out_cache_loc[indices]
        work.batch.filter_batch(keep_indices=keep)
        work.batch.out_cache_loc = out_cache_loc
        # Include logprob/hidden-return metadata in the filtered view, too.
        # This builds no new token allocation and preserves carried state.
        with self.scheduler._forward_isolation(work.batch, overlap=self.scheduler.enable_overlap):
            work.forward = ForwardBatch.init_new(work.batch, self.runner, return_hidden_states_before_norm=False)

    @span("recurrent.start")
    def _start(self, work, prepare=True):
        from sglang.srt.managers.overlap_utils import resolve_forward_inputs

        s, batch = self.scheduler, work.batch
        resolve_forward_inputs(batch, s.future_map)
        with s._forward_isolation(batch, overlap=s.enable_overlap):
            work.forward = ForwardBatch.init_new(batch, self.runner, return_hidden_states_before_norm=False)
        # Reserve once per logical token, never once per loop. Timeline maps
        # are device resident; attention never uses a different depth's KV.
        timeline = self.runner.token_to_kv_pool.timeline
        slots = batch.out_cache_loc if timeline.static else batch.out_cache_loc.tolist()
        timeline.ensure(slots, "pre", 0)
        for depth in range(self.total):
            timeline.ensure(slots, "core", depth)
        for depth in getattr(self.policy, "depths", ()):
            timeline.ensure(slots, "post", depth - 1)
        timeline.ensure(slots, "post", self.total - 1)
        if batch.forward_mode.is_extend():
            work.token_rows = torch.repeat_interleave(
                torch.arange(len(batch.reqs), device=self.runner.device),
                work.forward.extend_seq_lens, output_size=len(work.forward.input_ids),
            )
        pool = self.runner.token_to_kv_pool
        if getattr(pool, "specvq_enabled", False) and batch.forward_mode.is_extend():
            # A retracted Req may be prefilling fresh slots under the same RID.
            for req in batch.reqs:
                pool.histories.pop(req, None)
        if getattr(pool, "specvq_enabled", False) and batch.forward_mode.is_decode():
            rows = work.forward.req_pool_indices.tolist()
            lengths = work.forward.seq_lens.tolist()
            for req, row, length in zip(batch.reqs, rows, lengths, strict=True):
                committed = self.runner.req_to_token_pool.req_to_token[row, :length-1].tolist()
                pool.prepare_history(req, committed, length-1, length-1)
        if prepare:
            work.state = self.executor.prepare(work.forward, token_rows=work.token_rows)

    @span("recurrent.core", before=lambda self, works: {
        "owners": [[req.rid for req in w.batch.reqs] for w in works],
        "depths": [w.depth for w in works],
        "modes": [w.batch.forward_mode.name for w in works],
    })
    def _advance(self, works):
        for work in works:
            if work.forward is None:
                self._start(work)
        if len(works) == 1:
            work = works[0]
            batch, state = work.forward, work.state
            depths = torch.full_like(batch.req_pool_indices, work.depth)
            token_rows = work.token_rows
        else:
            batch = copy.copy(works[0].forward)
            for name in ("input_ids", "req_pool_indices", "seq_lens", "positions", "out_cache_loc"):
                setattr(batch, name, torch.cat([getattr(w.forward, name) for w in works]))
            batch.batch_size = sum(w.forward.batch_size for w in works)
            batch.seq_lens_sum = None
            batch.seq_lens_cpu = None
            state = RecurrentState(torch.cat([w.state.hidden for w in works]))
            if works[0].state.injected is not None:
                state.injected = torch.cat([w.state.injected for w in works])
            depths = torch.cat([torch.full_like(w.forward.req_pool_indices, w.depth) for w in works])
            token_rows = None
        advanced, used_graph = self.executor.execute_core(batch, state, depths, token_rows=token_rows)
        offset = 0
        core = getattr(self.runner.model, "model", self.runner.model)
        capture_taps = getattr(core, "capture_recurrent_taps", False)
        for work in works:
            length = len(work.state.hidden)
            keep_taps = capture_taps and work.batch.forward_mode.is_extend()
            features = (tuple(x[offset:offset+length].clone() if x is not None else None for x in advanced.features)
                        if advanced.features and (keep_taps or work.depth == self.total - 1) else None)
            capture = getattr(self.policy, "capture_prefill_features", None)
            if capture is not None:
                features = capture(work.state, advanced.hidden[offset:offset+length], work.depth) or features
            work.state = RecurrentState(advanced.hidden[offset:offset+length].clone(), work.state.injected, features)
            work.depth += 1
            if (work.batch.forward_mode.is_extend()
                    and work.depth in getattr(self.policy, "depths", ())
                    and work.depth != self.total
                    and self.runner.model.has_injection):
                post_depths = torch.full_like(work.forward.req_pool_indices, work.depth - 1)
                self.executor.finish(work.forward, work.state, post_depths, token_rows=work.token_rows)
            offset += length
        return used_graph

    def _publish_recurrent(self, batch, lengths, bonus_tokens=None):
        future_map = self.scheduler.future_map
        if bonus_tokens is not None:
            future_map.stash_bonus_tokens(batch.req_pool_indices, bonus_tokens)
        # Fence both the relay write and the committed lengths together.
        future_map.publish(batch.req_pool_indices, lengths)

    def forward(self, carrier):
        s = self.scheduler
        outputs = []
        with s.forward_stream_ctx:
            s.forward_stream.wait_stream(s.schedule_stream)
            works = carrier.recurrent_plan
            if self.policy and carrier.forward_mode.is_decode():
                if self.lcs_policy:
                    can_coalesce = (not s.waiting_queue and not self.chunks
                                    and not any(w.batch.forward_mode.is_extend() for w in self.pending))
                    finished = self.policy.forward_recurrent(
                        [work.batch for work in works],
                        self._publish_recurrent if self.use_future_map else None,
                        coalesce=can_coalesce,
                    )
                else:
                    finished = self.policy.forward_recurrent(
                        [work.batch for work in works],
                        self._publish_recurrent if self.use_future_map else None,
                    )
            else:
                # Coalesce only an aligned, uninterrupted ordinary-AR cohort.
                # Pending chunked prefill or mixed depth retains one-loop CDB.
                coalesce = (self.policy is None and len(works) == 1
                    and works[0].depth == 0 and carrier.forward_mode.is_decode()
                    and not s.waiting_queue and not self.chunks
                    and not any(w.batch.forward_mode.is_extend() for w in self.pending)
                    and bool(self.executor.full_graphs))
                complete_logits = None
                if coalesce:
                    work = works[0]
                    if work.forward is None:
                        self._start(work, prepare=False)
                    complete_logits = self.executor.full_decode(work.forward)
                    if complete_logits is not None:
                        work.depth = self.total
                    elif work.state is None:
                        work.state = self.executor.prepare(work.forward)
                used_graph = True if complete_logits is not None else self._advance(works)
                finished = []
                for work in works:
                    if work.depth != self.total:
                        continue
                    batch = work.batch
                    depths = torch.full_like(work.forward.req_pool_indices, self.total - 1)
                    logits = (complete_logits if complete_logits is not None else
                              self.executor.finish(work.forward, work.state, depths, token_rows=work.token_rows))
                    result = GenerationBatchResult(
                        logits_output=logits, can_run_cuda_graph=used_graph,
                        extend_input_len_per_req=batch.extend_lens if (batch.return_logprob or batch.return_hidden_states) else None,
                        extend_logprob_start_len_per_req=batch.extend_logprob_start_lens if batch.return_logprob else None,
                    )
                    result = s.tp_worker.sample_generation(result, work.forward)
                    if self.policy:
                        if getattr(self.policy, "hybrid", None) is not None:
                            result = self.policy.finish_recurrent_prefill(batch, result, target_features=work.state.features)
                        else:
                            result = self.policy.finish_recurrent_prefill(batch, result)
                    if self.use_future_map:
                        s.future_map.publish(batch.req_pool_indices,
                            result.new_seq_lens if self.policy else batch.seq_lens + 1)
                    finished.append((batch, result))
            for batch, result in finished:
                if result.recurrent_host_ready:
                    # LCS completed one batched readback; owned draft state
                    # carries the next token and length without another copy.
                    # Per-request D2H/events would repeat that completed work.
                    assert result.delay_sample_func is None
                    assert result.next_token_ids.is_cpu and result.accept_lens.is_cpu
                elif result.delay_sample_func is None:
                    result.copy_done = s.device_module.Event()
                    if self.use_future_map:
                        s._relay_forward_payload(batch, batch.req_pool_indices, result)
                    s.copy_stream.wait_stream(s.forward_stream)
                    with s.copy_stream_ctx:
                        result.copy_to_cpu(batch.return_logprob, batch.return_hidden_states)
                else:
                    result.copy_done = s.device_module.Event()
                    result.future_indices = batch.req_pool_indices
                batch.forward_iter, batch.launch_ts = carrier.forward_iter, carrier.launch_ts
                batch.after_idle_gap = carrier.after_idle_gap
                outputs.append((batch.copy(), result))
                batch.input_ids = None
                if self.policy:
                    batch.spec_info = result.next_draft_input
                    batch.spec_info.future_indices = batch.req_pool_indices if self.use_future_map else None
                    batch.seq_lens = result.new_seq_lens
                    batch.seq_lens_cpu = None
                    batch.seq_lens_sum = None
                self.completed.append(batch)
                self.pending = [work for work in self.pending if work.batch is not batch]
        # The event-loop result queue keeps completed snapshots/tensors alive;
        # partial work keeps its own state until a later loop or cancellation.
        return GenerationBatchResult(recurrent_outputs=outputs)
