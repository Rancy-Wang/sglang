"""Synchronous Floodgates policy for SGLang's recurrent Scheduler."""

import json
import logging
import time
from dataclasses import dataclass, field

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import get_exec, get_model, get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.loopspec.info import LoopSpecInput

from .checkpoint import load_adapter
from .info import Cycle
from .proposal import Proposal

logger = logging.getLogger(__name__)


@dataclass
class Request:
    row: int
    length: int
    sampling: bool
    stops: list[int]
    emitted: int = 0
    accepted: int = 0
    verified: int = 0
    timing: list = field(default_factory=list)


class FloodgatesWorker(BaseSpecWorker):
    uses_recurrent_future_map = False
    adaptive_controller = None

    @torch.no_grad()
    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        super().__init__()
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.server_args = server_args
        self.contexts, self.graphs = {}, {}
        self.cycle = 0
        self.reservation = None
        model = self.model_runner.model
        self.recurrent_decode_steps = model.config.total_ut_steps
        start = time.perf_counter()
        before = torch.cuda.memory_allocated()
        draft = load_adapter(
            model, get_model().model_path, get_spec().speculative_draft_model_path
        )
        self.proposal = Proposal(model, draft)
        self._bytes = torch.cuda.memory_allocated() - before
        self._load_time = time.perf_counter() - start
        self.cost = get_spec().floodgates_schedule == "cost"
        self.calibration_length = get_spec().floodgates_calibration_length
        self.speculative_num_draft_tokens = draft.k + 1
        model._derived_weight_cache_error = (
            "Restart FLOODGATES to rebuild merged draft projections."
        )

    @property
    def recurrent_policy(self):
        return self

    @property
    def weight_load_time(self):
        return self._load_time

    @property
    def preloaded_weights_bytes(self):
        return self._bytes

    def alloc_memory_pool(self, **kwargs):
        self.req_to_token_pool, self.allocator = self.target_worker.get_memory_pool()
        self.token_to_kv_pool_allocator = self.allocator
        self.token_to_kv_pool = self.model_runner.token_to_kv_pool

    def init_attention_backends(self):
        if (
            self.model_runner.recurrent_runner is None
            or self.token_to_kv_pool.dtype != torch.bfloat16
            or not self.token_to_kv_pool.timeline.static
        ):
            raise ValueError(
                "FLOODGATES needs the native BF16 full-depth timeline pool"
            )

    @torch.no_grad()
    def init_cuda_graphs(self):
        from sglang.srt.model_executor.cuda_graph_config import check_cuda_graph_backend

        self.use_graphs = not check_cuda_graph_backend("decode", "disabled")
        self.graph_pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        sizes = get_exec().graph.cuda_graph_config.decode.bs if self.use_graphs else [1]
        self.sizes = sorted(
            {1, *[int(n) for n in sizes if n <= self.model_runner.max_running_requests]}
        )
        start, allocated = time.perf_counter(), torch.cuda.memory_allocated()
        for size in self.sizes:
            self._prepare(size)
        self._additional_graph_memory_usage["draft_decode"] = (
            torch.cuda.memory_allocated() - allocated
        ) / 2**30
        self._additional_graph_time_usage["draft_decode"] = time.perf_counter() - start

    def _prepare(self, size):
        graph = Cycle(self, size)
        graph.prepare()
        self.graphs[size] = graph
        logger.info(
            "FLOODGATES BS=%d cost=%s graph=%s buckets=%s calibration_length=%d",
            size,
            self.cost,
            self.use_graphs,
            list(graph.buckets),
            graph.calibration_length,
        )
        return graph

    def split_recurrent_batch(self, batch):
        return [batch]

    def finish_recurrent_prefill(self, batch, result):
        # Native prefill and sampling have already produced the first anchor.
        for req, row, length in zip(
            batch.reqs,
            batch.req_pool_indices.tolist(),
            batch.seq_lens.tolist(),
            strict=True,
        ):
            params = req.sampling_params
            if req is batch.chunked_req or req.finished() or params.max_new_tokens <= 1:
                continue
            if req.rid in self.contexts:
                raise RuntimeError("Duplicate active request")
            stops = set(params.stop_token_ids or ()) | set(req.eos_token_ids or ())
            stops.update(getattr(req.tokenizer, "additional_stop_token_ids", ()) or ())
            if req.tokenizer.eos_token_id is not None:
                stops.add(req.tokenizer.eos_token_id)
            if params.ignore_eos:
                stops.clear()
            if len(stops) > 8:
                raise ValueError("At most eight stop token IDs are supported")
            self.contexts[req.rid] = Request(
                row, length, params.top_k != 1, sorted(stops) + [-1] * (8 - len(stops))
            )
        result.accept_lens = torch.ones_like(batch.seq_lens, dtype=torch.int32)
        result.new_seq_lens = batch.seq_lens
        result.speculative_num_draft_tokens = self.speculative_num_draft_tokens
        result.speculative_output_stride = 1
        result.next_draft_input = LoopSpecInput(result.next_token_ids, batch.seq_lens)
        return result

    def _run(self, requests, indices, anchors, sampling):
        n = len(indices)
        size = next((x for x in self.sizes if x >= n), n)
        graph = self.graphs.get(size) or self._prepare(size)
        width = graph.width
        meta = graph.host_meta.numpy()
        meta.fill(0)
        active = []
        for i, index in enumerate(indices):
            req = requests[index]
            state = self.contexts[req.rid]
            active.append((req, state))
            remaining = req.sampling_params.max_new_tokens - 1 - state.emitted
            if remaining <= 0 or state.length >= graph.table.shape[1]:
                raise RuntimeError("Scheduler submitted a completed request")
            meta[:, i] = (state.row, state.length, 0, remaining, *state.stops)
        self.reservation = self.allocator.alloc(n * width)
        if self.reservation is None:
            raise RuntimeError("FLOODGATES exhausted target KV reservations")
        graph.metadata.copy_(graph.host_meta, non_blocking=True)
        graph.anchor[:n].copy_(anchors)
        graph.slots[:n].copy_(self.reservation.view(n, width))
        graph.slots[n:].zero_()
        host, draft_ms, verify_ms = graph.replay(sampling)
        if graph.audit is not None and sampling and n == 1:
            from sglang.srt.speculative.nucleus_audit import record

            rows = graph.indices[0, : int(host[0, width])]
            record(
                active[0][0].rid, "floodgates", graph.logits[rows], graph.audit[rows]
            )
        self.cycle += 1
        kept = 0
        for (req, state), (count, accepted, verified) in zip(
            active, host[:n, width:].tolist(), strict=True
        ):
            if not 1 <= count <= accepted + 1 <= verified + 1 <= width:
                raise RuntimeError("Invalid verification result")
            state.length += count
            state.emitted += count
            state.accepted += accepted
            state.verified += verified
            state.timing.append((self.cycle, draft_ms, verify_ms))
            req.kv.kv_allocated_len = state.length
            kept += count
        # The graph never mutates the allocator's index view. Only the compact
        # rejected suffix goes back. No committed slot belongs to the worker.
        self.allocator.free(graph.free[: n * width - kept])
        self.reservation = None
        return host[:n], graph.relay[:, :n].clone()

    @torch.no_grad()
    def forward_batch_speculative_generation(self, batches):
        requests = [r for b in batches for r in b.reqs]
        if not requests:
            return []
        # Mixed greedy/sampling admission preserves the original scheduler order.
        anchors = torch.cat([b.spec_info.bonus_tokens for b in batches]).view(-1)
        partitions = {}
        for i, req in enumerate(requests):
            partitions.setdefault(self.contexts[req.rid].sampling, []).append(i)
        if len(partitions) == 1:
            sampling, indices = next(iter(partitions.items()))
            host, relay = self._run(requests, indices, anchors, sampling)
        else:
            chunks, relays, order = [], [], []
            for sampling, indices in partitions.items():
                rows, outputs = self._run(requests, indices, anchors[indices], sampling)
                chunks.append(rows)
                relays.append(outputs)
                order.extend(indices)
            restore = sorted(range(len(order)), key=order.__getitem__)
            host, relay = torch.cat(chunks)[restore], torch.cat(relays, 1)[:, restore]
        width = self.speculative_num_draft_tokens
        finished = []
        offset = 0
        for batch in batches:
            end = offset + len(batch.reqs)
            rows = host[offset:end]
            tokens, lengths = relay[:, offset:end].unbind(0)
            result = GenerationBatchResult(
                logits_output=LogitsProcessorOutput(next_token_logits=None),
                next_token_ids=rows[:, :width].contiguous().view(-1),
                accept_lens=rows[:, width].contiguous(),
                new_seq_lens=lengths,
                next_draft_input=LoopSpecInput(tokens, lengths),
                recurrent_host_ready=True,
                can_run_cuda_graph=self.use_graphs,
                speculative_num_draft_tokens=width,
                speculative_output_stride=width,
                num_non_draft_tokens_per_req=1,
            )
            finished.append((batch, result))
            offset = end
        return finished

    def forward_recurrent(self, batches, on_publish=None):
        assert on_publish is None
        return self.forward_batch_speculative_generation(batches)

    def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
        if batch.forward_mode.is_extend():
            raise RuntimeError("Prefill belongs to RecurrentScheduler")
        return GenerationBatchResult(
            recurrent_outputs=self.forward_recurrent([batch], on_publish)
        )

    def extra_owned_slots(self):
        return [] if self.reservation is None else self.reservation.tolist()

    def clear_cache_pool(self):
        if self.reservation is not None:
            self.allocator.free(self.reservation)
            self.reservation = None
        self.contexts.clear()

    def note_request_retracted(self, *, rid):
        self.contexts.pop(rid, None)

    def note_request_finished(self, *, rid, natural_stop):
        state = self.contexts.pop(rid, None)
        if state is not None:
            logger.info(
                "FLOODGATES rid=%s stats=%s",
                rid,
                json.dumps(
                    dict(
                        emitted=state.emitted,
                        accepted=state.accepted,
                        verified=state.verified,
                        cycles=state.timing,
                    ),
                    separators=(",", ":"),
                ),
            )
