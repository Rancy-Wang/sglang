"""LoopCache policy over native CDB admission, execution and results."""

import copy
import logging
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.recurrent_runner import (
    RecurrentCoreGraph,
    RecurrentRunner,
    RecurrentState,
)
from sglang.srt.runtime_context import get_exec, get_model, get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.loopspec.utils import split_batch
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from .attention import CyclicAttention, CyclicMetadata
from .config import CYCLIC_WIDTH, method_config
from .dynamic import DynamicState, readout_indices, update_dynamic
from .info import LoopCacheInput
from .pipeline import (
    CyclicState,
    ReferenceProjections,
    plan_cyclic,
    slide_cyclic,
    update_cyclic,
)
from .routing import RoutedKV

logger = logging.getLogger(__name__)


@dataclass
class RequestContext:
    req: object
    row: int
    length: int
    remaining: int
    method: int
    state: CyclicState | DynamicState
    stop_tokens: torch.Tensor
    slots: torch.Tensor | None = None
    dynamic_steps: int = 0
    steps: int = 0
    graph_steps: int = 0
    peak_batch: int = 0
    emitted: int = 0
    accepted: int = 0
    verified: int = 0

    def tick(self, used_graph: bool, batch_size: int, ticks: int = 1):
        # Per active request, including ticks that produce no committed token.
        self.steps += ticks
        self.graph_steps += ticks if used_graph else 0
        if self.method == 1:
            self.dynamic_steps += ticks
        self.peak_batch = max(self.peak_batch, batch_size)


class CyclicCoreGraph(RecurrentCoreGraph):
    """Capture one complete four-phase cycle between scheduler publications.

    Graph output is borrowed until the next replay. Slide creates fresh state
    and the published token IDs are copied before returning to the scheduler.
    """

    def __init__(self, executor, requests, worker):
        self.worker = worker
        device = worker.device
        self.inputs = CyclicState.stack([worker._make_state(0, 3)] * requests)
        self.inputs.valid.zero_()
        self.descriptors = torch.zeros((3, requests), device=device, dtype=torch.long)
        self.slots = torch.zeros(
            (requests, worker.width), device=device, dtype=torch.long
        )
        super().__init__(executor, rows=requests * 2 * worker.width)

    def run(self):
        self.output = self.worker._cycle(self.inputs, self.descriptors, self.slots)

    def replay_cyclic(self, state, descriptors, slots):
        n = slots.size(0)
        self.descriptors[:, :n].copy_(descriptors)
        self.descriptors[:, n:].zero_()
        self.slots[:n].copy_(slots)
        self.slots[n:].zero_()
        for name, dst in vars(self.inputs).items():
            dst[:n].copy_(getattr(state, name))
            dst[n:].zero_()
        self.graph.replay()
        updated, *results = self.output
        return CyclicState(*(x[:n] for x in vars(updated).values())), *(
            x[:n] for x in results
        )


class LoopCacheWorker(BaseSpecWorker):
    def __init__(self, server_args, gpu_id, nccl_port, target_worker):
        super().__init__()
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.model = self.model_runner.model
        self.device = self.model_runner.device
        self.total = self.model.config.total_ut_steps
        config = get_spec()
        selected = method_config(self.model.config, config, config.loopcache_method)
        self.method = (
            "auto" if config.loopcache_method == "auto" else str(selected["method"])
        )
        self.has_prelude = self.model.has_injection
        self.options = {
            number: method_config(self.model.config, config, number)["options"]
            for number in ((1,) if self.has_prelude else (1, 2, 3))
        }
        self.width = (
            self.total // self.options[1]["draft_depth"] + 1
            if self.has_prelude
            else CYCLIC_WIDTH
        )
        self.read_width = self.options[1].get("readout_width", self.width)
        self.lanes = torch.arange(self.width, device=self.device)
        self.contexts = {}
        self.cyclic_graphs = {}
        self.optimized = get_model().ouro_decode_profile == "optimized"
        self.routing = None
        self.dynamic_map = None

    @property
    def recurrent_policy(self):
        return self

    def alloc_memory_pool(self, **kwargs):
        self.req_to_token_pool, self.token_to_kv_pool_allocator = (
            self.target_worker.get_memory_pool()
        )
        self.request_map = self.req_to_token_pool.req_to_token

    def init_attention_backends(self):
        if self.model_runner.recurrent_runner is None:
            raise RuntimeError("LoopCache requires the native CDB executor")
        pool = self.req_to_token_pool
        if self.method in ("1", "auto"):
            pool = copy.copy(pool)
            self.dynamic_map = pool.req_to_token = torch.zeros_like(self.request_map)
        self.executor = RecurrentRunner(
            self.model_runner,
            request_pool=pool,
            max_rows=self.model_runner.max_running_requests
            * (1 if self.has_prelude else 2)
            * self.width,
        )
        if not self.has_prelude and self.method in ("3", "auto"):
            self.routing = RoutedKV(
                self.model_runner.token_to_kv_pool,
                len(self.request_map),
                self.model_runner.max_running_requests,
                self.width,
                self.options[3],
            )

    def _projections(self, batch):
        return (
            nullcontext()
            if self.optimized or self.has_prelude
            else ReferenceProjections(batch)
        )

    @torch.no_grad()
    def init_cuda_graphs(self):
        from sglang.srt.model_executor.cuda_graph_config import check_cuda_graph_backend

        if check_cuda_graph_backend("decode", "disabled"):
            return
        started = time.perf_counter()
        allocated = torch.cuda.memory_allocated()
        max_requests = self.model_runner.max_running_requests
        sizes = sorted(
            {
                n
                for n in get_exec().graph.cuda_graph_config.decode.bs
                if n <= max_requests
            }
            | {max_requests}
        )
        self.executor.graph_pool = torch.cuda.graph_pool_handle()
        for size in sizes:
            with self._projections(size):
                if self.method in ("1", "auto"):
                    rows = size * self.width
                    self.executor.graphs[rows] = RecurrentCoreGraph(self.executor, rows)
                    if self.has_prelude:
                        self.executor.prepare_graphs[size] = RecurrentCoreGraph(
                            self.executor, size, role="prepare"
                        )
                        rows = size * self.read_width
                    self.executor.finish_graphs[rows] = RecurrentCoreGraph(
                        self.executor, rows, role="finish"
                    )
                if not self.has_prelude and self.method != "1":
                    self.cyclic_graphs[size] = CyclicCoreGraph(
                        self.executor, size, self
                    )
        self._additional_graph_memory_usage["draft_decode"] = (
            torch.cuda.memory_allocated() - allocated
        ) / 2**30
        self._additional_graph_time_usage["draft_decode"] = (
            time.perf_counter() - started
        )

    def split_recurrent_batch(self, batch):
        return split_batch(batch)

    def _make_state(self, token, method):
        tokens = torch.zeros_like(self.lanes)
        tokens[0] = token
        valid = self.lanes == 0
        flags = torch.zeros_like(valid)
        hidden = self.model.get_input_embeddings().weight.new_zeros(
            self.width, self.model.config.hidden_size
        )
        if method == 1:
            return DynamicState(
                tokens,
                valid,
                torch.zeros_like(tokens),
                torch.full_like(tokens, -1),
                torch.zeros_like(tokens),
                hidden,
                torch.zeros_like(hidden) if self.has_prelude else None,
                torch.zeros_like(hidden) if self.read_width < self.width else None,
            )
        return CyclicState(
            tokens,
            valid,
            valid.clone(),
            torch.zeros_like(tokens),
            flags,
            flags.clone(),
            hidden,
            torch.zeros_like(hidden),
        )

    def _stop_tokens(self, req):
        if req.sampling_params.ignore_eos:
            return torch.empty(0, dtype=torch.long, device=self.device)
        stops = set(req.sampling_params.stop_token_ids or ())
        stops.update(req.eos_token_ids or ())
        if req.tokenizer is not None:
            if req.tokenizer.eos_token_id is not None:
                stops.add(req.tokenizer.eos_token_id)
            stops.update(req.tokenizer.additional_stop_token_ids or ())
        return torch.tensor(sorted(stops), dtype=torch.long, device=self.device)

    def finish_recurrent_prefill(self, batch, result):
        rows = batch.req_pool_indices.tolist()
        lengths = batch.seq_lens.tolist()
        for index, (req, row, length) in enumerate(
            zip(batch.reqs, rows, lengths, strict=True)
        ):
            remaining = req.sampling_params.max_new_tokens - len(req.output_ids) - 1
            if req is batch.chunked_req or req.finished() or remaining <= 0:
                continue
            if req.rid in self.contexts:
                raise RuntimeError("LoopCache request identity reused before release")
            method = (
                method_config(
                    self.model.config, get_spec(), "auto", len(req.origin_input_ids)
                )["method"]
                if self.method == "auto"
                else int(self.method)
            )
            if method == 1:
                self.dynamic_map[row, :length].copy_(self.request_map[row, :length])
            elif self.routing is not None:
                self.routing.clear(row)
            self.contexts[req.rid] = RequestContext(
                req,
                row,
                length,
                remaining,
                method,
                self._make_state(result.next_token_ids[index], method),
                self._stop_tokens(req),
            )
        result.accept_lens = torch.ones_like(batch.seq_lens, dtype=torch.int32)
        result.new_seq_lens = batch.seq_lens
        result.speculative_num_draft_tokens = self.width
        result.speculative_output_stride = 1
        result.next_draft_input = LoopCacheInput(result.next_token_ids, batch.seq_lens)
        return result

    def _reserve_slots(self, contexts):
        missing = [
            (ctx, self.width - (len(ctx.slots) if ctx.slots is not None else 0))
            for ctx in contexts
        ]
        count = sum(size for _, size in missing)
        if not count:
            return
        allocated = self.token_to_kv_pool_allocator.alloc(count)
        if allocated is None:
            raise RuntimeError("LoopCache exhausted its admitted KV window budget")
        offset = 0
        for ctx, size in missing:
            if size:
                new = allocated[offset : offset + size]
                ctx.slots = new if ctx.slots is None else torch.cat((ctx.slots, new))
                offset += size

    def _free_slots(self, ctx):
        if ctx.slots is not None and ctx.slots.numel():
            self.token_to_kv_pool_allocator.free(ctx.slots)
        ctx.slots = None

    def extra_owned_slots(self):
        return [
            slot
            for ctx in self.contexts.values()
            if ctx.slots is not None
            for slot in ctx.slots.tolist()
        ]

    def clear_cache_pool(self):
        for rid in list(self.contexts):
            self.note_request_retracted(rid=rid)

    def note_request_retracted(self, *, rid):
        self._release_context(rid)

    def note_request_finished(self, *, rid, natural_stop):
        ctx = self._release_context(rid)
        if ctx is not None:
            logger.info(
                "LoopCache rid=%s method=%d steps=%d emitted=%d accepted=%d verified=%d graph_steps=%d peak_batch=%d m1_steps=%d m3_steps=%d",
                rid,
                ctx.method,
                ctx.steps,
                ctx.emitted,
                ctx.accepted,
                ctx.verified,
                ctx.graph_steps,
                ctx.peak_batch,
                ctx.dynamic_steps,
                ctx.steps - ctx.dynamic_steps if ctx.method == 3 else 0,
            )

    def _release_context(self, rid):
        ctx = self.contexts.pop(rid, None)
        if ctx is None:
            return
        self._free_slots(ctx)
        if self.routing is not None and ctx.method == 3:
            self.routing.clear(ctx.row)
        return ctx

    def _batch(self, tokens, positions, request_rows, slots):
        return ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=tokens.numel(),
            input_ids=tokens.flatten(),
            positions=positions.flatten().clamp(
                max=self.model_runner.model_config.context_len - 1
            ),
            req_pool_indices=request_rows[:, None].expand_as(tokens).flatten(),
            seq_lens=(positions + 1).to(torch.int32).flatten(),
            seq_lens_sum=None,
            out_cache_loc=slots.flatten(),
            capture_hidden_mode=CaptureHiddenMode.NULL,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )

    def _cycle(self, state, descriptors, slots):
        rows, base, remaining = descriptors.unbind(0)
        method = 3 if self.routing is not None else 2
        options = self.options[method]
        joint_slots = torch.cat((slots, slots), 1)
        for phase in range(self.total):
            plan = plan_cyclic(state, base, self.lanes, phase, self.total)
            tokens = torch.cat((state.tokens, state.tokens), 1)
            batch = self._batch(tokens, plan.positions, rows, joint_slots)
            # Ouro has no prelude or input injection. Both halves use the
            # same token embedding, and only fresh draft lanes read it.
            initial = self.model.get_input_embeddings()(state.tokens.flatten()).view_as(
                state.spec_hidden
            )
            hidden = torch.cat(
                (
                    initial if phase == 0 else state.trusted_hidden,
                    torch.where(state.fresh[..., None], initial, state.spec_hidden),
                ),
                1,
            )
            meta = CyclicMetadata(
                rows,
                base,
                slots,
                plan.trusted,
                plan.ends,
                plan.mask,
                phase,
                state.spec_depth,
                plan.spec,
            )
            backend = CyclicAttention(
                self.model_runner.token_to_kv_pool,
                self.request_map,
                meta,
                options,
                self.routing,
                optimized=self.optimized,
            )
            advanced = self.executor.advance_mapped(
                batch, RecurrentState(hidden.flatten(0, 1)), backend
            )
            depths = torch.full_like(batch.req_pool_indices, phase)
            # Capture the same native readout in this graph, never replay
            # another graph inside a capture or alias its borrowed output.
            logits = self.executor._finish(batch, advanced, depths).next_token_logits
            updated, cut, predictions, commits = update_cyclic(
                state,
                plan,
                advanced.hidden.view_as(hidden),
                logits.view(len(rows), 2 * self.width, -1),
                self.lanes,
                remaining,
                phase,
                self.total,
                options,
            )
            if self.routing is not None:
                self.routing.invalidate(rows, base + cut + 1)
            if phase == self.total - 1:
                return updated, predictions, commits, state.valid, state.tokens
            state = updated

    def _run_cyclic(self, state, descriptors, slots):
        for requests, graph in self.cyclic_graphs.items():
            if requests >= len(slots):
                return graph.replay_cyclic(state, descriptors, slots), True
        if os.environ.get("SPECVQ_REQUIRE_CUDA_GRAPH") == "1":
            raise RuntimeError("Required LoopCache cyclic CUDA Graph is missing")
        with self._projections(len(slots)):
            return self._cycle(state, descriptors, slots), False

    def _truncate_at_eos(self, predictions, commits, contexts):
        stops = [ctx.stop_tokens for ctx in contexts]
        width = max((len(tokens) for tokens in stops), default=0)
        if not width:
            return commits
        stop_ids = torch.stack(
            [
                torch.nn.functional.pad(tokens, (0, width - len(tokens)), value=-1)
                for tokens in stops
            ]
        )
        stop = (predictions[..., None] == stop_ids[:, None, :]).any(-1)
        first_stop = torch.where(stop, self.lanes + 1, self.width + 1).min(1).values
        return torch.minimum(commits, first_stop)

    def _finish_result(
        self, batch, ctx, tokens, counts, can_run_graph, on_publish, *, retain_slots
    ):
        count, tested, correct = counts
        if not 0 < count <= ctx.remaining or ctx.slots is None:
            raise RuntimeError("LoopCache committed an invalid token span")
        # The input slot for each prediction has all four exact KV planes.
        end = ctx.length + count
        self.request_map[ctx.row, ctx.length : end].copy_(ctx.slots[:count])
        ctx.slots = ctx.slots[count:]
        if not retain_slots:
            self._free_slots(ctx)
        ctx.length = end
        ctx.req.kv.kv_allocated_len = end
        ctx.remaining -= count
        # Both policies already materialize these three integers for publication.
        ctx.emitted += count
        ctx.accepted += correct
        ctx.verified += tested
        lengths = torch.full_like(batch.seq_lens, end)
        result = GenerationBatchResult(
            next_token_ids=tokens[:count].contiguous(),
            accept_lens=torch.full_like(lengths, count, dtype=torch.int32),
            new_seq_lens=lengths,
            next_draft_input=LoopCacheInput(tokens[count - 1 : count], lengths),
            can_run_cuda_graph=can_run_graph,
            speculative_num_draft_tokens=self.width,
            speculative_output_stride=count,
            num_non_draft_tokens_per_req=count - correct,
        )
        if on_publish is not None:
            on_publish(batch, lengths)
        return batch, result

    def _cyclic_step(self, pairs, on_publish):
        contexts = [ctx for _, ctx in pairs]
        self._reserve_slots(contexts)
        state = CyclicState.stack([ctx.state for ctx in contexts])
        descriptors = (
            torch.tensor(
                [(ctx.row, ctx.length, ctx.remaining) for ctx in contexts],
                device="cpu",
                dtype=torch.long,
                pin_memory=True,
            )
            .to(self.device, non_blocking=True)
            .t()
            .contiguous()
        )
        slots = torch.stack([ctx.slots for ctx in contexts])
        results, used_graph = self._run_cyclic(state, descriptors, slots)
        updated, predictions, commits, valid, tokens = results
        predictions = predictions.clone()
        for ctx in contexts:
            ctx.tick(used_graph, len(pairs), self.total)
        commits = self._truncate_at_eos(predictions, commits, contexts)
        child_valid = valid.roll(-1, 1) & (self.lanes < self.width - 1)
        tested = child_valid & (self.lanes < commits[:, None])
        correct = tested & (tokens.roll(-1, 1) == predictions)
        counts = torch.stack((commits, tested.sum(1), correct.sum(1)), 1)
        updated = slide_cyclic(updated, self.lanes, predictions, commits)
        outputs = []
        for i, ((view, ctx), result_counts) in enumerate(
            zip(pairs, counts.tolist(), strict=True)
        ):
            ctx.state = updated.at(i)
            outputs.append(
                self._finish_result(
                    view,
                    ctx,
                    predictions[i],
                    result_counts,
                    used_graph,
                    on_publish,
                    retain_slots=False,
                )
            )
        return outputs

    def _dynamic_step(self, pairs, on_publish):
        contexts = [ctx for _, ctx in pairs]
        self._reserve_slots(contexts)
        for ctx in contexts:
            # The mapping is private to Method 1. Expose only through the
            # per-lane causal length and depth supplied to the native runner.
            size = min(self.width, self.dynamic_map.shape[1] - ctx.length)
            self.dynamic_map[ctx.row, ctx.length : ctx.length + size].copy_(
                ctx.slots[:size]
            )
        state = DynamicState.stack([ctx.state for ctx in contexts])
        rows, base, remaining, widths = (
            torch.tensor(
                [
                    (
                        ctx.row,
                        ctx.length,
                        ctx.remaining,
                        min(self.width, max(2, ctx.req.sampling_params.max_new_tokens)),
                    )
                    for ctx in contexts
                ],
                device=self.device,
                dtype=torch.long,
            )
            .t()
            .contiguous()
            .unbind(0)
        )
        positions = base[:, None] + self.lanes
        slots = torch.stack([ctx.slots for ctx in contexts])
        batch = self._batch(
            state.tokens,
            torch.where(state.valid, positions, 0),
            rows,
            torch.where(state.valid, slots, 0),
        )
        batch.req_pool_indices = torch.where(state.valid, rows[:, None], 0).flatten()
        if self.has_prelude:
            # M1 creates at most one lane per request per tick. Never rerun
            # prelude on a carried lane or write a padded lane to a live slot.
            fresh = state.valid & (state.depths == 0)
            lane = fresh.int().argmax(1, keepdim=True)
            active = fresh.any(1, keepdim=True)
            pre = self._batch(
                state.tokens.gather(1, lane),
                torch.where(active, positions.gather(1, lane), 0),
                rows,
                torch.where(active, slots.gather(1, lane), 0),
            )
            pre.req_pool_indices = torch.where(active.flatten(), rows, 0)
            start = self.executor.prepare(pre)
            state.injected = torch.where(
                fresh[..., None], start.injected[:, None], state.injected
            )
            hidden = torch.where(fresh[..., None], start.hidden[:, None], state.hidden)
        else:
            initial = self.executor.prepare(batch).hidden.reshape_as(state.hidden)
            hidden = torch.where((state.depths == 0)[..., None], initial, state.hidden)
        depths = torch.where(state.valid, state.depths, 0).flatten()
        eager = not self.optimized and not any(
            n >= batch.batch_size for n in self.executor.graphs
        )
        with self._projections(len(contexts)) if eager else nullcontext():
            advanced, used_graph = self.executor.execute_core(
                batch,
                RecurrentState(
                    hidden.flatten(0, 1),
                    state.injected.flatten(0, 1) if self.has_prelude else None,
                ),
                depths,
            )
            recurrent = advanced.hidden.reshape_as(hidden).clone()
            indices = None
            if self.has_prelude:
                # The post timeline is compact. The only published slot is
                # the fully verified root in _finish_result, never its suffix.
                opts = self.options[1]
                step = state.depths + state.valid.long()
                due = state.valid & (step >= opts["draft_depth"])
                if self.read_width < self.width:
                    child = state.valid.roll(-1, 1) & (self.lanes < widths[:, None] - 1)
                    indices = readout_indices(
                        recurrent, state.anchor, due, step, child, self.total, opts
                    )
                    ix = indices[..., None].expand(-1, -1, recurrent.size(-1))
                    advanced = RecurrentState(
                        recurrent.gather(1, ix).flatten(0, 1),
                        state.injected.gather(1, ix).flatten(0, 1),
                    )
                    due = due.gather(1, indices)
                    positions = positions.gather(1, indices)
                    slots = slots.gather(1, indices)
                batch = self._batch(
                    state.tokens
                    if indices is None
                    else state.tokens.gather(1, indices),
                    torch.where(due, positions, 0),
                    rows,
                    torch.where(due, slots, 0),
                )
                batch.req_pool_indices = torch.where(due, rows[:, None], 0).flatten()
                depths = torch.zeros_like(batch.req_pool_indices)
            logits = self.executor.finish(batch, advanced, depths).next_token_logits
        updated, predictions, final = update_dynamic(
            state,
            recurrent,
            logits.reshape(len(pairs), self.read_width, -1),
            self.lanes,
            remaining,
            widths,
            self.total,
            self.options[1],
            indices=indices,
        )
        tested = final & state.valid[:, 1]
        correct = tested & (state.tokens[:, 1] == predictions)
        counts = torch.stack((final, tested, correct), 1).long()
        outputs = []
        for i, ((view, ctx), result_counts) in enumerate(
            zip(pairs, counts.tolist(), strict=True)
        ):
            ctx.tick(used_graph, len(pairs))
            ctx.state = updated.at(i)
            if result_counts[0]:
                outputs.append(
                    self._finish_result(
                        view,
                        ctx,
                        predictions[i : i + 1],
                        result_counts,
                        used_graph,
                        on_publish,
                        retain_slots=True,
                    )
                )
        return outputs

    @torch.no_grad()
    def forward_recurrent(self, batches, on_publish=None):
        pairs = []
        for batch in batches:
            req = batch.reqs[0]
            ctx = self.contexts.get(req.rid)
            if ctx is None or req.finished() or ctx.remaining <= 0:
                continue
            if ctx.req is not req:
                raise RuntimeError("LoopCache request identity mismatch")
            pairs.append((batch, ctx))
        if not pairs:
            return []
        if not self.has_prelude and self.method == "auto":
            # Keep an active cyclic cohort together until completion. If
            # a larger cohort arrives, restart only the uncommitted M1 work
            # at the already verified root. Prefix maps remain untouched.
            contexts = [ctx for _, ctx in pairs]
            promote = any(ctx.method == 3 for ctx in contexts)
            if not promote and len(contexts) > 1:
                promote = (
                    method_config(
                        self.model.config,
                        get_spec(),
                        "auto",
                        max(len(ctx.req.origin_input_ids) for ctx in contexts),
                        batch=len(contexts),
                        kv_tokens=sum(ctx.length for ctx in contexts),
                    )["method"]
                    == 3
                )
            if promote:
                for ctx in contexts:
                    if ctx.method == 1:
                        self.routing.clear(ctx.row)
                        ctx.state = self._make_state(ctx.state.tokens[0], 3)
                        ctx.method = 3
        if pairs[0][1].method == 1:
            return self._dynamic_step(pairs, on_publish)
        return self._cyclic_step(pairs, on_publish)

    def forward_batch_generation(self, batch, on_publish=None, pp_proxy_tensors=None):
        if batch.forward_mode.is_extend():
            raise RuntimeError("LoopCache prefill must use the native CDB executor")
        callback = (lambda _batch, lengths: on_publish(lengths)) if on_publish else None
        return GenerationBatchResult(
            recurrent_outputs=self.forward_recurrent(split_batch(batch), callback)
        )
