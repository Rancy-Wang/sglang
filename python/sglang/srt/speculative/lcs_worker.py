"""Native SGLang LCS worker: request-owned state at recurrent loop boundaries.

The ordinary scheduler owns admission, prefill, streaming and completion.
This worker owns only uncommitted reservations and GPU speculation state.
"""
import logging
import json
import os
import time
from types import SimpleNamespace
import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.loopspec.info import LoopSpecInput
from sglang.srt.speculative.loopspec.utils import split_batch
from sglang.srt.speculative.lcs_info import Context, RequestBank, MixedCycleGraph, R32CycleGraph, HybridTailGraph
from sglang.srt.speculative.lcs_utils import install as install_decode_linear, model_policy, HybridDraft
from sglang.srt.utils.recurrent_trace import span

logger = logging.getLogger(__name__)


def _phase_metadata(worker, batches, on_publish=None, coalesce=False):
    return {"shared_core_pass": True, "coalesce": coalesce, "core_passes": worker.policy.loops_per_stage, "requests": [{"rid": req.rid, "phase": worker.contexts[req.rid].phase,
                           "position": worker.contexts[req.rid].length}
                          for batch in batches for req in batch.reqs]}


class LCSWorker(BaseSpecWorker):
    # The validated synchronous/no-mixed-chunk path carries owned lengths and
    # tokens directly in LoopSpecInput. No forward consumes FutureMap here.
    uses_recurrent_future_map = False
    recurrent_decode_steps = 1

    def __init__(self,server_args,gpu_id,nccl_port,target_worker):
        super().__init__()
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.server_args = server_args
        self.policy = model_policy(self.model_runner.model.config)
        self.hybrid = HybridDraft(self) if get_spec().speculative_algorithm == "LCSH" else None
        self.block_width = (get_spec().lcsh_verify_width or 8) if self.hybrid else self.policy.block_width
        self.stages = self.policy.stages
        if self.block_width == 7 and os.environ.get("SGLANG_LCS_AR_EQUIVALENT_VERIFY") == "1":
            raise ValueError("Seven-wide LCSH uses the native paged MQ backend")
        self.measure_cycles = os.environ.get("SGLANG_LCSH_COUNTERS") == "1"
        self.measure_head = self.hybrid is not None and self.stages == 4 and self.measure_cycles
        self.output_columns = self.block_width + 4 + int(self.hybrid is not None) + int(self.measure_head)
        self.tail_graphs = {}
        self.speculative_num_draft_tokens = self.block_width
        self.recurrent_decode_steps = self.policy.loops_per_stage
        self.graph_type = R32CycleGraph if self.policy.private_kv else MixedCycleGraph
        self.direct_bank_kv = not self.policy.private_kv and os.environ.get("SGLANG_LCS_AR_EQUIVALENT_VERIFY") != "1"
        self.adaptive_controller = None
        self.decoupled_layers = get_spec().lcs_decoupled_layers
        self.contexts, self.graphs = {}, {}
        self.reservations = None
        self.host_timing = os.environ.get("SGLANG_LCS_HOST_TIMING") == "1"
        self._wait_ns = 0
        self.profile_pending = []

    @property
    def recurrent_policy(self):
        return self

    @property
    def draft_worker(self):
        return None

    @property
    def weight_load_time(self):
        return self.hybrid.weight_load_seconds if self.hybrid else 0.0

    def alloc_memory_pool(self,**kwargs):
        self.req_to_token_pool,self.allocator = self.target_worker.get_memory_pool()
        self.bank = RequestBank(self.req_to_token_pool.size,self.model_runner.model.config.vocab_size,self.model_runner.device,self.block_width,self.stages,self.policy.private_kv)
        if self.hybrid:
            self.hybrid.allocate_context(self)
            self.bank.hybrid_hidden_size = self.hybrid.hidden_size
            self.bank.hybrid_num_taps = len(self.hybrid.layer_ids)
            if self.hybrid.use_shallow_head_context:
                self.bank.head_context = torch.zeros((len(self.bank.tokens), self.block_width, self.hybrid.hidden_size),
                                                    device=self.model_runner.device, dtype=torch.bfloat16)
                self.bank.head_context_valid = torch.zeros_like(self.bank.tokens, dtype=torch.bool)

    @torch.no_grad()
    def init_attention_backends(self):
        if self.model_runner.recurrent_runner is None:
            raise RuntimeError('LCS-v2 requires the native recurrent scheduler')
        model = self.model_runner.model
        if self.model_runner.token_to_kv_pool.dtype != torch.bfloat16:
            raise ValueError('LCS-v2 KV must be BF16')
        embedding = model.get_input_embeddings()
        if get_parallel().tp_size == 1:
            self.embedding_table = embedding.weight[:embedding.num_embeddings]
        else:
            self.embedding_table = torch.empty((embedding.num_embeddings,model.config.hidden_size),
                                               device=embedding.weight.device,dtype=torch.bfloat16)
            for start in range(0,len(self.embedding_table),2048):
                end = min(start+2048,len(self.embedding_table))
                ids = torch.arange(start,end,device=embedding.weight.device)
                self.embedding_table[start:end].copy_(embedding(ids))
        if os.environ.get("SGLANG_LCS_DEBUG_INVARIANT_LINEAR") == "1":
            install_decode_linear(model)
        self.output_host = torch.empty(self.output_columns*(self.req_to_token_pool.size+1),dtype=torch.int64,pin_memory=True)
        model._derived_weight_cache_error = 'LCS-v2 replicated embeddings require worker restart after checkpoint changes.'

    @torch.no_grad()
    def init_cuda_graphs(self):
        from sglang.srt.model_executor.cuda_graph_config import check_cuda_graph_backend
        self.use_graphs = not check_cuda_graph_backend('decode','disabled')
        sizes = get_exec().graph.cuda_graph_config.decode.bs if self.use_graphs else [1]
        self.sizes = sorted({1,*[int(x) for x in sizes if x <= self.model_runner.max_running_requests]})
        self.graph_pool = torch.cuda.graph_pool_handle() if self.use_graphs else None
        started,allocated = time.perf_counter(),torch.cuda.memory_allocated()
        if self.use_graphs:
            # A dedicated sampling server needs its own graphs before serving
            # requests. Warmup at full batch cannot cover all shrinking cohorts.
            # Leave the default greedy capture order and lazy fallback intact.
            greedy = os.environ.get("SGLANG_LCS_PRECAPTURE_SAMPLING") != "1"
            for size in (self.sizes if greedy else reversed(self.sizes)):
                self.graphs[size, greedy] = self.graph_type(self, size, greedy)
                for phase in range(self.stages):
                    self.graphs[size, greedy, phase] = self.graph_type(self, size, greedy, phase=phase)
                if self.hybrid:
                    self.tail_graphs[size, greedy] = HybridTailGraph(self, size, greedy)
                logger.info('LCS captured mixed-depth graph BS=%d decoupled_layers=%d',size,self.decoupled_layers)
            if not greedy:
                logger.info("LCS Sampling pre-captured sizes=%s free_mib=%d peak_mib=%d", self.sizes,
                            torch.cuda.mem_get_info()[0] // 2**20, torch.cuda.max_memory_allocated() // 2**20)
        self._additional_graph_memory_usage['draft_decode'] = (torch.cuda.memory_allocated()-allocated)/2**30
        self._additional_graph_time_usage['draft_decode'] = time.perf_counter()-started

    def split_recurrent_batch(self,batch):
        # A native batch already owns independent per-row sampling state. Rows
        # at the same phase publish together, even when acceptance/stop lengths
        # differ. Preserve its identity for RecurrentWork retirement, and avoid
        # reconstructing B full SamplingBatchInfo objects every cycle.
        phases = {self.contexts[req.rid].phase for req in batch.reqs}
        if len(phases) <= 1:
            return [batch]
        return split_batch(batch)

    def capture_prefill_features(self, previous, hidden, depth):
        """Request-owned R32 taps; decode owns its equivalent graph buffers."""
        if not self.hybrid or not self.hybrid.legacy_r32:
            return None
        features = list(previous.features or (previous.injected.clone(),))
        if depth in (7, 15, 23, 31):
            features.append(hidden.clone())
        return tuple(features)

    @torch.no_grad()
    def finish_recurrent_prefill(self,batch,result,target_features=None):
        if self.hybrid:
            if (
                target_features is None
                or len(target_features) != len(self.hybrid.layer_ids)
                or any(t is None for t in target_features)
            ):
                raise RuntimeError("LCSH prefill did not preserve final target hidden taps")
            projected = self.hybrid.project(target_features)
            positions = torch.tensor([position for start, length in zip(batch.prefix_lens, batch.extend_lens, strict=True)
                                      for position in range(start, start + length)],
                                     device=self.model_runner.device, dtype=torch.int64)
            if len(projected) != len(batch.out_cache_loc):
                raise RuntimeError("LCSH prefill feature/slot mismatch")
            self.hybrid.append_context(projected, positions, batch.out_cache_loc)
        if get_parallel().tp_size > 1:
            get_parallel().tp_group.broadcast(result.next_token_ids,src=0)
        rows = batch.req_pool_indices.tolist()
        lengths = batch.seq_lens.tolist()
        for i,(req,row,length) in enumerate(zip(batch.reqs,rows,lengths,strict=True)):
            if req is batch.chunked_req or req.finished() or req.sampling_params.max_new_tokens <= 1:
                continue
            if req.rid in self.contexts:
                raise RuntimeError('LCS-v2 request identity reused before completion')
            self.contexts[req.rid] = Context(req,row,length,req.sampling_params.top_k == 1)
            if self.hybrid and self.hybrid.use_shallow_head_context:
                self.bank.head_context[row].zero_()
                self.bank.head_context_valid[row].zero_()
            self.bank.phase[row] = 0
            self.bank.tokens[row].zero_()
            self.bank.tokens[row,0] = result.next_token_ids[i]
            self.bank.width[row] = 1
            self.bank.lengths[row] = length
            self.bank.remaining[row] = req.sampling_params.max_new_tokens-len(req.output_ids)-1
            self.bank.temperature[row] = 0 if req.sampling_params.top_k == 1 else req.sampling_params.temperature
            self.bank.top_p[row] = req.sampling_params.top_p
            stop_ids = set(req.sampling_params.stop_token_ids or ()) | set(req.eos_token_ids or ())
            stop_ids |= set(getattr(req.tokenizer,'additional_stop_token_ids',()) or ())
            if req.tokenizer.eos_token_id is not None:
                stop_ids.add(req.tokenizer.eos_token_id)
            if req.sampling_params.ignore_eos:
                stop_ids = set()
            if len(stop_ids) > 8:
                raise ValueError('LCS-v2 supports at most eight EOS/stop token IDs')
            self.bank.eos[row].fill_(-1)
            if stop_ids:
                self.bank.eos[row,:len(stop_ids)] = torch.tensor(sorted(stop_ids),device=self.model_runner.device)
        result.accept_lens = torch.ones_like(batch.seq_lens,dtype=torch.int32)
        result.new_seq_lens = batch.seq_lens
        result.speculative_num_draft_tokens = self.block_width
        result.speculative_output_stride = 1
        result.next_draft_input = LoopSpecInput(result.next_token_ids,batch.seq_lens)
        return result

    @torch.no_grad()
    @span('lcs.cdb_step', before=_phase_metadata)
    def forward_recurrent(self,batches,on_publish=None,coalesce=False):
        # One physical shared-weight core pass across all request phases.
        views = [view for batch in batches for view in self.split_recurrent_batch(batch)]
        return self._forward_group(views,on_publish,coalesce=coalesce)

    @torch.no_grad()
    @span('lcs.phase')
    def _forward_group(self,batches,on_publish,coalesce=False):
        started = time.perf_counter_ns() if self.host_timing else 0
        planned = [(batch,self.contexts[req.rid]) for batch in batches for req in batch.reqs]
        if not planned:
            return []
        count = len(planned)
        size = next((x for x in self.sizes if x >= count),count)
        greedy = all(context.greedy for _,context in planned)
        phases = {context.phase for _, context in planned}
        phase = next(iter(phases)) if len(phases) == 1 else None
        if coalesce and phase == 0:
            prepare_started = time.perf_counter_ns() if started else 0
            prepare_finished = 0
            for stage in range(self.stages):
                key = (size, greedy, stage)
                if key not in self.graphs:
                    self.graphs[key] = self.graph_type(self,size,greedy,capture=self.use_graphs,phase=stage)
                graph = self.graphs[key]
                for _, context in planned:
                    context.phase = stage
                self._prepare_cycle(planned,graph,greedy)
                if self.hybrid and stage == 0:
                    self._run_hybrid_tail(planned)
                if stage == 0:
                    prepare_finished = time.perf_counter_ns() if started else 0
                graph.replay()
                if graph.timing is not None:
                    self.profile_pending.append(graph)
            replay_finished = time.perf_counter_ns() if started else 0
        else:
            key = (size, greedy) if phase is None else (size, greedy, phase)
            if key not in self.graphs:
                self.graphs[key] = self.graph_type(self,size,greedy,capture=self.use_graphs,phase=phase)
            graph = self.graphs[key]
            prepare_started = time.perf_counter_ns() if started else 0
            self._prepare_cycle(planned,graph,greedy)
            if self.hybrid:
                self._run_hybrid_tail(planned)
            prepare_finished = time.perf_counter_ns() if started else 0
            graph.replay()
            if graph.timing is not None:
                self.profile_pending.append(graph)
            replay_finished = time.perf_counter_ns() if started else 0
            if not any(context.phase == self.stages - 1 for _,context in planned):
                for _, context in planned:
                    context.phase += 1
                return []
        accepted,host_output = self._wait_counts(graph,count)
        if graph.trace_nucleus and count == 1 and accepted[0]:
            from sglang.srt.speculative.nucleus_audit import record

            if os.environ.get("SGLANG_LCS_VALIDATE_AR") == "1" and planned[0][1].req.rid.startswith("nucleus-"):
                from sglang.srt.speculative.floodgates.sampling import target_nucleus

                scores = graph.trace_scores[0, :accepted[0]]
                torch.testing.assert_close(graph.trace_p[0, :accepted[0]], target_nucleus(scores), atol=0, rtol=0)
                logger.info("LCS_NUCLEUS_EXACT %s %d", planned[0][1].req.rid, len(scores))
            record(planned[0][1].req.rid, "lcs", graph.trace_scores[0, :accepted[0]],
                   graph.trace_p[0, :accepted[0]])
        if self.profile_pending:
            for timed in dict.fromkeys(self.profile_pending):
                logger.info("LCS_GPU_PROFILE %s", json.dumps(dict(
                    graph=type(timed).__name__, batch=timed.batch, active_rows=len(timed.owner_rows),
                    phase=getattr(timed, "fixed_phase", None), ms=timed.timing.results())))
            self.profile_pending.clear()
        readback_finished = time.perf_counter_ns() if started else 0
        if graph.trace_logits and get_parallel().tp_rank == 0:
            # Diagnostic-only synchronization/logging; never enabled for timing.
            top_values = graph.target_top.values[:count].tolist()
            top_ids = graph.target_top.indices[:count].tolist()
            widths = graph.width[:count].tolist()
            tokens = graph.tokens[:count].tolist()
            emitted = graph.output[:count].tolist()
            refinements = graph.refine_trace[:count].tolist()
            archives = graph.archive_tokens[:count].tolist()
            archive_bases = graph.archive_base[:count].tolist()
            archive_lengths = graph.archive_length[:count].tolist()
            chains = graph.chain[:count].tolist()
            chain_bases = graph.base[:count].tolist()
            chain_lengths = graph.spec_len[:count].tolist()
            next_widths = self.bank.width[graph.bank_ids[:count]].tolist()
            next_tokens = self.bank.tokens[graph.bank_ids[:count]].tolist()
            for i,(_,context) in enumerate(planned):
                logger.info('LCS_TARGET %s',json.dumps(dict(rid=context.req.rid,
                    generated=context.generated,position=context.length,width=widths[i],
                    count=accepted[i],tokens=tokens[i],output=emitted[i],
                    top_ids=top_ids[i],top_values=top_values[i],
                    refinements=refinements[i],next_width=next_widths[i],
                    next_tokens=next_tokens[i],archive_tokens=archives[i],
                    archive_bases=archive_bases[i],archive_lengths=archive_lengths[i],
                    chain=chains[i],chain_base=chain_bases[i],chain_length=chain_lengths[i])))
        result = self._publish_cycle(planned,graph,accepted,host_output,on_publish)
        for _, context in planned:
            context.phase = (context.phase + 1) % self.stages
        if started:
            elapsed = time.perf_counter_ns()-started
            logger.info('LCS_HOST %s',json.dumps(dict(bs=count,graph_bs=graph.batch,
                control_ms=(elapsed-self._wait_ns)/1.e6,wait_ms=self._wait_ns/1.e6,
                total_ms=elapsed/1.e6,
                plan_ms=(prepare_started-started)/1.e6,
                prepare_ms=(prepare_finished-prepare_started)/1.e6,
                replay_ms=(replay_finished-prepare_finished)/1.e6,
                readback_control_ms=(readback_finished-replay_finished-self._wait_ns)/1.e6,
                publish_ms=(elapsed+started-readback_finished)/1.e6)))
        return result

    def _stage_owners(self, graph, rows):
        count = len(rows)
        if rows != graph.owner_rows:
            if graph.owner_copy_pending:
                graph.owner_copy_done.synchronize()
            graph.owner_numpy.fill(self.bank.dummy)
            graph.owner_numpy[:count] = rows
            graph.bank_ids.copy_(graph.owner_host,non_blocking=True)
            graph.owner_copy_done.record()
            graph.owner_copy_pending = True
            graph.owner_rows = rows

    @span('lcsh.tail')
    def _run_hybrid_tail(self, planned):
        starts = [context for _, context in planned if context.phase == 0
                  and context.head_width < min(self.block_width,
                      context.req.sampling_params.max_new_tokens - len(context.req.output_ids))]
        if not starts:
            return
        size = next((x for x in self.sizes if x >= len(starts)), len(starts))
        greedy = all(context.greedy for context in starts)
        key = size, greedy
        if key not in self.tail_graphs:
            self.tail_graphs[key] = HybridTailGraph(self, size, greedy, capture=self.use_graphs)
        graph = self.tail_graphs[key]
        self._stage_owners(graph, tuple(context.row for context in starts))
        if not greedy:
            graph.uniforms.uniform_()
        graph.replay()
        if graph.timing is not None:
            self.profile_pending.append(graph)
        for context in starts:
            context.tail_calls += 1

    @span('lcs_v2.prepare',before=lambda self,planned,graph,greedy: {'bs':len(planned),'graph_bs':graph.batch})
    def _prepare_cycle(self,planned,graph,greedy):
        rows = tuple(context.row for _,context in planned)
        self._stage_owners(graph, rows)
        final_count = sum(context.phase == self.stages - 1 for _, context in planned)
        if self.policy.private_kv:
            starts = [context for _, context in planned if context.phase == 0]
            if starts:
                reserved = self.allocator.alloc(len(starts) * 2 * self.block_width)
                if reserved is None:
                    raise RuntimeError('LCS private KV allocation exhausted')
                for context, slots in zip(starts, reserved.view(len(starts), -1), strict=True):
                    if context.private_slots is not None:
                        raise AssertionError('LCS private reservation leaked across cycles')
                    context.private_slots = slots
                    self.bank.private_slots[context.row].copy_(slots)
        elif final_count:
            self.reservations = self.allocator.alloc(final_count*self.block_width)
            if self.reservations is None:
                raise RuntimeError('LCS KV allocation exhausted')
            # Commit compacts final rows; partial rows contribute count zero.
            graph.slots.view(-1)[:final_count*self.block_width].copy_(self.reservations)
        if not greedy:
            graph.uniforms.uniform_()
            if get_parallel().tp_size > 1:
                get_parallel().tp_group.broadcast(graph.uniforms,src=0)

    @span('lcs_v2.wait_counts',gpu=False)
    def _wait_counts(self,graph,count):
        width = graph.batch
        host = self.output_host[:self.output_columns*width]
        host.copy_(graph.packed,non_blocking=True)
        started = time.perf_counter_ns() if self.host_timing else 0
        torch.cuda.current_stream().synchronize()
        if started:
            self._wait_ns = time.perf_counter_ns()-started
        # The pinned staging buffer is reused next cycle. Returned tensors
        # must own their CPU storage until the scheduler consumes them.
        owned = host.clone()
        return owned[(self.block_width+1)*width:(self.block_width+1)*width+count].tolist(),owned

    @span('lcs_v2.publish',before=lambda self,planned,graph,accepted,host_output,on_publish: {'bs':len(planned),'graph_bs':graph.batch})
    def _publish_cycle(self,planned,graph,accepted,host_output,on_publish):
        count = len(planned)
        num_accept = sum(accepted)
        if self.policy.private_kv:
            for (_, context), accepted_count in zip(planned, accepted, strict=True):
                if context.phase == self.stages - 1:
                    self.allocator.free(context.private_slots[accepted_count:])
                    context.private_slots = None
        else:
            if num_accept < self.reservations.numel():
                # alloc() returns an immutable index view. Only accepted KV
                # values are written; reservation IDs themselves never change.
                self.allocator.free_unmodified(self.reservations[num_accept:])
            self.reservations = None
        # CPU outputs and GPU relay views each have owned backing storage.
        # Only the two relay columns need a device-side lifetime copy.
        relay = graph.relay.clone()
        width = graph.batch
        all_ids = host_output[:self.block_width*width]
        all_bonus,all_lengths = relay.unbind(0)
        all_counts = host_output[(self.block_width+1)*width:(self.block_width+2)*width]
        final_rows = [i for i,(_,context) in enumerate(planned) if context.phase == self.stages - 1]
        if on_publish is not None:
            selected = torch.tensor(final_rows,device=graph.req_rows.device,dtype=torch.int64)
            on_publish(SimpleNamespace(req_pool_indices=graph.req_rows[selected]),
                       all_lengths[selected],all_bonus[selected])
        for index, ((_,context),n) in enumerate(zip(planned,accepted,strict=True)):
            if context.phase != self.stages - 1:
                if n != 0:
                    raise AssertionError("Partial recurrent work published tokens")
                continue
            if self.hybrid:
                context.head_width = int(host_output[(self.block_width+2)*width + index])
                if self.measure_head:
                    if context.width_counts is None:
                        context.width_counts = [0] * self.stages
                    context.width_counts[context.head_width - 1] += 1
                    context.p1_resets += int(host_output[(self.block_width+3)*width + index])
            if self.measure_cycles:
                context.graph_cycles += int(graph.capture and bool(graph.graphs))
            context.length += n
            context.cycles += 1
            context.generated += n
            context.accepted_drafts += int(host_output[-2 * width + index])
            context.verified_drafts += int(host_output[-width + index])
            context.req.kv.kv_allocated_len = context.length
        outputs = []
        offset = 0
        while offset < count:
            batch = planned[offset][0]
            end = offset + len(batch.reqs)
            if planned[offset][1].phase != self.stages - 1:
                offset = end
                continue
            ids = all_ids[self.block_width*offset:self.block_width*end]
            lengths = all_lengths[offset:end]
            result = GenerationBatchResult(
                logits_output=LogitsProcessorOutput(next_token_logits=None),
                next_token_ids=ids,can_run_cuda_graph=self.use_graphs,
                accept_lens=all_counts[offset:end],new_seq_lens=lengths,
                next_draft_input=LoopSpecInput(all_bonus[offset:end],lengths),
                recurrent_host_ready=True,
                speculative_num_draft_tokens=self.block_width,speculative_output_stride=self.block_width,
                num_non_draft_tokens_per_req=1)
            outputs.append((batch,result))
            offset = end
        return outputs

    def extra_owned_slots(self):
        slots = [] if self.reservations is None else self.reservations.tolist()
        for context in self.contexts.values():
            if context.private_slots is not None:
                slots.extend(context.private_slots.tolist())
        return slots

    def clear_cache_pool(self):
        if self.reservations is not None:
            self.allocator.free(self.reservations)
            self.reservations = None
        for context in self.contexts.values():
            if context.private_slots is not None:
                self.allocator.free(context.private_slots)
        self.contexts.clear()

    def note_request_retracted(self,*,rid):
        context = self.contexts.pop(rid,None)
        if context is not None and context.private_slots is not None:
            self.allocator.free(context.private_slots)

    def note_request_finished(self,*,rid,natural_stop):
        context = self.contexts.pop(rid,None)
        if context:
            if context.private_slots is not None:
                self.allocator.free(context.private_slots)
            if self.hybrid:
                logger.info('LCSH rid=%s variant=%s tail_calls=%d completed_cycles=%d',
                            rid, self.hybrid.variant, context.tail_calls, context.cycles)
            if self.measure_cycles:
                logger.info("LCS_COUNTERS %s", json.dumps(dict(
                    rid=rid, cycles=context.cycles, captured=context.graph_cycles,
                    p1_resets=context.p1_resets if self.measure_head else None,
                    widths=context.width_counts)))
            logger.info('LCS-v2 rid=%s cycles=%d emitted=%d gamma=%.6f accepted=%d verified=%d',
                        rid, context.cycles, context.generated, context.generated/max(1,context.cycles),
                        context.accepted_drafts, context.verified_drafts)

    def forward_batch_generation(self,batch,on_publish=None,pp_proxy_tensors=None):
        if batch.forward_mode.is_extend():
            raise RuntimeError('LCS-v2 prefill uses the native recurrent executor')
        callback = (lambda b,lengths,bonus:on_publish(lengths)) if on_publish else None
        return GenerationBatchResult(recurrent_outputs=self.forward_recurrent([batch],callback))
