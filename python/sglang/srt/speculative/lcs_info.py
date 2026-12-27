"""Graph-resident LCS state and exact target publication.

The verify rows ALWAYS continue their own target recurrence. The draft row
is initialized from a token embedding each tick and may read a different prefix
only in the configured shallow layers. Draft hidden state never enters target.
"""

import os
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from sglang.kernels.ops.kvcache.recurrent_tail import commit_verified_tail
from sglang.srt.layers.attention.lcs_v2 import PagedMQAttention
from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from .lcs_utils import GraphTiming, draw, probabilities, reject_sample, selector_tail, strict_hybrid_head, verify_block


def _inject_head_context(hybrid, greedy):
    # A capture-time ablation. The full-depth committed prefix is unchanged.
    if hybrid is None or not hybrid.use_shallow_head_context:
        return False
    return not (greedy and hybrid.dflash2
                and os.environ.get("SGLANG_LCSH_GREEDY_HEAD_CONTEXT") == "0")


@dataclass
class Context:
    req: object
    row: int
    length: int
    greedy: bool
    cycles: int = 0
    generated: int = 0
    phase: int = 0
    private_slots: object = None
    head_width: int = 1
    tail_calls: int = 0
    accepted_drafts: int = 0
    verified_drafts: int = 0
    p1_resets: int = 0
    width_counts: object = None
    graph_cycles: int = 0


class RequestBank:
    def __init__(self, size, vocab, device, block_width=4, stages=4, private_kv=False):
        if block_width not in (4, 7, 8) or stages not in (4, 8) or stages > block_width:
            raise ValueError("LCS requires 4/8 stages and width >= stages")
        self.block_width, self.stages = block_width, stages
        self.private_kv = private_kv
        # ReqToTokenPool allocates real rows 1..size; zero is its padding.
        self.dummy = size + 1
        n = size + 2
        self.tokens = torch.zeros((n, self.block_width), device=device, dtype=torch.int64)
        self.vocab = vocab
        self.proposals = None
        self.width = torch.ones(n, device=device, dtype=torch.int64)
        self.lengths = torch.zeros(n, device=device, dtype=torch.int64)
        self.remaining = torch.zeros_like(self.lengths)
        self.phase = torch.zeros_like(self.lengths)
        self.temperature = torch.zeros((n, 1, 1), device=device)
        self.top_p = torch.ones((n, 1, 1), device=device)
        self.eos = torch.full((n, 8), -1, device=device, dtype=torch.int64)
        self.pipeline = {}
        if private_kv:
            self.private_slots = torch.zeros((n, 2 * block_width), device=device, dtype=torch.int64)

    def ensure_sampling(self):
        if self.proposals is None:
            self.proposals = torch.zeros(
                (len(self.tokens), self.block_width - 1, self.vocab), device=self.tokens.device,
                dtype=torch.float32,
            )

    def bind_pipeline(self, layers, heads, dim, hidden, sampling=False, trace=False):
        """Allocate request-owned in-flight state once, outside graph capture."""
        n, device = len(self.tokens), self.tokens.device
        if not self.pipeline:
            shapes = {
                "hidden": (n, self.block_width, hidden),
                "ver_k": (self.stages, layers, n, self.block_width, heads, dim),
                "ver_v": (self.stages, layers, n, self.block_width, heads, dim),
                "spec_k": (layers, n, self.block_width, heads, dim),
                "spec_v": (layers, n, self.block_width, heads, dim),
            }
            if self.private_kv:
                shapes = {"hidden": (n, self.block_width, hidden),
                          "injected": (n, self.block_width, hidden)}
            self.pipeline.update({name: torch.zeros(shape, device=device, dtype=torch.bfloat16)
                                  for name, shape in shapes.items()})
            for name, shape in {
                "base": (n,), "start": (n,), "pivot": (n,), "spec_len": (n,),
                "chain": (n, self.block_width), "archive_tokens": (n, self.stages - 2, self.block_width),
                "archive_base": (n, self.stages - 2), "archive_length": (n, self.stages - 2),
            }.items():
                self.pipeline[name] = torch.zeros(shape, device=device, dtype=torch.int64)
            self.pipeline["spec_len"].fill_(1)
            self.pipeline["pivot"].fill_(-1)
        if sampling and "chain_probs" not in self.pipeline:
            self.pipeline["chain_probs"] = torch.zeros(
                (n, self.block_width, self.vocab), device=device, dtype=torch.float32
            )
        if trace and "refine_trace" not in self.pipeline:
            self.pipeline["refine_trace"] = torch.zeros((n, self.stages - 2, 8), device=device, dtype=torch.int64)
        if getattr(self, "hybrid_hidden_size", 0):
            if self.private_kv and "hybrid_features" not in self.pipeline:
                taps = getattr(self, "hybrid_num_taps", 5)
                self.pipeline["hybrid_features"] = torch.zeros(
                    (n, self.block_width, taps, hidden), device=device, dtype=torch.bfloat16)
            elif not self.private_kv and "chain_context" not in self.pipeline:
                for prefix, shape in (("chain", (n, self.block_width)),
                                      ("archive", (n, self.stages - 2, self.block_width))):
                    self.pipeline[f"{prefix}_context"] = torch.zeros(
                        (*shape, self.hybrid_hidden_size), device=device, dtype=torch.bfloat16)
                    self.pipeline[f"{prefix}_context_valid"] = torch.zeros(
                        shape, device=device, dtype=torch.bool)



class CycleGraph:
    def __init__(self, worker, batch, greedy, capture=True, step=None):
        self.worker, self.runner, self.bank = worker, worker.model_runner, worker.bank
        self.timing = GraphTiming() if os.environ.get("SGLANG_LCS_CYCLE_PROFILE") == "1" else None
        self.model = self.runner.model
        self.block_width, self.stages = self.bank.block_width, self.bank.stages
        self.pool = self.runner.token_to_kv_pool
        self.table = worker.req_to_token_pool.req_to_token
        self.depth_map = self.pool.timeline.maps["core"]
        self.batch, self.greedy = batch, greedy
        self.device = self.runner.device
        self.layers = (self.model.config.n_layers_in_recurrent_block if self.bank.private_kv
                       else self.model.config.num_hidden_layers)
        self.heads = self.pool.head_num
        self.dim = self.pool.head_dim
        self.vocab = self.model.config.vocab_size
        self.hidden_dim = self.model.config.hidden_size
        self.step = step
        if not greedy:
            self.bank.ensure_sampling()
        if step is not None:
            if step not in range(self.stages):
                raise ValueError("Invalid LCS phase")
            self.bank.bind_pipeline(self.layers, self.heads, self.dim,
                                    self.hidden_dim, sampling=not greedy,
                                    trace=os.environ.get("SGLANG_LCS_TRACE_LOGITS") == "1")
        self.bank_ids = torch.full(
            (batch,), self.bank.dummy, device=self.device, dtype=torch.int64
        )
        self.owner_rows = None
        if step is not None:
            # Different phase graphs can be enqueued before any token readback.
            self.owner_host = torch.empty(batch, dtype=torch.int64, pin_memory=True)
            self.owner_numpy = self.owner_host.numpy()
            self.owner_copy_done = torch.cuda.Event()
            self.owner_copy_pending = False
        self.req_rows = torch.zeros(batch, device=self.device, dtype=torch.int64)
        self.slots = torch.zeros((batch, self.block_width), device=self.device, dtype=torch.int64)
        self.uniforms = torch.zeros(
            (batch, self.stages, max(8, self.block_width + 2), 2), device=self.device, dtype=torch.float32
        )
        self.hidden = torch.zeros(
            (batch, self.block_width, self.hidden_dim), device=self.device, dtype=torch.bfloat16
        )
        if getattr(worker, "direct_bank_kv", False):
            for name in ("ver_k", "ver_v", "spec_k", "spec_v"):
                setattr(self, name, self.bank.pipeline[name])
        elif not self.bank.private_kv:
            shape = (self.stages, self.layers, batch, self.block_width, self.heads, self.dim)
            self.ver_k, self.ver_v = [
                torch.zeros(shape, device=self.device, dtype=torch.bfloat16)
                for _ in range(2)
            ]
            self.spec_k, self.spec_v = [
                torch.zeros(shape[1:], device=self.device, dtype=torch.bfloat16)
                for _ in range(2)
            ]
        if not self.bank.private_kv:
            self.q_out = {
                r: torch.empty(
                    (batch, r, self.heads, self.dim),
                    device=self.device,
                    dtype=torch.bfloat16,
                )
                for r in (self.block_width, self.block_width + 1)
            }
            self.attention = {
                r: PagedMQAttention(
                    batch, r, self.heads, self.dim, self.table.shape[1], self.device,
                    verify_splits=getattr(self.runner.attn_backend, "max_kv_splits", 8),
                )
                for r in (1, self.block_width, self.block_width + 1)
            }
        self.columns = torch.arange(self.block_width, device=self.device)
        self.edges = torch.arange(self.block_width - 1, device=self.device)
        self.batch_indices = torch.arange(batch, device=self.device)
        self.graphs = []
        self.capture = capture
        self.trace_logits = os.environ.get("SGLANG_LCS_TRACE_LOGITS") == "1"
        self.trace_nucleus = not greedy and batch == 1 and getattr(self, "fixed_phase", None) in (None, self.stages - 1) and bool(os.environ.get("SGLANG_LOOPSPEC_NUCLEUS_AUDIT"))
        if self.trace_nucleus:
            self.trace_scores = torch.empty(
                (batch, self.block_width, self.vocab), device=self.device, dtype=torch.float32
            )
            self.trace_p = torch.empty_like(self.trace_scores)
        if self.trace_logits:
            self.refine_trace = torch.empty(
                (batch, self.stages - 2, 8), device=self.device, dtype=torch.int64
            )
        # SGLang's timeline folds recurrence into token addresses, not layers.
        if not self.bank.private_kv:
            self.k_ptrs = torch.tensor(
                [self.pool.get_key_buffer(l).data_ptr() for l in range(self.layers)],
                device=self.device,
                dtype=torch.uint64,
            )
            self.v_ptrs = torch.tensor(
                [self.pool.get_value_buffer(l).data_ptr() for l in range(self.layers)],
                device=self.device,
                dtype=torch.uint64,
            )
        self.forward_batches = {}
        for r in (1, self.block_width, self.block_width + 1):
            self.forward_batches[r] = ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                batch_size=batch * r,
                input_ids=torch.zeros(batch * r, device=self.device, dtype=torch.int64),
                req_pool_indices=torch.zeros(
                    batch * r, device=self.device, dtype=torch.int64
                ),
                seq_lens=torch.ones(batch * r, device=self.device, dtype=torch.int32),
                seq_lens_sum=batch * r,
                out_cache_loc=torch.zeros(
                    batch * r, device=self.device, dtype=torch.int64
                ),
                positions=torch.zeros(batch * r, device=self.device, dtype=torch.int64),
                capture_hidden_mode=CaptureHiddenMode.NULL,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
            self.forward_batches[r].lcs_v2_attention = self.attend
        if capture:
            self._capture()

    def _capture(self):
        from sglang.srt.distributed.parallel_state import graph_capture
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            model_capture_mode,
        )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream())
        # Production captures one phase; the full-cycle reference captures all
        # four. Both execute the same tick bodies and publication logic.
        with torch.cuda.stream(stream), model_capture_mode():
            for _ in range(2):
                self.run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        communication = (
            graph_capture(stream=stream)
            if get_parallel().tp_size > 1
            else nullcontext()
        )
        # Older graph owners can form cycles through bound attention methods.
        # Reclaim them before capture, never via a graph destructor mid-capture.
        with (
            freeze_gc(False),
            communication,
            model_capture_mode(),
            torch.cuda.graph(graph, stream=stream, pool=getattr(self.worker, "graph_pool", None)),
        ):
            self.run()
        self.graphs.append(graph)
        torch.cuda.current_stream().wait_stream(stream)
        # Instantiate/upload the executable while all owners are dummy rows.
        # The first real request must not pay CUDA's first-replay setup cost.
        graph.replay()
        torch.cuda.current_stream().synchronize()

    def attend(self, q, k, v, layer_id):
        tick, l = self.tick, layer_id % self.layers
        r = self.block_width if tick == 0 else self.block_width + 1
        q, k, v = [x.view(self.batch, r, self.heads, self.dim) for x in (q, k, v)]
        self.ver_k[tick, l].copy_(k[:, :self.block_width])
        self.ver_v[tick, l].copy_(v[:, :self.block_width])
        if tick:
            self.spec_k[l, :, tick - 1].copy_(k[:, self.block_width])
            self.spec_v[l, :, tick - 1].copy_(v[:, self.block_width])
        out = self.q_out[r]

        def invoke(rows, qs, os, depth, mask):
            self.attention[rows](
                qs,
                self.pool.get_key_buffer(l),
                self.pool.get_value_buffer(l),
                self.table,
                self.req_rows,
                self.depth_map[depth],
                self.lengths,
                self.ver_k[depth, l],
                self.ver_v[depth, l],
                self.spec_k[l],
                self.spec_v[l],
                mask,
                os,
            )

        if tick and l < self.worker.decoupled_layers:
            invoke(self.block_width, q[:, :self.block_width], out[:, :self.block_width], tick, self.tail_mask[:, :self.block_width])
            invoke(1, q[:, self.block_width:], out[:, self.block_width:], 0, self.tail_mask[:, self.block_width:])
        else:
            invoke(r, q, out, tick, self.tail_mask)
        return out.view(self.batch * r, -1)

    def distribution(self, logits):
        if self.greedy:
            return logits.argmax(-1)
        return probabilities(logits, self.temperature, self.top_p)

    def sample(self, law, tick, index):
        return law if self.greedy else draw(law, self.uniforms[:, tick, index, 0])

    def last(self, tensor, index):
        return tensor[self.batch_indices, index]

    def _mask(self, tick):
        vr = self.columns[None, :, None]
        vt = self.columns[None, None, :]
        verify_mask = (vt <= vr) & (vt < self.width[:, None, None])
        empty = torch.zeros_like(verify_mask)
        mask = torch.cat((verify_mask, empty), -1)
        if tick:
            vm = self.columns[None, :] < self.base[:, None]
            sm = (self.columns[None, :] >= self.start[:, None]) & (
                self.columns[None, :] <= tick - 1
            )
            mask = torch.cat((mask, torch.cat((vm, sm), -1)[:, None, :]), 1)
        self.tail_mask = mask

    def run_tick(self, tick):
        self.tick = tick
        if tick == 0:
            self.req_rows.copy_(
                torch.where(self.bank_ids == self.bank.dummy, 0, self.bank_ids)
            )
            self.tokens = self.bank.tokens[self.bank_ids]
            self.remaining = self.bank.remaining[self.bank_ids]
            self.width = torch.minimum(
                self.bank.width[self.bank_ids], self.remaining
            ).clamp_min(1)
            self.lengths = self.bank.lengths[self.bank_ids]
            self.temperature = self.bank.temperature[self.bank_ids]
            self.top_p = self.bank.top_p[self.bank_ids]
            if not self.greedy:
                self.proposals = self.bank.proposals[self.bank_ids]
            hidden = torch.nn.functional.embedding(
                self.tokens, self.worker.embedding_table
            )
            self.positions = self.lengths[:, None] + self.columns[None, :]
            self.base = self.width.clone()
            self.start = torch.zeros_like(self.width)
            self.pivot = torch.full_like(self.width, -1)
            self.spec_len = torch.ones_like(self.width)
            self.chain = torch.zeros_like(self.tokens)
            self.archive_tokens = torch.empty(
                (self.batch, self.stages - 2, self.block_width), device=self.device, dtype=torch.int64
            )
            self.archive_base = torch.empty(
                (self.batch, self.stages - 2), device=self.device, dtype=torch.int64
            )
            self.archive_length = torch.empty_like(self.archive_base)
            if not self.greedy:
                self.chain_probs = torch.zeros(
                    (self.batch, self.block_width, self.vocab), device=self.device
                )
        else:
            draft_token = self.last(self.chain, self.spec_len - 1)
            hidden = torch.cat(
                (
                    self.hidden,
                    torch.nn.functional.embedding(
                        draft_token, self.worker.embedding_table
                    )[:, None, :],
                ),
                1,
            )
            spec_position = self.lengths + self.base + tick - 1 - self.start
            self.positions = torch.cat(
                (self.lengths[:, None] + self.columns[None, :], spec_position[:, None]),
                1,
            )
        self._mask(tick)
        r = self.block_width if tick == 0 else self.block_width + 1
        fb = self.forward_batches[r]
        fb.positions.copy_(self.positions.flatten())
        with forward_context(
            ForwardContext(self.runner.attn_backend, use_lcs_v2_linear=True)
        ):
            hidden = self.model.model.advance_loop(
                hidden.view(-1, self.hidden_dim), fb.positions, fb, tick
            )
            logits = self.model.logits_processor(
                fb.input_ids, hidden, self.model.lm_head, fb
            ).next_token_logits
        self.hidden.copy_(hidden.view(self.batch, r, -1)[:, :self.block_width])
        law = self.distribution(logits.view(self.batch, r, self.vocab))
        if tick == 0:
            root = self.last(law, self.width - 1)
            self.chain[:, 0] = self.sample(root, 0, 0)
            if not self.greedy:
                self.chain_probs[:, 0] = root
        elif tick < self.stages - 1:
            self.refine(law, tick)
        else:
            if self.trace_logits:
                self.target_top = logits.view(self.batch, r, self.vocab)[:, :self.block_width].topk(
                    4, -1
                )
            self.append(law[:, self.block_width], tick)
            self.finish(law[:, :self.block_width])

    def root_q(self):
        if self.step == "mixed":
            return self.bank.pipeline["chain_probs"][self.bank_ids, 0]
        return self.chain_probs[:, 0]

    def write_q(self, slot, law):
        if self.step == "mixed":
            # For asynchronous phases only matching requests write; other
            # rows share the dummy sink, never another request's valid law.
            self.bank.pipeline["chain_probs"][self.q_owners, slot] = law
        else:
            self.chain_probs[self.batch_indices, slot] = law

    def append(self, law, tick):
        token = self.sample(law, tick, self.block_width)
        self.chain.scatter_(1, self.spec_len[:, None], token[:, None])
        if not self.greedy:
            self.write_q(self.spec_len, law)
        self.spec_len = self.spec_len + 1

    def proposal_root(self, law):
        """Choose the first active pivot and its proposal, or the tail law."""
        if self.greedy:
            mismatch = law[:, :self.block_width - 1] != self.tokens[:, 1:]
        else:
            ref = law[:, :self.block_width - 1].gather(-1, self.tokens[:, 1:, None]).squeeze(-1)
            owners = self.bank_ids if self.step == "mixed" else self.batch_indices
            old = self.proposals[owners[:, None], self.edges, self.tokens[:, 1:]]
            mismatch = ref < 0.35 * old
        mismatch &= self.edges[None, :] < self.width[:, None] - 1
        j = torch.where(mismatch, self.edges[None, :], self.block_width).amin(-1)
        pivot_now = j < self.block_width - 1
        safe_j = j.clamp_max(self.block_width - 2)
        tail_law = self.last(law, self.width - 1)
        if self.greedy:
            chosen = torch.where(pivot_now, self.last(law, safe_j), tail_law)
        else:
            p = self.last(law, safe_j)
            q = self.proposals[owners, safe_j]
            residual = (p - q).clamp_min(0)
            mass = residual.sum(-1, keepdim=True)
            pivot_law = torch.where(mass > 0, residual / mass.clamp_min(1.0e-30), p)
            chosen = torch.where(pivot_now[:, None], pivot_law, tail_law)
        new_pivot = torch.where(pivot_now, j, -1)
        return chosen, new_pivot, torch.where(pivot_now, j + 1, self.width)

    def refine(self, law, tick, append_law=None):
        chosen, new_pivot, new_base = self.proposal_root(law)
        moved = new_pivot != self.pivot
        if self.greedy:
            root = chosen
        else:
            # Refinement at a fixed edge is a maximal coupling. A changed
            # edge has a different conditioning prefix and starts a new chain.
            _, coupled = reject_sample(
                chosen,
                self.root_q(),
                self.chain[:, 0],
                self.uniforms[:, tick, 0, 0],
                self.uniforms[:, tick, 0, 1],
            )
            fresh = self.sample(chosen, tick, 1)
            root = torch.where(moved, fresh, coupled)
        reset = moved | (root != self.chain[:, 0])
        if self.trace_logits:
            self.refine_trace[:, tick - 1].copy_(
                torch.stack(
                    (
                        self.pivot,
                        new_pivot,
                        self.chain[:, 0],
                        root,
                        reset.long(),
                        self.spec_len,
                        self.base,
                        new_base,
                    ),
                    dim=-1,
                )
            )
        self.append(law[:, self.block_width] if append_law is None else append_law, tick)
        self.archive_tokens[:, tick - 1].copy_(self.chain)
        self.archive_base[:, tick - 1].copy_(self.base)
        self.archive_length[:, tick - 1].copy_(self.spec_len)
        if hasattr(self, "chain_context"):
            self.archive_context[:, tick - 1].copy_(self.chain_context)
            self.archive_context_valid[:, tick - 1].copy_(self.chain_context_valid)
            self.chain_context_valid &= ~reset[:, None]
        self.chain[:, 0] = torch.where(reset, root, self.chain[:, 0])
        if not self.greedy:
            self.write_q(0, chosen)
        self.spec_len = torch.where(reset, 1, self.spec_len)
        self.start = torch.where(reset, tick, self.start)
        self.base = new_base
        self.pivot = new_pivot

    def finish(self, law):
        if self.greedy:
            mismatch = (law[:, :self.block_width - 1] != self.tokens[:, 1:]) & (
                self.edges[None, :] < self.width[:, None] - 1
            )
            reject = torch.where(mismatch, self.edges[None, :], self.block_width).amin(-1)
            count = torch.minimum(reject + 1, self.width)
            rejected = torch.where(reject < self.block_width - 1, reject, -1)
            correction = self.last(law, count - 1)
            output = torch.cat((self.tokens[:, 1:], correction[:, None]), 1)
            output.scatter_(1, (count - 1)[:, None], correction[:, None])
        else:
            output, count, rejected = verify_block(
                law, self.proposals, self.tokens, self.width, self.uniforms[:, self.stages - 1, :self.block_width, :],
                owners=self.bank_ids if self.step == "mixed" else None,
            )
            correction = self.last(output, count - 1)
            # Handoff root is itself a proposal, verified against final p.
            root_p = self.last(law, self.width - 1)
            root_ok, root_token = reject_sample(
                root_p,
                self.root_q(),
                self.chain[:, 0],
                self.uniforms[:, self.stages - 1, self.block_width + 1, 0],
                self.uniforms[:, self.stages - 1, self.block_width + 1, 1],
            )
            handoff = (rejected < 0) & (self.pivot < 0)
            correction = torch.where(handoff, root_token, correction)
            output.scatter_(1, (count - 1)[:, None], correction[:, None])
            reuse = (handoff & root_ok) | (
                (rejected >= 0)
                & (rejected == self.pivot)
                & (self.chain[:, 0] == correction)
            )
            if getattr(self, "early_pivot", False):
                # A token match is insufficient if the root moved to another prefix.
                reuse &= (self.base == count) & (self.chain[:, 0] == correction)
        # Preserve the verifier's raw prefix, excluding its correction/bonus.
        # The published prefix below can be shorter, e.g. at an accepted EOS.
        raw_accepted = count - 1
        raw_verified = self.width - 1
        # Exact stop/length clipping BEFORE publishing any KV slots.
        eos = self.bank.eos[self.bank_ids]
        stop = (output[:, :, None] == eos[:, None, :]).any(-1)
        stop &= self.columns[None, :] < count[:, None]
        stop_count = torch.where(stop, self.columns[None, :] + 1, self.block_width).amin(-1)
        count = torch.minimum(torch.minimum(count, stop_count), self.remaining)
        active = self.bank_ids != self.bank.dummy
        if self.step == "mixed":
            active &= self.phases == self.stages - 1
        count = torch.where(active, count, 0)
        hybrid = getattr(self.worker, "hybrid", None)
        if self.greedy and hybrid is None:
            # Unaccepted suffix tokens remain guesses. They are re-evaluated
            # from embeddings under the corrected prefix, never with old KV.
            desired = count[:, None] + self.edges[None, :] + 1
            chain_index = desired - self.base[:, None]
            in_chain = (chain_index >= 0) & (chain_index < self.spec_len[:, None])
            in_verify = desired < self.width[:, None]
            candidates = self.tokens.gather(1, desired.clamp(0, self.block_width - 1))
            available = in_verify
            # Newer guesses take priority; only their token/position survives.
            for archive in range(self.stages - 2):
                index = desired - self.archive_base[:, archive, None]
                valid = (index >= 0) & (index < self.archive_length[:, archive, None])
                guesses = self.archive_tokens[:, archive].gather(1, index.clamp(0, self.block_width - 1))
                candidates = torch.where(valid, guesses, candidates)
                available = available | valid
            chain_candidates = self.chain.gather(1, chain_index.clamp(0, self.block_width - 1))
            candidates = torch.where(in_chain, chain_candidates, candidates)
            # A deeper handoff can temporarily move away from the eventual
            # exact correction. Prefer a saved chain rooted at that correction
            # over a newer guess conditioned on a different root. These remain
            # proposals: every token receives the next complete R4 verify.
            for archive in range(self.stages - 2):
                index = desired - self.archive_base[:, archive, None]
                matching_root = (self.archive_base[:, archive] == count) & (
                    self.archive_tokens[:, archive, 0] == correction
                )
                valid = (
                    matching_root[:, None]
                    & (index >= 0)
                    & (index < self.archive_length[:, archive, None])
                )
                guesses = self.archive_tokens[:, archive].gather(1, index.clamp(0, self.block_width - 1))
                candidates = torch.where(valid, guesses, candidates)
            matching_root = (self.base == count) & (self.chain[:, 0] == correction)
            candidates = torch.where(
                in_chain & matching_root[:, None], chain_candidates, candidates
            )
            contiguous = (available | in_chain).long().cumprod(-1)
            next_width = 1 + contiguous.sum(-1)
            next_tokens = torch.cat((correction[:, None], candidates), 1)
        elif not self.greedy:
            # Reuse only the current chain whose root survived exact verify.
            # A failed handoff/pivot starts with the exact correction alone;
            # never retain historical draws conditioned on branch selection.
            next_tokens = self.chain.clone()
            next_tokens[:, 0] = correction
            next_width = torch.where(reuse, self.spec_len, 1)
            if self.step != "mixed":
                next_q = self.chain_probs[:, 1:]
        if hybrid is not None:
            if self.greedy:
                next_tokens, next_width, head_context, context_valid = self.reuse_head(count, correction)
            elif hybrid.use_shallow_head_context:
                head_context = self.chain_context
                context_valid = self.chain_context_valid & reuse[:, None]
            next_width = next_width.clamp_max(self.stages)
            if hybrid.use_shallow_head_context:
                context_valid &= self.columns[None] < next_width[:, None] - 1
                self.bank.head_context.index_copy_(0, self.bank_ids, torch.where(
                    active[:, None, None], head_context, self.bank.head_context[self.bank_ids]))
                self.bank.head_context_valid.index_copy_(0, self.bank_ids, torch.where(
                    active[:, None], context_valid, self.bank.head_context_valid[self.bank_ids]))
        self.commit(count)
        if hybrid is not None:
            features = ([self.hybrid_features[:, :, i].reshape(-1, self.hidden_dim) for i in range(len(hybrid.layer_ids))]
                        if self.bank.private_kv else
                        [self.model.model.dflash_features[i].view(self.batch, self.block_width + 1, -1)[:, :self.block_width].reshape(-1, self.hidden_dim)
                         for i in hybrid.layer_ids])
            with self.profile("project_committed"):
                projected = hybrid.project(features)
            positions = self.lengths[:, None] + self.columns[None]
            locations = self.table[self.req_rows[:, None], positions].long().flatten()
            valid = ((self.columns[None] < count[:, None]) & active[:, None]).flatten()
            with self.profile("append_context"):
                hybrid.append_context(projected, positions.flatten(), locations, valid)
        self.new_lengths = self.lengths + count
        if self.step == "mixed":
            next_tokens = torch.where(active[:, None], next_tokens, self.tokens)
            next_width = torch.where(active, next_width, self.bank.width[self.bank_ids])
            if not self.greedy:
                from .lcs_sampling import publish_chain

                publish_chain(self.bank.pipeline["chain_probs"], self.bank.proposals,
                              self.bank_ids, next_width, active, self.stages)
        self.bank.tokens.index_copy_(0, self.bank_ids, next_tokens)
        self.bank.width.index_copy_(0, self.bank_ids, next_width)
        self.bank.lengths.index_copy_(0, self.bank_ids, self.new_lengths)
        self.bank.remaining.index_copy_(0, self.bank_ids, self.remaining - count)
        if not self.greedy and self.step != "mixed":
            self.bank.proposals.index_copy_(0, self.bank_ids, next_q)
        self.output, self.counts = output, count
        self.correction = correction
        # One owned copy suffices for IDs, lengths and acceptance counts.
        columns = (output.flatten(), self.new_lengths, count)
        if hybrid is not None:
            columns += (next_width,)
            if getattr(self.worker, "measure_head", False):
                # Four-stage hybrids refine only at phase one. Later phases
                # append without changing start. Piggyback on the existing D2H.
                columns += ((self.start == 1).long(),)
        self.packed = torch.cat((*columns, raw_accepted, raw_verified))
        # Relay the last actually emitted token, including an EOS/length clip.
        bonus = self.last(output, (count - 1).clamp_min(0))
        self.relay = torch.stack((bonus, self.new_lengths))

    def reuse_head(self, count, correction):
        """Keep guesses and shallow features from exactly the same source slots.

        Missing features stay masked; a verified target feature is not a shallow
        draft feature. All reused tokens still undergo full-depth verification.
        """
        hybrid = self.worker.hybrid
        if hybrid.dflash2:
            # DFlash2 LCSH refines only at phase 1. The remaining phases append
            # to the live branch and never populate a second archive.
            if hybrid.use_shallow_head_context:
                saved = (self.archive_base[:, 0], self.archive_length[:, 0],
                         self.archive_tokens[:, 0], self.archive_context[:, 0],
                         self.archive_context_valid[:, 0])
                live = (self.base, self.spec_len, self.chain, self.chain_context,
                        self.chain_context_valid)
            else:
                saved = (self.archive_base[:, 0], self.archive_length[:, 0],
                         self.archive_tokens[:, 0], None, None)
                live = (self.base, self.spec_len, self.chain, None, None)
            return strict_hybrid_head(count, correction, self.columns, (saved, live),
                                      _inject_head_context(hybrid, self.greedy))
        desired = count[:, None] + self.columns[None]
        index = desired.clamp(0, self.block_width - 1)
        tokens = self.tokens.gather(1, index)
        available = desired < self.width[:, None]
        with_context = self.worker.hybrid.use_shallow_head_context
        context = valid_context = None
        if with_context:
            context = self.bank.head_context[self.bank_ids].gather(
                1, index[:, :, None].expand(-1, -1, self.worker.hybrid.hidden_size))
            valid_context = self.bank.head_context_valid[self.bank_ids].gather(1, index) & available

        def select(source, base, length, features=None, feature_valid=None, root_only=False):
            nonlocal tokens, available, context, valid_context
            relative = desired - base[:, None]
            valid = (relative >= 0) & (relative < length[:, None])
            if root_only:
                valid &= ((base == count) & (source[:, 0] == correction))[:, None]
            relative = relative.clamp(0, self.block_width - 1)
            tokens = torch.where(valid, source.gather(1, relative), tokens)
            available = available | valid
            if with_context:
                selected = features.gather(1, relative[:, :, None].expand(-1, -1, features.shape[-1]))
                context = torch.where(valid[:, :, None], selected, context)
                valid_context = torch.where(valid, feature_valid.gather(1, relative), valid_context)

        for root_only in (False, True):
            for archive in range(self.stages - 2):
                select(self.archive_tokens[:, archive], self.archive_base[:, archive],
                       self.archive_length[:, archive],
                       self.archive_context[:, archive] if with_context else None,
                       self.archive_context_valid[:, archive] if with_context else None, root_only)
            select(self.chain, self.base, self.spec_len,
                   self.chain_context if with_context else None,
                   self.chain_context_valid if with_context else None, root_only)
        if with_context:
            # The correction may replace a guess for which a feature was cached.
            valid_context[:, 0] &= tokens[:, 0] == correction
        tokens[:, 0] = correction
        width = 1 + available[:, 1:].long().cumprod(-1).sum(-1)
        return tokens, width, context, valid_context

    def commit(self, count):
        commit_verified_tail(
            self.k_ptrs,
            self.v_ptrs,
            self.ver_k,
            self.ver_v,
            self.slots,
            count,
            self.depth_map,
            self.table,
            self.req_rows,
            self.lengths,
            bank_ids=self.bank_ids if getattr(self.worker, "direct_bank_kv", False) else None,
        )

    def profile(self, name):
        return self.timing.scope(name) if self.timing is not None else nullcontext()

    def replay(self):
        with self.profile("replay"):
            if self.capture:
                for graph in self.graphs:
                    graph.replay()
            else:
                self.run()

    def run(self):
        if self.step is None:
            for tick in range(self.stages):
                self.run_tick(tick)
            return
        if self.step:
            self.req_rows.copy_(torch.where(self.bank_ids == self.bank.dummy, 0, self.bank_ids))
            self.tokens = self.bank.tokens[self.bank_ids]
            self.remaining = self.bank.remaining[self.bank_ids]
            self.width = torch.minimum(self.bank.width[self.bank_ids], self.remaining).clamp_min(1)
            self.lengths = self.bank.lengths[self.bank_ids]
            self.temperature = self.bank.temperature[self.bank_ids]
            self.top_p = self.bank.top_p[self.bank_ids]
            if not self.greedy:
                self.proposals = self.bank.proposals[self.bank_ids]
            for name, stored in self.bank.pipeline.items():
                if name == "chain_probs" and self.greedy:
                    continue
                if name.startswith("ver_"):
                    # Intermediate drafts read only depth0 in shallow layers.
                    # Publication additionally needs every already-computed depth.
                    depths = self.step if self.step == self.stages - 1 else 1
                    getattr(self, name)[:depths].copy_(stored[:depths].index_select(2, self.bank_ids))
                    continue
                axis = 1 if name in ("spec_k", "spec_v") else 0
                value = stored.index_select(axis, self.bank_ids)
                if name in ("hidden", "ver_k", "ver_v", "spec_k", "spec_v"):
                    getattr(self, name).copy_(value)
                else:
                    setattr(self, name, value)
            # Dummy padding may be replayed repeatedly during capture warmup.
            self.spec_len = torch.where(self.bank_ids == self.bank.dummy, 1, self.spec_len)
        self.run_tick(self.step)
        if self.step < self.stages - 1:
            for name, stored in self.bank.pipeline.items():
                if name == "chain_probs" and self.greedy:
                    continue
                if name.startswith("ver_"):
                    stored[self.step].index_copy_(1, self.bank_ids, getattr(self, name)[self.step])
                    continue
                axis = 1 if name in ("spec_k", "spec_v") else 0
                stored.index_copy_(axis, self.bank_ids, getattr(self, name))


class MixedCycleGraph(CycleGraph):
    """One physical core pass for requests at different recurrent phases.

    All state crossing graph boundaries is request-owned. Phase-specific
    proposal transitions reuse CycleGraph's exact numerical routines.
    """

    def __init__(self, worker, batch, greedy, capture=True, phase=None):
        self.fixed_phase = phase
        hybrid = getattr(worker, "hybrid", None)
        eligible = (not greedy and hybrid is not None and hybrid.dflash2
                    and not hybrid.r32 and worker.stages == 4)
        self.early_pivot = eligible and os.environ.get("SGLANG_LCSH_P0_PIVOT") == "1"
        self.split_append = eligible and os.environ.get("SGLANG_LCSH_SPLIT_APPEND") == "1"
        super().__init__(worker, batch, greedy, capture=False, step=0)
        self.step, self.capture = "mixed", capture
        self.zero_depths = torch.zeros(batch, device=self.device, dtype=torch.int64)
        if capture:
            self._capture()

    def attend(self, q, k, v, layer_id):
        layer = layer_id % self.layers
        verify_only = (not self.bank.private_kv) and (self.fixed_phase == 0)
        r = self.block_width if verify_only else self.block_width + 1
        q, k, v = [x.view(self.batch, r, self.heads, self.dim) for x in (q, k, v)]
        direct = getattr(self.worker, "direct_bank_kv", False)
        if direct:
            from sglang.kernels.ops.kvcache.recurrent_tail import store_bank_tail
            store_bank_tail(k, v, self.ver_k[:, layer], self.ver_v[:, layer],
                            self.spec_k[layer], self.spec_v[layer], self.bank_ids, self.phases, self.bank.dummy)
        else:
            self.ver_k[self.phases, layer, self.batch_indices] = k[:, :self.block_width]
            self.ver_v[self.phases, layer, self.batch_indices] = v[:, :self.block_width]
            if not verify_only:
                draft_slot = (self.phases - 1).clamp_min(0)
                self.spec_k[layer, self.batch_indices, draft_slot] = k[:, self.block_width]
                self.spec_v[layer, self.batch_indices, draft_slot] = v[:, self.block_width]
        out = self.q_out[r]

        def invoke(rows, query, output, depths, mask):
            vk = self.ver_k[:, layer] if direct else self.ver_k[depths, layer, self.batch_indices]
            vv = self.ver_v[:, layer] if direct else self.ver_v[depths, layer, self.batch_indices]
            self.attention[rows](query, self.pool.get_key_buffer(layer),
                self.pool.get_value_buffer(layer), self.table, self.req_rows,
                self.depth_map, self.lengths, vk, vv,
                self.spec_k[layer], self.spec_v[layer], mask, output, depths=depths,
                bank_ids=self.bank_ids if direct else None)

        if not verify_only and layer < self.worker.decoupled_layers:
            invoke(self.block_width, q[:, :self.block_width], out[:, :self.block_width], self.phases, self.tail_mask[:, :self.block_width])
            invoke(1, q[:, self.block_width:], out[:, self.block_width:], self.zero_depths, self.tail_mask[:, self.block_width:])
        else:
            invoke(r, q, out, self.phases, self.tail_mask)
        return out.view(self.batch * r, -1)

    def advance_model(self, hidden, fb, first):
        verify_only = (not self.bank.private_kv) and (self.fixed_phase == 0)
        with forward_context(ForwardContext(self.runner.attn_backend, use_lcs_v2_linear=True)):
            model = self.model.model
            hybrid = getattr(self.worker, "hybrid", None) is not None
            model.dflash_feature_profile = self.profile if self.timing is not None else None
            prefill_capture = getattr(model, "capture_current_loop", False)
            draft_features_only = hybrid and self.fixed_phase in (1, 2)
            model.capture_current_loop = hybrid and self.fixed_phase != 0 and (
                not draft_features_only or _inject_head_context(self.worker.hybrid, self.greedy))
            model.dflash_capture_rows = ((self.batch, self.block_width + 1, self.block_width,
                                         self.block_width + 1) if draft_features_only else None)
            try:
                hidden = model.advance_loop(hidden.view(-1, self.hidden_dim), fb.positions, fb, 0)
            finally:
                model.dflash_feature_profile = None
                model.capture_current_loop = prefill_capture
                model.dflash_capture_rows = None
            rows = self.block_width if verify_only else self.block_width + 1
            readout = hidden
            if self.fixed_phase == 0 and not self.greedy and not self.early_pivot:
                readout = self.last(hidden.view(self.batch, rows, -1), self.width - 1)
                rows = 1
            elif hybrid and self.fixed_phase == 2:
                rows = 1
                readout = hidden.view(self.batch, self.block_width + 1, -1)[:, -1].contiguous()
            elif hybrid and self.fixed_phase == 0:
                rows = self.block_width
                readout = hidden if verify_only else hidden.view(self.batch, self.block_width + 1, -1)[:, :rows].reshape(-1, self.hidden_dim)
            logits_fb = self.forward_batches[rows]
            with self.profile("lm_head"):
                logits = self.model.logits_processor(logits_fb.input_ids, readout, self.model.lm_head, logits_fb).next_token_logits
        return hidden, logits

    def _transition(self, phase, function):
        if self.fixed_phase is not None:
            if self.fixed_phase == phase:
                function()
            return
        # These are captured allocations, not allocations during replay.
        names = ["base", "start", "pivot", "spec_len", "chain",
                 "archive_tokens", "archive_base", "archive_length"]
        if hasattr(self, "chain_context"):
            names.extend(("chain_context", "chain_context_valid", "archive_context", "archive_context_valid"))
        if not self.greedy:
            self.q_owners = torch.where(self.phases == phase, self.bank_ids, self.bank.dummy)
        if self.trace_logits:
            names.append("refine_trace")
        before = {name: getattr(self, name).clone() for name in names}
        function()
        selected = self.phases == phase
        for name, old in before.items():
            current = getattr(self, name)
            setattr(self, name, torch.where(selected.view(-1, *([1] * (old.ndim - 1))), current, old))

    def run(self):
        self.req_rows.copy_(torch.where(self.bank_ids == self.bank.dummy, 0, self.bank_ids))
        self.phases = self.bank.phase[self.bank_ids]
        first = self.phases == 0
        self.tokens = self.bank.tokens[self.bank_ids]
        self.remaining = self.bank.remaining[self.bank_ids]
        self.width = torch.minimum(self.bank.width[self.bank_ids], self.remaining).clamp_min(1)
        self.lengths = self.bank.lengths[self.bank_ids]
        self.temperature = self.bank.temperature[self.bank_ids]
        self.top_p = self.bank.top_p[self.bank_ids]
        if not self.greedy:
            # Only pivot selection and exact verification read the original q.
            self.proposals = self.bank.proposals
            self.q_owners = self.bank_ids
        for name, stored in self.bank.pipeline.items():
            if getattr(self.worker, "direct_bank_kv", False) and name in ("ver_k", "ver_v", "spec_k", "spec_v"):
                continue
            if name == "chain_probs":
                continue
            axis = 2 if name.startswith("ver_") else 1 if name in ("spec_k", "spec_v") else 0
            value = stored.index_select(axis, self.bank_ids)
            if name in ("hidden", "ver_k", "ver_v", "spec_k", "spec_v"):
                getattr(self, name).copy_(value)
            else:
                setattr(self, name, value)
        self.base = torch.where(first, self.width, self.base)
        self.start = torch.where(first, 0, self.start)
        self.pivot = torch.where(first, -1, self.pivot)
        self.spec_len = torch.where(first | (self.bank_ids == self.bank.dummy), 1, self.spec_len).clamp(1, self.stages - 1)
        self.chain = torch.where(first[:, None], 0, self.chain)
        if hasattr(self, "chain_context_valid"):
            self.chain_context_valid &= ~first[:, None]
        embedded = torch.nn.functional.embedding(self.tokens, self.worker.embedding_table)
        target_hidden = torch.where(first[:, None, None], embedded, self.hidden)
        verify_only = (not self.bank.private_kv) and (self.fixed_phase == 0)
        vr, vt = self.columns[None, :, None], self.columns[None, None, :]
        verify_mask = (vt <= vr) & (vt < self.width[:, None, None])
        if verify_only:
            hidden = target_hidden
            self.positions = self.lengths[:, None] + self.columns[None, :]
            self.tail_mask = torch.cat((verify_mask, torch.zeros_like(verify_mask)), -1)
            fb = self.forward_batches[self.block_width]
        else:
            draft_token = self.last(self.chain, self.spec_len - 1)
            hidden = torch.cat((target_hidden, torch.nn.functional.embedding(draft_token, self.worker.embedding_table)[:, None]), 1)
            spec_position = self.lengths + self.base + self.phases - 1 - self.start
            self.positions = torch.cat((self.lengths[:, None] + self.columns[None, :], spec_position.clamp_min(0)[:, None]), 1)
            vm = self.columns[None, :] < self.base[:, None]
            sm = (self.columns[None, :] >= self.start[:, None]) & (self.columns[None, :] < self.phases[:, None])
            self.tail_mask = torch.cat((torch.cat((verify_mask, torch.zeros_like(verify_mask)), -1), torch.cat((vm, sm), -1)[:, None]), 1)
            fb = self.forward_batches[self.block_width + 1]
        fb.positions.copy_(self.positions.flatten())
        # Ouro's shared core has identical weights/norms at every phase. Its
        # attention hook resolves per-request depth, so this scalar is only an
        # entry-point selector, never a target-depth approximation.
        with self.profile("model"):
            hidden, logits = self.advance_model(hidden, fb, first)
        hybrid = getattr(self.worker, "hybrid", None)
        if (hybrid is not None and not self.bank.private_kv and self.fixed_phase != 0
                and _inject_head_context(hybrid, self.greedy)):
            feature_rows = 1 if self.fixed_phase in (1, 2) else self.block_width + 1
            draft_features = [self.model.model.dflash_features[i].view(self.batch, feature_rows, -1)[:, -1]
                              for i in hybrid.layer_ids]
            with self.profile("project_shallow"):
                shallow = hybrid.project(draft_features)
            slot = self.spec_len - 1
            selected = ~first & (self.bank_ids != self.bank.dummy)
            self.chain_context[self.batch_indices, slot] = torch.where(
                selected[:, None], shallow, self.chain_context[self.batch_indices, slot])
            self.chain_context_valid[self.batch_indices, slot] |= selected
        r_out = self.block_width if verify_only else self.block_width + 1
        self.hidden.copy_(hidden.view(self.batch, r_out, -1)[:, :self.block_width])
        scores = logits.view(self.batch, -1, self.vocab)
        if self.greedy:
            law = self.distribution(scores)
            append_law = law[:, -1]
        else:
            draft = self.fixed_phase not in (None, self.stages - 1)
            with self.profile("draft_q" if draft else "target_p"):
                split = self.split_append and not draft
                verify = scores[:, :self.block_width] if split else scores
                law = probabilities(verify, self.temperature, self.top_p, draft=draft, restore_append=split)
            if split:
                with self.profile("draft_q_append"):
                    append_law = probabilities(scores[:, -1:], self.temperature, self.top_p, draft=True)[:, 0]
            else:
                append_law = law[:, -1]
        if self.fixed_phase in (None, 0):
            if self.early_pivot:
                # A mixed graph also contains verifier rows. Never substitute
                # this cheap draft filter for their full-depth target law.
                first_q = law if self.fixed_phase == 0 else probabilities(
                    scores[:, :self.block_width], self.temperature, self.top_p, draft=True)
                root, pivot, base = self.proposal_root(first_q)
                self.base = torch.where(first, base, self.base)
                self.pivot = torch.where(first, pivot, self.pivot)
            elif (hybrid is not None and self.greedy
                    and (not self.bank.private_kv or (hybrid.dflash2 and not hybrid.r32))):
                root, pivot, base = self.proposal_root(law)
                self.base = torch.where(first, base, self.base)
                self.pivot = torch.where(first, pivot, self.pivot)
            else:
                root = law[:, 0] if self.fixed_phase == 0 and not self.greedy else self.last(law, self.width - 1)
            self.chain[:, 0] = torch.where(first, self.sample(root, 0, 0), self.chain[:, 0])
            if not self.greedy:
                if self.fixed_phase is None:
                    self.q_owners = torch.where(first, self.bank_ids, self.bank.dummy)
                self.write_q(0, root)
            self.archive_length = torch.where(first[:, None], 0, self.archive_length)
        for phase in range(1, self.stages - 1):
            # R32 fast-coda refines the head once (depth8); later phases only
            # grow its speculative tail. Final target verification is unchanged.
            if phase >= 2 and (self.bank.private_kv or hybrid is not None):
                self._transition(phase, lambda phase=phase: self.append(append_law, phase))
            else:
                self._transition(phase, lambda phase=phase: self.refine(law, phase, append_law))
        self._transition(self.stages - 1, lambda: self.append(append_law, self.stages - 1))
        if self.fixed_phase in (None, self.stages - 1):
            if self.trace_nucleus:
                self.trace_scores.copy_(logits.view(self.batch, -1, self.vocab)[:, :self.block_width])
                self.trace_p.copy_(law[:, :self.block_width])
            if self.trace_logits:
                self.target_top = logits.view(self.batch, self.block_width + 1, self.vocab)[:, :self.block_width].topk(4, -1)
            with self.profile("verify_commit"):
                self.finish(law[:, :self.block_width])
        for name, stored in self.bank.pipeline.items():
            if getattr(self.worker, "direct_bank_kv", False) and name in ("ver_k", "ver_v", "spec_k", "spec_v"):
                continue
            if name == "chain_probs":
                continue
            axis = 2 if name.startswith("ver_") else 1 if name in ("spec_k", "spec_v") else 0
            stored.index_copy_(axis, self.bank_ids, getattr(self, name))
        self.bank.phase.index_copy_(0, self.bank_ids, (self.phases + 1) % self.stages)


class R32CycleGraph(MixedCycleGraph):
    """Per-request private KV with one or more core recurrences per phase."""

    def __init__(self, worker, batch, greedy, capture=True, phase=None):
        from .lcs_utils import NativePagedTailAttention, SharedPagedTailAttention
        super().__init__(worker, batch, greedy, capture=False, phase=phase)
        self.capture = capture
        shared = os.environ.get("SGLANG_LCS_R32_Q1_DEBUG") != "1"
        if worker.decoupled_layers:
            raise ValueError("R32 LCS current-depth policy requires decoupled_layers=0")
        attention_type = SharedPagedTailAttention if shared else NativePagedTailAttention
        dory = self.model.config.model_type == "dory"
        if dory and not shared:
            from .lcs_utils import DoryPagedTailAttention
            attention_type = DoryPagedTailAttention
        self.role_attention = {rows: attention_type(
            batch, rows, self.model.config.num_attention_heads,
            self.pool.head_num, self.dim, self.table.shape[1], self.device,
            splits=getattr(self.runner.attn_backend, "max_kv_splits", 8),
            **(dict(positions=self.forward_batches[rows].positions if dory else None,
                    spec_loops=worker.policy.loops_per_stage) if shared else
               dict(positions=self.forward_batches[rows].positions,
                    window=self.model.config.sliding_window) if dory else {}),
        ) for rows in (1, self.block_width + 1)}
        self.native_attention = self.role_attention[self.block_width + 1]
        for fb in self.forward_batches.values():
            fb.lcs_private_attention = self.private_attention
        if capture:
            self._capture()

    def private_attention(self, query, key, value, layer):
        return self.native_attention(query, key, value, self.pool, layer)

    def prepare_role(self, role, depths, draft_only=False, write_depths=None):
        rows = 1 if draft_only else self.block_width + 1
        self.native_attention = self.role_attention[rows]
        self.native_attention.prepare(
            self.table, self.req_rows, self.pool.timeline.maps[role], depths,
            self.lengths, self.pending_slots,
            self.tail_mask[:, -1:] if draft_only else self.tail_mask,
            self.write_slots[:, -1:] if draft_only else self.write_slots,
            write_depths=(write_depths[:, -1:] if (draft_only and write_depths is not None) else write_depths),
        )

    def advance_model(self, hidden, fb, first):
        width, loops = self.block_width, self.worker.policy.loops_per_stage
        self.pending_slots = self.bank.private_slots[self.bank_ids]
        draft_slot = width + (self.phases - 1).clamp_min(0)
        self.write_slots = torch.cat((self.pending_slots[:, :width],
            self.pending_slots.gather(1, draft_slot[:, None])), 1)
        zeros = torch.zeros((self.batch, width + 1), device=self.device, dtype=torch.int64)
        groups = [(0, 0, self.batch * (width + 1), fb, None)]
        draft_only_pre = self.fixed_phase is not None and self.fixed_phase > 0
        draft_only_post = self.fixed_phase is not None and 2 <= self.fixed_phase < self.stages - 1
        small_fb = self.forward_batches[1]
        small_fb.positions.copy_(fb.positions.view(self.batch, width + 1)[:, -1])
        small_groups = [(0, 0, self.batch, small_fb, None)]
        draft_token = self.last(self.chain, self.spec_len - 1)
        fb.input_ids.copy_(torch.cat((self.tokens, draft_token[:, None]), 1).flatten())
        small_fb.input_ids.copy_(draft_token)
        self.prepare_role("pre", zeros[:, -1:] if draft_only_pre else zeros, draft_only_pre)
        pre_fb = small_fb if draft_only_pre else fb
        if draft_only_pre:
            embedded = hidden[:, width:].reshape(self.batch, -1)
        else:
            embedded = torch.cat((torch.nn.functional.embedding(self.tokens, self.worker.embedding_table),
                                  hidden[:, width:]), 1).flatten(0, 1)
        hybrid = getattr(self.worker, "hybrid", None)
        backbone = getattr(self.model, "model", self.model)
        tap_depths = getattr(backbone, "dflash_tap_depths", {}) if (hybrid is not None and not hybrid.legacy_r32) else {}
        tap_index = {lid: idx for idx, lid in enumerate(hybrid.layer_ids)} if tap_depths else {}
        with forward_context(ForwardContext(self.runner.attn_backend)):
            capture_pre = bool(tap_depths) and not draft_only_pre and any(
                role == "pre" for role, _ in tap_depths.values()
            )
            if capture_pre:
                backbone.dflash_features = {}
                backbone._dflash_capture_active = True
                backbone._dflash_capture_depth = 0
                backbone._dflash_capture_rows = (self.batch, width + 1, 0, width)
                backbone._dflash_capture_all_depths = False
                try:
                    initial, injected = self.model.prepare_recurrent(
                        pre_fb.input_ids, pre_fb.positions, pre_fb, input_embeds=embedded)
                finally:
                    backbone._dflash_capture_active = False
                    backbone._dflash_capture_depth = None
                    backbone._dflash_capture_rows = None
                    backbone._dflash_capture_all_depths = False
                captured_pre = dict(backbone.dflash_features)
            else:
                initial, injected = self.model.prepare_recurrent(
                    pre_fb.input_ids, pre_fb.positions, pre_fb, input_embeds=embedded)
                captured_pre = {}
            if draft_only_pre:
                injected = torch.cat((self.injected, injected[:, None]), 1).flatten(0, 1)
                carried = torch.cat((hidden[:, :width], initial[:, None]), 1).flatten(0, 1)
            else:
                initial = initial.view(self.batch, width + 1, -1)
                injected = injected.view(self.batch, width + 1, -1)
                target_injected = torch.where(first[:, None, None], injected[:, :width], self.injected)
                self.injected = target_injected
                injected = torch.cat((target_injected, injected[:, width:]), 1).flatten(0, 1)
                target_hidden = torch.where(first[:, None, None], initial[:, :width], hidden[:, :width])
                carried = torch.cat((target_hidden, initial[:, width:]), 1).flatten(0, 1)
            if hybrid is not None and hybrid.legacy_r32:
                pre_features = injected.view(self.batch, width + 1, -1)[:, :width]
                self.hybrid_features[:, :, 0] = torch.where(first[:, None, None], pre_features, self.hybrid_features[:, :, 0])
            elif captured_pre:
                for lid, feat in captured_pre.items():
                    idx = tap_index[lid]
                    if self.fixed_phase == 0:
                        self.hybrid_features[:, :, idx] = feat
                    else:
                        self.hybrid_features[:, :, idx] = torch.where(
                            first[:, None, None], feat, self.hybrid_features[:, :, idx]
                        )
            for step in range(loops):
                depths = (self.phases * loops + step)[:, None].expand(-1, width + 1)
                draft_write_depths = torch.full((self.batch, 1), step, device=self.device, dtype=torch.int64)
                write_depths = torch.cat((depths[:, :width], draft_write_depths), 1)
                self.prepare_role("core", depths, write_depths=write_depths)
                if tap_depths:
                    if self.fixed_phase is not None:
                        phase_depth = self.fixed_phase * loops + step
                        capture_core = ("core", phase_depth) in tap_depths.values()
                        all_depths = False
                    else:
                        phase_depth = None
                        capture_core = any(role == "core" for role, _ in tap_depths.values())
                        all_depths = capture_core
                else:
                    phase_depth = None
                    capture_core = False
                    all_depths = False
                if capture_core:
                    backbone.dflash_features = {}
                    backbone._dflash_capture_active = True
                    backbone._dflash_capture_depth = phase_depth
                    backbone._dflash_capture_rows = (self.batch, width + 1, 0, width)
                    backbone._dflash_capture_all_depths = all_depths
                    try:
                        carried = self.model.advance_recurrent(carried, fb.positions, groups, injected)
                    finally:
                        backbone._dflash_capture_active = False
                        backbone._dflash_capture_depth = None
                        backbone._dflash_capture_rows = None
                        backbone._dflash_capture_all_depths = False
                    for lid, feat in backbone.dflash_features.items():
                        role, slot_depth = tap_depths[lid]
                        if role != "core":
                            continue
                        idx = tap_index[lid]
                        if self.fixed_phase is not None:
                            self.hybrid_features[:, :, idx] = feat
                        else:
                            mask = ((self.phases * loops + step) == slot_depth)[:, None, None]
                            self.hybrid_features[:, :, idx] = torch.where(
                                mask, feat, self.hybrid_features[:, :, idx]
                            )
                else:
                    carried = self.model.advance_recurrent(carried, fb.positions, groups, injected)
            if hybrid is not None and hybrid.legacy_r32:
                target_features = carried.view(self.batch, width + 1, -1)[:, :width]
                for index, phase in enumerate((1, 3, 5, 7), 1):
                    if self.fixed_phase in (None, phase):
                        self.hybrid_features[:, :, index] = torch.where(
                            (self.phases == phase)[:, None, None], target_features, self.hybrid_features[:, :, index])
            if self.fixed_phase == 0 and not self.greedy and not self.early_pivot:
                # Draft coda sees the committed prefix and its own fresh slot.
                # Other provisional post slots have not been written yet.
                index = self.width - 1
                small_fb.positions.copy_(self.last(self.positions, index))
                small_fb.input_ids.copy_(self.last(self.tokens, index))
                readout = self.last(carried.view(self.batch, width + 1, -1), index)
                self.native_attention = self.role_attention[1]
                mask = torch.arange(2 * width, device=self.device)[None, None, :] == index[:, None, None]
                self.native_attention.prepare(
                    self.table, self.req_rows, self.pool.timeline.maps["post"], zeros[:, :1].contiguous(),
                    self.lengths, self.pending_slots, mask, self.pending_slots.gather(1, index[:, None]))
                post_fb, post_groups = small_fb, small_groups
            else:
                self.prepare_role("post", zeros[:, -1:] if draft_only_post else zeros, draft_only_post)
                post_fb, post_groups = (small_fb, small_groups) if draft_only_post else (fb, groups)
                readout = carried.view(self.batch, width + 1, -1)[:, -1].contiguous() if draft_only_post else carried
            capture_post = (
                bool(tap_depths)
                and self.fixed_phase in (None, self.stages - 1)
                and any(role == "post" for role, _ in tap_depths.values())
            )
            with self.profile("post"):
                if capture_post:
                    backbone.dflash_features = {}
                    backbone._dflash_capture_active = True
                    backbone._dflash_capture_depth = 0
                    backbone._dflash_capture_rows = (self.batch, width + 1, 0, width)
                    backbone._dflash_capture_all_depths = False
                    try:
                        post = self.model.post_hidden(readout, post_fb.positions, post_groups)
                    finally:
                        backbone._dflash_capture_active = False
                        backbone._dflash_capture_depth = None
                        backbone._dflash_capture_rows = None
                        backbone._dflash_capture_all_depths = False
                    for lid, feat in backbone.dflash_features.items():
                        idx = tap_index[lid]
                        if self.fixed_phase == self.stages - 1:
                            self.hybrid_features[:, :, idx] = feat
                        else:
                            mask = (self.phases == self.stages - 1)[:, None, None]
                            self.hybrid_features[:, :, idx] = torch.where(
                                mask, feat, self.hybrid_features[:, :, idx]
                            )
                else:
                    post = self.model.post_hidden(readout, post_fb.positions, post_groups)
            with self.profile("lm_head"):
                logits = self.model.logits_processor(post_fb.input_ids, post, self.model.lm_head, post_fb).next_token_logits
        return carried, logits

    def commit(self, count):
        from sglang.kernels.ops.kvcache.recurrent_tail import publish_private_tail
        publish_private_tail(self.table, self.req_rows, self.lengths,
                             self.pending_slots[:, :self.block_width].contiguous(), count)


class HybridTailGraph:
    """Conditional DFlash/DSpark tail for a packed set of phase-zero owners."""

    _capture = CycleGraph._capture
    replay = CycleGraph.replay
    profile = CycleGraph.profile

    def __init__(self, worker, batch, greedy, capture=True):
        self.worker, self.runner, self.bank = worker, worker.model_runner, worker.bank
        self.timing = GraphTiming() if os.environ.get("SGLANG_LCS_CYCLE_PROFILE") == "1" else None
        self.hybrid, self.batch, self.greedy = worker.hybrid, batch, greedy
        self.use_head_context = (
            self.hybrid.use_shallow_head_context
            and _inject_head_context(self.hybrid, greedy)
        )
        self.device, self.capture, self.graphs = self.runner.device, capture, []
        self.width = 8 if self.hybrid.dflash2 else worker.block_width
        self.hidden_size = self.hybrid.hidden_size
        self.bank_ids = torch.full((batch,), self.bank.dummy, device=self.device, dtype=torch.int64)
        self.owner_rows = None
        self.owner_host = torch.empty(batch, dtype=torch.int64, pin_memory=True)
        self.owner_numpy = self.owner_host.numpy()
        self.owner_copy_done = torch.cuda.Event()
        self.owner_copy_pending = False
        self.uniforms = torch.zeros((batch, self.width - 1), device=self.device)
        self.columns = torch.arange(self.width, device=self.device)
        self.table = worker.req_to_token_pool.req_to_token
        heads, dim = self.hybrid.heads, self.hybrid.dim
        self.attention = PagedMQAttention(batch, self.width, self.hybrid.query_heads, dim, self.table.shape[1], self.device,
                                         sliding_window=self.hybrid.sliding_window)
        shape = (batch, self.width, heads, dim)
        self.noise_k, self.noise_v = [
            torch.empty(shape, device=self.device, dtype=torch.bfloat16) for _ in range(2)]
        self.context_width = self.width if not self.hybrid.use_shallow_head_context else self.bank.stages - 1
        self.head_k, self.head_v = [torch.empty(
            (batch, self.context_width, heads, dim), device=self.device, dtype=torch.bfloat16)
            for _ in range(2)]
        if not self.use_head_context:
            self.head_k.zero_()
            self.head_v.zero_()
        self.output = torch.empty((batch, self.width, self.hybrid.query_heads, dim), device=self.device, dtype=torch.bfloat16)
        if not greedy:
            self.bank.ensure_sampling()
        if capture:
            self._capture()

    def run(self):
        from sglang.srt.speculative.dflash_utils import table_qk_norm_rope_
        hybrid, width, batch = self.hybrid, self.width, self.batch
        owners = torch.where(self.bank_ids == self.bank.dummy, 0, self.bank_ids)
        lengths = self.bank.lengths[self.bank_ids]
        head_width = self.bank.width[self.bank_ids].clamp(1, width)
        tokens = self.bank.tokens[self.bank_ids]
        extra = width - self.bank.block_width
        noise = torch.nn.functional.pad(tokens, (0, extra), value=hybrid.mask_token) if extra else tokens
        input_ids = torch.where(self.columns[None] < head_width[:, None], noise, hybrid.mask_token)
        positions = (lengths[:, None] + self.columns[None]).flatten()
        hidden = torch.nn.functional.embedding(input_ids, self.worker.embedding_table) * hybrid.embedding_scale
        if hybrid.legacy_r32:
            if hybrid.emb_in is not None:
                hidden = torch.nn.functional.linear(hidden, hybrid.emb_in)
            hidden = torch.where((self.columns[None] < head_width[:, None])[:, :, None], hidden, hybrid.mask_embedding)
            hidden = hidden + hybrid.slot_embedding
        hidden = hidden.flatten(0, 1)
        known_mask = torch.zeros((batch, width), device=self.device, dtype=torch.bool)
        if self.use_head_context:
            known_context = self.bank.head_context[self.bank_ids, :self.context_width].flatten(0, 1)
            known_positions = positions.view(batch, width)[:, :self.context_width].reshape(-1)
            known_mask[:, :self.context_width] = (
                (self.columns[None, :self.context_width] < (head_width - 1)[:, None])
                & self.bank.head_context_valid[self.bank_ids, :self.context_width]
            )
        tail_mask = torch.cat((torch.ones((batch, width), device=self.device, dtype=torch.bool), known_mask), -1)
        tail_mask = tail_mask[:, None].expand(-1, width, -1)
        residual = None
        for index, layer in enumerate(hybrid.model.layers):
            if residual is None:
                residual, hidden = hidden, layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)
            if layer.attention_conv is not None:
                hidden, attention_kernel = layer.attention_conv.prepare(hidden)
            attn = layer.self_attn
            qkv = attn.qkv_proj(hidden)[0]
            if hybrid.use_qk_norm:
                table_qk_norm_rope_(qkv, positions, attn.q_norm.weight, attn.k_norm.weight,
                    attn.rotary_emb.cos_sin_cache, attn.num_heads, attn.num_kv_heads,
                    attn.head_dim, attn.q_norm.variance_epsilon)
            q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], -1)
            if not hybrid.use_qk_norm:
                q, k = attn.rotary_emb(positions, q, k)
            self.noise_k.copy_(k.view_as(self.noise_k))
            self.noise_v.copy_(v.view_as(self.noise_v))
            if self.use_head_context:
                with self.profile(f"known_context_kv.{index}"):
                    k, v = hybrid.context_kv(known_context, known_positions, layer)
                self.head_k.copy_(k.view_as(self.head_k))
                self.head_v.copy_(v.view_as(self.head_v))
            self.attention(q.view(batch, width, hybrid.query_heads, hybrid.dim),
                hybrid.context_k[index], hybrid.context_v[index], self.table, owners,
                hybrid.identity_map, lengths, self.noise_k, self.noise_v, self.head_k,
                self.head_v, tail_mask, self.output)
            hidden = attn.o_proj(self.output.flatten(0, 1).flatten(1))[0]
            if layer.attention_conv is not None:
                hidden = layer.attention_conv.finish(hidden, attention_kernel)
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            if layer.mlp_conv is not None:
                hidden, mlp_kernel = layer.mlp_conv.prepare(hidden)
            hidden = layer.mlp(hidden)
            if layer.mlp_conv is not None:
                hidden = layer.mlp_conv.finish(hidden, mlp_kernel)
        hidden, _ = hybrid.model.norm(hidden, residual)
        hidden = hidden.view(batch, width, -1)
        readout = hidden[:, 1:]
        if hybrid.dflash2:
            with self.profile("dflash2_selector"):
                proposals = None if self.greedy else self.bank.proposals[self.bank_ids]
                tokens, proposals = selector_tail(
                    hybrid.model, readout, tokens, head_width, self.uniforms,
                    self.bank.temperature[self.bank_ids, 0, 0], proposals,
                )
            self._publish(tokens, head_width, proposals)
            return
        if hybrid.head_out is not None:
            readout = torch.nn.functional.linear(readout, hybrid.head_out)
        logits = torch.matmul(readout, self.runner.model.lm_head.weight.T)
        proposals = self.bank.proposals[self.bank_ids] if not self.greedy else None
        previous = tokens[:, 0]
        for column in range(width - 1):
            scores = logits[:, column]
            if hybrid.markov is not None:
                bias, _ = hybrid.markov.step_bias(previous, hidden_states=hidden[:, column + 1], state=None)
                scores = scores + bias
            if self.greedy:
                predicted = scores.argmax(-1)
            else:
                law = probabilities(scores, self.bank.temperature[self.bank_ids, 0], self.bank.top_p[self.bank_ids, 0])
                predicted = draw(law, self.uniforms[:, column])
                proposals[:, column] = torch.where((column + 1 >= head_width)[:, None], law, proposals[:, column])
            previous = torch.where(column + 1 < head_width, tokens[:, column + 1], predicted)
            tokens[:, column + 1] = previous
        self._publish(tokens, head_width, proposals)

    def _publish(self, tokens, head_width, proposals):
        self.bank.tokens.index_copy_(0, self.bank_ids, tokens)
        self.bank.width.index_copy_(0, self.bank_ids, torch.full_like(head_width, self.bank.block_width))
        if proposals is not None:
            self.bank.proposals.index_copy_(0, self.bank_ids, proposals)
