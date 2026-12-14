"""CUDA graphs over native recurrent model modules, with packed verification."""

from statistics import median

import torch

from sglang.srt.model_executor.forward_batch_info import (
    CaptureHiddenMode,
    ForwardBatch,
    ForwardMode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.speculative import nucleus_audit
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

from .attention import PagedBlock, publish
from .sampling import allocation, draw, nucleus, pack, publication, verify


class Cycle:
    """Shared per-size I/O. Only graph-private temporaries use the common pool.

    All capture/calibration writes are masked by the dummy owner and slot 0.
    No draft state is reused as a target activation.
    """

    def __init__(self, worker, batch):
        self.worker, self.batch = worker, batch
        self.runner = worker.model_runner
        self.model = self.runner.model
        self.table = worker.req_to_token_pool.req_to_token
        self.device = self.table.device
        self.k = worker.proposal.k
        self.width = self.k + 1
        self.cost = worker.cost
        self.graphs = {}
        self.buckets = range(self.width) if self.cost else [self.k]
        self.stream = torch.cuda.Stream(device=self.device)

        def zeros(*shape, dtype=torch.int64):
            return torch.zeros(shape, device=self.device, dtype=dtype)

        self.metadata = zeros(12, batch)
        self.host_meta = torch.zeros_like(self.metadata, device="cpu", pin_memory=True)
        self.owners, self.lengths, self.anchor, self.remaining = self.metadata[
            :4
        ].unbind(0)
        self.stops = self.metadata[4:].T
        self.positions = torch.arange(self.width, device=self.device)
        self.slots = zeros(batch, self.width)
        self.free = zeros(batch * self.width)
        self.tokens = zeros(batch, self.k)
        self.gains = zeros(batch, self.k, dtype=torch.float32)
        self.costs = torch.ones((2, self.width), device=self.device)
        self.choice = zeros(1)
        self.widths = zeros(batch)
        self.indices = zeros(batch, self.width)
        self.logits = zeros(
            batch * self.width, self.model.config.vocab_size, dtype=torch.float32
        )
        self.q = zeros(batch, self.k, self.model.config.vocab_size, dtype=torch.float32)
        self.audit = torch.empty_like(self.logits) if nucleus_audit.TRACE else None
        self.result = zeros(batch, self.width + 3)
        self.host_result = torch.empty_like(self.result, device="cpu", pin_memory=True)
        self.relay = zeros(2, batch)
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]

    def _forward(self, ids, pos, owners, starts, counts, draft):
        n = len(ids)
        attention = PagedBlock(
            self.runner,
            self.table,
            self.owners,
            self.lengths,
            self.slots,
            starts,
            counts,
            n,
            draft,
        )
        fb = ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=n,
            input_ids=ids,
            positions=pos,
            req_pool_indices=self.owners[owners],
            seq_lens=(pos + 1).int(),
            seq_lens_sum=n,
            out_cache_loc=self.slots[owners, pos - self.lengths[owners]],
            capture_hidden_mode=CaptureHiddenMode.NULL,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        fb.lcs_v2_attention = fb.lcs_private_attention = attention
        with forward_context(ForwardContext(self.runner.attn_backend)):
            if draft:
                return self.worker.proposal(fb, attention, self.batch)
            model = self.model
            ouro = self.worker.proposal.ouro
            if not ouro:
                attention.plane("pre", 0)
            hidden, injected = model.prepare_recurrent(ids, pos, fb)
            for depth in range(model.config.total_ut_steps):
                attention.plane("core", depth)
                if ouro:
                    hidden = model.model.advance_loop(hidden, pos, fb, depth)
                else:
                    groups = [(depth, 0, n, fb, None)]
                    hidden = model.advance_recurrent(hidden, pos, groups, injected)
            if not ouro:
                attention.plane("post", 0)
                hidden = model.finish_recurrent(hidden, pos, groups)
            return model.logits_processor(
                ids, hidden, model.lm_head, fb
            ).next_token_logits

    def _draft(self, sampling):
        b, w = self.batch, self.width
        rows = torch.arange(b, device=self.device)
        ids = torch.where(
            self.positions[None, :] == 0, self.anchor[:, None], 0
        ).flatten()
        positions = (self.lengths[:, None] + self.positions).flatten()
        logits = self._forward(
            ids,
            positions,
            rows.repeat_interleave(w),
            rows * w,
            torch.full_like(rows, w),
            True,
        )
        if sampling:
            self.q.copy_(nucleus(logits))
            self.tokens.copy_(draw(self.q))
            confidence = self.q.amax(-1)
        else:
            self.tokens.copy_(logits.argmax(-1))
            if not self.cost:
                return
            confidence = logits.float().softmax(-1).amax(-1)
        if self.cost:
            live = self.owners != 0
            self.gains.copy_(confidence.cumprod(1) * live[:, None])
            gains = self.gains.flatten().sort(descending=True).values
            total = torch.cat((gains.new_zeros(1), gains.cumsum(0)))
            self.choice.copy_(
                ((live.sum() + total[::b]) / self.costs[int(sampling)]).argmax()
            )

    def _verify(self, width):
        budget = width * self.batch
        widths = allocation(self.gains, self.owners != 0, budget)
        self.widths.copy_(widths)
        n = budget + self.batch
        args, indices = pack(self.anchor, self.tokens, self.lengths, widths, n)
        self.indices.copy_(indices)
        self.logits[:n].copy_(self._forward(*args, False))

    def _finish(self, width, sampling):
        logits = self.logits[: self.batch * (width + 1)]
        accepted, last = verify(
            logits,
            self.indices,
            self.widths,
            self.tokens,
            self.q if sampling else None,
            audit=self.audit,
        )
        tokens, counts, anchor = publication(
            self.tokens, accepted, last, self.remaining, self.stops
        )
        self.result[:, : self.width].copy_(tokens)
        self.result[:, self.width :].copy_(
            torch.stack((counts, accepted, self.widths), 1)
        )
        self.relay[0].copy_(anchor)
        self.relay[1].copy_(self.lengths + counts)
        publish(self.table, self.owners, self.lengths, self.slots, counts, self.free)

    def _capture(self, key, fn):
        if not self.worker.use_graphs:
            self.graphs[key] = fn
            return
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import freeze_gc

        stream = self.stream
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), model_capture_mode():
            fn()
            fn()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with (
            freeze_gc(False),
            model_capture_mode(),
            torch.cuda.graph(graph, stream=stream, pool=self.worker.graph_pool),
        ):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        graph.replay()
        self.graphs[key] = graph.replay

    def _median(self, *keys):
        times = []
        start, _, end = self.events
        for _ in range(5):
            start.record()
            for key in keys:
                self.graphs[key]()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        return median(times)

    def prepare(self):
        # These are lengths for dummy graph owners only. The campaign passes
        # the actual maximum prompt length of the same cases as the reference.
        limit = self.runner.model_config.context_len - self.width - 1
        self.calibration_length = self.worker.calibration_length or min(512, limit)
        if not 0 < self.calibration_length <= limit:
            raise ValueError("FLOODGATES calibration plus verification exceeds context")
        self.lengths.fill_(self.calibration_length)
        for sampling in (False, True):
            self._capture(("draft", sampling), lambda s=sampling: self._draft(s))
        for width in self.buckets:
            self._capture(width, lambda w=width: self._verify(w))
            for sampling in (False, True):
                self._capture(
                    (width, sampling), lambda w=width, s=sampling: self._finish(w, s)
                )
        if self.cost:
            for s in (False, True):
                draft = self._median(("draft", s))
                cost = [draft + self._median(w, (w, s)) + 0.03 for w in self.buckets]
                self.costs[int(s)].copy_(torch.tensor(cost, device=self.device))

    def replay(self, sampling):
        start, middle, end = self.events
        start.record()
        self.graphs["draft", sampling]()
        middle.record()
        # Only Cost-Aware needs the scalar to dispatch a differently sized graph.
        width = self.choice.item() if self.cost else self.k
        self.graphs[width]()
        self.graphs[width, sampling]()
        end.record()
        self.host_result.copy_(self.result, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        return (
            self.host_result.clone(),
            start.elapsed_time(middle),
            middle.elapsed_time(end),
        )
