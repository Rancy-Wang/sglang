"""Floodgates offline batch runner. One runner owns one private, static KV slab.

Logical KV identity is (row, stage, recurrence, layer, position). Only positions
< Lc are readable across cycles. The verifier overwrites provisional positions
before making any of them visible. The final emitted token is the next anchor.
"""

from statistics import median
from time import perf_counter

import torch

from .checkpoint import load_stack
from .sampling import allocation, draw, nucleus, pack, target_nucleus, verify


class FloodgatesRunner:
    @torch.inference_mode()
    def __init__(self, model_path, draft_path, *, batch, capacity, sampling, seed=1234):
        if batch < 1 or capacity < 32:
            raise ValueError("Invalid Floodgates batch/capacity")
        self.s = load_stack(model_path, draft_path, batch, capacity, seed)
        self.batch, self.k, self.capacity = batch, self.s.k, capacity
        self.sampling = sampling
        self.device = self.s.dev
        shape = (batch, self.k)
        self.tokens = torch.zeros(shape, device=self.device, dtype=torch.long)
        self.gains = torch.zeros(shape, device=self.device)
        self.active = torch.ones(batch, device=self.device, dtype=torch.bool)
        self.widths = torch.arange(self.k + 1, device=self.device) * batch
        self.costs = torch.ones_like(self.widths, dtype=torch.float32)
        self.selected = torch.zeros((), device=self.device, dtype=torch.long)
        self.result = torch.empty(
            batch, self.k + 3, dtype=torch.long, device=self.device
        )
        self.host = torch.empty_like(self.result, device="cpu", pin_memory=True)
        self.q = None
        if sampling:
            self.q = torch.zeros((*shape, self.s.dr.V), device=self.device)
        self.graphs = {}
        self.pool = None
        self.timings = {}

    def _draft(self):
        logits = self.s.draft()
        if self.sampling:
            self.q.copy_(nucleus(logits))
            confidence = self.q.amax(-1)
            self.tokens.copy_(draw(self.q))
        else:
            self.tokens.copy_(logits.argmax(-1))
            confidence = logits.softmax(-1).amax(-1)
        # Independent of the sampled token path, including the allocation step.
        self.gains.copy_(confidence.cumprod(1))

    def _policy(self):
        gains = self.gains * self.active[:, None]
        expected = torch.cat(
            (gains.new_zeros(1), gains.flatten().sort(descending=True).values.cumsum(0))
        )
        score = (expected[self.widths] + self.active.sum()) / self.costs
        self.selected.copy_(score.argmax())

    def _verify(self, budget, plain=False):
        widths = allocation(self.gains, self.active, budget)
        s = self.s
        args, indices = pack(s.y, self.tokens, s.Lc, widths, self.batch + budget)
        logits = s.target(*args)
        # With zero budget every row samples only its target bonus.
        if plain or budget == 0:
            n = torch.zeros_like(s.Lc)
            last = draw(target_nucleus(logits)) if self.sampling else logits.argmax(-1)
        else:
            n, last = verify(logits, indices, widths, self.tokens, self.q)
        self.result[:, 0].copy_(n)
        self.result[:, 1].copy_(widths)
        self.result[:, 2:-1].copy_(self.tokens)
        self.result[:, 2:].scatter_(1, n[:, None], last[:, None])
        s.y.copy_(torch.where(self.active, last, s.y))
        s.Lc.add_((n + 1) * self.active)

    def _capture(self, key, fn, length):
        if key in self.graphs:
            return
        # Scratch KV is discarded by the real prefill. Keep dummy writes inside
        # the slab even when every draft happens to be accepted.
        self.s.Lc.fill_(length)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                fn()
                self.s.Lc.fill_(length)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self.pool):
            fn()
        self.graphs[key] = graph
        self.pool = graph.pool()
        self.s.Lc.fill_(length)

    def _median_ms(self, key, length, reps=7):
        times = []
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for _ in range(reps):
            self.s.Lc.fill_(length)
            start.record()
            self.graphs[key].replay()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        return median(times)

    @torch.inference_mode()
    def prepare(self, mode, length):
        """Capture before prefill. Use the measured cost on this device only."""
        if mode not in ("plain", "fixed", "cost"):
            raise ValueError(mode)
        length = min(length, self.capacity - self.k - 2)
        self.active.fill_(True)
        self.s.y.fill_(1)
        if mode == "plain":
            self._capture("plain", lambda: self._verify(0, plain=True), length)
            return
        self._capture("draft", self._draft, length)
        if mode == "cost":
            self._capture("policy", self._policy, length)
        buckets = list(range(self.k + 1)) if mode == "cost" else [self.k]
        for width in buckets:
            self._capture(width, lambda w=width: self._verify(w * self.batch), length)
        draft = self._median_ms("draft", length)
        policy = self._median_ms("policy", length) if mode == "cost" else 0.0
        verifier = {w: self._median_ms(w, length) for w in buckets}
        if mode == "cost":
            self.costs.copy_(
                torch.tensor(
                    [draft + policy + verifier[w] + 0.03 for w in buckets],
                    device=self.device,
                )
            )
        self.timings[mode] = dict(
            draft_ms=draft,
            policy_ms=policy,
            verify_ms=verifier,
            calibration_length=length,
        )

    @torch.inference_mode()
    def generate(self, prompts, mode, *, max_new_tokens, stop_ids=()):
        if (
            mode not in ("plain", "fixed", "cost")
            or len(prompts) != self.batch
            or not all(prompts)
            or max_new_tokens < 1
        ):
            raise ValueError(
                "A non-empty, full prompt cohort and positive token limit are required"
            )
        if max(map(len, prompts)) + max_new_tokens + self.k + 1 > self.capacity:
            raise ValueError("Generation could exceed the private KV capacity")
        if mode != "plain" and mode not in self.timings:
            raise RuntimeError("Call prepare before timing a workload")
        stops = set(stop_ids)
        torch.cuda.synchronize()
        start = perf_counter()
        self.active.fill_(True)
        logits = self.s.prefill(prompts)
        self.s.y.copy_(
            draw(target_nucleus(logits)) if self.sampling else logits.argmax(-1)
        )
        outputs = [[t] for t in self.s.y.tolist()]
        active = [row[0] not in stops and max_new_tokens > 1 for row in outputs]
        if not all(active):
            self.active.copy_(torch.tensor(active, device=self.device))
        torch.cuda.synchronize()
        split = perf_counter()
        live_end = split
        live_tokens = cycles = rows = accepted = proposed = 0
        trace = []
        while any(active):
            full = all(active)
            if mode == "plain":
                key = "plain"
            else:
                self.graphs["draft"].replay()
                key = self.k
                if mode == "cost":
                    self.graphs["policy"].replay()
                    key = int(self.selected.item())
            self.graphs[key].replay()
            self.host.copy_(self.result)
            cycles += 1
            row_stats = []
            changed = False
            for i, (n, k, *block) in enumerate(self.host.tolist()):
                if not active[i]:
                    continue
                if not (0 <= n <= k <= self.k):
                    raise RuntimeError("Invalid verifier counts")
                accepted += n
                proposed += k
                rows += 1
                before = len(outputs[i])
                for token in block[: n + 1]:
                    outputs[i].append(token)
                    if token in stops or len(outputs[i]) == max_new_tokens:
                        active[i] = False
                        changed = True
                        break
                emitted = len(outputs[i]) - before
                row_stats.append((i, n, k, emitted))
                if full:
                    live_tokens += emitted
            if changed and any(active):
                self.active.copy_(torch.tensor(active, device=self.device))
            trace.append((key, row_stats))
            if full:
                live_end = perf_counter()
        end = perf_counter()
        decode = sum(map(len, outputs)) - self.batch
        duration = end - split
        cal = self.timings.get(mode, {})
        return dict(
            output_ids=outputs,
            stop_reasons=["stop" if row[-1] in stops else "length" for row in outputs],
            prefill_s=split - start,
            decode_s=duration,
            e2e_s=end - start,
            prompt_tokens=sum(map(len, prompts)),
            output_tokens=decode + self.batch,
            decode_tokens=decode,
            whole_decode_tok_s=decode / duration if decode else None,
            live_B_tokens=live_tokens,
            live_B_seconds=live_end - split,
            live_B_tok_s=live_tokens / (live_end - split) if live_tokens else None,
            accepted_draft_tokens=accepted,
            verified_draft_tokens=proposed,
            accept_rate=accepted / proposed if proposed else None,
            verify_cycles=cycles,
            active_row_cycles=rows,
            accept_length=decode / rows if rows else None,
            emit_per_row=decode / rows if rows else None,
            ms_per_cycle=1000 * duration / cycles if cycles else None,
            draft_ms=cal.get("draft_ms"),
            verify_ms=(
                sum(cal["verify_ms"][key] for key, _ in trace) / cycles
                if cal and cycles
                else None
            ),
            calibration=cal,
            trace=trace,
        )
