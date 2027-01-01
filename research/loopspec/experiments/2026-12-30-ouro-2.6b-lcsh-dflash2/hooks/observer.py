"""B=1 probes only. Keep a real projected head and readout once per request and h."""

import json
import os
from pathlib import Path


def _always_active():
    return True


def install(module):
    import torch
    from sglang.srt.speculative import lcs_info as info

    folder = Path(os.environ["OL30_OBSERVE"])
    old_finish = info.CycleGraph.finish
    old_tail = info.HybridTailGraph.run
    old_selector = info.selector_tail
    old_launch = module.LCSWorker._run_hybrid_tail
    old_commit = module.LCSWorker._publish_cycle
    pending = {}
    sampled = set()
    phases = {}
    raw_mode = os.getenv("OL30_SAVE_TENSORS") == "1"
    if raw_mode and os.getenv("SGLANG_LCS_DEBUG_INVARIANT_LINEAR") == "1":
        from sglang.srt.speculative import lcs_utils

        lcs_utils._active = _always_active
    advance = info.MixedCycleGraph.advance_model
    replay = info.MixedCycleGraph.replay

    def tap(self, hidden, fb, first):
        result = advance(self, hidden, fb, first)
        if self.fixed_phase != 0:
            features = self.model.model.dflash_features
            self.ol_raw = torch.cat(
                [features[i][-1] for i in self.worker.hybrid.layer_ids]
            ).clone()
            self.ol_pos = fb.positions[-1].clone()
        return result

    def remember(self):
        result = replay(self)
        if self.batch == 1 and self.fixed_phase != 0:
            p = (
                self.fixed_phase
                if self.fixed_phase is not None
                else int(self.phases[0])
            )
            if p:
                phases[int(self.bank_ids[0]), p] = (int(self.ol_pos), self.ol_raw.cpu())
        return result

    if raw_mode:
        info.MixedCycleGraph.advance_model = tap
        info.MixedCycleGraph.replay = remember

    def check(self, law):
        if not self.greedy:
            p = law[:, : self.block_width - 1].float()
            q = self.proposals.index_select(0, self.bank_ids).float()
            ids = self.tokens[:, 1:, None]
            self.ol_probs = torch.stack(
                [
                    p.gather(-1, ids).squeeze(-1),
                    q.gather(-1, ids).squeeze(-1),
                    torch.minimum(p, q).sum(-1),
                    (q * (p == 0)).sum(-1),
                    p.sum(-1),
                    q.sum(-1),
                ],
                -1,
            )
        return old_finish(self, law)

    def tail(self):
        def observed(model, readout, tokens, head_width, *rest):
            self.ol_readout = readout.clone()
            self.ol_inputs = tokens.clone()
            self.ol_before = None if self.greedy else rest[-1].clone()
            answer = old_selector(model, readout, tokens, head_width, *rest)
            if raw_mode:
                ids, logits = model.compute_candidates(readout.flatten(0, 1))
                self.ol_ids = ids.clone()
                self.ol_logits = logits.clone()
                if not self.greedy:
                    self.ol_q = answer[1][0].gather(
                        -1, ids[: answer[1].shape[1]].long()
                    )
            return answer

        get_kv = self.hybrid.context_kv
        self.ol_kv = []

        def head_kv(*args):
            k, v = get_kv(*args)
            self.ol_kv.append(torch.stack((k, v)))
            return k, v

        if raw_mode:
            self.hybrid.context_kv = head_kv
        info.selector_tail = observed
        try:
            return old_tail(self)
        finally:
            info.selector_tail = old_selector
            if raw_mode:
                self.hybrid.context_kv = get_kv

    def launch(self, planned):
        assert len(planned) == 1 and self.use_graphs
        ctx = planned[0][1]
        rid = ctx.req.rid
        take = (
            rid.startswith("ol30-")
            and ctx.phase == 0
            and ctx.head_width
            < min(
                self.block_width,
                ctx.req.sampling_params.max_new_tokens - len(ctx.req.output_ids),
            )
        )
        result = old_launch(self, planned)
        if take:
            graph = self.tail_graphs[(1, ctx.greedy)]
            assert graph.capture and graph.graphs and graph.use_head_context
            b = graph.bank
            row = ctx.row
            h = ctx.head_width
            a = int(b.lengths[row])
            assert a == ctx.length and 1 <= h <= 4
            valid = b.head_context_valid[row, :3].tolist()
            assert all(valid[: h - 1]) and (ctx.greedy or h != 2)
            assert rid not in pending
            line = {
                "rid": rid,
                "a": a,
                "h": h,
                "W": self.block_width,
                "tokens": b.tokens[row].tolist(),
                "sampling": not ctx.greedy,
                "valid": valid,
                "graph": True,
            }
            assert graph.ol_inputs[0, :h].tolist() == line["tokens"][:h]
            if not ctx.greedy:
                assert torch.equal(
                    graph.ol_before[0, : h - 1], b.proposals[row, : h - 1]
                )
            if (
                (rid, h) not in sampled
                and raw_mode
                and int(b.remaining[row]) >= self.block_width
            ):
                raw = graph.ol_readout.new_zeros((3, 5 * 2048), device="cpu")
                for j in range(h - 1):
                    pos, features = phases[row, j + 1 + int(h == 3)]
                    assert pos == a + j
                    raw[j] = features
                name = f"{rid}-{a}-{h}.pt"
                with (folder / name).open("xb") as f:
                    torch.save(
                        {
                            "raw": raw,
                            "readout": graph.ol_readout[0].cpu(),
                            "ids": graph.ol_ids.cpu(),
                            "unary": graph.ol_logits.cpu(),
                            "q": None if ctx.greedy else graph.ol_q.cpu(),
                            "kv": torch.stack(graph.ol_kv).cpu(),
                            "shallow": b.head_context[row, :3].cpu(),
                        },
                        f,
                    )
                sampled.add((rid, h))
                line["evidence"] = name
            pending[rid] = line
        return result

    def commit(self, planned, graph, accepted, host_output, on_publish):
        ctx = planned[0][1]
        rid = ctx.req.rid
        if ctx.phase == self.stages - 1 and rid in pending:
            assert (
                type(graph) is info.MixedCycleGraph and graph.capture and graph.graphs
            )
            event = pending.pop(rid)
            assert graph.batch == 1 and graph.tokens[0].tolist() == event["tokens"]
            event.update(
                raw=int(host_output[-2]),
                verified=int(host_output[-1]),
                published=int(accepted[0]),
            )
            if not graph.greedy:
                event["prob"] = graph.ol_probs[0, : event["verified"]].cpu().tolist()
            with (folder / f"{rid}.jsonl").open("a") as f:
                f.write(json.dumps(event, allow_nan=False) + "\n")
        return old_commit(self, planned, graph, accepted, host_output, on_publish)

    info.CycleGraph.finish = check
    info.HybridTailGraph.run = tail
    module.LCSWorker._run_hybrid_tail = launch
    module.LCSWorker._publish_cycle = commit
