"""Test-only observation points in the serving process. Never used for timing.

Spawn re-imports this entry point in the scheduler. Forced proposals are installed
BEFORE verification and only for a named, sequential greedy probe. The target,
accept/commit implementation, and cache updates always run unmodified.
"""

import json
import os
import sys
from pathlib import Path
import torch

from sglang.launch_server import load_plugins, prepare_server_args, run_server
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2 as Worker

ROOT = Path(os.environ["D2_AUDIT"])
control = ROOT / "probe.json"
draft_forward = Worker._profile_draft_forward
verify = Worker._profile_target_verify
accept = Worker._accept_block
append = Worker._append_target_hidden_to_draft_kv_by_loc


def probe():
    return json.loads(control.read_text()) if control.exists() else None


def draft_hook(self, batch):
    output = draft_forward(self, batch)
    self.audit_draft_graph = bool(output.can_run_graph)
    return output


def verify_hook(self, batch):
    case = probe()
    self.audit_case = case
    if case and case["force"] is not None:
        start = int(batch.positions[0].item()) - case["length"]
        if start == 0:
            n = case["force"]
            gold = case["ar"]
            block = batch.input_ids.view(-1, 8)
            assert block.shape == (1, 8) and int(block[0, 0]) == gold[0]
            block[0, 1 : 1 + n] = block.new_tensor(gold[1 : 1 + n])
            if n < 7:
                block[0, n + 1] = (gold[n + 1] + 1) % 131072
            assert torch.equal(block, self._draft_block_tokens_buf[:1])
    output = verify(self, batch)
    self.audit_target_graph = bool(output.can_run_cuda_graph)
    return output


def accept_hook(self, **kw):
    case = self.audit_case
    result = accept(self, **kw)
    if case:
        a, commit, bonus, tokens, lengths = result
        assert torch.equal(a + 1, commit)
        if lengths is not None:
            assert torch.equal(lengths, kw["prefix_lens"] + commit)
        head = self.target_worker.model_runner.model.get_dflash_lm_head()
        assert head is self.draft_model.lm_head
        q = self._selector_sample
        if q is not None:
            ids, prob = q
            assert (
                prob.shape[-1] == 32
                and torch.isfinite(prob).all()
                and (prob >= 0).all()
            )
            assert (prob.sum(-1) - 1).abs().max() < 1e-5
            assert not self._draft_probs_buf.count_nonzero()
            sample_path = ROOT / "sample.pt"
            if case["name"].startswith("sample"):
                from sglang.srt.speculative.dflash_utils import (
                    build_speculative_verify_target_probs,
                )

                p = build_speculative_verify_target_probs(
                    next_token_logits=kw["next_token_logits"],
                    sampling_info=kw["sampling_info"],
                    draft_token_num=8,
                    bs=1,
                )
                # Keep the least concentrated true prefix distribution for replay.
                peak = float(p[0, 0].max())
                if peak < getattr(self, "audit_peak", 2.0):
                    self.audit_peak = peak
                    torch.save(
                        dict(
                            case=case["name"],
                            prefix=int(kw["prefix_lens"][0]),
                            peak=peak,
                            p=p[0, 0].cpu(),
                            ids=ids[0, 0].cpu(),
                            q=prob[0, 0].cpu(),
                            anchor=int(kw["candidates"][0, 0]),
                        ),
                        sample_path,
                    )
        self.audit_row = dict(
            case=case["name"],
            prefix=kw["prefix_lens"].tolist(),
            a=a.tolist(),
            commit=commit.tolist(),
            bonus=bonus.tolist(),
            block=kw["candidates"].tolist(),
            target_graph=self.audit_target_graph,
            draft_graph=self.audit_draft_graph,
            sampler=type(self._draft_sampler).__name__,
            q_checked=q is not None,
            head_ptr=head.weight.data_ptr(),
        )
    return result


def append_hook(self, **kw):
    case = probe()
    if case and kw.get("commit_lens") is None and case.get("capture"):
        value = kw["target_hidden"]
        assert tuple(value.shape) == (case["length"], 12800)
        torch.save(value.cpu(), ROOT / (case["name"] + ".pt"))
    result = append(self, **kw)
    if case and kw.get("commit_lens") is not None:
        row = self.audit_row
        assert kw["commit_lens"].tolist() == row["commit"]
        row["positions"] = kw["positions"].reshape(-1, 8).tolist()
        row["slots"] = kw["cache_loc"].reshape(-1, 8).tolist()
        with (ROOT / "cycles.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
    return result


Worker._profile_draft_forward = draft_hook
Worker._profile_target_verify = verify_hook
Worker._accept_block = accept_hook
Worker._append_target_hidden_to_draft_kv_by_loc = append_hook

if __name__ == "__main__":
    load_plugins()
    run_server(prepare_server_args(sys.argv[1:]))
