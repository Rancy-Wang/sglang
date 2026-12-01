"""Capture native AR raw logits, outside graphs, for numerical diagnostics.

Loaded only by run_service --system ar --phase audit. This synchronous capture
must never be enabled for throughput measurements. Sampling is unchanged.
"""
import json
import os
import runpy
import sys
from pathlib import Path

try:
    import torch

    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / "2026-11-30-specvq/hooks/sitecustomize.py"))
    from sglang.srt.managers.scheduler_components.recurrent import RecurrentScheduler
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.runtime_context import get_parallel

    forward = RecurrentScheduler.forward
    sample = TpModelWorker.sample_generation

    def audit_forward(self, carrier):
        worker = self.scheduler.tp_worker
        worker._raw_ar_audit_requests = {
            req.kv.req_pool_idx: req
            for work in carrier.recurrent_plan for req in work.batch.reqs
        }
        try:
            return forward(self, carrier)
        finally:
            worker._raw_ar_audit_requests = {}

    def audit_sample(self, result, batch, *, is_verify=False):
        if not is_verify and get_parallel().tp_rank == 0:
            requests = [self._raw_ar_audit_requests[row]
                        for row in batch.req_pool_indices.tolist()]
            logits = result.logits_output.next_token_logits
            assert len(logits) == len(requests)
            top = logits.float().topk(4, dim=-1)
            values, indices = top.values.tolist(), top.indices.tolist()
            finite = torch.isfinite(logits).all(dim=-1).tolist()
            for req, vals, ids, ok in zip(requests, values, indices, finite, strict=True):
                print("AR_TARGET " + json.dumps(dict(
                    rid=req.rid, generated=len(req.output_ids),
                    top_ids=ids, top_values=vals, finite=ok,
                )), file=sys.stderr, flush=True)
        return sample(self, result, batch, is_verify=is_verify)

    RecurrentScheduler.forward = audit_forward
    TpModelWorker.sample_generation = audit_sample
    print("AR RAW LOGITS AUDIT: NOT PERFORMANCE", file=sys.stderr, flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from audit_tensors import install as install_tensor_audit
    install_tensor_audit('ar')
except BaseException:
    import traceback
    traceback.print_exc()
    os._exit(80)
