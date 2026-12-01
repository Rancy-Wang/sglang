"""Explicit teacher-forcing diagnostic; never used for serving or timing.

The real four-tick model computes every target logit. Only publication is forced
onto the supplied AR trajectory, so later comparisons have identical prefixes.
"""
import os
import sys
import runpy
from pathlib import Path

try:
    import json
    import torch
    root = Path(__file__).resolve().parents[2]
    runpy.run_path(str(root / '2026-11-30-specvq/hooks/sitecustomize.py'))
    reference_path = Path(os.environ['SGLANG_LCS_AUDIT_REFERENCE'])
    references = json.loads(reference_path.read_text())
    lookup = {tuple(x): y for x,y in zip(references['input_ids'],references['output_ids'],strict=True)}
    from sglang.srt.speculative.lcs_v2_worker import LCSV2Worker
    from sglang.srt.speculative.lcs_v2.runtime import CycleGraph
    allocate = LCSV2Worker.alloc_memory_pool
    prefill = LCSV2Worker.finish_recurrent_prefill
    tick = CycleGraph.run_tick
    finish = CycleGraph.finish

    def audit_allocate(self, **kwargs):
        allocate(self, **kwargs)
        n = len(self.bank.tokens)
        self.bank.audit_reference = torch.zeros((n,132),device=self.bank.tokens.device,dtype=torch.int64)
        self.bank.audit_offset = torch.zeros(n,device=self.bank.tokens.device,dtype=torch.int64)
        self.bank.audit_active = torch.zeros(n,device=self.bank.tokens.device,dtype=torch.bool)

    @torch.no_grad()
    def audit_prefill(self,batch,result):
        result = prefill(self,batch,result)
        for i,req in enumerate(batch.reqs):
            context = self.contexts.get(req.rid)
            if context is None:
                continue
            row = context.row
            reference = lookup.get(tuple(req.origin_input_ids))
            self.bank.audit_active[row] = reference is not None
            if reference is not None:
                assert len(reference)==128 and int(result.next_token_ids[i])==reference[0]
                self.bank.audit_reference[row,:128] = torch.tensor(reference,device=self.bank.tokens.device)
                self.bank.audit_offset[row] = 0
        return result

    def audit_tick(self,ut):
        if ut==0:
            active = self.bank.audit_active[self.bank_ids]
            reference = self.bank.audit_reference[self.bank_ids]
            offset = self.bank.audit_offset[self.bank_ids]
            positions = offset[:,None]+self.arange4[None,:]
            tokens = reference.gather(1,positions)
            self.bank.tokens.index_copy_(0,self.bank_ids,torch.where(active[:,None],tokens,self.bank.tokens[self.bank_ids]))
            width = torch.where(active,4,self.bank.width[self.bank_ids])
            self.bank.width.index_copy_(0,self.bank_ids,width)
        return tick(self,ut)

    def audit_finish(self,law):
        assert self.greedy, 'Teacher forcing audit requires greedy mode'
        active = self.bank.audit_active[self.bank_ids]
        offset = self.bank.audit_offset[self.bank_ids]
        positions = offset[:,None]+1+self.arange4[None,:]
        forced = self.bank.audit_reference[self.bank_ids].gather(1,positions)
        finish(self,torch.where(active[:,None],forced,law))
        self.bank.audit_offset.index_copy_(0,self.bank_ids,offset+torch.where(active,self.counts,0))

    LCSV2Worker.alloc_memory_pool = audit_allocate
    LCSV2Worker.finish_recurrent_prefill = audit_prefill
    CycleGraph.run_tick = audit_tick
    CycleGraph.finish = audit_finish
    print('LCS TARGET AUDIT: TEACHER FORCING; NOT GENERATION OR PERFORMANCE',file=sys.stderr,flush=True)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from audit_tensors import install as install_tensor_audit
    install_tensor_audit('lcs')
except BaseException:
    import traceback
    traceback.print_exc()
    os._exit(79)
