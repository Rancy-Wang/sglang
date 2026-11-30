"""Actual Ouro TP2 dimensions; invariant BF16 and FP32-logit output."""
import argparse
import json
import os
from pathlib import Path
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser();p.add_argument('--model',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
assert os.environ.get('SPECVQ_INVARIANT_MATH')=='1'
c=json.loads((a.model/'config.json').read_text());h=c['hidden_size'];m=c['intermediate_size']
shapes=((3*h//2,h),(h,h//2),(m,h),(h,m//2),(c['vocab_size']//2,h))
torch.manual_seed(940);records=[]
for n,k in shapes:
    x=torch.randn(64,k,device='cuda',dtype=torch.bfloat16)
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)/k**.5
    for output in ('bf16','fp32'):
        def calculate(v):
            return F.linear(v,w) if output=='bf16' else torch.mm(v,w.T,out_dtype=torch.float32)
        ref=calculate(x[:1])
        for b in (2,4,8,16,32,64):
            out=calculate(x[:b])[:1]
            row=dict(n=n,k=k,output=output,batch=b,different=int((out!=ref).sum()),max_abs=float((out-ref).abs().max()))
            records.append(row);print(json.dumps(row),flush=True)
result=dict(passed=all(r['different']==0 for r in records),records=records)
a.output.write_text(json.dumps(result,indent=2)+'\n')
assert result['passed']
