"""Locate batch-dependent BF16 linear reductions independently of KV/lane code."""
import argparse
import json
from pathlib import Path
import torch
import torch.nn.functional as F

p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--model',type=Path);a=p.parse_args()
torch.manual_seed(940);records=[]
shapes=((3072,2048),(2048,1024),(11008,2048),(2048,5504),(65536,2048))
if a.model:
    c=json.loads((a.model/'config.json').read_text());h=c['hidden_size'];m=c['intermediate_size']
    assert c['num_attention_heads']==c['num_key_value_heads']
    shapes=((3*h//2,h),(h,h//2),(m,h),(h,m//2),(c['vocab_size']//2,h))
for n,k in shapes:
    x=torch.randn(64,k,device='cuda',dtype=torch.bfloat16)
    w=torch.randn(n,k,device='cuda',dtype=torch.bfloat16)/k**.5
    for reduced in (True,False):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=reduced
        ref=F.linear(x[:1],w)
        for b in (2,4,8,16,32,64):
            out=F.linear(x[:b],w)[:1]
            row=dict(n=n,k=k,reduced=reduced,batch=b,different=int((out!=ref).sum()),
                     max_abs=float((out.float()-ref.float()).abs().max()))
            records.append(row);print(json.dumps(row),flush=True)
a.output.write_text(json.dumps(records,indent=2)+'\n')
