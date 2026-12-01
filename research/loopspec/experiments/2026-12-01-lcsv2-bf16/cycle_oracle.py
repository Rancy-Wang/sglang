"""Exercise production cycle graphs with a deterministic synthetic R4 target.

This checks state ownership/stop/publication mechanics, not Ouro numerics.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sglang.srt.speculative.lcs_v2 import runtime


def check(capture,greedy):
    device='cuda'
    batch,size,layers,heads,dim,vocab,hidden = 2,8,48,1,64,16,64
    bank=runtime.RequestBank(size,vocab,device)
    assert bank.dummy > size and len(bank.tokens) > bank.dummy
    capacity=96
    table=torch.zeros((size+1,128),device=device,dtype=torch.int32)
    maps=torch.arange(capacity+1,device=device)[None,:] + capacity*torch.arange(4,device=device)[:,None]
    maps[:,0]=0
    k=[torch.zeros((capacity*4+1,heads,dim),device=device,dtype=torch.bfloat16) for _ in range(layers)]
    v=[torch.zeros_like(x) for x in k]
    pool=NS(head_num=heads,head_dim=dim,timeline=NS(maps={'core':maps}),
            get_key_buffer=lambda l:k[l],get_value_buffer=lambda l:v[l])
    embedding=torch.zeros((vocab,hidden),device=device,dtype=torch.bfloat16)
    embedding[:,0]=torch.arange(vocab,device=device)
    def logits(ids,h,head,fb):
        # Every recurrence has the same exact prediction, a successor token.
        next_ids=(h[:,0].long()+1)%vocab
        out=torch.full((len(h),vocab),-100.,device=device)
        out.scatter_(1,next_ids[:,None],100.)
        return NS(next_token_logits=out)
    model=NS(config=NS(num_hidden_layers=layers,vocab_size=vocab,hidden_size=hidden),
             model=NS(advance_loop=lambda h,p,fb,t:h),lm_head=None,logits_processor=logits)
    worker=NS(bank=bank,req_to_token_pool=NS(req_to_token=table),embedding_table=embedding,decoupled_layers=2,
              model_runner=NS(device=device,model=model,token_to_kv_pool=pool,attn_backend=NS()))
    runtime.get_parallel=lambda:NS(tp_size=1)
    graph=runtime.CycleGraph(worker,batch,greedy,capture=capture)
    owner=size  # Highest legal row; dummy must never alias it.
    bank.tokens[owner,0]=1
    bank.remaining[owner]=12
    bank.lengths[owner]=3
    bank.temperature[owner]=0 if greedy else 1
    bank.top_p[owner]=.7
    graph.bank_ids[0]=owner; graph.bank_ids[1]=bank.dummy
    graph.req_rows[0]=owner
    emitted=[]; counts=[]
    for cycle in range(6):
        graph.slots[0]=torch.arange(1+4*cycle,5+4*cycle,device=device)
        graph.uniforms.uniform_()
        graph.replay()
        n=int(graph.counts[0]); counts.append(n)
        emitted.extend(graph.output[0,:n].tolist())
        assert graph.counts[1]==0
        if len(emitted)==12:break
    assert emitted==list(range(2,14)),(capture,greedy,emitted,counts)
    assert counts[:3]==[1,4,4],counts
    assert bank.lengths[owner]==15
    assert (table[owner,3:15]>0).all()
    # Reuse another owner under the same capture with an early EOS inside block.
    owner=2
    bank.tokens[owner]=torch.tensor([4,5,6,7],device=device)
    bank.width[owner]=4; bank.remaining[owner]=8; bank.lengths[owner]=1
    bank.eos[owner,0]=6
    bank.temperature[owner]=0 if greedy else 1
    if not greedy:
        bank.proposals[owner]=torch.nn.functional.one_hot(bank.tokens[owner,1:],vocab).float()
    graph.bank_ids[0]=owner; graph.req_rows[0]=owner
    graph.slots[0]=torch.arange(40,44,device=device)
    graph.replay()
    assert graph.counts[0]==2 and graph.output[0,:2].tolist()==[5,6]
    assert bank.lengths[owner]==3 and table[owner,3]==0
    return dict(graph=capture,greedy=greedy,counts=counts,passed=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    results=[check(g,s) for g in (False,True) for s in (True,False)]
    a.output.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
