"""Exercise production cycle graphs with a deterministic synthetic R4 target.

This checks state ownership/stop/publication mechanics, not Ouro numerics.
"""
import argparse
import json
import itertools
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sglang.srt.speculative import lcs_info as runtime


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
    predictions=((torch.arange(vocab,device=device)+1)%vocab).repeat(4,1)
    depth=[0]
    def advance(h,p,fb,t):
        depth[0]=t
        return h
    def logits(ids,h,head,fb):
        # Every recurrence has the same exact prediction, a successor token.
        next_ids=predictions[depth[0],h[:,0].long()]
        out=torch.full((len(h),vocab),-100.,device=device)
        out.scatter_(1,next_ids[:,None],100.)
        return NS(next_token_logits=out)
    model=NS(config=NS(num_hidden_layers=layers,vocab_size=vocab,hidden_size=hidden),
             model=NS(advance_loop=advance),lm_head=None,logits_processor=logits)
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
        emitted.extend(graph.packed[:batch*4].view(batch,4)[0,:n].tolist())
        assert int(graph.packed[5*batch])==n
        assert int(graph.packed[4*batch])==3+len(emitted)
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
    assert graph.relay[:,0].tolist()==[6,3], 'relay must respect EOS clipping'
    if greedy:
        # The deeper intermediate root flips 5 -> 4 -> 5, while exact R4 says
        # 4. Its saved [4,6] chain must beat the newer wrong-root [5,8] chain.
        # Change device laws after capture to exercise actual replay state.
        predictions[:,1]=torch.tensor([5,4,5,4],device=device)
        predictions[:,4]=6;predictions[:,5]=8
        bank.tokens[owner].zero_();bank.tokens[owner,0]=1
        bank.width[owner]=1;bank.lengths[owner]=0;bank.remaining[owner]=8
        bank.eos[owner].fill_(-1)
        graph.slots[0]=torch.arange(60,64,device=device)
        graph.replay()
        assert graph.counts[0]==1 and graph.output[0,0]==4
        assert bank.width[owner]==2 and bank.tokens[owner,:2].tolist()==[4,6]
        graph.slots[0]=torch.arange(64,68,device=device)
        graph.replay()
        assert graph.counts[0]==2 and graph.output[0,:2].tolist()==[6,7]
    return dict(graph=capture,greedy=greedy,counts=counts,passed=True)

def stochastic_chain(steps=3,top_p=1.0,step_mode=False,mixed_core=False, block_width=4, stages=4):
    """Joint three-token law through production refinement/pivot/reuse code.

    KV publication is independently covered above. The synthetic Markov target
    has different early-depth laws to exercise rejection and matching redraws.
    No same-seed sequence equality is expected for a stochastic algorithm.
    """
    device='cuda'
    batch,vocab,hidden=4096,3,64
    bank=runtime.RequestBank(batch,vocab,device,block_width,stages)
    table=torch.zeros((batch+1,16),device=device,dtype=torch.int32)
    storage=torch.zeros((5,1,64),device=device,dtype=torch.bfloat16)
    maps=torch.zeros((stages,5),device=device,dtype=torch.int64)
    pool=NS(head_num=1,head_dim=64,timeline=NS(maps={'core':maps}),
            get_key_buffer=lambda l:storage,get_value_buffer=lambda l:storage)
    embedding=torch.zeros((vocab,hidden),device=device,dtype=torch.bfloat16)
    embedding[:,0]=torch.arange(vocab,device=device)
    laws=torch.tensor([
        [[.8,.15,.05],[.1,.8,.1],[.1,.2,.7]],
        [[.2,.7,.1],[.6,.2,.2],[.7,.1,.2]],
        [[.5,.1,.4],[.3,.5,.2],[.2,.6,.2]],
        [[.35,.4,.25],[.2,.3,.5],[.5,.2,.3]]],device=device)
    laws=torch.cat((laws[:3].repeat((stages - 1 + 2)//3,1,1)[:stages - 1],laws[3:]),0)
    depth=[0]
    def advance(h,p,fb,t):
        depth[0]=fb.lcs_v2_attention.__self__.phases.repeat_interleave(block_width + 1) if mixed_core else t
        return h
    def logits(ids,h,head,fb):
        return NS(next_token_logits=laws[depth[0],h[:,0].long()].log())
    model=NS(config=NS(num_hidden_layers=1,vocab_size=vocab,hidden_size=hidden),
             model=NS(advance_loop=advance),lm_head=None,logits_processor=logits)
    worker=NS(bank=bank,req_to_token_pool=NS(req_to_token=table),embedding_table=embedding,decoupled_layers=2,
              model_runner=NS(device=device,model=model,token_to_kv_pool=pool,attn_backend=NS()))
    runtime.get_parallel=lambda:NS(tp_size=1)
    original_commit=runtime.commit_verified_tail
    runtime.commit_verified_tail=lambda *args:None
    try:
        if step_mode or mixed_core:
            class StepCycle:
                def __init__(self):
                    self.parts=([runtime.MixedCycleGraph(worker,batch,False,capture=True)] * stages
                                if mixed_core else
                                [runtime.CycleGraph(worker,batch,False,capture=True,step=phase)
                                 for phase in range(stages)])

                def __getattr__(self,name):
                    return getattr(self.parts[-1],name)

                def replay(self):
                    for part in self.parts:
                        part.bank_ids.copy_(self.bank_ids)
                        part.uniforms.copy_(self.uniforms)
                        part.replay()

            graph=StepCycle()
        else:
            graph=runtime.CycleGraph(worker,batch,False,capture=True)
    finally:
        runtime.commit_verified_tail=original_commit
    ids=torch.arange(1,batch+1,device=device)
    graph.bank_ids.copy_(ids);graph.req_rows.copy_(ids)
    bank.temperature.fill_(1);bank.top_p.fill_(top_p)
    histogram=torch.zeros(3**steps,device=device,dtype=torch.int64)
    torch.manual_seed(31918)
    for repeat in range(32):
        bank.tokens.zero_();bank.width.fill_(1);bank.remaining.fill_(steps);bank.lengths.zero_()
        emitted=torch.zeros((batch,steps+block_width),device=device,dtype=torch.int64)
        offset=torch.zeros(batch,device=device,dtype=torch.int64)
        for cycle in range(steps):
            graph.uniforms.uniform_();graph.replay()
            positions=offset[:,None]+torch.arange(block_width,device=device)[None,:]
            valid=torch.arange(block_width,device=device)[None,:]<graph.counts[:,None]
            values=torch.where(valid,graph.output,emitted.gather(1,positions))
            emitted.scatter_(1,positions,values)
            offset+=graph.counts
        assert (offset==steps).all()
        powers=3**torch.arange(steps-1,-1,-1,device=device)
        code=(emitted[:,:steps]*powers).sum(-1)
        histogram+=torch.bincount(code,minlength=3**steps)
    p=runtime.probabilities(laws[stages - 1].log(),torch.ones((vocab,1),device=device),
                            torch.full((vocab,1),top_p,device=device)).double()
    expected=[]
    for sequence in itertools.product(range(3),repeat=steps):
        law=p[0,sequence[0]]
        for x,y in zip(sequence,sequence[1:]):law=law*p[x,y]
        expected.append(law)
    expected=torch.stack(expected)
    measured=histogram.double()/(batch*32)
    error=(measured-expected).abs().max().item()
    assert error<.0045,(error,measured.tolist(),expected.tolist())
    return dict(block_width=block_width,stages=stages,samples=batch*32,joint_tokens=steps,top_p=top_p,step_mode=step_mode,mixed_core=mixed_core,max_error=error,
                expected=expected.tolist(),measured=measured.tolist(),passed=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    p.add_argument('--step-mode',action='store_true')
    p.add_argument('--mixed-core',action='store_true')
    p.add_argument('--block-width',type=int,default=4,choices=[4,8])
    p.add_argument('--stages',type=int,default=4,choices=[4,8]);a=p.parse_args()
    results=dict(state=[check(g,s) for g in (False,True) for s in (True,False)],stochastic_chain=stochastic_chain(step_mode=a.step_mode,mixed_core=a.mixed_core,block_width=a.block_width,stages=a.stages),stochastic_chain_five=stochastic_chain(5,step_mode=a.step_mode,mixed_core=a.mixed_core,block_width=a.block_width,stages=a.stages),stochastic_top_p=stochastic_chain(5,.7,step_mode=a.step_mode,mixed_core=a.mixed_core,block_width=a.block_width,stages=a.stages))
    a.output.write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
