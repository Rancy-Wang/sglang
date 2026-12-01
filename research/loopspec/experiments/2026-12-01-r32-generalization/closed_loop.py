"""Scalar numerical execution of real pipelined branches, with tick cost ledger.

This is not a fused CUDA implementation. Distinct-prefix scheduling counters are
an ideal-sharing model; scalar execution traffic and elapsed time are separate.
"""
import argparse
import json
import math
from pathlib import Path
import socket
import subprocess
import time

import torch
from transformers import AutoModelForCausalLM
from engine import Bank, Engine
from sampling import Sampler, distribution, residual, exact_law_test


def protected(policy,r,l):
    return ((policy in ('dec_L0','dec_L0+early_r1') and l==0)
        or (policy=='dec_L01' and l<2)
        or (policy in ('dec_early_r1','dec_L0+early_r1') and r<1)
        or (policy=='dec_early_r2' and r<2))


class Meter:
    def __init__(self,engine):
        self.engine=engine;self.enabled=False;self.ticks=0
        self.ffn_rows=0;self.core_rows=0;self.pre_rows=0;self.coda_rows=0
        self.head_rows=0;self.executed_read_bytes=0;self.ideal_prefix_bytes=0
        self.seen=set();self.tick_rows=0;self.rows=[];self.adapter_rows=0

    def tick(self):
        if self.ticks:self.rows.append(self.tick_rows)
        self.ticks+=1;self.tick_rows=0;self.seen=set()

    def block(self,slot,read_slot,start,rows,base_end):
        if not self.enabled:return
        e=self.engine
        per_token=2*e.cfg.num_key_value_heads*e.cfg.head_dim*2
        self.ffn_rows+=rows
        if slot<0:self.coda_rows+=rows
        elif slot<e.P:self.pre_rows+=rows
        else:self.core_rows+=rows
        self.executed_read_bytes+=per_token*start*rows
        # All rows in a global tick can theoretically reuse the same committed
        # prefix slot. Private causal tails are excluded from this ideal counter.
        key=slot if read_slot is None else read_slot
        if slot<e.P:
            # Prelude and coda are separately executed stages; do not silently
            # give repeated readouts the core's hypothetical fused reuse.
            self.ideal_prefix_bytes+=per_token*base_end*rows
        elif key not in self.seen:
            self.ideal_prefix_bytes+=per_token*base_end;self.seen.add(key)


class MeasuredEngine(Engine):
    def __init__(self,model):
        super().__init__(model);self.meter=Meter(self)

    def block(self,block,x,freqs,slot,bank,start,read_slot=None):
        self.meter.block(slot,read_slot,start,x.shape[0]*x.shape[1],getattr(bank,'base_end',start))
        return super().block(block,x,freqs,slot,bank,start,read_slot)

    def tick(self,h,injected,freqs,r,bank,start,source=None):
        if self.meter.enabled:
            self.meter.adapter_rows+=h.shape[1]
            self.meter.tick_rows+=h.shape[1]
        bank.current_r=r
        return super().tick(h,injected,freqs,r,bank,start,source)

    def readout(self,h,freqs,bank,start):
        if self.meter.enabled:self.meter.head_rows+=h.shape[1]
        return super().readout(h,freqs,bank,start)


class Canon(Bank):
    def __init__(self):super().__init__();self.end=0

    def commit(self,row):
        assert row.pos==self.end and row.depth==32
        for slot,(k,v) in row.cache.own.items():self.put(slot,row.pos,k,v)
        self.end+=1


class DepthCodaBank:
    """LoopSpec C caches at each proposal/verification depth (paper App. B)."""
    def __init__(self,bank,depth,coda_layers):
        self.bank=bank;self.depth=depth;self.C=coda_layers

    @property
    def base_end(self):return getattr(self.bank,'base_end',getattr(self.bank,'end',0))

    def key(self,slot):
        assert slot<0
        return slot if self.depth==32 else -1000-self.depth*self.C+slot

    def get(self,slot,end):return self.bank.get(self.key(slot),end)

    def put(self,slot,start,k,v):self.bank.put(self.key(slot),start,k,v)


class LaneCache:
    """Private one-position KV; ancestors referenced, never mutated or freed here."""
    def __init__(self,base,parents,engine,kind='exact',verify_prefix=()):
        self.base=base;self.parents=parents;self.engine=engine
        self.kind=kind;self.verify_prefix=list(verify_prefix)
        self.own={};self.current_r=0

    @property
    def base_end(self):return self.base.end

    def get(self,slot,end):
        if end==0:return None
        base_end=min(self.base.end,end)
        parts=[]
        if base_end:parts.append(self.base.get(slot,base_end))
        chain=[p for p in self.parents if base_end<=p.pos<end]
        assert [p.pos for p in chain]==list(range(base_end,end)), ('branch holes',base_end,end,[p.pos for p in chain])
        for parent in chain:
            chosen=slot
            if slot>=self.engine.P and self.kind=='draft' and parent not in self.verify_prefix:
                # Long verified prefix uses the global recurrence; unverified
                # draft tail uses its actually computed native draft recurrence.
                chosen=self.engine.P+self.current_r*self.engine.L+(slot-self.engine.P)%self.engine.L
            assert chosen in parent.cache.own, ('unmaterialized ancestor',slot,chosen,parent.pos,parent.depth,self.current_r)
            parts.append(parent.cache.own[chosen])
        assert parts
        return tuple(torch.cat([x[i] for x in parts],-2) for i in (0,1))

    def put(self,slot,start,k,v):
        assert k.shape[-2]==1
        self.own[slot]=(k,v)


class Row:
    def __init__(self,e,base,parents,token,pos,states,kind='exact',verify_prefix=()):
        self.token=token;self.pos=pos;self.depth=0;self.props={}
        self.cache=LaneCache(base,list(parents),e,kind,verify_prefix)
        ids=torch.tensor([[token]],device='cuda')
        self.h,self.injected,self.freqs=e.prelude(ids,self.cache,pos,states[:,pos:pos+1])

    def advance(self,e,source=None):
        self.h=e.tick(self.h,self.injected,self.freqs,self.depth,self.cache,self.pos,source)
        self.depth+=1

    def logits(self,e,depth_specific=False):
        bank=DepthCodaBank(self.cache,self.depth,e.C) if depth_specific else self.cache
        return e.readout(self.h,self.freqs,bank,self.pos)[0,0]


def setup(e,tr,mode,seed,readout_depths=()):
    ids=torch.tensor([tr['prompt']['input_ids']],device='cuda')
    states=tr['states'].cuda()
    base=Canon()
    e.meter=Meter(e)
    start=time.perf_counter()
    if readout_depths:
        h,inj,freqs=e.prelude(ids,base,0,states[:,:ids.shape[1]])
        for r in range(32):
            h=e.tick(h,inj,freqs,r,base,0)
            if r+1 in readout_depths:
                e.readout(h,freqs,DepthCodaBank(base,r+1,e.C),0)
        lg=e.readout(h,freqs,base,0)[0,-1]
    else:
        lg=e.forward(ids,base,0,states=states[:,:ids.shape[1]])[0,-1]
    base.end=ids.shape[1]
    sampler=Sampler(mode,seed)
    first,_=sampler.propose(lg)
    prefill=time.perf_counter()-start
    e.meter.enabled=True
    return base,states,sampler,[first],prefill


def finish(e,tr,tokens,sampler,prefill,begin,extra):
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-begin
    m=e.meter;n=len(tokens)
    m.rows.append(m.tick_rows)
    match=tokens==tr['tokens'][:n] if sampler.mode=='greedy' else None
    divergence=next((i for i,(a,b) in enumerate(zip(tokens,tr['tokens'])) if a!=b),None) if match is False else None
    row={'mode':sampler.mode,'output_tokens':tokens,'n_tokens':n,'core_ticks':m.ticks,
         'gamma':32*n/m.ticks,'gamma_decode_only':32*(n-1)/m.ticks,
         'ideal_shared_prefix_bytes':m.ideal_prefix_bytes,'executed_scalar_prefix_read_bytes':m.executed_read_bytes,
         'ffn_rows':m.ffn_rows,'core_ffn_rows':m.core_rows,'prelude_ffn_rows':m.pre_rows,
         'coda_ffn_rows':m.coda_rows,'adapter_rows':m.adapter_rows,'lm_head_rows':m.head_rows,
         'active_core_rows_per_tick':m.rows,'max_core_rows':max(m.rows),
         'bm16_tiles_per_tick':[math.ceil(x/16) for x in m.rows],
         'draft_tested':sampler.tested,'draft_accepted':sampler.accepted,
         'acceptance':sampler.accepted/max(1,sampler.tested),
         'mean_distribution_alpha':sampler.alpha_sum/max(1,sampler.tested),
         'residual_draws':sampler.residual_draws,'greedy_exact':match,'first_divergence':divergence,
         'prefill_s':prefill,'scalar_simulation_decode_s':elapsed,'scalar_simulation_e2e_s':prefill+elapsed,
         'stop':'fixed output budget; EOS retained, same as Part A',**extra}
    return row


@torch.inference_mode()
def audit_depth_coda(e,tr,steps=8):
    """Compare independent branch banks against Part A's native-depth AR banks.

    Reference banks are used only in this audit, never by a decoder or sampler.
    """
    depths=(2,4,8)
    base,states,_,tokens,_=setup(e,tr,'greedy',71,depths)
    assert tokens[0]==tr['tokens'][0]
    e.meter.enabled=False
    max_logit_diff=0.
    for step in range(steps):
        row=Row(e,base,[],tr['tokens'][step],base.end,states)
        for _ in range(32):
            row.advance(e)
            if row.depth in depths:row.logits(e,depth_specific=True)
        lg=row.logits(e,depth_specific=True)
        max_logit_diff=max(max_logit_diff,float((lg.cpu()-tr['logits'][step]).abs().max()))
        base.commit(row)
    diffs={}
    for d in depths:
        view=DepthCodaBank(base,d,e.C)
        maxdiff=0.
        for i in range(e.C):
            actual=view.get(-1-i,base.end)
            reference=tr['coda_data'][d][-1-i]
            for a,b in zip(actual,reference):
                maxdiff=max(maxdiff,float((a.cpu().float()-b[...,:base.end,:].float()).abs().max()))
        diffs[d]=maxdiff
    assert max(diffs.values())<1e-3 and max_logit_diff<1e-3,(diffs,max_logit_diff)
    return {'passed':True,'steps':steps,'coda_kv_max_diff':diffs,'target_logit_max_diff':max_logit_diff,
            'reference':'Part A native-depth coda caches; comparison only, not decoder inputs'}


@torch.inference_mode()
def ar(e,tr,mode='greedy',seed=71,budget=128):
    base,states,sampler,tokens,prefill=setup(e,tr,mode,seed)
    begin=time.perf_counter()
    while len(tokens)<budget:
        row=Row(e,base,[],tokens[-1],base.end,states)
        for _ in range(32):e.meter.tick();row.advance(e)
        nxt,_=sampler.propose(row.logits(e));base.commit(row);tokens.append(nxt)
    return finish(e,tr,tokens,sampler,prefill,begin,{'algorithm':'AR'})


@torch.inference_mode()
def loopspec(e,tr,d1=4,d2=None,mode='greedy',seed=71,budget=128):
    base,states,sampler,tokens,prefill=setup(e,tr,mode,seed,tuple(d for d in (d1,d2) if d is not None))
    begin=time.perf_counter()
    root=Row(e,base,[],tokens[-1],base.end,states)
    lanes=[root]
    while len(tokens)<budget:
        e.meter.tick();created=[];final=None
        for row in lanes:
            row.advance(e)
            if row.depth in (d1,d2,32):
                logits=row.logits(e,depth_specific=True)
                p=distribution(logits,mode)
                if row.depth==32:final=(row,p)
                elif row.pos+1< len(tr['prompt']['input_ids'])+budget:
                    if row.depth==d1:
                        token=sampler.draw(p);q=p;enabled=True
                    else:
                        t1,q1,_=row.props[d1]
                        enabled=float(p[t1])<float(q1[t1])
                        if enabled:q=residual(p,q1);token=sampler.draw(q)
                    if enabled:
                        child=Row(e,base,row.cache.parents+[row],token,row.pos+1,states)
                        row.props[row.depth]=(token,q,child)
                        created.append(child)
        lanes+=created
        if final is not None:
            row,p=final
            assert row is root and row.pos==base.end
            t1,q1,c1=row.props[d1]
            if sampler.accept(p,q1,t1):token,selected=t1,c1
            else:
                r1=residual(p,q1)
                if d2 in row.props:
                    t2,q2,c2=row.props[d2]
                    if sampler.accept(r1,q2,t2):token,selected=t2,c2
                    else:
                        token=sampler.draw(residual(r1,q2));selected=None;sampler.residual_draws+=1
                else:token=sampler.draw(r1);selected=None;sampler.residual_draws+=1
            base.commit(row);tokens.append(token)
            if selected is None:
                root=Row(e,base,[],token,base.end,states);lanes=[root]
            else:
                root=selected
                lanes=[l for l in lanes if l is root or root in l.cache.parents]
        assert e.meter.ticks<budget*64, 'scheduler failed to progress'
    return finish(e,tr,tokens,sampler,prefill,begin,{'algorithm':'LoopSpec','d1':d1,'d2':d2,
        'coda_prefix':'separate native coda bank at each proposal and verification depth'})


@torch.inference_mode()
def lcs(e,tr,d=4,K=8,policy='dec_L0',mode='greedy',seed=71,budget=128):
    base,states,sampler,tokens,prefill=setup(e,tr,mode,seed)
    begin=time.perf_counter();v_tokens=[tokens[-1]];v_probs=[]
    pivot_triggers=0;pivot_hits=0;refinements=0;cycles=[]
    while len(tokens)<budget:
        cap=min(K,budget-len(tokens))
        v_tokens=v_tokens[:cap];v_probs=v_probs[:max(0,len(v_tokens)-1)]
        verified=[]
        for token in v_tokens:
            verified.append(Row(e,base,verified,token,base.end+len(verified),states))
        m=len(verified)
        spec_tokens=[];spec_probs=[];spec_rows=[];working=None;pivot=None
        cycle_start=base.end
        for phase in range(32):
            e.meter.tick()
            for row in verified:row.advance(e)
            need_more=len(tokens)+m<budget
            if phase+1>=d and (phase+1)%d==0 and phase<31 and need_more:
                all_logits=[row.logits(e) for row in verified]
                reset=False
                if pivot is None:
                    for j in range(m-1):
                        p=distribution(all_logits[j],mode)
                        if mode=='greedy':bad=int(p.argmax())!=v_tokens[j+1]
                        else:bad=float(p[v_tokens[j+1]])<.35*float(v_probs[j][v_tokens[j+1]])
                        if bad:
                            q=p if mode=='greedy' else residual(p,v_probs[j])
                            t=sampler.draw(q);pivot=j;pivot_triggers+=1
                            spec_tokens=[t];spec_probs=[q];spec_rows=[];working=None;reset=True
                            break
                    if not reset:
                        t,q=sampler.propose(all_logits[-1])
                        changed=not spec_tokens or t!=spec_tokens[0]
                        if changed:
                            spec_tokens=[t];spec_probs=[q];spec_rows=[];working=None;reset=True
                            refinements+=1
                        else:
                            # Mandatory even when token unchanged: the latest
                            # sample came from q, not the prior proposal law.
                            spec_probs[0]=q
                if reset:continue  # newborn draft starts at next global tick
            if need_more and spec_tokens and len(spec_tokens)<K:
                prefix=verified if pivot is None else verified[:pivot+1]
                if working is None:
                    pos=base.end+len(prefix)+len(spec_rows)
                    working=Row(e,base,prefix+spec_rows,spec_tokens[-1],pos,states,'draft',prefix)
                working.advance(e,lambda r,l: r if protected(policy,r,l) else phase)
                if working.depth==d:
                    t,q=sampler.propose(working.logits(e))
                    spec_rows.append(working);working=None
                    spec_tokens.append(t);spec_probs.append(q)
        final=[row.logits(e) for row in verified]
        n_accept=0;next_token=None;reject=None
        for j in range(m-1):
            ok,token=sampler.verify(distribution(final[j],mode),v_probs[j],v_tokens[j+1])
            if not ok:next_token=token;reject=j;break
            n_accept+=1
        keep=n_accept+1
        if reject is None:
            if pivot is None and spec_tokens:
                ok,next_token=sampler.verify(distribution(final[-1],mode),spec_probs[0],spec_tokens[0])
                next_v=spec_tokens if ok else [next_token]
                next_q=spec_probs[1:] if ok else []
            else:
                next_token=sampler.draw(distribution(final[-1],mode));next_v=[next_token];next_q=[]
        elif pivot==reject and spec_tokens and spec_tokens[0]==next_token:
            pivot_hits+=1;next_v=spec_tokens;next_q=spec_probs[1:]
        else:next_v=[next_token];next_q=[]
        for row in verified[:keep]:base.commit(row)
        tokens.extend(v_tokens[1:keep]);tokens.append(next_token)
        cycles.append({'start':cycle_start,'verify_rows':m,'accepted_interior':n_accept,
                       'pivot':pivot,'rejected_at':reject,'next_rows':len(next_v)})
        v_tokens,v_probs=next_v,next_q
        assert e.meter.ticks<budget*64
    return finish(e,tr,tokens[:budget],sampler,prefill,begin,{'algorithm':'LCS-v2','depth':d,'K':K,
        'policy':policy,'draft_rows':1,'pivot_triggers':pivot_triggers,'pivot_hits':pivot_hits,
        'handoff_replacements':refinements,'cycles':cycles})


class CyclicCache(LaneCache):
    def get(self,slot,end):
        if end==0:return None
        base_end=min(self.base.end,end)
        parts=[self.base.get(slot,base_end)] if base_end else []
        chain=[s for s in self.parents if base_end<=s['pos']<end]
        assert [s['pos'] for s in chain]==list(range(base_end,end))
        for parent in chain:
            vr,sr=parent.get('v'),parent.get('s')
            if vr is not None and slot in vr.cache.own:
                kv=vr.cache.own[slot]
            elif sr is not None and slot in sr.cache.own:
                kv=sr.cache.own[slot]
            elif slot>=self.engine.P and sr is not None:
                l=(slot-self.engine.P)%self.engine.L
                native=self.engine.P+self.current_r*self.engine.L+l
                available=[k for k in sr.cache.own if k>=self.engine.P and (k-self.engine.P)%self.engine.L==l]
                assert available, ('no materialized speculative tail',parent['pos'],slot)
                key=native if native in sr.cache.own else max(available)
                kv=sr.cache.own[key]
            else:
                raise AssertionError(('unmaterialized nonrecurrent tail',parent['pos'],slot))
            parts.append(kv)
        return tuple(torch.cat([x[i] for x in parts],-2) for i in (0,1))


def cycle_row(e,base,parents,slot,states):
    # Build the row explicitly so prelude uses the cyclic ancestor selector too.
    row=object.__new__(Row)
    row.token=slot['token'];row.pos=slot['pos'];row.depth=0;row.props={}
    row.cache=CyclicCache(base,list(parents),e,'draft')
    ids=torch.tensor([[row.token]],device='cuda')
    row.h,row.injected,row.freqs=e.prelude(ids,row.cache,row.pos,states[:,row.pos:row.pos+1])
    return row


@torch.inference_mode()
def loopcache(e,tr,mode='greedy',seed=71,budget=128):
    base,states,sampler,tokens,prefill=setup(e,tr,mode,seed)
    begin=time.perf_counter();W=16 if e.huginn else 8;interval=4 if e.huginn else 8
    slots=[{'token':tokens[-1],'q':None,'pos':base.end,'v':None,'s':None}]
    updates=0;cycles=[]
    while len(tokens)<budget:
        cycle_base=base.end
        for phase in range(32):
            e.meter.tick()
            advanced_spec=set()
            if phase==0:
                parents=[]
                for slot in slots:
                    vr=Row(e,base,parents,slot['token'],slot['pos'],states)
                    slot['v']=vr;parents.append(vr)
                    if slot['s'] is None or slot['s'].depth==0:slot['s']=vr
            for slot in slots:
                if slot['v'] is not None:slot['v'].advance(e)
            for i,slot in enumerate(slots):
                if slot['s'] is None:slot['s']=cycle_row(e,base,slots[:i],slot,states)
                sr=slot['s']
                if sr is not slot['v'] and sr.depth<32:
                    sr.cache.parents=list(slots[:i])
                    sr.advance(e,lambda r,l:r if l<2 and abs(r-phase)>=1 else phase)
                    advanced_spec.add(sr)
            if phase<31 and (phase+1)%interval==0:
                # Read all rows before changing the tree; break at first changed
                # child so no descendant is processed under a stale prefix.
                observed=[]
                for slot in slots:
                    candidates=[]
                    for row in (slot['v'],slot['s']):
                        due=row is slot['v'] or row in advanced_spec
                        if row is not None and due and row.depth>=4 and not any(row is r for r,_ in candidates):
                            candidates.append((row,row.logits(e)))
                    observed.append(candidates)
                for i,candidates in enumerate(observed):
                    if not candidates or i+1>=W or slots[i]['pos']+1>=len(tr['prompt']['input_ids'])+budget:continue
                    child=slots[i+1] if i+1<len(slots) else None
                    # Official confidence policy chooses the source by its
                    # top1/top2 margin, then tests advantage over the old child.
                    # Stable max breaks ties toward the verifier, as take_k does.
                    def confidence(z):
                        top=z.topk(2).values.float()
                        return float(top[0]-top[1])
                    logits=max((lg for _,lg in candidates),key=confidence)
                    if child is None:
                        allow=True
                    else:
                        old=child['token'] if mode=='greedy' else int(child['q'].argmax())
                        allow=int(logits.argmax())!=old and float(logits.max()-logits[old])>=.125
                    if not allow:continue
                    token,q=sampler.propose(logits)
                    if child is not None and child['token']==token:
                        child['q']=q
                        continue
                    slots=slots[:i+1]+[{'token':token,'q':q,'pos':slots[i]['pos']+1,'v':None,'s':None}]
                    updates+=1
                    break
        valid=[]
        for slot in slots:
            if slot['v'] is None:break
            valid.append(slot)
        assert valid and valid[0]['pos']==base.end
        final=[s['v'].logits(e) for s in valid]
        keep=0;next_token=None;next_slots=None
        for i,slot in enumerate(valid):
            keep=i+1;p=distribution(final[i],mode)
            child=slots[i+1] if i+1<len(slots) else None
            if child is None:
                next_token=sampler.draw(p);next_slots=[];break
            ok,token=sampler.verify(p,child['q'],child['token'])
            if not ok:next_token=token;next_slots=[];break
            if i+1==len(valid):next_token=token;next_slots=slots[i+1:];break
        for slot in valid[:keep]:base.commit(slot['v'])
        tokens.extend(s['token'] for s in valid[1:keep]);tokens.append(next_token)
        cycles.append({'start':cycle_base,'verified':len(valid),'committed_rows':keep,'surviving_draft_rows':len(next_slots)})
        if next_slots:
            slots=next_slots
            for slot in slots:slot['v']=None
        else:slots=[{'token':next_token,'q':None,'pos':base.end,'v':None,'s':None}]
        assert e.meter.ticks<budget*64
    return finish(e,tr,tokens[:budget],sampler,prefill,begin,{'algorithm':'LoopCache','W':W,'depth':4,
        'confidence_margin':.125,'shallow_layers':2,'loop_gap':1,'readout_interval':interval,
        'updates':updates,'cycles':cycles,
        'sampling_extension':'confidence decisions use old proposal mode, not sampled child; keeps replacement law explicit' if mode!='greedy' else None})


def normalize(row,baseline):
    for key in ('ideal_shared_prefix_bytes','executed_scalar_prefix_read_bytes','ffn_rows','core_ffn_rows'):
        row[key+'_normalized_ar']=row[key]/baseline[key]
    return row


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model',required=True);ap.add_argument('--part-a-dir',required=True)
    ap.add_argument('--out',required=True)
    ap.add_argument('--stage',choices=['smoke','sweep','full'],default='smoke')
    ap.add_argument('--selection')
    args=ap.parse_args()
    pa=Path(args.part_a_dir);a=json.loads((pa/'part-a.json').read_text())
    assert a['complete'] and a['model']==args.model
    torch.set_num_threads(4)
    model=AutoModelForCausalLM.from_pretrained(args.model,trust_remote_code=True,torch_dtype=torch.bfloat16).cuda().eval()
    e=MeasuredEngine(model)
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    result={'model':args.model,'host':socket.gethostname(),
        'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        'stage':args.stage,'sampling_law_test':exact_law_test(),'runs':[],'complete':False,
        'traffic_note':'ideal unique committed-prefix slot reads per tick; scalar read estimates separate; neither is a hardware HBM measurement',
        'gamma_note':'gamma=32*N/decode_ticks (Ouro legacy); gamma_decode_only=32*(N-1)/decode_ticks; first token belongs to prefill',
        'sampling_probability_arithmetic':'FP64 top-p membership, retained-logit softmax, residuals and acceptance uniforms; T=1 p=.7',
        'initialization':'identical frozen native-initializer per-position state table as Part A',
        'reference_scope':'LoopSpec Raven paper d1=2/4 and (2,8); no paper Huginn optimum exists; transferred baseline labeled'}
    if args.stage=='smoke':
        cases=[('AR',{}),('LoopSpec',{'d1':4}),('LoopSpec',{'d1':2,'d2':8}),('LoopCache',{}),
               ('LCS-v2',{'d':4,'K':8,'policy':'dec_L0'}),('LCS-v2',{'d':2,'K':16,'policy':'dec_early_r1'})]
        prompt_indices=[0];budget=32;modes=['greedy','sampling']
    elif args.stage=='sweep':
        # Select minimal protection by Part A alpha within 0.01 of best, then
        # sweep actual d,K closed loops; final best judged by actual gamma.
        selected={}
        for d in (1,2,4,8):
            entries=[]
            for pol in ('dec0','dec_L0','dec_L01','dec_early_r1','dec_early_r2','dec_L0+early_r1'):
                key=f'd{d}_cyclic16_{pol}_coda-target32'
                val=a['summary'][key]
                entries.append((pol,val['alpha'],sum(protected(pol,r,l) for r in range(d) for l in range(e.L))/(d*e.L)))
            best=max(x[1] for x in entries)
            selected[d]=min((x for x in entries if x[1]>=best-.01),key=lambda x:(x[2],-x[1]))[0]
        result['part_a_protection_selection']=selected
        cases=[('AR',{})]+[('LCS-v2',{'d':d,'K':K,'policy':selected[d]}) for d in (1,2,4,8) for K in (4,8,12,16)]
        prompt_indices=[0,1,2,3];budget=128;modes=['greedy']
    else:
        assert args.selection,'full stage requires sweep result path'
        sweep=json.loads(Path(args.selection).read_text());assert sweep['complete']
        grouped={}
        for row in sweep['runs']:
            if row['algorithm']=='LCS-v2':grouped.setdefault((row['depth'],row['K'],row['policy']),[]).append(row)
        eligible={k:v for k,v in grouped.items() if len(v)==4 and all(x['greedy_exact'] for x in v)}
        assert eligible
        choice=max(eligible,key=lambda k:sum(x['gamma_decode_only'] for x in eligible[k])/4)
        result['selected_lcs']={'d':choice[0],'K':choice[1],'policy':choice[2]}
        cases=[('AR',{}),('LoopSpec',{'d1':2}),('LoopSpec',{'d1':4}),('LoopSpec',{'d1':8}),
            ('LoopSpec',{'d1':2,'d2':8}),('LoopCache',{}),('LCS-v2',result['selected_lcs'])]
        prompt_indices=[0,1,2,3];budget=128;modes=['greedy','sampling']
    dispatch={'AR':ar,'LoopSpec':loopspec,'LoopCache':loopcache,'LCS-v2':lcs}
    for pid in prompt_indices:
        tr=torch.load(pa/f'trajectory-{pid}.pt',weights_only=False,map_location='cpu')
        if args.stage=='smoke':
            result['depth_coda_audit']=audit_depth_coda(e,tr)
            print(json.dumps({'depth_coda_audit':result['depth_coda_audit']}),flush=True)
        # Downstream only needs tokens/states/prompt, not gigabytes of AR cache.
        tr.pop('bank_data');tr.pop('coda_data')
        for mode in modes:
            baseline=None
            for algorithm,kwargs in cases:
                print(json.dumps({'start':algorithm,'prompt':pid,'mode':mode,**kwargs}),flush=True)
                row=dispatch[algorithm](e,tr,mode=mode,seed=71+pid,budget=budget,**kwargs)
                row['prompt_id']=pid
                if algorithm=='AR':baseline=row
                normalize(row,baseline)
                result['runs'].append(row)
                out.write_text(json.dumps(result,indent=2))
                print(json.dumps({k:row[k] for k in ('algorithm','prompt_id','mode','gamma','greedy_exact','acceptance','core_ticks')}),flush=True)
                assert row['greedy_exact'] is not False, ('greedy mismatch',algorithm,pid,row['first_divergence'])
                torch.cuda.empty_cache()
    result['complete']=True;out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
