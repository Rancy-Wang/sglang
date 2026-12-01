"""Part A on true AR trajectories, native initial-state law and exact prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from engine import Bank, Engine, load_prompts


DEPTHS = (1, 2, 4, 8)
POLICIES = ('dec0', 'dec_L0', 'dec_L01', 'dec_early_r1', 'dec_early_r2', 'dec_L0+early_r1')


def filtered(logits):
    p = logits.float().softmax(-1)
    values, indices = p.sort(descending=True, dim=-1)
    values = values.masked_fill(values.cumsum(-1)-values >= .7, 0)
    values = values / values.sum(-1, keepdim=True)
    return torch.zeros_like(p).scatter(-1, indices, values)


def source(r, l, src, policy):
    protected = ((policy in ('dec_L0', 'dec_L0+early_r1') and l == 0)
                 or (policy == 'dec_L01' and l < 2)
                 or (policy in ('dec_early_r1', 'dec_L0+early_r1') and r < 1)
                 or (policy == 'dec_early_r2' and r < 2))
    return r if src == 'aligned' or protected else ((16+r) % 32 if src == 'cyclic16' else int(src))


class ProbeBank:
    """Read-only true prefix. Queries in batch are independent policies, one position."""
    def __init__(self, target, coda, batch):
        self.target, self.coda, self.batch = target, coda, batch

    def get(self, slot, end):
        if end == 0:
            return None
        slots = slot if isinstance(slot, list) else [slot]*self.batch
        values = [(self.coda if s < 0 else self.target).get(s, end) for s in slots]
        return tuple(torch.cat([v[i] for v in values], 0) for i in (0, 1))

    def put(self, *args):
        pass


class ProbeEngine(Engine):
    def tick(self, h, injected, freqs, r, bank, start, source=None):
        h = self.tr.adapter(torch.cat((h, injected), -1))
        for l, block in enumerate(self.tr.core_block):
            slots = [self.P + source_fn(r, l)*self.L+l for source_fn in source]
            h = self.block(block, h, freqs, self.P+r*self.L+l, bank, start, slots)
        return h


@torch.inference_mode()
def trajectory(engine, prompt, length, seed):
    model = engine.model
    ids = torch.tensor([prompt['input_ids']], device='cuda')
    t0 = ids.shape[1]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    states = model.initialize_state(torch.empty((1, t0+length+32, engine.cfg.n_embd),
                                                device='cuda', dtype=torch.bfloat16))
    bank = Bank()
    codas = {d: Bank() for d in DEPTHS}
    tokens, logits_list = [], []
    native_cache = None
    gate = {'matches': 0, 'max_logit_diff': 0.0, 'n': 64}
    prefill_s = 0
    begin = time.perf_counter()
    for step in range(length+1):
        start = 0 if step == 0 else t0+step-1
        inp = ids if step == 0 else torch.tensor([[tokens[-1]]], device='cuda')
        s0 = states[:, start:start+inp.shape[1]]
        h, injected, freqs = engine.prelude(inp, bank, start, s0)
        for r in range(32):
            h = engine.tick(h, injected, freqs, r, bank, start)
            if r+1 in codas:
                engine.readout(h, freqs, codas[r+1], start)
        lg = engine.readout(h, freqs, bank, start)[:, -1]
        if step < 64:
            ref = model(input_ids=inp, input_states=s0, num_steps=32, use_cache=True,
                        past_key_values=native_cache,
                        cache_position=torch.arange(start, start+inp.shape[1], device='cuda'))
            native_cache = ref.past_key_values
            diff = float((ref.logits[:, -1].float()-lg).abs().max())
            gate['max_logit_diff'] = max(gate['max_logit_diff'], diff)
            gate['matches'] += int(ref.logits[:, -1].argmax() == lg.argmax())
            if step == 63:
                del ref, native_cache
                native_cache = None
                assert gate['matches'] == 64 and gate['max_logit_diff'] < 1e-3, gate
        if step == 0:
            prefill_s = time.perf_counter()-begin
        else:
            logits_list.append(lg[0].cpu())
        if step < length:
            tokens.append(int(lg.argmax()))
        if step % 32 == 0:
            print(json.dumps({'stage':'AR','prompt':prompt['id'],'step':step,'elapsed_s':time.perf_counter()-begin}), flush=True)
    return {'prompt': prompt, 'tokens': tokens, 'logits': torch.stack(logits_list),
            'states': states, 'bank': bank, 'codas': codas, 'native_gate': gate,
            'prefill_s_including_gate': prefill_s, 'e2e_s_including_gate':time.perf_counter()-begin}


def cpu_bank(bank):
    return {s: tuple(x.cpu() for x in kv) for s,kv in bank.data.items()}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--inputs', required=True)
    ap.add_argument('--gate', required=True)
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    args = ap.parse_args()
    gate = json.loads(Path(args.gate).read_text())
    assert gate['passed'] and gate['model'] == args.model
    torch.set_num_threads(4)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True,
                torch_dtype=torch.bfloat16).cuda().eval()
    engine, probes = Engine(model), ProbeEngine(model)
    result = {'model':args.model, 'host':socket.gethostname(),
              'git_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              'prior_gate_sha256':hashlib.sha256(Path(args.gate).read_bytes()).hexdigest(),
              'R':32, 'core_layers':engine.L, 'prelude_layers':engine.P, 'coda_layers':engine.C,
              'dtype':'bfloat16', 'sampling':{'temperature':1.,'top_p':.7},
              'cosine_definition':'post-RoPE K/V, cosine over head_dim then mean over heads and generated positions',
              'KL':'KL(target32 || draft), unfiltered softmax, log_softmax without clipping',
              'stop':'fixed 256 tokens, EOS positions recorded; no early stop in mechanism probe',
              'nonrecurrent_cross_loop':'prelude/coda have no repeated loop index; matrices not applicable',
              'runs':[], 'complete':False}
    for prompt in load_prompts(tok,args.inputs,4):
        path = out / ('trajectory-'+str(prompt['id'])+'.pt')
        if path.exists():
            tr = torch.load(path, weights_only=False, map_location='cpu')
            assert tr['prompt'] == prompt
            bank = Bank(); bank.data = {s:tuple(x.cuda() for x in kv) for s,kv in tr.pop('bank_data').items()}
            codas = {}
            for d, data in tr.pop('coda_data').items():
                cb=Bank();cb.data={s:tuple(x.cuda() for x in kv) for s,kv in data.items()};codas[d]=cb
            tr.update(bank=bank,codas=codas,states=tr['states'].cuda())
        else:
            tr = trajectory(engine,prompt,256,20261201+int(prompt['id']))
            serial = {k:v for k,v in tr.items() if k not in ('bank','codas','states')}
            serial.update(bank_data=cpu_bank(tr['bank']),coda_data={d:cpu_bank(b) for d,b in tr['codas'].items()},states=tr['states'].cpu())
            torch.save(serial,path)
            del serial
        t0 = len(prompt['input_ids'])
        bank = tr['bank']
        cosines={}
        for name,ki in (('K',0),('V',1)):
            layers=[]
            for l in range(engine.L):
                x=torch.stack([bank.data[engine.P+r*engine.L+l][ki][0,:,t0:t0+256].float() for r in range(32)])
                z=F.normalize(x,dim=-1)
                layers.append((torch.einsum('rhtd,shtd->rs',z,z)/(z.shape[1]*z.shape[2])).cpu().tolist())
            cosines[name]=layers
        run={'prompt':prompt,'tokens':tr['tokens'],'native_gate':tr['native_gate'],
             'eos_positions':[i for i,x in enumerate(tr['tokens']) if x==tok.eos_token_id],
             'cosines':cosines,'probes':[],'batch_check':{'n':0,'matches':0,'max_logit_diff':0.},
             'trajectory_path':str(path)}
        configs=[(src,pol) for src in ('15','23','31','cyclic16') for pol in POLICIES]
        configs.insert(0,('aligned','native'))
        for si in range(0,256,4):
            pos=t0+si
            token=tr['tokens'][si]
            target=tr['logits'][si].cuda()
            p=filtered(target)
            plog=target.log_softmax(-1)
            # Same math/order as all policy batches; prohibit silent batch drift.
            bs=args.batch_size
            input_ids=torch.full((bs,1),token,device='cuda',dtype=torch.long)
            states=tr['states'][:,pos:pos+1].expand(bs,-1,-1)
            pb=ProbeBank(bank,bank,bs)
            raw=probes.forward(input_ids,pb,pos,32,[lambda r,l:r]*bs,states)
            delta=float((raw[0,-1]-target).abs().max())
            bc=run['batch_check'];bc['n']+=1;bc['matches']+=int(raw[0,-1].argmax()==target.argmax());bc['max_logit_diff']=max(bc['max_logit_diff'],delta)
            assert delta < 1e-3 and int(raw[0,-1].argmax())==int(target.argmax()), ('batch32 numeric gate',args.batch_size,prompt['id'],si,delta)
            measurements=[]
            for depth in DEPTHS:
                for st in range(0,len(configs),bs):
                    batch=configs[st:st+bs]
                    n=len(batch)
                    fns=[lambda r,l,s=s,pol=pol:source(r,l,s,pol) for s,pol in batch]
                    # Evaluate the same core states with both coda prefix definitions.
                    pb=ProbeBank(bank,bank,n)
                    inp=torch.full((n,1),token,device='cuda',dtype=torch.long)
                    s0=tr['states'][:,pos:pos+1].expand(n,-1,-1)
                    h,inj,freqs=probes.prelude(inp,pb,pos,s0)
                    for r in range(depth):h=probes.tick(h,inj,freqs,r,pb,pos,fns)
                    for coda_kind,coda in (('target32',bank),('native_depth',tr['codas'][depth])):
                        lg=probes.readout(h,freqs,ProbeBank(bank,coda,n),pos)[:,0]
                        q=filtered(lg)
                        alpha=torch.minimum(p[None],q).sum(-1)
                        kl=(plog.exp()[None]*(plog[None]-lg.log_softmax(-1))).sum(-1)
                        for j,(src,pol) in enumerate(batch):
                            protected=sum(source(r,l,src,pol)==r for r in range(depth) for l in range(engine.L))
                            measurements.append({'depth':depth,'src':src,'policy':pol,'coda_prefix':coda_kind,
                                'greedy_match':int(lg[j].argmax()==target.argmax()),'alpha':float(alpha[j]),'KL':float(kl[j]),
                                'draft_top1':int(lg[j].argmax()),'aligned_core_reads_fraction':protected/(depth*engine.L)})
            run['probes'].append({'step':si,'position':pos,'input_token':token,'target_top1':int(target.argmax()),'measurements':measurements})
            if si%32==0:print(json.dumps({'stage':'scan','prompt':prompt['id'],'probe':si//4,'of':64}),flush=True)
        result['runs'].append(run)
        (out/'part-a.json').write_text(json.dumps(result,indent=2))
        del tr,bank,run,pb,h,inj
        torch.cuda.empty_cache()
    groups={}
    for run in result['runs']:
        for probe in run['probes']:
            for m in probe['measurements']:
                key=f"d{m['depth']}_{m['src']}_{m['policy']}_coda-{m['coda_prefix']}"
                groups.setdefault(key,[]).append(m)
    result['summary']={k:{'n':len(rows),**{f:sum(x[f] for x in rows)/len(rows) for f in ('greedy_match','alpha','KL','aligned_core_reads_fraction')}} for k,rows in groups.items()}
    result['mean_cosines']={name:torch.tensor([r['cosines'][name] for r in result['runs']]).mean(0).tolist() for name in ('K','V')}
    result['complete']=True
    (out/'part-a.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':main()
