"""Isolated 2K standalone cells; original fixture IDs and complete output evidence."""
import argparse
import ast
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
import traceback

FIXTURE_SHA='2fa4c9126e0c3791e25fa0a79717a63ca4c75ca59e63bc2ed2782fceb4e57c95'
ENGINE=Path('/homes/ruoxi07/experiments/inkling2-lcs-20261203/scripts')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8<<20),b''):h.update(data)
    return h.hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2)+'\n')


def gpu_snapshot(gpu):
    return subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=index,uuid,name,memory.used',
                                    '--format=csv,noheader,nounits'],text=True).strip()


def idle(gpu):
    row=gpu_snapshot(gpu)
    if int(row.split(',')[3])!=0:raise RuntimeError('GPU must be 0 MiB: '+row)
    return row


class LegacyTrace:
    """Observe output delivery in existing CPU loops without changing GPU math.

    Legacy runners produce a final block past the requested boundary. Preserve
    those raw tokens, while timestamping each request's first 128 tokens only.
    """
    def __init__(self,limit):self.limit=limit;self.events=[];self.begin=None

    def rows(self,rows):
        trace=self
        class Row(list):
            def extend(self,values):
                previous=len(self)
                super().extend(values)
                if previous<trace.limit and len(self)>previous:
                    trace.events[self.index].append({'time':time.perf_counter(),'tokens':min(len(self),trace.limit)})
            def append(self,value):self.extend([value])
        result=[]
        for i,row in enumerate(rows):
            x=Row(row);x.index=i;result.append(x);self.events.append([])
        return result

    def start(self,t):
        self.begin=t
        for events in self.events:events.append({'time':t,'tokens':1})
        return t

    def instrument(self,function):
        tree=ast.parse(inspect.getsource(function));trace=self;counts={'rows':0,'start':0}
        class Rewrite(ast.NodeTransformer):
            def visit_Assign(self,node):
                self.generic_visit(node)
                names=[x.id for x in node.targets if isinstance(x,ast.Name)]
                if 'toks_gen' in names:
                    node.value=ast.Call(ast.Attribute(ast.Name('_dflash_trace',ast.Load()),'rows',ast.Load()),[node.value],[])
                    counts['rows']+=1
                if 't0' in names and isinstance(node.value,ast.Call):
                    node.value=ast.Call(ast.Attribute(ast.Name('_dflash_trace',ast.Load()),'start',ast.Load()),[node.value],[])
                    counts['start']+=1
                return node
        tree=ast.fix_missing_locations(Rewrite().visit(tree))
        assert counts=={'rows':1,'start':1},counts
        namespace=dict(function.__globals__,_dflash_trace=trace)
        exec(compile(tree,inspect.getsourcefile(function),'exec'),namespace)
        return namespace[function.__name__]

    def summarize(self,result):
        assert self.begin is not None and all(e[-1]['tokens']==self.limit for e in self.events)
        end=max(e[-1]['time'] for e in self.events)
        live_end=min(e[-1]['time'] for e in self.events)
        live=sum(max(x['tokens'] for x in e if x['time']<=live_end)-1 for e in self.events)
        total=len(self.events)*(self.limit-1)
        return {'output_ids':[row[:self.limit] for row in result['toks']], 'events':self.events,
                'whole_decode_tokens':total,'whole_decode_seconds':end-self.begin,
                'whole_decode_tok_s':total/(end-self.begin),'live_B_tokens':live,
                'live_B_seconds':live_end-self.begin,'live_B_tok_s':live/(live_end-self.begin),
                'legacy_raw':result,'gamma':result.get('gamma'),'accept_length':result.get('gamma'),
                'accept_rate_pct':None,'verify_cycles':None,
                'acceptance_note':'Legacy-specific counters retained raw; not converted to DFlash 15-slot statistics',
                'timing_semantics':'standalone CPU output delivery; final-block overrun retained raw and excluded from requested outputs'}


def legacy_runner(method,weights,device):
    if method=='LCS_v2':
        import inkling2_methods_lcs as module
        return module.run_lcs_v2_e2e,lambda pf:[weights,pf]
    if method=='LoopCache':
        import inkling2_methods_loopcache as module
        return module.run_loopcache_m3,lambda pf:[weights,pf]
    if method=='Floodgates':
        import inkling2_methods_floodgate as module
        fg=module.load_floodgate_weights(str(ENGINE.parent/'checkpoints/Floodgate_Inkling2_K8/checkpoint.pt'),weights,device)
        return module.run_floodgate_k8_e2e,lambda pf:[fg,weights,pf]
    if method=='LCSH':
        import inkling2_methods_lcsh as module
        bundle=module.load_bd_bundle('BD4_MTP_MultiPass_Full',device)
        return module.run_lcsh_e2e,lambda pf:[bundle,weights,pf,
            [module.project_ctx_taps_to_df_kv(bundle,x['taps_5'],device) for x in pf]]
    raise ValueError(method)


def worker(a):
    import torch
    from standard_dflash_standalone import StandardDFlash
    from inkling_dflash_decode import Decoder
    sys.path.insert(0,str(ENGINE))
    import inkling2_standalone_engine as eng
    torch.manual_seed(0)
    prompts=json.loads(a.fixture.read_text())['prompts_2k']
    assert len(prompts)==4 and all(len(x)==2048 for x in prompts)
    b=a.batch
    chosen=[prompts[i%4] for i in range(b)]
    need_taps=a.method in ('DFlash','LCSH')
    with torch.inference_mode():
        w=eng.load_inkling2_weights(a.model,'cuda:0')
        draft=StandardDFlash(a.draft,'cuda:0') if a.method=='DFlash' else None
        if a.method not in ('DFlash','AR_standalone'):
            legacy,args=legacy_runner(a.method,w,w.device)
        eng.prefill_prompt_with_taps(w,chosen[0],capture_taps=need_taps)
        prefills=[eng.prefill_prompt_with_taps(w,ids,capture_taps=need_taps) for ids in chosen]
        decoder=Decoder(eng,w,prefills,b,draft) if a.method in ('DFlash','AR_standalone') else None
        if decoder is not None:
            warmup=decoder.generate(min(32,a.gen_len))
        else:
            trace=LegacyTrace(min(32,a.gen_len))
            warmup=trace.summarize(trace.instrument(legacy)(*args(prefills),B=b,
                gen_len=min(32,a.gen_len)-1,max_ctx=2240,record_toks=True))
        save(a.output/'warmup.json',warmup)
        rows=[]
        for repeat in range(a.repeats):
            torch.cuda.synchronize();start=time.perf_counter()
            prefills=[eng.prefill_prompt_with_taps(w,ids,capture_taps=need_taps) for ids in chosen]
            if decoder is not None:
                decoder.reset(prefills)
                torch.cuda.synchronize();prefill=time.perf_counter()-start
                row=decoder.generate(a.gen_len)
            else:
                positional=args(prefills)
                torch.cuda.synchronize();prefill=time.perf_counter()-start
                trace=LegacyTrace(a.gen_len)
                raw=trace.instrument(legacy)(*positional,B=b,gen_len=a.gen_len-1,max_ctx=2240,record_toks=True)
                row=trace.summarize(raw)
            row.update(prefill_seconds=prefill,e2e_seconds=prefill+row['whole_decode_seconds'])
            row['e2e_tok_s']=b*a.gen_len/row['e2e_seconds']
            row['prefill_timing_source']='measured sequential target prefills plus required context transfer/projection; graph setup excluded'
            row['repeat']=repeat
            save(a.output/f'raw-rep{repeat}.json',row);rows.append(row)
        result={'status':'ok','framework':'standalone','method':a.method,'B':b,'L':2048,
                'gen_len':a.gen_len,'repeats':rows,'torch':torch.__version__,
                'peak_allocated_GB':torch.cuda.max_memory_allocated()/1e9}
        for name in ('whole_decode_tok_s','live_B_tok_s','e2e_tok_s','prefill_seconds','whole_decode_seconds',
                     'e2e_seconds','gamma','accept_length','accept_rate_pct','verify_cycles'):
            values=[r[name] for r in rows if r.get(name) is not None]
            if values:
                result[name]=statistics.mean(values)
                result[name+'_min']=min(values);result[name+'_max']=max(values)
        save(a.output/'result.json',result)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',action='store_true')
    p.add_argument('--method',default='DFlash')
    p.add_argument('--methods',nargs='+',default=['AR_standalone','DFlash','LCS_v2','LCSH','LoopCache','Floodgates'])
    p.add_argument('--batches',nargs='+',type=int,default=[1,2,4,8,16])
    p.add_argument('--batch',type=int,default=1)
    p.add_argument('--gpu',default='0')
    p.add_argument('--model',default='/homes/ruoxi07/models/Inkling-2-Mini')
    p.add_argument('--draft',type=Path,required=True)
    p.add_argument('--fixture',type=Path,default=ENGINE.parent/'results/bench_prompts_2k.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gen-len',type=int,default=128)
    p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    assert sha(a.fixture)==FIXTURE_SHA
    if a.worker:
        try:worker(a)
        except Exception as exc:
            save(a.output/'result.json',{'status':'oom' if 'out of memory' in str(exc).lower() else 'error',
                 'error':repr(exc),'traceback':traceback.format_exc(),'framework':'standalone','method':a.method,'B':a.batch,'L':2048})
            raise
        return
    if a.gen_len==128 and a.repeats==2:
        manifest=json.loads((a.draft/'export-manifest.json').read_text())
        assert manifest['global_step']>=10000
    results=[]
    for method in a.methods:
        for b in a.batches:
            directory=a.output/method/f'L2048-B{b}'
            directory.mkdir(parents=True,exist_ok=False)
            provenance={'hostname':socket.gethostname(),'gpu_before':idle(a.gpu),'fixture_sha256':sha(a.fixture),
                'framework':'standalone','sglang_sha':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                'engine_sha256':sha(ENGINE/'inkling2_standalone_engine.py'),
                'draft_path':str(a.draft),'draft_sha256':{name:sha(a.draft/name) for name in
                    ('config.json','model.safetensors','export-manifest.json') if (a.draft/name).exists()},
                'sampling':{'temperature':0,'top_k':1,'top_p':1.0,'ignore_eos':True,'random_seed':0},
                'context_capacity':2240,'tp_size':1}
            save(directory/'provenance.json',provenance)
            command=[sys.executable,'-u',__file__,'--worker','--method',method,'--batch',str(b),
                '--model',a.model,'--draft',str(a.draft),'--fixture',str(a.fixture),'--output',str(directory),
                '--gen-len',str(a.gen_len),'--repeats',str(a.repeats)]
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpu)
            for key in list(env):
                if 'INVARIANT' in key:env.pop(key)
            with (directory/'worker.log').open('w') as log:
                completed=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
            result=json.loads((directory/'result.json').read_text()) if (directory/'result.json').exists() else {'status':'worker_failed'}
            result.update(exit_code=completed.returncode,provenance=provenance)
            deadline=time.monotonic()+90
            while int(gpu_snapshot(a.gpu).split(',')[3])!=0 and time.monotonic()<deadline:time.sleep(2)
            result['gpu_after']=idle(a.gpu)
            baseline_path=a.output/'AR_standalone'/f'L2048-B{b}'/'result.json'
            if method!='AR_standalone' and baseline_path.exists() and result['status']=='ok':
                baseline=json.loads(baseline_path.read_text())
                if baseline['status']=='ok':
                    assert baseline['provenance']['hostname']==provenance['hostname']
                    assert baseline['provenance']['gpu_before'].split(',')[1]==provenance['gpu_before'].split(',')[1]
                    mismatches=[];matched=0
                    for n,(ar,candidate) in enumerate(zip(baseline['repeats'],result['repeats'])):
                        for i,(x,y) in enumerate(zip(ar['output_ids'],candidate['output_ids'])):
                            if x==y:matched+=1
                            else:mismatches.append({'repeat':n,'request':i,'first_diff':next(
                                (j for j,(u,v) in enumerate(zip(x,y)) if u!=v),min(len(x),len(y)))})
                    result['parity']={'matched_requests':matched,'num_requests':b*a.repeats,
                        'passed':matched==b*a.repeats,'mismatches':mismatches}
                    result['paired_ar_speedup']=result['whole_decode_tok_s']/baseline['whole_decode_tok_s']
            save(directory/'result.json',result);results.append(result)
            print(json.dumps({k:v for k,v in result.items() if k not in ('repeats','provenance')}),flush=True)
    save(a.output/'summary_inkling.json',results)


if __name__=='__main__':main()
