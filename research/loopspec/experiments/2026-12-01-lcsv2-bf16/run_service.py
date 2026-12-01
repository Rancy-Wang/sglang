"""LCS-v2 evaluation, copied from the frozen task-one service driver.

The prompt construction, matrix, timing and launch settings are identical; only
the LCS algorithm and a separate sampling correctness phase are added. All raw SSE events are retained.

Decode is an explicit client wall interval after EVERY request has produced its
first token, with exactly the remaining tokens as numerator. It excludes all
prefill; retraction or any request ending before that barrier invalidates a cell.
It is not CUDA kernel-only time. Profiling is a separate, untimed diagnostic.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

DIAGNOSTIC = {}
SAMPLING = dict(temperature=0,top_k=1,top_p=1.0)
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]

def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)

def http(url, route, payload=None, timeout=3600):
    return urlopen(Request(url + route, data=None if payload is None else json.dumps(payload).encode(),
                           headers={'Content-Type': 'application/json'}), timeout=timeout)

def info(url):
    with http(url, '/get_server_info', timeout=20) as r:
        return json.load(r)

def fixture(a):
    path = a.root / 'inputs.json'
    if path.exists():
        data = json.loads(path.read_text())
        assert data['model_path'] == str(a.model)
        return data
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    raw = a.dataset.read_bytes()
    source = [json.loads(x) for x in raw.splitlines() if x.strip()]
    marker = 'TASK_CONTEXT_MARKER'
    template = tok.apply_chat_template([{'role':'user','content':marker}], tokenize=False,
                                       enable_thinking=True, add_generation_prompt=True)
    prefix, suffix = template.split(marker)
    p, s = [tok.encode(x, add_special_tokens=False) for x in (prefix, suffix)]
    assert '<think>' in suffix
    inputs = {}
    for length in (2048,4096):
        rows = []
        for index in range(32):
            texts = [str(source[(index+j) % len(source)].get('problem', source[(index+j) % len(source)].get('question',''))) for j in range(len(source))]
            assert all(texts)
            text = f'Document {index+1}. Read the following mathematics problems and explain a useful general solution approach.\n\n' + '\n\n'.join(texts * 3)
            body = tok.encode(text, add_special_tokens=False)
            ids = p + body[:length-len(p)-len(s)] + s
            assert len(ids) == length
            rows.append(ids)
        assert len({tuple(x) for x in rows}) == 32
        inputs[str(length)] = rows
    data = dict(model_path=str(a.model), chat_template=tok.chat_template, rendered_template=template,
                enable_thinking=True, prefix_ids=p, suffix_ids=s,
                dataset=str(a.dataset), dataset_sha256=hashlib.sha256(raw).hexdigest(), input_ids=inputs,
                sampling=dict(temperature=0,top_k=1,ignore_eos=True,stop=[],max_new_tokens=512))
    save(path,data)
    return data

def command(a):
    common = ['--model-path',str(a.model),'--trust-remote-code','--host','127.0.0.1',
              '--port',str(a.port),'--tp-size','2','--dtype','bfloat16',
              '--context-length','8192','--max-running-requests','32',
              '--mem-fraction-static','.85','--disable-radix-cache',
              '--chunked-prefill-size','512','--random-seed','0',
              '--stream-interval','1']
    if a.system == 'loopcache':
        return [a.server_python,str(HERE/'observe_loopcache.py'),*common,
                '--loopcache-method','3','--loopcache-model','ouro-2.6b-thinking']
    cmd = [a.server_python,'-m','sglang.launch_server',*common,'--return-output-ids',
           '--attention-backend','triton','--sampling-backend','pytorch','--page-size','1',
           '--incremental-streaming-output','--disable-overlap-schedule',
           '--cuda-graph-backend-decode','full','--cuda-graph-bs-decode','1','2','4','8','16','32',
           '--cuda-graph-backend-prefill','disabled','--decode-log-interval','10']
    if a.system != 'dflash':
        cmd += ['--ouro-decode-profile','optimized','--triton-attention-num-kv-splits','8']
    if a.system in ('orig','fixed'):
        cmd += ['--speculative-algorithm','LOOPSPEC','--speculative-draft-depth','1']
    elif a.system == 'lcs':
        cmd += ['--speculative-algorithm','LCS_V2','--lcs-decoupled-layers',str(a.lcs_decoupled_layers)]
    elif a.system == 'dflash':
        cmd += ['--speculative-algorithm','DFLASH','--speculative-draft-model-path',str(a.draft),
                '--speculative-dflash-block-size','16']
    if a.math_profile == 'invariant':
        cmd += ['--enable-fp32-lm-head']
    return cmd

def generate(url, ids, rid, count, barrier):
    barrier.wait()
    sent = time.perf_counter()
    events, output, final = [], [], None
    top_logprobs = []
    with http(url,'/generate',dict(rid=rid,input_ids=ids,stream=True,**DIAGNOSTIC,
              sampling_params=dict(**SAMPLING,ignore_eos=True,max_new_tokens=count))) as r:
        for line in r:
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            final = json.loads(raw)
            if 'error' in final:
                raise RuntimeError(final)
            meta = final['meta_info']
            n = meta['completion_tokens']
            current = final.get('output_ids',[])
            if DIAGNOSTIC.get('return_logprob'):
                new_top = meta.get('output_top_logprobs',[])
                if len(new_top) == n:
                    top_logprobs = new_top
                else:
                    top_logprobs.extend(new_top)
            # Both native incremental streams and LoopCache cumulative streams.
            if len(current) == n:
                output = current
            else:
                output.extend(current)
            assert len(output) == n, (rid,n,len(output))
            events.append(dict(time=time.perf_counter(),tokens=n))
    assert final and len(output)==count, (rid,final)
    if DIAGNOSTIC.get('return_logprob'):
        assert len(top_logprobs)==count,(rid,len(top_logprobs),count)
        final['meta_info']['output_top_logprobs']=top_logprobs
    assert final['meta_info']['finish_reason']['type'] == 'length', final
    return dict(rid=rid,input_tokens=len(ids),output_ids=output,events=events,sent=sent,meta=final['meta_info'])

def generate_batch(url, inputs, prefix, count):
    """One batch envelope, including for the official adapter's fixed groups."""
    sent = time.perf_counter()
    rows = [dict(rid=f'{prefix}-{i}', input_tokens=len(ids), output_ids=[],
                 events=[], sent=sent, meta=None) for i, ids in enumerate(inputs)]
    with http(url, '/generate', dict(rid=[r['rid'] for r in rows], input_ids=inputs,
              stream=True, sampling_params=dict(**SAMPLING,
              ignore_eos=True, max_new_tokens=count))) as response:
        for line in response:
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            event = json.loads(raw)
            if 'error' in event:
                raise RuntimeError(event)
            row = rows[event['index']]
            meta = event['meta_info']
            assert meta['id'] == row['rid'], (meta['id'], row['rid'])
            current, n = event.get('output_ids', []), meta['completion_tokens']
            if len(current) == n:
                row['output_ids'] = current
            else:
                row['output_ids'].extend(current)
            assert len(row['output_ids']) == n, (row['rid'], n)
            row['events'].append(dict(time=time.perf_counter(), tokens=n))
            row['meta'] = meta
    for row in rows:
        assert len(row['output_ids']) == count, row
        assert row['meta']['finish_reason']['type'] == 'length', row['meta']
    return rows

def measure(a, inputs, label, count, directory):
    bs = len(inputs)
    barrier = threading.Barrier(bs)
    finished = threading.Event()
    memory = []
    def monitor():
        while not finished.is_set():
            raw = subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
            memory.append(dict(time=time.perf_counter(), gpus=[list(map(int,line.split(','))) for line in raw.strip().splitlines()]))
            finished.wait(.25)
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        if a.phase == 'matrix':
            rows = generate_batch(a.url, inputs, f'{a.system}-{directory.name}-{label}', count)
        else:
            with ThreadPoolExecutor(max_workers=bs) as pool:
                futures = [pool.submit(generate,a.url,ids,f'{a.system}-{label}-{i}',count,barrier) for i,ids in enumerate(inputs)]
                rows = [f.result() for f in futures]
    finally:
        finished.set()
        watcher.join(timeout=5)
    save(directory/(label+'-memory.json'),memory)
    save(directory/(label+'.json'),rows)
    starts = [next(e['time'] for e in r['events'] if e['tokens']>0) for r in rows]
    start = max(starts)
    end = max(r['events'][-1]['time'] for r in rows)
    consumed = [max((e['tokens'] for e in r['events'] if e['time']<=start),default=0) for r in rows]
    valid = all(0<c<count for c in consumed) and end>start
    tokens = bs*count-sum(consumed)
    result = dict(label=label,bs=bs,output_tokens=bs*count,
                  peak_gpu_memory_gib=max((m for sample in memory for _,m in sample['gpus']),default=0)/1024,
                  peak_gpu_memory_definition='max per device nvidia-smi used, sampled every 250ms; includes reserved KV and graphs',
                  pure_decode_tokens=tokens,decode_start=start,decode_end=end,
                  tokens_before_decode_barrier=consumed,decode_valid=valid,
                  decode_seconds=end-start,decode_tokens_s=tokens/(end-start) if valid else None,
                  e2e_seconds=end-min(r['sent'] for r in rows),
                  e2e_tokens_s=bs*count/(end-min(r['sent'] for r in rows)),
                  tpot_ms=statistics.mean((r['events'][-1]['time']-first)/(count-next(e['tokens'] for e in r['events'] if e['tokens']>0))*1000 for r,first in zip(rows,starts)),
                  ttft_ms=statistics.mean((first-r['sent'])*1000 for r,first in zip(rows,starts)))
    save(directory/(label+'-summary.json'),result)
    print(json.dumps(result),flush=True)
    return result

def stop(proc):
    if proc and proc.poll() is None:
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=30)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--system',choices=['ar','orig','fixed','dflash','loopcache','lcs'],required=True)
    p.add_argument('--phase',choices=['correctness','sampling','matrix','profile','audit'],required=True)
    p.add_argument('--repo',type=Path,default=REPO)
    p.add_argument('--model',type=Path,default=Path('/homes/ruoxi07/models/Ouro-2.6B-Thinking'))
    p.add_argument('--dataset',type=Path,default=Path('/homes/ruoxi07/experiments/loopspec/tp2-20261106/aime25-matharena.jsonl'))
    p.add_argument('--draft',type=Path)
    p.add_argument('--lcs-decoupled-layers',type=int,default=2)
    p.add_argument('--audit-reference',type=Path)
    p.add_argument('--audit-tensors',type=Path)
    p.add_argument('--gpus',default='0,1')
    p.add_argument('--port',type=int,default=31421)
    p.add_argument('--server-python',default=sys.executable)
    p.add_argument('--attempt',default='r1')
    p.add_argument('--math-profile',choices=['native','invariant'],default='native')
    a=p.parse_args()
    assert a.audit_tensors is None or a.phase == 'audit'
    if a.phase=='audit':
        assert a.system in ('ar','lcs')
        if a.system=='ar':
            assert a.audit_reference is None
            DIAGNOSTIC.update(return_logprob=True,top_logprobs_num=4,logprob_start_len=-1)
        else:
            assert a.audit_reference is not None
    else:
        assert a.audit_reference is None
    if a.phase == 'sampling':
        SAMPLING.update(temperature=1.0,top_k=-1,top_p=.7)
    a.url=f'http://127.0.0.1:{a.port}'
    a.root.mkdir(parents=True,exist_ok=True)
    data=fixture(a)
    out=a.root/a.phase/(a.system+'-'+a.attempt);out.mkdir(parents=True,exist_ok=False)
    source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.repo,text=True).strip()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpus,OMP_NUM_THREADS='4')
    env['PYTHONPATH']=str(a.repo/'python') if a.system!='loopcache' else str(a.repo)+':'+str(a.repo/'sglang')
    if a.phase == 'matrix' and a.system != 'loopcache':
        env['SGLANG_ENABLE_COLOCATED_BATCH_GEN'] = '1'
    if a.math_profile == 'invariant' and a.system != 'loopcache':
        env.update(SPECVQ_GEMM_FULL_PRECISION='1',SPECVQ_INVARIANT_MATH='1')
        env['PYTHONPATH']=str(REPO/'research/loopspec/experiments/2026-11-30-specvq/hooks')+':'+env['PYTHONPATH']
    if a.audit_tensors is not None:
        env['LCS_AUDIT_TENSORS'] = str(a.audit_tensors.resolve())
    else:
        env.pop('LCS_AUDIT_TENSORS', None)
    if a.audit_reference is not None:
        env['SGLANG_LCS_AUDIT_REFERENCE']=str(a.audit_reference.resolve())
        env['SGLANG_LCS_TRACE_LOGITS']='1'
        env['PYTHONPATH']=str(HERE/'audit_hooks')+':'+env['PYTHONPATH']
    elif a.phase == 'audit' and a.system == 'ar':
        env['PYTHONPATH']=str(HERE/'ar_audit_hooks')+':'+env['PYTHONPATH']
    if a.phase=='profile':
        env.update(SGLANG_RECURRENT_TRACE='1',SGLANG_PROFILE_V2='0')
    else:
        env.pop('SGLANG_RECURRENT_TRACE',None)
    occupancy=subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True)
    save(out/'preflight.json',dict(host=os.uname().nodename,
         memory=subprocess.check_output(['free','-b'],text=True),
         uptime=subprocess.check_output(['uptime'],text=True),
         gpu_processes=occupancy,
         listener=subprocess.check_output(['ss','-ltnp',f'sport = :{a.port}'],text=True)))
    assert not occupancy.strip(),occupancy
    gpu=subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-gpu=index,uuid,name,memory.used','--format=csv'],text=True)
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        s.bind(('127.0.0.1',a.port))
    cmd=command(a)
    save(out/'launch.json',dict(command=cmd,sha=source,repo=str(a.repo),gpu=gpu,math_profile=a.math_profile,env={k:env.get(k) for k in ('PYTHONPATH','CUDA_VISIBLE_DEVICES','LD_LIBRARY_PATH','CUDA_HOME','PATH','SPECVQ_GEMM_FULL_PRECISION','SPECVQ_INVARIANT_MATH','SGLANG_ENABLE_COLOCATED_BATCH_GEN','SGLANG_LCS_AUDIT_REFERENCE','SGLANG_LCS_TRACE_LOGITS')},metric='client wall decode after all first tokens; not kernel-only'))
    proc=None
    try:
        with (out/'server.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=a.repo,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        save(out/'process.json',dict(pid=proc.pid))
        deadline=time.monotonic()+1800
        while time.monotonic()<deadline:
            if proc.poll() is not None:
                raise RuntimeError(f'server exited {proc.returncode}')
            try:
                with http(a.url,'/health',timeout=3):pass
                break
            except Exception:
                time.sleep(3)
        else:raise TimeoutError('startup')
        save(out/'server-info.json',info(a.url))
        cells=[]
        if a.phase in ('correctness','sampling','audit'):
            for bs in (1,8):
                for rep in range(2):
                    measure(a,data['input_ids']['2048'][:bs],f'b{bs}-r{rep}',128,out)
        else:
            for length in ((2048,) if a.phase=='profile' else (2048,4096)):
                for bs in ((8,16) if a.phase=='profile' else (1,2,4,8,16,32)):
                    cell=out/f'l{length}-b{bs}';cell.mkdir()
                    inputs=data['input_ids'][str(length)][:bs]
                    offset=(out/'server.log').stat().st_size
                    measure(a,inputs,'warmup',512 if a.phase=='matrix' else 64,cell)
                    if a.phase=='profile':
                        trace=cell/'trace';trace.mkdir()
                        with http(a.url,'/start_profile',dict(output_dir=str(trace),activities=['CPU','GPU'],profile_id=f'b{bs}',with_stack=False,record_shapes=False,detailed_annotations=True)) as r:r.read()
                        measure(a,inputs,'profile',128,cell)
                        with http(a.url,'/stop_profile',{}) as r:r.read()
                    else:
                        repeats=[measure(a,inputs,f'measure-{r}',512,cell) for r in range(3)]
                        with (out/'server.log').open() as log:
                            log.seek(offset);lines=log.read()
                        retracted=bool(re.search(r'retract(?:ed|ing|ion|s)?[^\n]*(?:request|req)|KV cache pool is full',lines,re.I))
                        status='retraction' if retracted else 'ok' if all(r['decode_valid'] for r in repeats) else 'invalid_decode_barrier'
                        summary=dict(length=length,bs=bs,status=status,repeats=repeats)
                        for key in ('decode_tokens_s','e2e_tokens_s','tpot_ms','ttft_ms','peak_gpu_memory_gib'):
                            summary[key+'_median']=statistics.median(r[key] for r in repeats) if status=='ok' else None
                        save(cell/'summary.json',summary);cells.append(summary);save(out/'results.json',cells)
                        if status!='ok':break
        save(out/'execution.json',dict(passed=True,phase=a.phase,sha=source))
    except Exception as error:
        save(out/'execution.json',dict(passed=False,error=repr(error),phase=a.phase,sha=source))
        raise
    finally:
        stop(proc)
        time.sleep(2)
        save(out/'gpu-after.json',dict(snapshot=subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-gpu=index,uuid,memory.used','--format=csv'],text=True)))

if __name__=='__main__':main()
