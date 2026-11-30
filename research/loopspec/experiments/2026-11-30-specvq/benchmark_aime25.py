"""Four methods on one TP2 GPU pair, fixed cohorts and normal EOS.

Primary rate excludes all initial prefills: start once every row has delivered
at least two tokens, subtract all counts already received, end at last token.
No request is replaced inside a cohort. Retraction invalidates pure decode.
This measures client-observed serving decode, including scheduler/HTTP costs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import socket
import shutil
import subprocess
import sys
import time
from urllib.request import Request,urlopen
from check_serving import stop,request

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]
METHODS=('bf16','loopspec','specvq','specvqplus')


def save(path,value):
    tmp=path.with_suffix('.partial');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def summarize_events(events,bs):
    rows=[[] for _ in range(bs)]
    for ev in events:rows[ev['index']].append(ev)
    assert all(r and r[-1]['finish_reason'] is not None for r in rows)
    assert all(r[-1]['count']>=2 for r in rows),'Too short for pure-decode interval'
    assert all(all(y['count']>=x['count'] for x,y in zip(r,r[1:])) for r in rows)
    start=max(next(e['time'] for e in r if e['count']>=2) for r in rows)
    end=max(next(e['time'] for e in r if e['count']==r[-1]['count']) for r in rows)
    before=[max((e['count'] for e in r if e['time']<=start),default=0) for r in rows]
    tokens=sum(r[-1]['count']-n for r,n in zip(rows,before))
    assert tokens>0 and end>start
    retractions=max(e.get('retraction_count',0) for e in events)
    active=sum(next(e['time'] for e in r if e['count']==r[-1]['count'])>start for r in rows)
    return dict(decode_start=start,decode_end=end,decode_seconds=end-start,decode_tokens=tokens,
                decode_tokens_per_second=tokens/(end-start),initial_counts=before,
                output_tokens=[r[-1]['count'] for r in rows],finish_reasons=[r[-1]['finish_reason'] for r in rows],
                ttft=[next(e['time'] for e in r if e['count']>0) for r in rows],
                retraction_count=retractions,valid_pure_decode=retractions==0 and active==bs,actual_batch=bs,active_at_decode_start=active)


def cohort(url,rows,path,max_tokens=32768):
    assert not path.exists(),'Never overwrite a partial or completed cohort'
    path.mkdir()
    req=Request(url+'/generate',data=json.dumps(dict(input_ids=[r['input_ids'] for r in rows],stream=True,
        sampling_params=dict(temperature=0,top_p=1,max_new_tokens=max_tokens,ignore_eos=False,stream_interval=1))).encode(),
        headers={'Content-Type':'application/json'})
    started=time.monotonic();events=[];texts=['']*len(rows)
    with (path/'events.jsonl').open('w',buffering=1) as log, urlopen(req,timeout=14400) as response:
        for line in response:
            if not line.startswith(b'data:'):continue
            body=line[5:].strip()
            if body==b'[DONE]':break
            item=json.loads(body)
            if 'error' in item:raise RuntimeError(item['error'])
            i=item.get('index',0)
            assert 0<=i<len(rows)
            m=item['meta_info'];count=m['completion_tokens']
            assert 0<=count<=max_tokens
            assert m['prompt_tokens']==len(rows[i]['input_ids'])
            ev=dict(index=i,id=rows[i]['id'],time=time.monotonic()-started,count=count,
                    finish_reason=m.get('finish_reason'),retraction_count=m['num_retractions'])
            events.append(ev);log.write(json.dumps(ev)+'\n')
            texts[i]+=item.get('text','')
    summary=summarize_events(events,len(rows));summary['e2e_seconds']=time.monotonic()-started
    summary['ids']=[r['id'] for r in rows]
    save(path/'responses.json',dict(texts=texts));save(path/'summary.json',summary)
    return summary


def command(a,method):
    book=method in ('specvq','specvqplus')
    cmd=[sys.executable,'-m','sglang.launch_server','--model-path',a.model,'--trust-remote-code',
         '--host','127.0.0.1','--port',str(a.port),'--tp-size','2','--dtype','bfloat16',
         '--attention-backend','triton','--sampling-backend','pytorch','--page-size','8' if method=='bf16' else '1',
         '--context-length','40960','--max-total-tokens',str(196608 if book else 81920),
         '--max-running-requests',str(a.bs),'--max-prefill-tokens','4096','--mem-fraction-static','.85',
         '--disable-radix-cache','--chunked-prefill-size','-1','--disable-overlap-schedule',
         '--ouro-decode-profile','optimized','--triton-attention-num-kv-splits','48' if book else '8',
         '--cuda-graph-backend-decode','full','--cuda-graph-bs-decode',*[str(b) for b in (1,2,4,8,16) if b<=a.bs],
         '--cuda-graph-backend-prefill','disabled','--decode-log-interval','100','--random-seed','0',
         '--stream-interval','1','--incremental-streaming-output']
    if a.fp32_head:cmd+=['--enable-fp32-lm-head']
    if method!='bf16':cmd+=['--speculative-algorithm','LOOPSPEC','--speculative-draft-depth','1']
    if book:cmd+=['--loopvq-codebook-dir',a.residual_book if method=='specvqplus' else a.book,
                 '--loopvq-prefix-tokens','64','--loopvq-recent-tokens','256']
    if method=='specvqplus':cmd+=['--loopvq-residual-bits','4','--loopvq-residual-codebook','global','--loopvq-residual-layout','page-head']
    return cmd


def reuse_first(a,method,rows,manifest,d):
    """Reuse only a complete, identically configured first cohort; preserve provenance."""
    old=a.root/'throughput'/f'bs{a.bs}'
    src=old/method
    if not (src/'cohort-00'/'summary.json').exists():return False
    prior=json.loads((old/'manifest.json').read_text())
    for key in ('host','gpus','gpu_uuids','source','protocol','require_cuda_graph',
                'fp32_lm_head','full_precision_reduction','invariant_math','workload_sha256','bs'):
        assert prior[key]==manifest[key], f'Reuse mismatch: {key}'
    assert not prior['smoke'] and prior['require_cuda_graph']
    assert json.loads((src/'command.json').read_text())==command(a,method), 'Reuse command mismatch'
    info=json.loads((src/'server-info.json').read_text());cfg=info.get('server_args',info)
    assert cfg['tp_size']==2 and cfg['dp_size']==1
    assert cfg['cuda_graph_config']['decode']['backend']=='full'
    old_summary=json.loads((src/'cohort-00'/'summary.json').read_text())
    assert old_summary['ids']==[r['id'] for r in rows]
    events=[json.loads(line) for line in (src/'cohort-00'/'events.jsonl').open()]
    result=summarize_events(events,a.bs)
    for key in ('decode_tokens','decode_seconds','output_tokens','finish_reasons'):
        assert result[key]==old_summary[key], f'Reuse event mismatch: {key}'
    result.update(ids=old_summary['ids'],e2e_seconds=old_summary['e2e_seconds'])
    lines=[l for l in (src/'server.log').read_text().splitlines() if 'Decode batch,' in l]
    assert lines and all('cuda graph: True' in l for l in lines)
    d.mkdir();shutil.copytree(src/'cohort-00',d/'cohort-00')
    save(d/'cohort-00'/'summary.json',result)
    for name in ('command.json','server-info.json'):shutil.copy2(src/name,d/name)
    summary=dict(method=method,complete=True,valid_pure_decode=result['valid_pure_decode'],
        decode_tokens=result['decode_tokens'],decode_seconds=result['decode_seconds'],
        samples=len(rows),output_tokens=sum(result['output_tokens']),cohorts=[result],
        decode_tokens_per_second=result['decode_tokens_per_second'] if result['valid_pure_decode'] else None,
        cuda_graph_verified=True,decode_log_lines=len(lines),reused_from=str(src),
        source_log=str(src/'server.log'))
    save(d/'summary.json',summary)
    print(json.dumps(dict(method=method,bs=a.bs,reused_from=str(src),ids=result['ids'])),flush=True)
    return True


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--workload',type=Path,required=True);ap.add_argument('--model',required=True)
    ap.add_argument('--book',required=True);ap.add_argument('--residual-book',required=True)
    ap.add_argument('--gpus',required=True);ap.add_argument('--port',type=int,required=True)
    ap.add_argument('--bs',type=int,choices=[1,2,4,8,16],required=True)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--single-cohort',action='store_true')
    a=ap.parse_args();assert os.environ.get('TMUX')
    assert not (a.smoke and a.single_cohort)
    gate=json.loads((a.root/'acceptance.json').read_text())
    assert gate['audit_passed'] and gate['native_performance_authorized']
    assert gate['protocol']=='native-performance-with-disclosed-fp-drift'
    a.fp32_head=gate['fp32_lm_head']
    a.full_reduce=gate.get('full_precision_reduction',False)
    a.invariant_math=gate.get('invariant_math',False)
    subprocess.run(['git','diff','--exit-code',gate['source'],'HEAD','--','python'],cwd=REPO,check=True)
    workload=json.loads(a.workload.read_text());rows=workload['rows'];assert len(rows)==30
    assert workload['max_new_tokens']==32768 and not workload['ignore_eos']
    assert not a.fp32_head and not a.full_reduce and not a.invariant_math
    rows=rows[:a.bs] if a.smoke or a.single_cohort else rows
    max_tokens=128 if a.smoke else 32768
    root=a.root/('native-smoke' if a.smoke else 'throughput-single' if a.single_cohort else 'throughput')/f'bs{a.bs}';root.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpus,PYTHONPATH=str(REPO/'python'),OMP_NUM_THREADS='4',SPECVQ_REQUIRE_CUDA_GRAPH='1')
    for key in ['SPECVQ_GEMM_FULL_PRECISION','SPECVQ_INVARIANT_MATH']:
        env.pop(key,None)
    if a.full_reduce or a.invariant_math:
        env.update(SPECVQ_GEMM_FULL_PRECISION='1',PYTHONPATH=str(HERE/'hooks')+os.pathsep+str(REPO/'python'))
    if a.invariant_math:env['SPECVQ_INVARIANT_MATH']='1'
    url=f'http://127.0.0.1:{a.port}';server=None
    manifest=dict(host=platform.node(),gpus=a.gpus,source=gate['source'],bs=a.bs,protocol=gate['protocol'],require_cuda_graph=True,smoke=a.smoke,
                  fp32_lm_head=a.fp32_head,full_precision_reduction=a.full_reduce,invariant_math=a.invariant_math,workload_sha256=hashlib.sha256(a.workload.read_bytes()).hexdigest(),methods=METHODS)
    manifest.update(single_cohort=a.single_cohort,sample_ids=[r['id'] for r in rows],harness_source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip())
    manifest['gpu_uuids']=subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-gpu=uuid,name','--format=csv,noheader'],text=True)
    save(root/'manifest.json',manifest)
    try:
        for method in METHODS:
            d=root/method
            if a.single_cohort and reuse_first(a,method,rows,manifest,d):continue
            d.mkdir();cmd=command(a,method)
            while subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip():
                save(root/'state.json',dict(method=method,status='waiting_gpu',gpus=a.gpus))
                time.sleep(30)
            assert not subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);sock.bind(('127.0.0.1',a.port))
            save(d/'command.json',cmd)
            with (d/'server.log').open('w') as log:
                server=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            save(root/'state.json',dict(method=method,status='starting',pid=server.pid))
            deadline=time.monotonic()+1800
            while time.monotonic()<deadline:
                if server.poll() is not None:raise RuntimeError(f'{method} server exit {server.returncode}')
                try:request(url,'/health',timeout=3);break
                except OSError:time.sleep(3)
            else:raise TimeoutError('server start')
            info=request(url,'/get_server_info');cfg=info.get('server_args',info)
            save(d/'server-info.json',info)
            assert cfg['tp_size']==2 and cfg['dp_size']==1 and cfg['context_length']==40960
            assert cfg['cuda_graph_config']['decode']['backend']=='full'
            request(url,'/generate',dict(input_ids=rows[0]['input_ids'],sampling_params=dict(temperature=0,max_new_tokens=8)))
            results=[]
            for start in range(0,len(rows),a.bs):
                save(root/'state.json',dict(method=method,status='generating',completed=len(results),next_id=start))
                results.append(cohort(url,rows[start:start+a.bs],d/f'cohort-{start:02}',max_tokens=max_tokens))
                print(json.dumps(dict(method=method,bs=a.bs,ids=results[-1]['ids'],tokens=results[-1]['output_tokens'],decode_tps=results[-1]['decode_tokens_per_second'])),flush=True)
            valid=all(x['valid_pure_decode'] for x in results)
            summary=dict(method=method,complete=True,valid_pure_decode=valid,
                         decode_tokens=sum(x['decode_tokens'] for x in results),decode_seconds=sum(x['decode_seconds'] for x in results),
                         samples=len(rows),output_tokens=sum(sum(x['output_tokens']) for x in results),cohorts=results)
            summary['decode_tokens_per_second']=summary['decode_tokens']/summary['decode_seconds'] if valid else None
            stop(server);server=None;time.sleep(2)
            decode_lines=[line for line in (d/'server.log').read_text().splitlines() if 'Decode batch,' in line]
            assert decode_lines and all('cuda graph: True' in line for line in decode_lines), 'Decode graph usage not verified'
            summary['cuda_graph_verified']=True
            summary['decode_log_lines']=len(decode_lines)
            save(d/'summary.json',summary)
        save(root/'state.json',dict(status='complete'))
    except BaseException as exc:
        save(root/'state.json',dict(status='failed',error=str(exc)));raise
    finally:stop(server)

if __name__=='__main__':main()
