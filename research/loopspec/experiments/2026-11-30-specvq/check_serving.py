"""TP2 greedy AR/spec target pairs; identical checkpoint prompts and stopping."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[3]


def request(url, path, payload=None, timeout=1800):
    req=Request(url+path, data=None if payload is None else json.dumps(payload).encode(),
                headers={'Content-Type':'application/json'})
    with urlopen(req, timeout=timeout) as r:
        body=r.read()
        return json.loads(body) if body else None


def stop(server):
    if server is not None and server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try:server.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid,signal.SIGKILL);server.wait(timeout=30)


def command(a,spec):
    natural=a.graph_profile=='natural'
    sizes=['1','2','4','8','16'] if natural else ['8']
    cmd=[sys.executable,'-m','sglang.launch_server','--model-path',str(a.model),'--trust-remote-code',
         '--host','127.0.0.1','--port',str(a.port),'--tp-size','2','--dtype','bfloat16',
         '--attention-backend','triton','--sampling-backend','pytorch','--page-size','8' if natural and a.kind=='bf16' and not spec else '1',
         '--context-length','40960','--max-total-tokens','8192' if natural else '4096','--max-running-requests','16' if natural else '8',
         '--max-prefill-tokens','2048','--mem-fraction-static','.85','--disable-radix-cache',
         '--chunked-prefill-size','-1','--disable-overlap-schedule','--ouro-decode-profile','optimized',
         '--triton-attention-num-kv-splits','8' if a.kind=='bf16' else '48',
         '--cuda-graph-backend-decode','full','--cuda-graph-bs-decode',*sizes,
         '--cuda-graph-backend-prefill','disabled','--decode-log-interval','10','--random-seed','0']
    if a.fp32_head:cmd+=['--enable-fp32-lm-head']
    if a.book:cmd+=['--loopvq-codebook-dir',str(a.book),'--loopvq-prefix-tokens','64','--loopvq-recent-tokens','256']
    if a.kind=='vqplus':cmd+=['--loopvq-residual-bits','4','--loopvq-residual-codebook','global','--loopvq-residual-layout','page-head']
    if spec:cmd+=['--speculative-algorithm','LOOPSPEC','--speculative-draft-depth','1']
    return cmd


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--book',type=Path)
    ap.add_argument('--kind',choices=['bf16','vq','vqplus'],required=True)
    ap.add_argument('--gpus',required=True);ap.add_argument('--port',type=int,required=True)
    ap.add_argument('--attempt',default='r6')
    ap.add_argument('--graph-profile',choices=['fixed8','natural'],default='fixed8')
    ap.add_argument('--fp32-head',action='store_true')
    ap.add_argument('--full-reduce',action='store_true')
    ap.add_argument('--invariant-math',action='store_true')
    a=ap.parse_args();assert os.environ.get('TMUX')
    assert bool(a.book)==(a.kind!='bf16')
    root=a.root/(a.kind+'-'+a.attempt);root.mkdir(parents=True,exist_ok=False)
    source_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
    (root/'source.sha').write_text(source_sha+'\n')
    assert json.loads((a.root/'kernel-r1.json').read_text())['passed']
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
    prompt=tokenizer.apply_chat_template([{'role':'user','content':
        'Find the sum of all positive integer divisors of 2025. Explain your reasoning.'}],
        tokenize=False,add_generation_prompt=True,enable_thinking=True)
    ids=tokenizer.encode(prompt,add_special_tokens=False)
    # Preserve the complete template, add text inside the user content for a
    # second input that exercises the first compression/window boundary.
    long_prompt=tokenizer.apply_chat_template([{'role':'user','content':
        ('Please calculate carefully. '*80)+'Find the sum of all positive integer divisors of 2025.'}],
        tokenize=False,add_generation_prompt=True,enable_thinking=True)
    long_ids=tokenizer.encode(long_prompt,add_special_tokens=False)
    fixtures=[('short',[ids],64),('boundary',[long_ids],96),
              ('reuse',[long_ids],96),('uneven',[ids,long_ids],64)]
    if a.graph_profile=='natural':
        fixtures += [(f'batch{b}',[ids,long_ids]*(b//2),96) for b in (4,8,16)]
    (root/'inputs.json').write_text(json.dumps(dict(prompt=prompt,prompt_ids=ids,long_prompt=long_prompt,long_ids=long_ids)))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=a.gpus,PYTHONPATH=str(REPO/'python'),OMP_NUM_THREADS='4')
    if a.full_reduce or a.invariant_math:
        env.update(SPECVQ_GEMM_FULL_PRECISION='1',PYTHONPATH=str(HERE/'hooks')+os.pathsep+str(REPO/'python'))
    if a.invariant_math:env['SPECVQ_INVARIANT_MATH']='1'
    url=f'http://127.0.0.1:{a.port}';server=None;results={}
    try:
        for spec in (False,True):
            subprocess.run(['git','diff','--exit-code',source_sha,'HEAD','--','python'],cwd=REPO,check=True)
            name='spec' if spec else 'ar'
            # Never evict another job to make room.
            assert not subprocess.check_output(['nvidia-smi','-i',a.gpus,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                sock.bind(('127.0.0.1',a.port))
            cmd=command(a,spec);(root/(name+'-command.json')).write_text(json.dumps(cmd))
            with (root/(name+'-server.log')).open('w') as log:
                server=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            (root/(name+'-pid')).write_text(str(server.pid))
            deadline=time.monotonic()+1500
            while time.monotonic()<deadline:
                if server.poll() is not None:raise RuntimeError(f'{name} server exited {server.returncode}')
                try:request(url,'/health',timeout=3);break
                except Exception:time.sleep(3)
            else:raise TimeoutError(name+' startup')
            info=request(url,'/get_server_info');(root/(name+'-info.json')).write_text(json.dumps(info,default=str))
            results[name]={}
            for label,inputs,count in fixtures:
                data=request(url,'/generate',dict(input_ids=inputs,sampling_params=dict(temperature=0,max_new_tokens=count),return_logprob=True,logprob_start_len=-1,top_logprobs_num=5))
                (root/(name+'-'+label+'.json')).write_text(json.dumps(data))
                rows=data if isinstance(data,list) else [data]
                results[name][label]=[r.get('output_ids') or [x[1] for x in r['meta_info']['output_token_logprobs']] for r in rows]
                assert all(0<len(x)<=count for x in results[name][label])
                print(a.kind,name,label,[len(x) for x in results[name][label]],flush=True)
            stop(server);server=None
            # The terminated server's process group is ours; a subsequent GPU
            # occupant may belong to another task. The next start rechecks GPUs.
            time.sleep(2)
        comparison={}
        for label,_,_ in fixtures:
            comparison[label]=results['ar'][label]==results['spec'][label]
        result=dict(passed=all(comparison.values()),exact=comparison,results=results,
                    sha=source_sha,fp32_lm_head=a.fp32_head,full_precision_reduction=a.full_reduce,invariant_math=a.invariant_math)
        (root/'comparison.json').write_text(json.dumps(result,indent=2))
        assert result['passed'],comparison
    finally:stop(server)

if __name__=='__main__':main()
