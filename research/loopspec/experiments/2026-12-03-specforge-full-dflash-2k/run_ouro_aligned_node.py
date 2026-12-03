"""Durable node relay: approved training, audited export, same-card benchmarks."""
import argparse
import datetime
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

from producer_pool import atomic_json

MODELS = {'raven':'Raven-Llama-3.2','huginn':'Huginn-3.5B','inkling':'Inkling-2-Mini','ouro':'Ouro-2.6B-Thinking'}
SGLANG_PYTHON = '/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin/python'
INKLING_PYTHON = '/homes/ruoxi07/experiments/inkling2-lcs-20261203/venv/bin/python'


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--node',choices=['a10','a12'],required=True)
    p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gate-dir',type=Path,required=True)
    a=p.parse_args()
    if socket.gethostname().split('.')[0]!=a.node:
        raise ValueError('Node relay launched on wrong host')
    code=Path(__file__).resolve().parent
    state_dir=a.root/f'ouro-aligned-{a.node}-relay'
    state_dir.mkdir(exist_ok=False)
    state={'host':socket.gethostname(),'events':[],'complete':False}
    def save(event):
        state['events'].append({'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),**event})
        atomic_json(state_dir/'state.json',state)
        print(json.dumps(state['events'][-1]),flush=True)
    def run(label,command):
        save({'event':'launch','label':label,'command':command})
        with (state_dir/(label+'.log')).open('w') as f:
            result=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT)
        save({'event':'exit','label':label,'returncode':result.returncode})
        return result.returncode==0
    kinds=['raven','inkling'] if a.node=='a10' else ['huginn']
    successful=[]
    # Run the next model immediately after CUDA release, before CPU export work.
    for kind in kinds:
        output=a.root/f'ouro-aligned-{kind}-{a.node}'
        reference={'raven':'round2/raven/native.pt','huginn':'round3/huginn/native.pt',
                   'inkling':'round9-a12/inkling-native/native.pt'}[kind]
        command=[sys.executable,str(code/'launch_ouro_aligned.py'),'--mode','full','--kind',kind,
                 '--repo',str(a.repo),'--output',str(output),'--model',f'/homes/ruoxi07/models/{MODELS[kind]}',
                 '--config',str(code/'configs'/f'{kind}.json'),'--data',str(a.root/f'data-{kind}-v1'),
                 '--gate-evidence',str(a.gate_dir/f'{kind}-full-gates.json'),
                 '--target-python',INKLING_PYTHON if kind=='inkling' else SGLANG_PYTHON,
                 '--reference',str(a.root/reference)]
        if not run('train-'+kind,command):
            save({'event':'training_failed','kind':kind,'note':'Preserved all outputs; no automatic source edits or destructive restart.'})
            return
        successful.append(kind)
    exported=[]
    for kind in successful:
        output=a.root/f'ouro-aligned-{kind}-{a.node}'
        if not run('assess-'+kind,[sys.executable,str(code/'assess_convergence.py'),'--run',str(output)]):continue
        command=[sys.executable,str(code/'export_full_dflash.py'),'--run',str(output),
                 '--checkpoint',str(output/'checkpoint-00010000'),'--data',str(a.root/f'data-{kind}-v1'),
                 '--output',f'/homes/ruoxi07/models/{MODELS[kind]}-DFlash',
                 '--convergence-report',str(output/'convergence-report.json')]
        if run('export-'+kind,command):exported.append(kind)
    for kind in (['ouro'] if a.node=='a10' else [])+exported:
        output=a.root/f'final-{a.node}-gpu0'
        if kind=='inkling':
            command=[INKLING_PYTHON,str(code/'bench_inkling_dflash_2k.py'),'--gpu','0',
                     '--draft',f'/homes/ruoxi07/models/{MODELS[kind]}-DFlash','--output',str(output/'inkling'),
                     '--batches','1','2','4','8','16','--gen-len','128','--repeats','2']
        else:
            command=[SGLANG_PYTHON,str(code/'bench_dflash_2k.py'),'--repo',str(a.repo),
                     '--model',f'/homes/ruoxi07/models/{MODELS[kind]}','--model-kind',kind,
                     '--draft-model',f'/homes/ruoxi07/models/{MODELS[kind]}-DFlash',
                     '--fixture',f'/homes/ruoxi07/lcs-lcsh-20261202/e38/{kind}-reference-fixture.json',
                     '--output',str(output),'--cache-dir',str(a.root/f'final-cache-{a.node}'),
                     '--gpu','0','--port','31917','--python',SGLANG_PYTHON,'--methods','ar','dflash',
                     '--batches','1','2','4','8','16','--length','2048','--gen-len','128','--repeats','2']
        run('benchmark-'+kind,command)
    # A zero driver exit only means its failure ledger was written. A separate
    # audit must inspect each status/parity row before claiming task completion.
    save({'event':'relay_finished','trained':successful,'exported':exported,
          'note':'Per-cell result, convergence and parity audit still required.'})


if __name__=='__main__':main()
