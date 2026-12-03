"""Own an entire eight-GPU run, including producer lifetime and cleanup."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time

from producer_pool import atomic_json


def idle_snapshot():
    raw = subprocess.check_output(['nvidia-smi','--query-gpu=index,name,uuid,memory.used',
                                   '--format=csv,noheader,nounits'], text=True)
    rows = [line.split(',') for line in raw.strip().splitlines()]
    if len(rows) != 8 or any('A100' not in row[1] or int(row[3].strip()) != 0 for row in rows):
        raise RuntimeError(f'Expected whole idle eight-A100 node, got:\n{raw}')
    apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name',
                                   '--format=csv,noheader'],text=True)
    if apps.strip():
        raise RuntimeError(f'Compute process still active: {apps}')
    return {'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'hostname':socket.gethostname(), 'gpus':raw, 'compute_processes':apps,
            'memory':subprocess.check_output(['free','-h'],text=True),
            'disk':subprocess.check_output(['df','-h','/homes/ruoxi07','/dev/shm'],text=True),
            'ports':subprocess.check_output(['ss','-ltnp'],text=True)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['raven','huginn','inkling'], required=True)
    p.add_argument('--mode', choices=['smoke','full'], required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--target-python', required=True)
    p.add_argument('--reference', type=Path, required=True)
    p.add_argument('--data', type=Path)
    p.add_argument('--gate-evidence', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--smoke-steps', type=int, default=3)
    p.add_argument('--smoke-length', type=int, default=3072)
    p.add_argument('--checkpoint-every', type=int, default=2000)
    a = p.parse_args()
    logs = a.output.with_name(a.output.name+'.launcher')
    logs.mkdir(parents=True, exist_ok=False)
    atomic_json(logs/'before.json',idle_snapshot())
    if a.output.exists() and a.resume is None:
        raise FileExistsError('Use a fresh output directory for the new schedule')
    env = dict(os.environ, PYTHONPATH=f'{a.repo}/python:/homes/ruoxi07/repo/SpecForge',
               OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
    env.pop('PYTORCH_NO_CUDA_MEMORY_CACHING',None)
    pool = a.kind in ('huginn','inkling')
    world, batch = (3,2) if pool else (8,1)
    code = Path(__file__).resolve().parent
    command = [sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node',str(world),
               str(code/'train_full_dflash.py'),'--kind',a.kind,'--mode',a.mode,
               '--repo',str(a.repo),'--output',str(a.output),'--model',str(a.model),
               '--config',str(a.config),'--target-python',a.target_python,'--reference',str(a.reference),
               '--budget-profile','ouro-aligned','--max-steps','10000','--accumulation','1',
               '--batch-size',str(batch),'--topology','disaggregated' if pool else 'colocated',
               '--smoke-steps',str(a.smoke_steps),'--smoke-length',str(a.smoke_length),
               '--checkpoint-every',str(a.checkpoint_every),'--validate-every','2000',
               '--validation-subset','256']
    for name in ('data','gate_evidence','resume'):
        value = getattr(a,name)
        if value is not None:
            command += ['--'+name.replace('_','-'),str(value)]
    workers, handles, trainer = [], [], None
    scratch = tempfile.TemporaryDirectory(prefix='dflash-pool-',dir='/dev/shm') if pool else None
    root = Path(scratch.name) if scratch else None
    def interrupted(signum, frame):
        raise InterruptedError(f'Controller received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    signal.signal(signal.SIGINT,interrupted)
    result = 1
    try:
        if pool:
            config = json.loads(a.config.read_text())
            atomic_json(root/'pool.json',{'producers':5,'taps':config['dflash_config']['target_layer_ids'],
                                         'max_training_requests':12,'trainer_world_size':3})
            for i in range(5):
                handle = (logs/f'producer-{i}.log').open('w'); handles.append(handle)
                worker_command = [sys.executable,'-u',str(code/'producer_pool.py'),'--root',str(root),
                    '--worker',str(i),'--gpu',str(i),'--kind',a.kind,'--model',str(a.model),
                    '--target-python',a.target_python,'--repo',str(a.repo),'--log',str(logs/f'target-{i}.log')]
                workers.append(subprocess.Popen(worker_command,env=dict(env,CUDA_VISIBLE_DEVICES=str(i)),
                    stdout=handle,stderr=subprocess.STDOUT,start_new_session=True))
            deadline = time.monotonic()+1800
            while len(list(root.glob('ready-*.json'))) != 5:
                if any(w.poll() is not None for w in workers):
                    raise RuntimeError(f'Producer failed at startup; inspect {logs}')
                if time.monotonic()>deadline:
                    raise TimeoutError('Producers failed to become ready in 30 minutes')
                time.sleep(1)
            atomic_json(logs/'producers.json',[json.loads((root/f'ready-{i}.json').read_text()) for i in range(5)])
            command += ['--pool-dir',str(root)]
        env['CUDA_VISIBLE_DEVICES'] = '5,6,7' if pool else '0,1,2,3,4,5,6,7'
        atomic_json(logs/'launch.json',{'command':command,'trainer_gpus':env['CUDA_VISIBLE_DEVICES'],
                    'producer_pids':[w.pid for w in workers],'pool':str(root) if root else None,
                    'sglang_sha':subprocess.check_output(['git','-C',str(a.repo),'rev-parse','HEAD'],text=True).strip()})
        trainer = subprocess.Popen(command,env=env,start_new_session=True)
        while trainer.poll() is None:
            if any(w.poll() is not None for w in workers):
                raise RuntimeError(f'Producer exited during training; inspect {logs}')
            time.sleep(1)
        result = trainer.returncode
        if result:
            raise RuntimeError(f'Trainer exited with code {result}')
    finally:
        if trainer is not None and trainer.poll() is None:
            os.killpg(trainer.pid,signal.SIGTERM)
            try: trainer.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(trainer.pid,signal.SIGKILL); trainer.wait()
        if root is not None:
            (root/'STOP').touch()
        deadline = time.monotonic()+90
        while any(w.poll() is None for w in workers) and time.monotonic()<deadline:
            time.sleep(.5)
        for w in workers:
            if w.poll() is None:
                os.killpg(w.pid,signal.SIGTERM)
                try:w.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(w.pid,signal.SIGKILL);w.wait()
        for handle in handles: handle.close()
        if scratch is not None:scratch.cleanup()
        atomic_json(logs/'exit.json',{'trainer_returncode':result,
                    'time_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
    # Wait only for our own just-ended CUDA contexts; never reset a device.
    for attempt in range(24):
        try:
            atomic_json(logs/'after.json',idle_snapshot())
            return
        except RuntimeError:
            if attempt == 23:raise
            time.sleep(5)


if __name__ == '__main__':
    main()
