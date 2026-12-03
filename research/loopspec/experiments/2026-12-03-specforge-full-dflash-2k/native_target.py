"""SpecForge DFlash adapter backed by the exact deployed full-depth SGLang target.

A separate interpreter isolates the target's TP globals from draft FSDP. Only
CPU BF16 bit patterns cross the boundary, through local shared-memory files.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile

import numpy as np
import torch
from specforge.inference.target_engine.dflash_target_model import DFlashTargetEngine, DFlashTargetOutput


class RavenDFlashTargetEngine(DFlashTargetEngine):
    backend = 'sglang_isolated'
    worker_name = 'target_worker.py'
    feature_semantics = 'zero-based full-depth unrolled block output before extra stage/final norm'

    def __init__(self, model_path, target_python, gpu, log_path, repo, seed=0):
        super().__init__()
        if seed != 0:
            raise ValueError('This experiment fixes position initialization seed to zero')
        self.model_path, self.target_python = str(model_path), str(target_python)
        self.gpu, self.log_path, self.repo = str(gpu), Path(log_path), Path(repo)
        self.proc = None
        self.scratch = None
        self.control = None
        self.log = None

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, torch_dtype=None, device=None, cache_dir=None, **kwargs):
        return cls(pretrained_model_name_or_path, **kwargs)

    def set_capture_layers(self, layer_ids=None):
        if self.proc is not None:
            raise RuntimeError('Capture contract cannot change on a live target')
        self.capture_layer_ids = list(layer_ids)
        self.scratch = tempfile.TemporaryDirectory(prefix='dflash-target-',dir='/dev/shm')
        parent, child = socket.socketpair()
        parent.settimeout(1800)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.gpu,
                   PYTHONPATH=str(self.repo/'python'), OMP_NUM_THREADS='4', PYTHONDONTWRITEBYTECODE='1')
        # Independent TP=1 target processes must not race for the same TCP port.
        env['SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE'] = 'file://' + self.scratch.name + '/rendezvous'
        for key in list(env):
            if (key in {'RANK','LOCAL_RANK','WORLD_SIZE','LOCAL_WORLD_SIZE','MASTER_ADDR','MASTER_PORT','GROUP_RANK','ROLE_RANK','ROLE_WORLD_SIZE'}
                    or key.startswith('TORCHELASTIC_')):
                env.pop(key)
        self.log_path.parent.mkdir(parents=True,exist_ok=True)
        self.log = self.log_path.open('w')
        cmd = [self.target_python, '-u', str(Path(__file__).with_name(self.worker_name)),
               '--fd',str(child.fileno()),'--directory',self.scratch.name,'--model',self.model_path,
               '--taps',*map(str,layer_ids)]
        self.proc = subprocess.Popen(cmd,env=env,cwd=self.repo,pass_fds=(child.fileno(),),
                                     stdout=self.log,stderr=subprocess.STDOUT)
        child.close()
        self.control = parent.makefile('rw')
        self.socket = parent
        self.provenance = self._read()
        if not self.provenance.get('ready'):
            self.close()
            raise RuntimeError(self.provenance)

    def _read(self):
        line = self.control.readline()
        if not line:
            raise RuntimeError(f'Target process exited; inspect {self.log_path}')
        return json.loads(line)

    @torch.no_grad()
    def generate_dflash_data(self, input_ids, attention_mask, loss_mask, diagnostic=False):
        if self.proc is None:
            raise RuntimeError('set_capture_layers must start target before extraction')
        sequences = []
        for ids, mask in zip(input_ids,attention_mask):
            n=int(mask.sum())
            if not bool((mask[:n] == 1).all()) or bool((mask[n:] != 0).any()):
                raise ValueError('Only right-padded rows are supported')
            sequences.append(ids[:n].tolist())
        self.control.write(json.dumps({'input_ids':sequences,'padded_length':input_ids.shape[1],
                                       'diagnostic':diagnostic})+'\n')
        self.control.flush()
        reply = self._read()
        if not reply.get('ok'):
            raise RuntimeError(reply)
        # Copy before the next request overwrites the shared file. uint16 view
        # preserves every BF16 bit, unlike a numerical uint16 conversion.
        data = np.load(Path(self.scratch.name)/'features.npy',mmap_mode='r').copy()
        hidden = torch.from_numpy(data).view(torch.bfloat16).to(input_ids.device)
        return DFlashTargetOutput(hidden,input_ids,attention_mask,loss_mask)

    def diagnostic(self):
        return torch.load(Path(self.scratch.name)/'diagnostic.pt',map_location='cpu',weights_only=True)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None and self.control:
                    self.control.write('{"close":true}\n');self.control.flush()
                self.proc.wait(timeout=60)
            except (OSError,subprocess.TimeoutExpired):
                self.proc.terminate()
                try:self.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
            finally:
                if self.control:
                    try:self.control.close()
                    except (OSError, ValueError):pass
                if hasattr(self,'socket'):self.socket.close()
                if self.log:self.log.close()
                if self.scratch:self.scratch.cleanup()
                self.proc=None


class InklingDFlashTargetEngine(RavenDFlashTargetEngine):
    backend = 'inkling_standalone_isolated'
    worker_name = 'inkling_target_worker.py'
    feature_semantics = 'logical visit inputs at 5/17/23/41; final normalized output at 48'


def verify_bridge():
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--model',required=True);p.add_argument('--target-python',required=True)
    p.add_argument('--gpu',default='0');p.add_argument('--repo',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    ref=torch.load(a.reference,map_location='cpu',weights_only=True)
    engine=RavenDFlashTargetEngine(a.model,a.target_python,a.gpu,a.output/'target.log',a.repo)
    try:
        engine.set_capture_layers(ref['taps'])
        ids=torch.tensor([ref['ids']]);mask=torch.ones_like(ids)
        output=engine.generate_dflash_data(ids,mask,mask,diagnostic=True)
        actual=engine.diagnostic()
        fields={k:bool(torch.equal(actual[k],ref[k])) for k in ['embedding','head_sample','logits']}
        features=[bool(torch.equal(f,g)) for f,g in zip(actual['features'],ref['features'])]
        transport=bool(torch.equal(output.hidden_states[0],torch.cat(ref['features'],-1)))
        # Reuse the same worker for a second request: catches stale capture/IPC.
        again=engine.generate_dflash_data(ids,mask,mask)
        repeated=bool(torch.equal(again.hidden_states,output.hidden_states))
        report={'fields_exact':fields,'features_exact':features,'transport_exact':transport,
                'second_request_exact':repeated,'provenance':engine.provenance,
                'reference':str(a.reference),'input_ids':ref['ids'],'taps':ref['taps']}
        report['passed']=all(fields.values()) and all(features) and transport and repeated
        (a.output/'report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
        return 0 if report['passed'] else 2
    finally:engine.close()


if __name__=='__main__':
    raise SystemExit(verify_bridge())
