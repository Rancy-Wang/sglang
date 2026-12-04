"""Same real token batches, A10 local versus A12 IB TCP, exact BF16 bytes."""
import argparse
import hashlib
import os
from pathlib import Path
import torch
from capture import Capture
from common import ROOT, TokenCache, collate, save, sha, require_environment
from remote_capture import RemoteCapture, identity


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint16).numpy().tobytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--base-port',type=int,default=29760)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require_environment()
    assert a.output.is_relative_to(ROOT)
    a.output.mkdir(parents=True,exist_ok=True)
    data=TokenCache(ROOT/'datasets/ouro-full-8192')
    local=remote=None
    try:
        local=Capture('0',a.output/'local-capture.log')
        remote=RemoteCapture(0,a.base_port,a.token_file)
        reports=[]
        for indices in ([0,1],[2]):
            batch=collate([data[i] for i in indices])
            left=local(batch);right=remote(batch)
            report=dict(indices=indices,sample_ids=batch['sample_ids'],shape=list(left.shape),
                        lengths=batch['attention_mask'].sum(1).tolist(),
                        local_sha256=digest(left),remote_sha256=digest(right),exact=torch.equal(left,right))
            reports.append(report);save(a.output/'remote-exact.json',dict(passed=all(r['exact'] for r in reports),batches=reports,
                local=identity(),remote=remote.provenance,transport='A12-to-A10-IB-TCP'))
            assert report['exact'],report
    finally:
        if remote:remote.close()
        if local:local.close()

if __name__=='__main__':main()
