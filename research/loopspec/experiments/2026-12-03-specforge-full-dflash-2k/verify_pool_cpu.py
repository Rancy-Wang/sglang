"""Exercise actual queue client with out-of-order synthetic CPU producers."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import time

import torch
from producer_pool import PoolTargetEngine, atomic_json
from specforge.lr_scheduler import CosineAnnealingWarmupLR


def main():
    with tempfile.TemporaryDirectory(prefix='dflash-queue-cpu-',dir='/dev/shm') as directory:
        root=Path(directory)
        atomic_json(root/'pool.json',{'producers':2,'taps':[1,2,3,4,5]})
        for i in range(2):atomic_json(root/f'ready-{i}.json',{'ready':True})
        client=PoolTargetEngine(root,0,[1,2,3,4,5])
        ids=torch.tensor([[3,4,5],[6,7,0]])
        attention=torch.tensor([[1,1,1],[1,1,0]])
        def producer(index):
            deadline=time.monotonic()+30
            while time.monotonic()<deadline:
                for p in root.glob('*.job'):
                    claimed=p.with_suffix(f'.claimed-{index}')
                    try:p.rename(claimed)
                    except FileNotFoundError:continue
                    request=json.loads(claimed.read_text());token=request['id']
                    row=torch.tensor(request['input_ids'],dtype=torch.bfloat16)
                    time.sleep(.1 if row[0]==3 else .01)
                    value=row[None,:,None].expand(1,len(row),10).clone()
                    torch.save({'features':value},root/(token+'.partial'))
                    os.replace(root/(token+'.partial'),root/(token+'.pt'))
                    atomic_json(root/(token+'.ready'),{'id':token,'ok':True})
                    claimed.unlink();return
                time.sleep(.001)
            raise TimeoutError('CPU producer received no job')
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures=[executor.submit(producer,i) for i in range(2)]
            result=client.generate_dflash_data(ids,attention,attention).hidden_states
            for f in futures:f.result()
        expected=ids.to(torch.bfloat16)[:,:,None].expand(2,3,10).clone()
        assert torch.equal(result,expected)
        assert not list(root.glob('*.job')) and not list(root.glob('*.pt'))
    parameter=torch.nn.Parameter(torch.ones(1))
    optimizer=torch.optim.SGD([parameter],lr=6e-4)
    schedule=CosineAnnealingWarmupLR(optimizer,total_steps=10000,warmup_steps=400)
    rates=[]
    for step in range(10000):
        rates.append(optimizer.param_groups[0]['lr'])
        optimizer.step();schedule.step()
    assert abs(max(rates)-6e-4)<1e-12
    assert abs(optimizer.param_groups[0]['lr'])<1e-12
    assert max(range(len(rates)),key=rates.__getitem__) in (399,400)
    print(json.dumps({'queue_BF16_exact':True,'out_of_order_responses_ordered':True,
                      'remaining_payloads':0,'schedule_steps':10000,'warmup_steps':400,
                      'peak_lr':max(rates),'final_lr':optimizer.param_groups[0]['lr']}))


if __name__=='__main__':main()
