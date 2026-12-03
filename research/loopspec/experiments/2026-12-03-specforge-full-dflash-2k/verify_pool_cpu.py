"""Exercise actual queue client with out-of-order synthetic CPU producers."""
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import tempfile
import time

import torch
from producer_pool import PoolTargetEngine, atomic_json
from specforge.lr_scheduler import CosineAnnealingWarmupLR


def check_lr_curve(rates, final_lr):
    # The stock scheduler has a 1.606e-11 transition overshoot. Bound that
    # numerical discrepancy while checking every point, not just the peak.
    if len(rates) != 10000 or final_lr != 0.0:
        raise ValueError('Expected 10000 updates followed by exactly zero LR')
    expected = [6e-4*(i+1)/400 if i < 400 else
                3e-4*(1+math.cos(math.pi*(i-400)/9600)) for i in range(10000)]
    for i, (actual, wanted) in enumerate(zip(rates, expected)):
        if not math.isfinite(actual) or not math.isclose(actual, wanted, rel_tol=1e-7, abs_tol=1e-14):
            raise ValueError(f'Learning-rate curve mismatch at update {i+1}: {actual} != {wanted}')
    if not all(a < b for a,b in zip(rates[:399], rates[1:400])):
        raise ValueError('Warmup must increase for all 400 updates')
    if not all(a >= b for a,b in zip(rates[400:-1], rates[401:])):
        raise ValueError('Cosine decay must be monotone after the transition')
    if not math.isclose(rates[399],6e-4,rel_tol=0,abs_tol=1e-15) or rates[-1] <= 0:
        raise ValueError('Warmup endpoint or last positive update is incorrect')
    return max(abs(a-b) for a,b in zip(rates,expected))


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
    max_curve_error = check_lr_curve(rates, optimizer.param_groups[0]['lr'])
    # Negative controls: do not let the tolerance accept a wrong budget,
    # a wrong warmup slope, a missing decay, or a nonzero final LR.
    wrong_warmup = list(rates); wrong_warmup[199] *= .9
    for bad_rates, bad_final in ((rates[:-1],0.0), (wrong_warmup,0.0),
                                  ([6e-4]*10000,0.0), (rates,1e-12)):
        try: check_lr_curve(bad_rates,bad_final)
        except ValueError: pass
        else: raise AssertionError('Invalid learning-rate schedule accepted')
    print(json.dumps({'queue_BF16_exact':True,'out_of_order_responses_ordered':True,
                      'remaining_payloads':0,'schedule_steps':10000,'warmup_steps':400,
                      'peak_lr':max(rates),'peak_overshoot':max(rates)-6e-4,
                      'max_curve_absolute_error':max_curve_error,
                      'curve_relative_tolerance':1e-7,'curve_absolute_tolerance':1e-14,
                      'negative_controls_rejected':4,
                      'final_lr':optimizer.param_groups[0]['lr']}))


if __name__=='__main__':main()
