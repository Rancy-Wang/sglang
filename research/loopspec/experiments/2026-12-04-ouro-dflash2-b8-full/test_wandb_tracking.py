"""Pure CPU: merge validation before next step, skip replay, retain failed step."""
from wandb_tracking import PendingStep,train_metrics,val_metrics
class Run:
    def __init__(self,step=0):self.step=step;self.rows=[];self.fail=False
    def log(self,data,step):
        if self.fail:raise ConnectionError('simulated')
        self.rows.append((step,dict(data)))
r=Run();p=PendingStep(r)
p.add({'step':1,'metrics':{'train/loss':2.}})
p.add({'step':1,'metrics':{'val/loss':3.}})
p.add({'step':2,'metrics':{'train/loss':1.}});p.emit()
assert r.rows==[(1,{'train/loss':2.,'val/loss':3.}),(2,{'train/loss':1.})]
r=Run(step=0);p=PendingStep(r,remote_last=2);p.add({'step':1,'metrics':{}});p.add({'step':2,'metrics':{}});assert p.step is None
p.add({'step':3,'metrics':{'train/loss':.5}});r.fail=True
try:p.emit()
except ConnectionError:pass
else:raise AssertionError('Failure not simulated')
assert p.step==3 and p.last==2
r.fail=False;p.emit();assert r.rows==[(3,{'train/loss':.5})]
row={'metrics':{'loss':1.,'selector/recall':.7},'learning_rate':.0005,'consumed_samples':64,'step_seconds':3.,'samples_per_second':20.,'eta_seconds':3600}
assert train_metrics(row,128)['train/epoch']==.5
v=val_metrics({'full':True,'samples':1232,'metrics':{'loss':{'value':.8},'positions':{'value':[.5,.6]}}})
assert v['val/loss']==.8 and v['val/positions/position_1']==.6
print('W&B merging, replay, network-error retention and metric contracts passed')
