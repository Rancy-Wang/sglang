"""Read-only accounting around the unmodified official LoopCache adapter.

Installed before spawn imports so each TP child sees the same wrappers. No
additional device reads/synchronizations: advance already returns Python IDs.
"""
import json
import runpy
import time

from loopcache_sglang.decoder import _Batch

_init = _Batch.__init__
_advance = _Batch.advance
_remove = _Batch.remove
_reuse = _Batch.reuse


def reset_metrics(self):
    self.audit = dict(rids=list(self.rids), calls=0, emitted=0, active_cycles=0,
                      wall_seconds=0.0, first_capture_seconds=0.0,
                      method=self.shape[0], batch=len(self.rids), capacity=self.shape[-1],
                      width=getattr(self.engine,'width',None), cycles_per_call=getattr(self,'cycles',0),
                      graph_enabled=self.capture, graph_calls=0)


def init(self,*args,**kwargs):
    _init(self,*args,**kwargs)
    reset_metrics(self)


def reuse(self,*args,**kwargs):
    result=_reuse(self,*args,**kwargs)
    reset_metrics(self)
    return result


def advance(self):
    initial=self.capture and self.graph is None
    start=time.perf_counter()
    result=_advance(self)
    elapsed=time.perf_counter()-start
    m=self.audit
    m['calls']+=1
    m['emitted']+=sum(map(len,result.values()))
    m['active_cycles']+=len(self.active)*getattr(self,'cycles',0)
    m['graph_calls']+=int(self.graph is not None)
    if initial:
        m['first_capture_seconds']+=elapsed
    else:
        m['wall_seconds']+=elapsed
    return result


def remove(self,rid):
    result=_remove(self,rid)
    if not self.active:
        m=self.audit
        m['gamma_emitted_per_active_cycle']=m['emitted']/m['active_cycles'] if m['active_cycles'] else None
        m['acceptance_note']='gamma measures verified outputs per active cycle; not draft accepted/tested probability'
        m['tp_rank']=getattr(getattr(self.model,'tp_group',None),'rank_in_group',None)
        print('LOOPCACHE_ACCOUNTING '+json.dumps(m),flush=True)
    return result

_Batch.__init__=init
_Batch.reuse=reuse
_Batch.advance=advance
_Batch.remove=remove

if __name__=='__main__':
    runpy.run_module('loopcache_sglang.launch_server',run_name='__main__')
