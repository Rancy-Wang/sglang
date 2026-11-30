"""Compare mixed-depth adapters against unchanged single-depth CUDA readers.

Same partitions and tensors; no altered dense arithmetic is used as the oracle.
Includes padding, logical-slot permutations, arbitrary depths, and 40K context.
"""
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sglang.kernels.ops.loopvq.specvq_attention import SpecVQAttention
from sglang.kernels.ops.loopvq.official_quant_cuda import prepare_official_quant, official_quant_attention
from sglang.kernels.ops.loopvq.official_hp import official_hp_attention
from sglang.kernels.ops.loopvq.official_reduce import official_reduce
from sglang.kernels.ops.loopvq.residual_attention_paged_cuda import prepare as prepare_residual, page_pack
from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import prepare as prepare_payload, _split_policy


def build(residual):
    h, lb, n, nq = 8, 2, 41000, 41008
    p=NS(head_num=h,head_dim=128,base_layers=lb,logical_size=n,quant_size=nq,
         hp_size=n+1,residual_bits=residual,hp_prefix_tokens=64,hp_recent_tokens=256)
    p.hp_map=torch.randperm(n,device='cuda',dtype=torch.int64)+1
    p.hp_map=torch.cat((torch.zeros(1,device='cuda',dtype=torch.int64),p.hp_map))
    for kind in ('k','v'):
        hp=torch.randn(4*lb,n+1,h,128,device='cuda',dtype=torch.bfloat16)*.2
        hp[:,0].fill_(float('nan'))
        setattr(p,'hp_'+kind,hp)
        book=torch.randn(4*lb,h,32,256,4,device='cuda',dtype=torch.float16)*.2
        setattr(p,kind+'_book',NS(cb16=book.bfloat16() if residual else book))
        idx=torch.randint(0,256,(lb,nq,h,32),device='cuda',dtype=torch.uint8)
        if residual:idx=torch.stack([page_pack(x,2) for x in idx])
        setattr(p,kind+'_indices',idx)
        if residual:
            r=torch.randint(0,256,(4*lb,nq,h,64),device='cuda',dtype=torch.uint8)
            s=torch.rand(4*lb,nq,h,4,device='cuda',dtype=torch.float16)*.02
            setattr(p,kind+'_residual',torch.stack([page_pack(x,2) for x in r]))
            setattr(p,kind+'_residual_scale',torch.stack([page_pack(x,2) for x in s]))
    return p


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();torch.manual_seed(318);records=[]
    angle=torch.arange(40960,device='cuda').float()[:,None]*torch.exp(-torch.arange(64,device='cuda').float()/8)[None,:]
    rope=torch.cat((angle.cos(),angle.sin()),1).contiguous()
    for residual in (0,4):
        p=build(residual)
        reader=SpecVQAttention(p,max_batch=64,max_context_len=40960)
        if residual:
            old=prepare_residual('cuda',layout=2,cooperative=False,max_context_len=40960)
            payload,_=prepare_payload('cuda',max_context_len=40960)
        else:prepare_official_quant(device='cuda',max_context_len=40960)
        for lengths in ([1], [320,321], [328,329,2048,0], [32769,40960,2048,329],
                        [1,320,321,328,329,2048,32769,0], [2048,329,321,0]*4, [329,321,2048,0]*16):
            b=len(lengths);depths=[(i*3+1)%4 for i in range(b)]
            # Different logical slots per row; HP mapping is also permuted.
            logical=[(torch.arange(n,device='cuda',dtype=torch.int64)+i*3)%p.logical_size+1 for i,n in enumerate(lengths)]
            encoded=[ids+d*p.logical_size if n else torch.zeros(1,device='cuda',dtype=torch.int64)
                     for ids,d,n in zip(logical,depths,lengths)]
            ptr=torch.tensor([0]+list(__import__('itertools').accumulate(max(1,n) for n in lengths)),device='cuda',dtype=torch.int32)
            loc=torch.cat(encoded)
            q=torch.randn(b,8,128,device='cuda',dtype=torch.bfloat16)
            reader.update(ptr,loc,b)
            for base in (0,1):
                got=reader.forward(q,base,ptr,loc,rope,128**-.5)
                expected=[]
                for i,(n,dep,ids) in enumerate(zip(lengths,depths,logical)):
                    plane=dep*p.base_layers+base
                    partial=torch.empty((1,8,32 if residual else 60,128),device='cuda')
                    lse=torch.full(partial.shape[:-1],-float('inf'),device='cuda')
                    if residual:
                        lo,hi=ptr[i:i+2].tolist()
                        mloc=reader.mixed[lo:hi].clone()
                        hp=mloc>=p.quant_size
                        mloc[hp]-=dep*p.base_layers*p.hp_size
                        rp=torch.tensor([0,len(mloc)],device='cuda',dtype=torch.int32)
                        use_payload=reader.payload and 4<=b<=16
                        # Host row-by-row oracle uses the original batch policy.
                        target=(_split_policy(b,min(32,math.ceil(n/1024))) if use_payload else
                                max(1,math.ceil(2*reader.sm_count/(b*8))))
                        (payload if use_payload else old).residual_cuda(q[i:i+1],p.k_indices[base],p.v_indices[base],
                            p.k_book.cb16[plane],p.v_book.cb16[plane],p.k_residual[plane],p.v_residual[plane],
                            p.k_residual_scale[plane],p.v_residual_scale[plane],p.hp_k[plane],p.hp_v[plane],
                            rp,mloc,rope,partial,lse,p.quant_size,128**-.5,target)
                    else:
                        qa,qz=reader.qptr[i:i+2].tolist();ha,hz=reader.hptr[i:i+2].tolist()
                        qp=torch.tensor([0,qz-qa],device='cuda',dtype=torch.int32)
                        hp=torch.tensor([0,hz-ha],device='cuda',dtype=torch.int32)
                        official_quant_attention(q[i:i+1],p.k_indices[base],p.k_book.cb16[plane],
                            p.v_indices[base],p.v_book.cb16[plane],qp,reader.qloc[qa:qz],reader.qsplits[i:i+1],
                            partial[:,:,12:],lse[:,:,12:],rope,128**-.5,pos_offset=64)
                        official_hp_attention(q[i:i+1],p.hp_k[plane],p.hp_v[plane],rope,reader.full[i:i+1],
                            partial[:,:,:12],lse[:,:,:12],hp,reader.hloc[ha:hz]-dep*p.base_layers*p.hp_size,
                            reader.hsplits[i:i+1],sm_scale=128**-.5,prefix_tokens=64)
                    expected.append(official_reduce(partial,lse,torch.empty_like(q[i:i+1])))
                expected=torch.cat(expected)
                error=(got.float()-expected.float()).abs().max().item()
                assert torch.isfinite(got).all() and torch.equal(got,expected),(residual,lengths,base,error)
                # Capture metadata at base0 and reuse at base1, as real core graphs do.
                reader.forward(q,0,ptr,loc,rope,128**-.5)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    reader.forward(q,0,ptr,loc,rope,128**-.5)
                    replay=reader.forward(q,base,ptr,loc,rope,128**-.5)
                graph.replay();torch.cuda.synchronize()
                assert torch.equal(replay,expected),(residual,lengths,base,'graph')
                record=dict(residual_bits=residual,batch=b,lengths=lengths,base=base,max_abs=error,exact=True,graph_exact=True)
                print(json.dumps(record),flush=True);records.append(record)
                del graph,replay
        del reader,p
        torch.cuda.empty_cache()
    a.output.write_text(json.dumps(dict(passed=True,cases=records),indent=2)+'\n')

if __name__=='__main__':main()
