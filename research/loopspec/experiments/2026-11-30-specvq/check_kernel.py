"""Independent dense reconstruction oracle for mixed depth, INT4 and >32K."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS
import torch
from sglang.kernels.ops.loopvq.specvq import attention, write


def build(length, residual):
    h, lb, n = 2, 2, length + 16
    pool = NS(head_num=h, head_dim=128, base_layers=lb, logical_size=n,
              quant_size=n+1, hp_size=n+1, residual_bits=residual,
              hp_prefix_tokens=64, hp_recent_tokens=256)
    pool.hp_map = torch.arange(n+1, device='cuda', dtype=torch.int64)
    for kind in ('k', 'v'):
        setattr(pool, 'hp_'+kind, torch.randn(4*lb,n+1,h,128,device='cuda',dtype=torch.bfloat16)*0.2)
        book = torch.randn(4*lb,h,32,256,4,device='cuda',dtype=torch.float16)*0.2
        setattr(pool, kind+'_book', NS(cb16=book.to(torch.bfloat16) if residual else book))
        setattr(pool, kind+'_indices', torch.randint(0,256,(lb,n+1,h,32),device='cuda',dtype=torch.uint8))
        if residual:
            setattr(pool, kind+'_residual', torch.randint(0,256,(4*lb,n+1,h,64),device='cuda',dtype=torch.uint8))
            setattr(pool, kind+'_residual_scale', torch.rand(4*lb,n+1,h,4,device='cuda',dtype=torch.float16)*0.02)
    return pool


def reference(q,pool,layer,length,rope):
    n,h=length,pool.head_num
    pos=torch.arange(n,device='cuda'); d=torch.arange(128,device='cuda')
    head=torch.arange(h,device='cuda')
    quant=(pos>=64)&(pos<max(64,(n-1-256)//8*8))
    outputs=[]
    for depth in range(4):
        tensors=[]
        for kind in ('k','v'):
            codes=getattr(pool,kind+'_indices')[layer,1:n+1]
            table=getattr(pool,kind+'_book').cb16[depth*pool.base_layers+layer]
            center=table[head[None,:,None],d[None,None,:]//4,codes.repeat_interleave(4,-1).long(),d[None,None,:]%4].bfloat16()
            if pool.residual_bits:
                packed=getattr(pool,kind+'_residual')[depth*pool.base_layers+layer,1:n+1].long().repeat_interleave(2,-1)
                z=(packed >> ((d%2)*4))&15
                z=torch.where(z>=8,z-16,z)
                scale=getattr(pool,kind+'_residual_scale')[depth*pool.base_layers+layer,1:n+1].repeat_interleave(32,-1).float()
                center=(center.float()+z*scale).bfloat16()
            raw=getattr(pool,'hp_'+kind)[depth*pool.base_layers+layer,1:n+1]
            tensors.append(torch.where(quant[:,None,None],center,raw))
        k,v=tensors
        cos=rope[:n,:64].repeat(1,2)[:,None,:]
        sin=rope[:n,64:].repeat(1,2)[:,None,:]
        rotated=torch.cat((-k[:,:,64:],k[:,:,:64]),-1)
        k=(k*cos+rotated*sin).bfloat16()
        scores=(torch.einsum('hd,nhd->hn',q[depth].float(),k.float()).bfloat16().float()*(128**-0.5)).bfloat16().float()
        out=torch.einsum('hn,nhd->hd',scores.softmax(-1),v.float()).bfloat16()
        outputs.append(out)
    return torch.stack(outputs)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    torch.manual_seed(19); results=[]
    for residual in (0,4):
        for length in (1,320,321,328,329,2048,32769):
            pool=build(length,residual);n=pool.logical_size;h=pool.head_num
            q=torch.randn(4,h,128,device='cuda',dtype=torch.bfloat16)
            angle=torch.arange(length+1,device='cuda').float()[:,None]*torch.exp(-torch.arange(64,device='cuda').float()/8)[None,:]
            rope=torch.cat((angle.cos(),angle.sin()),1).bfloat16()
            ptr=torch.arange(5,device='cuda',dtype=torch.int32)*length
            loc=(torch.arange(1,length+1,device='cuda')[None,:]+torch.arange(4,device='cuda')[:,None]*n).flatten().int()
            expected=reference(q,pool,1,length,rope)
            # Poison/release compressed HP storage: the reader must not use it.
            boundary=max(64,(length-1-256)//8*8)
            if boundary>64:
                pool.hp_map[65:boundary+1]=0
                pool.hp_k[:,:,].nan_to_num_()  # keep ordinary rows finite
                pool.hp_k[:,0].fill_(float('nan'));pool.hp_v[:,0].fill_(float('nan'))
            got=attention(q,pool,1,ptr,loc,rope,128**-0.5)
            torch.cuda.synchronize()
            error=(got.float()-expected.float()).abs().max().item()
            assert torch.isfinite(got).all() and error<0.004, (residual,length,error)
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph): cached=attention(q,pool,1,ptr,loc,rope,128**-0.5)
            graph.replay();torch.cuda.synchronize()
            assert torch.equal(got,cached)
            # Mixed depths write to distinct HP planes, including max logical id.
            ids=torch.tensor([2,2+n,2+2*n,n+3*n],device='cuda')
            keys=torch.randn(4,h,128,device='cuda',dtype=torch.bfloat16); values=-keys
            write(keys,values,pool,1,ids)
            for depth,logical in enumerate((2,2,2,n)):
                assert torch.equal(pool.hp_k[depth*pool.base_layers+1,logical],keys[depth])
                assert torch.equal(pool.hp_v[depth*pool.base_layers+1,logical],values[depth])
            results.append(dict(residual_bits=residual,length=length,max_abs=error,graph_exact=True))
            print(results[-1],flush=True)
            del pool,graph,cached,got
    a.output.write_text(json.dumps(dict(passed=True,cases=results),indent=2)+'\n')

if __name__=='__main__':main()
