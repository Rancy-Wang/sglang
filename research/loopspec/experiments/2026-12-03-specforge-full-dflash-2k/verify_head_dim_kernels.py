"""GPU regression: padded head dimensions, skipped KV rows and both RoPE layouts."""
import argparse
import json
from pathlib import Path
import torch
from sglang.srt.speculative.dflash_utils import table_qk_norm_rope_
from sglang.kernels.ops.speculative.dspark.fused_kv_write import fused_kv_norm_rope_write


def reference(x, w, table, pos, eps, neox):
    z = x.float()
    z = (z * torch.rsqrt(z.square().mean(-1,keepdim=True)+eps) * w.float()).bfloat16().float()
    cos,sin = table[pos].float().chunk(2,-1)
    cos,sin = cos[:,None,:],sin[:,None,:]
    out = torch.empty_like(z)
    if neox:
        a,b = z.chunk(2,-1)
        out = torch.cat((a*cos-b*sin,b*cos+a*sin),-1)
    else:
        a,b = z[...,::2],z[...,1::2]
        out[...,::2],out[...,1::2] = a*cos-b*sin,b*cos+a*sin
    return out.bfloat16()


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    torch.manual_seed(27);results=[]
    for d,nq,nk in [(64,32,8),(96,55,55),(128,24,8)]:
        t,l,capacity=5,2,11
        pos=torch.tensor([0,1,5,2048,4095],device='cuda',dtype=torch.int64)
        angle=torch.randn(4096,d//2,device='cuda')
        table=torch.cat((angle.cos(),angle.sin()),-1).bfloat16()
        qweight=torch.randn(d,device='cuda').bfloat16();kweight=torch.randn(d,device='cuda').bfloat16()
        backing=torch.randn(t,(nq+2*nk)*d+13,device='cuda').bfloat16()
        original=backing.clone();qkv=backing[:,:-13]
        qref=reference(original[:,:nq*d].reshape(t,nq,d),qweight,table,pos,1e-6,True)
        kref=reference(original[:,nq*d:(nq+nk)*d].reshape(t,nk,d),kweight,table,pos,1e-6,True)
        table_qk_norm_rope_(qkv,pos,qweight,kweight,table,nq,nk,d,1e-6)
        torch.testing.assert_close(qkv[:,:nq*d].reshape_as(qref),qref,rtol=.016,atol=.0625)
        torch.testing.assert_close(qkv[:,nq*d:(nq+nk)*d].reshape_as(kref),kref,rtol=.016,atol=.0625)
        assert torch.equal(backing[:,(nq+nk)*d:],original[:,(nq+nk)*d:]),'V or trailing storage changed'
        for neox in (True,False):
            kv=torch.randn(t,l,2*nk*d,device='cuda').bfloat16()
            weights=torch.randn(l,d,device='cuda').bfloat16()
            kbuf=[torch.full((capacity,nk,d),7,device='cuda',dtype=torch.bfloat16) for _ in range(l)]
            vbuf=[torch.full_like(k,9) for k in kbuf]
            meta=torch.tensor([[k.data_ptr(),v.data_ptr(),k.stride(0),v.stride(0)] for k,v in zip(kbuf,vbuf)],device='cuda',dtype=torch.int64)
            locs=torch.tensor([2,-1,4,6,8],device='cuda',dtype=torch.int64)
            # Commit the first three rows only; second row is explicitly invalid.
            commit=torch.tensor([3],device='cuda',dtype=torch.int32)
            fused_kv_norm_rope_write(kv,meta,weights,table,pos,locs,l,nk*d,d,1e-6,
                commit_lens=commit,locs_row_width=t,is_neox_style=neox)
            for i in range(l):
                gold=reference(kv[:,i,:nk*d].reshape(t,nk,d),weights[i],table,pos,1e-6,neox)
                torch.testing.assert_close(kbuf[i][[2,4]],gold[[0,2]],rtol=.016,atol=.0625)
                assert torch.equal(vbuf[i][[2,4]],kv[[0,2],i,nk*d:].reshape(2,nk,d))
                untouched=[j for j in range(capacity) if j not in (2,4)]
                assert bool((kbuf[i][untouched]==7).all()) and bool((vbuf[i][untouched]==9).all())
            results.append({'head_dim':d,'neox':neox,'passed':True,'invalid_and_uncommitted_rows_untouched':True})
    torch.cuda.synchronize()
    a.output.write_text(json.dumps({'passed':True,'torch':torch.__version__,'tests':results},indent=2)+'\n')
    print(a.output.read_text())


if __name__=='__main__':main()
