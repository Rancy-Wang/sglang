"""Independent FP32 attention, delayed publication, and rejection-law checks."""
import argparse
import importlib.util
import json
from pathlib import Path
import torch
import triton
import triton.language as tl

REPO = Path(__file__).resolve().parents[4]

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, REPO / path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def sampling():
    m = module('lcs_sampling', 'python/sglang/srt/speculative/lcs_v2/sampling.py')
    torch.manual_seed(817)
    n = 200000
    results = []
    for p, q in [([.5,.5,0],[.8,.2,0]), ([.5,.5,0],[.2,.8,0]),
                 ([0,1,0],[1,0,0]), ([.1,.2,.7],[.1,.2,.7]),
                 ([.1,.2,.7],[.7,.3,0])]:
        p, q = torch.tensor(p).expand(n,-1), torch.tensor(q).expand(n,-1)
        proposed = m.draw(q, torch.rand(n))
        _, output = m.reject_sample(p,q,proposed,torch.rand(n),torch.rand(n))
        empirical = torch.bincount(output,minlength=3) / n
        error = (empirical-p[0]).abs().max().item()
        assert error < .005, (p[0],q[0],empirical)
        results.append(error)
    # Forced first/middle/last rejection and all accepted, variable widths.
    tokens = torch.tensor([[0,1,2,3]] * 8)
    width = torch.tensor([1,2,3,4,4,4,4,2])
    pred = torch.tensor([[2,2,2,2],[1,3,0,0],[1,2,3,0],[1,2,3,0],
                         [2,2,3,0],[1,3,3,0],[1,2,0,0],[3,0,0,0]])
    p = torch.nn.functional.one_hot(pred,4).float()
    q = torch.nn.functional.one_hot(tokens[:,1:],4).float()
    out,count,reject = m.verify_block(p,q,tokens,width,torch.rand(8,4,2))
    expected = [[2],[1,3],[1,2,3],[1,2,3,0],[2],[1,3],[1,2,0],[3]]
    assert [out[i,:count[i]].tolist() for i in range(8)] == expected
    assert reject.tolist() == [-1,-1,-1,-1,0,1,2,0]
    # Top-p uses transformed, normalized laws, including deterministic mode.
    probs = m.probabilities(torch.tensor([[2.,1.,0.],[2.,1.,0.]]),
                            torch.tensor([[1.],[0.]]),torch.tensor([[.7],[.7]]))
    assert torch.allclose(probs.sum(-1),torch.ones(2)) and probs[0,2] == 0
    assert probs[1].tolist() == [1.,0.,0.]
    # A rounded CDF with zero-mass final bins must not emit outside support.
    weights = torch.tensor([[.1,.2,0.]],dtype=torch.float32)
    assert m.draw(weights,torch.tensor([.99999994])).item() == 1
    from sglang.srt.sampling.sampling_params import SamplingParams, TOP_K_ALL
    from sglang.srt.speculative.lcs_v2.config import validate_request
    from types import SimpleNamespace
    for temperature,top_k in ((0,1),(1,-1)):
        params=SamplingParams(temperature=temperature,top_k=top_k,top_p=.7)
        params.normalize(None)
        validate_request(params,SimpleNamespace())
        assert params.top_k == (1 if temperature == 0 else TOP_K_ALL)
    return dict(monte_carlo_max_error=max(results),forced_blocks=8,normalized_request_params=True)


@triton.jit
def _qk_arithmetic(Q,K,A,T):
    d,n,r=tl.arange(0,128),tl.arange(0,32),tl.arange(0,16)
    q=tl.load(Q+d)
    k=tl.load(K+n[:,None]*128+d[None,:])
    ar=tl.sum((q[None,:]*k).to(tl.float32),1)
    qm=tl.load(Q+d[None,:]+tl.zeros((16,1),tl.int32))
    tc=tl.dot(qm,tl.trans(k))
    tl.store(A+n,ar)
    tl.store(T+r[:,None]*32+n[None,:],tc)


def arithmetic(device):
    torch.manual_seed(941)
    q=torch.randn(128,device=device,dtype=torch.bfloat16)
    k=torch.randn((32,128),device=device,dtype=torch.bfloat16)
    ar=torch.empty(32,device=device);tc=torch.empty((16,32),device=device)
    _qk_arithmetic[(1,)](q,k,ar,tc)
    exact=(q.float()*k.float()).sum(-1)
    rounded=(q*k).float().sum(-1)
    return dict(ar_vs_fp32=(ar-exact).abs().max().item(),
                ar_vs_rounded_products=(ar-rounded).abs().max().item(),
                tc_vs_fp32=(tc[0]-exact).abs().max().item(),
                ar_vs_tc=(ar-tc[0]).abs().max().item())


def attention(device):
    m = module('lcs_attention', 'python/sglang/srt/layers/attention/lcs_v2.py')
    torch.manual_seed(918)
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    b, h, d, capacity = 8, 8, 128, 4096
    n = b * capacity + 1
    table = torch.zeros((b+2,capacity+8),device=device,dtype=torch.int64)
    rows = torch.randperm(b,device=device) + 1
    logical = torch.randperm(n-1,device=device).view(b,capacity)+1
    table[rows,:capacity] = logical
    depth_map = torch.cat((torch.zeros(1,device=device,dtype=torch.int64),torch.randperm(n-1,device=device)+1))
    k, v = [torch.randn((n,h,d),device=device,dtype=torch.bfloat16) for _ in range(2)]
    tails = [torch.randn((b,4,h,d),device=device,dtype=torch.bfloat16) for _ in range(4)]
    lengths = torch.tensor([0,1,31,32,33,257,2048,4096],device=device,dtype=torch.int32)
    for qr in (1,4,5):
        # Noncontiguous views model MQ4+Q1 shallow-decoupling without copies.
        allq = torch.randn((b,5,h,d),device=device,dtype=torch.bfloat16)
        q = allq[:,4:] if qr == 1 else allq[:,:qr]
        allout = torch.empty_like(allq)
        out = allout[:,4:] if qr == 1 else allout[:,:qr]
        mask = torch.zeros((b,qr,8),device=device,dtype=torch.bool)
        for i in range(b):
            for j in range(qr):
                mask[i,j,:min(j+1,4)] = True
                if qr == 1 or j == 4:
                    mask[i,j,:] = False
                    mask[i,j,:i%4+1] = True
                    mask[i,j,4:4+i%4] = True
        op = m.PagedMQAttention(b,qr,h,d,capacity,device)
        def run():
            op(q,k,v,table,rows,depth_map,lengths,*tails,mask,out)
        def check():
            worst = 0.
            for i in range(b):
                ids = depth_map[table[rows[i],:int(lengths[i])]]
                for j in range(qr):
                    kt = torch.cat((k[ids],tails[0][i][mask[i,j,:4]],tails[2][i][mask[i,j,4:]]),0).float()
                    vt = torch.cat((v[ids],tails[1][i][mask[i,j,:4]],tails[3][i][mask[i,j,4:]]),0).float()
                    if len(kt):
                        scores = torch.einsum('hd,nhd->hn',q[i,j].float(),kt) * d**-.5
                        ref = torch.einsum('hn,nhd->hd',scores.softmax(-1),vt)
                    else:
                        ref = torch.zeros((h,d),device=device)
                    error = (out[i,j].float()-ref).abs().max().item()
                    worst = max(worst,error)
            assert torch.isfinite(out).all() and worst < 1.e-2, (qr,worst)
            return worst
        run()
        eager = check()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        # Empty prefix + fully masked NaN stale spec tail, after capture.
        lengths[0] = 0
        mask[0] = False
        tails[2][0].fill_(float('nan')); tails[3][0].fill_(float('nan'))
        lengths[7] = 191
        graph.replay()
        captured = check()
        tails[2][0].zero_(); tails[3][0].zero_()
        results.append(dict(q_rows=qr,eager_max_error=eager,graph_max_error=captured,splits=op.splits))
    return results


def commit(device):
    m = module('lcs_commit','python/sglang/srt/layers/attention/lcs_v2.py')
    b,layers,h,d,size = 4,3,8,128,64
    k = [torch.full((size*4+1,h,d),-7.,device=device,dtype=torch.bfloat16) for _ in range(layers)]
    v = [torch.full_like(x,-9.) for x in k]
    kp = torch.tensor([x.data_ptr() for x in k],device=device,dtype=torch.uint64)
    vp = torch.tensor([x.data_ptr() for x in v],device=device,dtype=torch.uint64)
    vk,vv = [torch.randn((4,layers,b,4,h,d),device=device,dtype=torch.bfloat16) for _ in range(2)]
    maps = torch.arange(size+1,device=device)[None,:] + size*torch.arange(4,device=device)[:,None]
    maps[:,0] = 0
    slots = (torch.randperm(size,device=device)[:b*4]+1).view(b,4)
    counts = torch.arange(1,5,device=device)
    table = torch.zeros((b,32),device=device,dtype=torch.int64)
    rows = torch.tensor([3,1,2,0],device=device)
    lengths = torch.tensor([3,6,4,8],device=device)
    def run():
        m.commit_verified_tail(kp,vp,vk,vv,slots,counts,maps,table,rows,lengths)
    def check():
        offset=0
        expected=torch.zeros_like(table)
        for i,n in enumerate(counts.tolist()):
            dest=slots.flatten()[offset:offset+n]
            expected[rows[i],lengths[i]:lengths[i]+n]=dest
            for ut in range(4):
                for l in range(layers):
                    for t in range(n):
                        p=maps[ut,dest[t]]
                        assert torch.equal(k[l][p],vk[ut,l,i,t])
                        assert torch.equal(v[l][p],vv[ut,l,i,t])
            offset+=n
        assert torch.equal(table,expected)
        unused=maps[:,slots.flatten()[offset:]].flatten()
        assert all((layer[unused]==-7).all() for layer in k)
        assert all((layer[unused]==-9).all() for layer in v)
    run();check()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph):run()
    torch.cuda.current_stream().wait_stream(stream)
    for layer in k:layer.fill_(-7)
    for layer in v:layer.fill_(-9)
    table.zero_()
    counts.copy_(torch.tensor([4,0,2,1],device=device))
    vk[:,:,1].fill_(float('nan'));vv[:,:,1].fill_(float('nan'))
    graph.replay();check()
    return dict(requests=b,depths=4,layers=layers,compact=True,
                graph_count_mutation=True,passed=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = dict(sampling=sampling())
    if args.cuda:
        result.update(arithmetic=arithmetic('cuda'),attention=attention('cuda'),commit=commit('cuda'))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
