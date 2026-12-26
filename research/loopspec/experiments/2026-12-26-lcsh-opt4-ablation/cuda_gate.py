"""Isolated CUDA distribution checks before serving the first AR group."""

import torch
from sglang.srt.speculative.floodgates.sampling import target_nucleus
from sglang.srt.speculative.lcs_utils import (
    draw,
    probabilities,
    reject_sample,
    verify_block,
)

assert torch.cuda.device_count() == 1
print(torch.__version__, torch.cuda.get_device_properties(0), flush=True)
torch.manual_seed(146)
for v in (49152, 131072):
    for w in (7, 8):
        for b in (1, 8, 16):
            scores = torch.randn(b, w + 1, v, device="cuda")
            scores[0, 0] = 0
            scores[0, 1] = torch.arange(v, device="cuda") % 16
            p = torch.full((b, 1, 1), 0.7, device="cuda")
            t = torch.ones_like(p)
            unpadded = probabilities(scores[:, :w], t, p)
            got = probabilities(scores[:, :w], t, p, restore_append=True)
            expected = target_nucleus(scores)[:, :w]
            for name, result in (("sliced",unpadded),("restored",got)):
                print(name,v,w,b,"different",int((result!=expected).sum()),
                      "support",int(((result>0)!=(expected>0)).sum()),
                      "max",float((result-expected).abs().max()),flush=True)
            assert torch.equal(got, expected), (v, w, b)
            q = probabilities(scores[:, -1:], t, p, draft=True)
            assert torch.isfinite(q).all() and (q >= 0).all()
            torch.testing.assert_close(
                q.sum(-1), torch.ones_like(q[..., 0]), atol=2e-5, rtol=0
            )
n = 150000
p = torch.tensor([0.31, 0.19, 0.50], device="cuda").expand(n, -1)
q = torch.tensor([0.15, 0.84, 0.01], device="cuda").expand(n, -1)
token = draw(q)
u = torch.rand(n, 2, 2, device="cuda")
ok, out = reject_sample(p, q, token, u[:, 0, 0], u[:, 0, 1])
assert abs(ok.float().mean() - torch.minimum(p[0], q[0]).sum()) < 0.006
ids, counts, rejected = verify_block(
    p[:, None, :].expand(-1, 2, -1),
    q[:, None, :],
    torch.stack([token, token], 1),
    torch.full_like(token, 2),
    u,
)
assert torch.equal(counts == 2, ok) and torch.equal(rejected == -1, ok)
for result in (ids[:, 0], out):
    freq = torch.bincount(result, minlength=3) / n
    torch.testing.assert_close(freq, p[0], atol=0.006, rtol=0)
    print("observed", freq.tolist(), flush=True)
print("CUDA nucleus, proposal and rejection gates passed", flush=True)
