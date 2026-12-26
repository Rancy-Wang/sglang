"""Isolated CUDA distribution checks before serving the first AR group."""

import torch
from sglang.kernels.ops.kvcache.recurrent_tail import (
    private_tail_indices,
    publish_private_tail,
)
from sglang.srt.speculative.floodgates.sampling import target_nucleus
from sglang.srt.speculative.lcs_utils import (
    draw,
    probabilities,
    reject_sample,
    verify_block,
)

assert torch.cuda.device_count() == 1
print(torch.__version__, torch.cuda.get_device_properties(0), flush=True)
def check_private_tail(w):
    b = w + 2
    owners = torch.arange(b - 1, -1, -1, dtype=torch.int32, device="cuda")
    counts = torch.arange(b, dtype=torch.int32, device="cuda").clamp_max(w)
    lengths = owners % 3 + 1
    slots = torch.arange(b * 2 * w, dtype=torch.int32, device="cuda").view(b, 2 * w) + 30
    for source in (slots[:, :w], slots[:, :w].contiguous()):
        table = torch.full((b, w + 5), -11, dtype=torch.int32, device="cuda")
        expected = table.clone()
        for i in range(b - 1):
            start = int(lengths[i])
            expected[b - 1 - i, start : start + i] = source[i, :i]
        publish_private_tail(table, owners, lengths, source, counts)
        assert torch.equal(table, expected), w

    # Test the alternate indexed attention path with noncontiguous visibility.
    table = torch.arange(b * 8, dtype=torch.int32, device="cuda").view(b, 8)
    depth_map = torch.arange(8 * 256, dtype=torch.int32, device="cuda").view(8, 256)
    depths = torch.tensor([[1, 6]] * b, device="cuda", dtype=torch.int32)
    mask = (slots[:, None, :] + depths[:, :, None]) % 3 != 0
    expected, ptr = [], [0]
    for i in range(b):
        for row, depth in enumerate((1, 6)):
            if i == b - 1:
                expected.append(0)
            else:
                prefix = table[b - 1 - i, : int(lengths[i])]
                expected.extend((prefix + 256 * depth).tolist())
                for j in range(2 * w):
                    if mask[i, row, j]:
                        d = depth if j < w else depth % 4
                        expected.append(256 * d + int(slots[i, j]))
            ptr.append(len(expected))
    indptr = torch.tensor(ptr, device="cuda", dtype=torch.int32)
    indices = torch.full((ptr[-1] + 1,), -11, device="cuda", dtype=torch.int32)
    private_tail_indices(table, owners, depth_map, depths, lengths, slots,
                         mask, indptr, indices)
    assert indices.tolist() == expected + [-11], w
    print("private tail publication and indices passed", w, flush=True)


for width in (4, 7, 8):
    check_private_tail(width)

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
