"""Replay one real proposal distribution and an analytic residual outside its support."""

import sys
from pathlib import Path
import torch
from common import save


def trial(p, q, n=16384):
    from sglang.srt.speculative.dflash_utils import _get_or_create_chain_verify_buffers
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )

    assert p.shape == q.shape and (p >= 0).all() and (q >= 0).all()
    assert abs(p.sum().item() - 1) < 1e-5 and abs(q.sum().item() - 1) < 1e-5
    device = p.device
    # Fixed first-slot context. Stride-zero rows share read-only distributions.
    ids = q.nonzero().flatten()
    proposal = ids[torch.multinomial(q[ids], n, replacement=True)]
    candidates = torch.stack((torch.zeros_like(proposal), proposal), 1)
    index, nxt, sibling, pred, accepted, count = _get_or_create_chain_verify_buffers(
        bs=n, draft_token_num=2, device=device
    )
    chain_speculative_sampling_triton(
        pred,
        accepted,
        count,
        candidates,
        index,
        nxt,
        sibling,
        torch.rand(n, 1, device=device),
        torch.rand(n, device=device),
        p.expand(n, 2, -1),
        q.expand(n, 1, -1),
        1.0,
        1.0,
        True,
    )
    out = pred.view(n, 2)[:, 0].long()
    ok = count == 1
    assert (out[ok] == proposal[ok]).all() and (out >= 0).all() and (out < len(p)).all()
    accepted_prob = torch.minimum(p, q)
    residual = (p - q).clamp_min(0)
    expected_accept = accepted_prob.sum()

    def check(obs, expect):
        delta = (obs.float() / n - expect).abs()
        sigma = (expect * (1 - expect).clamp_min(0) / n).sqrt()
        assert (delta <= 6 * sigma + 6 / n).all(), (delta.max(), sigma.max())
        return delta.max().item()

    observed = out.bincount(minlength=len(p))
    observed_accept = out[ok].bincount(minlength=len(p))
    reject = observed - observed_accept
    check(ok.sum(), expected_accept)
    for tok in ids:
        proposed = proposal == tok
        cond = (p[tok] / q[tok]).clamp_max(1)
        size = proposed.sum()
        assert ((proposed & ok).sum() - cond * size).abs() <= 6 * (
            size * cond * (1 - cond)
        ).sqrt() + 6
    check(observed[q == 0].sum(), p[q == 0].sum())
    return dict(
        samples=n,
        accept=ok.float().mean().item(),
        expected=expected_accept.item(),
        p_error=check(observed, p),
        accepted_error=check(observed_accept, accepted_prob),
        residual_error=check(reject, residual),
        outside=int(observed[q == 0].sum()),
    )


@torch.inference_mode()
def main(folder, source):
    from sglang.srt.models.dflash import _radix_topk, _flashinfer_top_k
    from sglang.kernels.ops.speculative.dflash import selector_walk_triton

    assert _flashinfer_top_k is not None
    torch.manual_seed(419)
    sample = torch.load(source, map_location="cuda", weights_only=True)
    p = sample["p"].float()
    q = torch.zeros_like(p).scatter_(0, sample["ids"].long(), sample["q"].float())
    assert len(p) == 131072
    assert sample["peak"] < 1.0 and (p > 0).sum() >= 2
    real = trial(p, q)
    synthetic = trial(
        torch.tensor([0.1, 0.3, 0.6] + [0.0] * 61, device="cuda"),
        torch.tensor([0.8, 0.2] + [0.0] * 62, device="cuda"),
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        x = torch.randn(14, 131072, device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        scores = torch.randn(2, 7, 32, 32, device="cuda")
        u = torch.rand(2, 7, device="cuda")
        temp = torch.ones(2, device="cuda")
        greedy = torch.tensor([True, False], device="cuda")

        def execute():
            vals, ids = _radix_topk(x, 32)
            tokens, rows = selector_walk_triton(
                candidate_ids=ids.long().view(2, 7, 32),
                scores=scores,
                uniforms=u,
                temperatures=temp,
                greedy_mask=greedy,
            )
            return vals, ids, tokens, rows

        for _ in range(3):
            eager = execute()
        assert torch.equal(eager[0], torch.topk(x, 32).values)
        assert torch.equal(x.gather(-1, eager[1].long()), eager[0])
        assert eager[1][0].unique().numel() == 32
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            replay = execute()
        for _ in range(3):
            graph.replay()
            assert all(torch.equal(a, b) for a, b in zip(eager, replay))
        torch.cuda.synchronize()
        assert (eager[3].sum(-1) - 1).abs().max() < 1e-5

        def profile(step):
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            for _ in range(200):
                step()
            end.record()
            end.synchronize()
            return start.elapsed_time(end) * 1000 / 200

        selected = eager[1].long().view(2, 7, 32)
        walk = lambda: selector_walk_triton(
            candidate_ids=selected,
            scores=scores,
            uniforms=u,
            temperatures=temp,
            greedy_mask=greedy,
        )
        result = dict(
            real=real,
            prefix=sample["prefix"],
            case=sample["case"],
            peak=sample["peak"],
            selector_walk_us=profile(walk),
            topk_walk_replay_us=profile(graph.replay),
            synthetic=synthetic,
            anchor=sample["anchor"],
            tied_ids=eager[1][0].tolist(),
            replay=3,
        )
    save(folder / "evidence.json", result)
    print(result)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
