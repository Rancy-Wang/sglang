"""CUDA event microbench of existing 6dbf9f2b45 primitives, no new kernels."""

import json
import statistics
import sys
from pathlib import Path

import torch
from sglang.kernels.ops.attention.lcs_v2 import private_mq_attention
from sglang.srt.speculative.lcs_utils import probabilities


def measure(op):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            op()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            result = op()
        g.replay()
        times = []
        for _ in range(9):
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(30):
                g.replay()
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b) / 30)
    return result, statistics.median(times), min(times), max(times)


@torch.inference_mode()
def main(path):
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        8,
        0,
    )
    torch.manual_seed(71)
    rows = []
    dev = "cuda"
    bf = torch.bfloat16
    for b in (1, 16):
        for v in (49152, 131072):
            t = torch.ones((b, 1, 1), device=dev)
            p = t * 0.7
            for r in (1, 5, 8, 9):
                x = torch.randn((b, r, v), device=dev, dtype=torch.float32)
                for draft in (False, True):

                    def op(x=x, t=t, p=p, draft=draft):
                        return probabilities(x, t, p, draft=draft)

                    z, ms, lo, hi = measure(op)
                    assert torch.isfinite(z).all() and torch.allclose(
                        z.sum(-1), torch.ones_like(z[..., 0]), rtol=2e-5
                    )
                    rows.append(
                        {
                            "test": "q" if draft else "p",
                            "b": b,
                            "v": v,
                            "r": r,
                            "ms": ms,
                            "lo": lo,
                            "hi": hi,
                        }
                    )
        h, kv, d = 16, 4, 256
        stride = 2080
        table = torch.arange((b + 1) * stride, device=dev, dtype=torch.int32).view(
            b + 1, -1
        )
        owners = torch.arange(1, b + 1, device=dev)
        mapping = torch.randperm(table.numel() * 4, device=dev).view(4, -1)
        k, v = [
            torch.randn((mapping.numel(), kv, d), device=dev, dtype=bf)
            for _ in range(2)
        ]
        for length in (256, 2048):
            lens = torch.full((b,), length, device=dev, dtype=torch.int64)
            for r in (5, 9):
                w = r - 1
                slots = table[1:, -2 * w :].long().contiguous()
                mask = torch.zeros((b, r, 2 * w), device=dev, dtype=torch.bool)
                mask[:, :w, :w] = torch.ones(
                    (w, w), device=dev, dtype=torch.bool
                ).tril()
                mask[:, -1, : w + 1] = True
                pos = lens[:, None] + torch.arange(r, device=dev)
                depths = torch.full((b, r), 2, device=dev, dtype=torch.long)
                q = torch.randn((b, r, h, d), device=dev, dtype=bf)
                out = torch.empty_like(q)
                for win in (0, 1024):
                    g0, sp0, bn0 = (
                        4 if r == 5 else 2,
                        16 if b == 1 else 4,
                        32 if b == 1 else 64,
                    )
                    ref = None
                    for group, sp, bn in (
                        (g0, sp0, bn0),
                        (6 - g0, sp0, bn0),
                        (g0, 8, bn0),
                        (g0, sp0, 96 - bn0),
                    ):
                        partial = torch.empty((b, h, sp, r, d), device=dev)
                        lse = torch.empty(partial.shape[:-1], device=dev)
                        args = (
                            q,
                            k,
                            v,
                            table,
                            owners,
                            mapping,
                            depths,
                            lens,
                            slots,
                            mask,
                            partial,
                            lse,
                            out,
                            1,
                        )
                        opts = {
                            "positions": pos.flatten(),
                            "window": win,
                            "group": group,
                            "bn": bn,
                            "warps": 8,
                            "stages": 2,
                        }

                        def op(a=args, kw=opts):
                            return private_mq_attention(*a, **kw)

                        kernel, ms, lo, hi = measure(op)
                        assert torch.isfinite(out).all()
                        if ref is None:
                            ref = out.clone()
                        rows.append(
                            {
                                "test": "attn",
                                "b": b,
                                "r": r,
                                "length": length,
                                "win": win,
                                "group": group,
                                "splits": sp,
                                "bn": bn,
                                "ms": ms,
                                "lo": lo,
                                "hi": hi,
                                "regs": kernel.n_regs,
                                "spills": kernel.n_spills,
                                "changed": (ref != out).sum().item(),
                                "max_diff": (ref.float() - out.float())
                                .abs()
                                .max()
                                .item(),
                            }
                        )
    path.write_text(json.dumps(rows))
    print(len(rows), "measurements", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
