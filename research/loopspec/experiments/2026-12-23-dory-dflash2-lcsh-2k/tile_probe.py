"""Fixed-input SM80 Dory DFlash2 verify comparison. Invoked only by supervised()."""

import json
import os
import statistics
import sys
from pathlib import Path

LAYOUTS = ("64x8", "16x4", "16x2", "32x4", "32x8", "64x4")


def winner(cases):
    """No tolerance for differences from the default BF16 kernel."""
    if not cases:
        raise ValueError("empty comparison")
    eligible = [k for k in LAYOUTS if all(r["layouts"][k]["identical"] for r in cases)]
    if "64x8" not in eligible:
        raise ValueError("unstable reference")

    def cost(k):
        return sum(r["layouts"][k]["ms"] for r in cases if r["batch"] == 16)

    best = min(eligible, key=cost)
    return None if best == "64x8" else best


def measure():
    import torch
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability() != (8, 0):
        raise RuntimeError("A single SM80 GPU is required")
    torch.manual_seed(71)
    rows = []

    def make(*shape):
        return torch.randn(shape, device="cuda", dtype=torch.bfloat16)

    for b in (1, 16):
        q, k, v = make(b * 8, 16, 256), make(b * 8, 4, 256), make(b * 8, 4, 256)
        q_ind = torch.arange(b + 1, device="cuda", dtype=torch.int32) * 8
        for window in (-1, 1023):
            for lengths in (
                [49] * b,
                [1020 + i for i in range(b)],
                [2353 - i for i in range(b)],
            ):
                sizes = [min(n, 1024) if window > 0 else n for n in lengths]
                total = sum(sizes)
                kv_ind = torch.tensor(
                    [0] + sizes, dtype=torch.int32, device="cuda"
                ).cumsum(0, dtype=torch.int32)
                slots = torch.randperm(total, device="cuda", dtype=torch.int32)
                kb, vb = make(total, 4, 256), make(total, 4, 256)
                result = {}
                for name in LAYOUTS:
                    out = torch.full_like(q, float("nan"))

                    def run():
                        extend_attention_fwd(
                            q,
                            k,
                            v,
                            out,
                            kb,
                            vb,
                            q_ind,
                            kv_ind,
                            slots,
                            None,
                            True,
                            None,
                            8,
                            1.0,
                            1.0,
                            sliding_window_size=window,
                            short_verify=None if name == "64x8" else name,
                        )

                    run()
                    if name == "64x8":
                        ref = out.clone()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                        for _ in range(8):
                            run()
                    graph.replay()
                    samples = []
                    for _ in range(7):
                        begin, end = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        begin.record()
                        graph.replay()
                        end.record()
                        end.synchronize()
                        samples.append(begin.elapsed_time(end) / 8)
                    if not torch.isfinite(out).all():
                        raise RuntimeError("nonfinite attention")
                    result[name] = dict(
                        ms=statistics.median(samples),
                        identical=torch.equal(
                            out.view(torch.int16), ref.view(torch.int16)
                        ),
                        unequal=int((out != ref).sum()),
                        max_abs=float((out.float() - ref.float()).abs().max()),
                    )
                    del graph
                rows.append(
                    dict(batch=b, window=window, prefix=lengths, layouts=result)
                )
                print(
                    b,
                    window,
                    lengths[0],
                    [(k, v["unequal"], round(v["ms"], 4)) for k, v in result.items()],
                    flush=True,
                )
    return dict(
        cases=rows, selected=winner(rows), uuid=os.environ["CUDA_VISIBLE_DEVICES"]
    )


if __name__ == "__main__":
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        report = measure()
    Path(sys.argv[1]).write_text(json.dumps(report, allow_nan=False))
