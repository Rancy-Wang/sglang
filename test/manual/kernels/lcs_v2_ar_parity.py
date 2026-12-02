"""Diagnose LCS attention against the actual frozen AR operator on identical KV.

This is a numerical investigation, not a substitute for the end-to-end gate.
Both paths consume the same shuffled pages, causal verify tail and draft tail.
The FP32 output comparison exposes errors hidden by the final BF16 cast.
"""

import argparse
import json
from pathlib import Path

import torch
import triton.testing

from sglang.kernels.ops.attention.lcs_v2 import ar_equivalent_verify

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd_normal
from sglang.srt.layers.attention.lcs_v2 import PagedMQAttention


def compare(batch, length, query_scale, strict=False, width=4):
    torch.manual_seed(7219 + length + batch)
    device = "cuda"
    heads, dim, rows = 8, 128, width + 1
    capacity = batch * (length + 2 * width)
    kv = [torch.randn((capacity, heads, dim), device=device, dtype=torch.bfloat16)
          for _ in range(2)]
    table = torch.randperm(capacity, device=device).view(batch, length + 2 * width)
    owners = torch.arange(batch, device=device)
    depth = torch.arange(capacity, device=device)
    row_depths = None
    if strict:
        depth = torch.stack([torch.roll(depth, 97 * phase) for phase in range(4)])
        row_depths = torch.arange(batch, device=device) % 4
    lengths = torch.full((batch,), length, device=device, dtype=torch.int32)
    if strict:
        lengths -= torch.arange(batch, device=device, dtype=torch.int32) % 4
    query = (torch.randn((batch, rows, heads, dim), device=device) * query_scale).bfloat16()
    tails = [torch.randn((batch, width, heads, dim), device=device, dtype=torch.bfloat16)
             for _ in range(4)]
    mask = torch.zeros((batch, rows, 2 * width), device=device, dtype=torch.bool)
    for row in range(width):
        mask[:, row, :row + 1] = True
    mask[:, width, :width - 1] = True
    mask[:, width, width:2 * width - 1] = True
    if strict:
        # Inactive speculative suffixes may contain NaNs from rejected work.
        for owner in range(batch):
            active_width = 1 + owner % width
            mask[owner, :width, active_width:width] = False
            tails[0][owner, active_width:] = float("nan")
            tails[1][owner, active_width:] = float("nan")
        mask[:, width, :width] = False
    operation = PagedMQAttention(batch, rows, heads, dim, length + 2 * width, device,
                                 verify_splits=8 if strict else None)
    actual = torch.empty_like(query, dtype=torch.float32)
    operation(query, *kv, table, owners, depth, lengths, *tails, mask, actual, depths=row_depths)

    # Build the AR page list independently, explicitly appending visible tails.
    key = torch.cat((kv[0], tails[0].flatten(0, 1), tails[2].flatten(0, 1)))
    value = torch.cat((kv[1], tails[1].flatten(0, 1), tails[3].flatten(0, 1)))
    indices, indptr = [], [0]
    for owner in range(batch):
        for row in range(rows):
            prefix_slots = table[owner, :int(lengths[owner])]
            if row_depths is not None:
                prefix_slots = depth[row_depths[owner], prefix_slots]
            visible = torch.cat((prefix_slots,
                capacity + owner * width + torch.where(mask[owner, row, :width])[0],
                capacity + batch * width + owner * width + torch.where(mask[owner, row, width:])[0]))
            indices.append(visible)
            indptr.append(indptr[-1] + visible.numel())
    indices = torch.cat(indices).int()
    indptr = torch.tensor(indptr, device=device, dtype=torch.int32)
    diagnostics = []
    for splits in sorted({8, operation.splits}):
        reference = torch.empty_like(query, dtype=torch.float32)
        partial = torch.empty((batch * rows, heads, splits, dim), device=device)
        lse = torch.empty((batch * rows, heads, splits), device=device)
        counts = torch.full((batch * rows,), splits, device=device, dtype=torch.int32)
        decode_attention_fwd_normal(query.flatten(0, 1), key, value,
            reference.flatten(0, 1), indptr, indices, partial, lse, counts,
            splits, dim ** -0.5, 1.0)
        assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
        result = {"ar_splits": splits, "lcs_splits": operation.splits}
        for name, select in (("verify", slice(0, width)), ("draft", slice(width, width + 1))):
            left, right = actual[:, select], reference[:, select]
            error = (left - right).abs()
            result[name] = dict(fp32_max=error.max().item(),
                fp32_mean=error.mean().item(),
                bf16_max=(left.bfloat16().float()-right.bfloat16().float()).abs().max().item(),
                bf16_different_fraction=(left.bfloat16()!=right.bfloat16()).float().mean().item())
        diagnostics.append(result)
        if strict and splits == 8:
            assert torch.equal(actual[:, :width], reference[:, :width]), result
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                operation(query, *kv, table, owners, depth, lengths, *tails, mask, actual, depths=row_depths)
            graph.replay()
            assert torch.equal(actual[:, :width], reference[:, :width]), "graph target mismatch"
            result["target_fp32_bitwise_equal"] = True
            result["graph_target_fp32_bitwise_equal"] = True
    timing = {}
    if strict and query_scale == 1.0:
        paired_output = actual[:, :width].clone()
        for paired in (False, True):
            def invoke():
                ar_equivalent_verify(query, *kv, table, owners, depth, lengths,
                    *tails[:2], mask, actual, operation.verify_partial,
                    operation.verify_lse, 8, paired=paired, depths=row_depths)
            invoke()
            assert torch.equal(actual[:, :width], paired_output), "paired/reference target mismatch"
            timing["paired_us" if paired else "reference_us"] = 1000 * triton.testing.do_bench_cudagraph(invoke, rep=100)
    return dict(width=width, batch=batch, length=length, query_scale=query_scale,
                diagnostics=diagnostics, target_replay_latency=timing)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict", action="store_true",
                        help="Require native AR bitwise target equality, including graph replay")
    parser.add_argument("--widths", type=int, nargs="+", default=[4], choices=[4, 8])
    args = parser.parse_args()
    result = [compare(batch, length, scale, args.strict, width) for width in args.widths for batch in (1, 8)
              for length in (63, 255, 256, 2047, 2048, 4095, 4096) for scale in (1.0, 3.0)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
