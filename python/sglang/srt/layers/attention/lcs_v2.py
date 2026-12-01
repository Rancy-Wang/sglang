"""BF16 paged MQ1/4/5 with graph-safe device lengths and FP32 tail merge.

SGLang page-size-one req_to_token indexes logical slots; depth_map translates
these to physical recurrent slots. Rejected tails never enter the main pool.
"""

import torch
import triton

from sglang.kernels.ops.attention.lcs_v2 import paged_mq_bf16


def pick_splits(batch, heads, max_length, sm_count=108):
    occupancy = triton.next_power_of_2(triton.cdiv(sm_count * 2, batch * heads))
    work = triton.next_power_of_2(max(1, triton.cdiv(max_length, 256)))
    return max(1, min(32, occupancy, work))


class PagedMQAttention:
    """Graph-owned scratch; Q/Out views may have non-contiguous row strides."""

    def __init__(self, batch, rows, heads, dim, max_length, device, sm_count=108):
        if rows not in (1, 4, 5) or dim not in (64, 128):
            raise ValueError("LCS-v2 requires MQ1/4/5 and head dimension 64/128")
        self.splits = pick_splits(batch, heads, max_length, sm_count)
        self.partial = torch.empty(
            (batch, rows, heads, self.splits, dim), device=device, dtype=torch.float32
        )
        self.lse = torch.empty(
            (batch, rows, heads, self.splits), device=device, dtype=torch.float32
        )

    def __call__(
        self, q, k, v, table, rows, depth_map, lengths, vk, vv, sk, sv, mask, out
    ):
        return paged_mq_bf16(
            q,
            k,
            v,
            table,
            rows,
            depth_map,
            lengths,
            vk,
            vv,
            sk,
            sv,
            mask,
            out,
            self.partial,
            self.lse,
            self.splits,
        )
