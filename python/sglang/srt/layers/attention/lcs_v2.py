"""BF16 paged MQ1/4/5/7/8/9 with graph-safe device lengths and FP32 tail merge.

SGLang page-size-one req_to_token indexes logical slots; depth_map translates
these to physical recurrent slots. Rejected tails never enter the main pool.
"""

import os
import torch
import triton

from sglang.kernels.ops.attention.lcs_v2 import ar_equivalent_verify, paged_mq_bf16


def pick_splits(batch, heads, max_length, sm_count=108):
    occupancy = triton.next_power_of_2(triton.cdiv(sm_count * 2, batch * heads))
    work = triton.next_power_of_2(max(1, triton.cdiv(max_length, 256)))
    return max(1, min(32, occupancy, work))


class PagedMQAttention:
    """Graph-owned scratch; Q/Out views may have non-contiguous row strides."""

    def __init__(self, batch, rows, heads, dim, max_length, device, sm_count=108,
                 verify_splits=None, sliding_window=0):
        self.sliding_window = sliding_window
        if sliding_window and (sliding_window < rows or verify_splits is not None):
            raise ValueError("DFlash2 window must cover the bidirectional tail")
        if rows not in (1, 4, 5, 7, 8, 9) or dim not in (64, 128):
            raise ValueError("LCS requires MQ1/4/5/7/8/9 and head dimension 64/128")
        self.splits = pick_splits(batch, heads, max_length, sm_count)
        self.verify_width = rows if rows % 2 == 0 else rows - 1
        self.verify_splits = (verify_splits if rows > 1 and os.environ.get("SGLANG_LCS_AR_EQUIVALENT_VERIFY") == "1" else None)
        if self.verify_splits is not None:
            self.verify_partial = torch.empty(
                (batch, self.verify_width, heads, verify_splits, dim), device=device, dtype=torch.float32
            )
            self.verify_lse = torch.empty(
                (batch, self.verify_width, heads, verify_splits), device=device, dtype=torch.float32
            )
            # Only the draft row uses the shared-prefix / separate-tail path.
            rows = 1
        self.partial = torch.empty(
            (batch, rows, heads, self.splits, dim), device=device, dtype=torch.float32
        )
        self.lse = torch.empty(
            (batch, rows, heads, self.splits), device=device, dtype=torch.float32
        )

    def __call__(
        self, q, k, v, table, rows, depth_map, lengths, vk, vv, sk, sv, mask, out, depths=None, bank_ids=None
    ):
        if self.verify_splits is not None:
            ar_equivalent_verify(
                q, k, v, table, rows, depth_map, lengths, vk, vv, mask, out,
                self.verify_partial, self.verify_lse, self.verify_splits, depths=depths,
            )
            if q.shape[1] == self.verify_width:
                return out
            paged_mq_bf16(
                q[:, self.verify_width:], k, v, table, rows, depth_map, lengths, vk, vv, sk, sv,
                mask[:, self.verify_width:], out[:, self.verify_width:], self.partial, self.lse, self.splits, depths=depths,
            )
            return out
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
            depths=depths,
            bank_ids=bank_ids,
            sliding_window=self.sliding_window,
        )
