"""A100 checks of segmented verification, recurrent addressing and rollback."""

import sys
import unittest
from types import SimpleNamespace

import torch
from sglang.kernels.ops.attention.lcs_v2 import ar_equivalent_verify
from sglang.kernels.ops.kvcache.recurrent_tail import publish_private_tail
from sglang.srt.speculative.lcs_utils import DoryPagedTailAttention, model_policy


class Kernel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(133)
        self.prefix = torch.tensor([1022, 1053], device="cuda", dtype=torch.int64)
        self.owners = torch.tensor([1, 2], device="cuda")
        self.table = torch.zeros((3, 1100), device="cuda", dtype=torch.long)
        self.table[1:, :1053] = torch.arange(1, 2107, device="cuda").view(2, 1053)
        self.map = torch.arange(4 * 2200, device="cuda").view(4, -1)
        self.depth = torch.tensor([1, 3], device="cuda")

    def test_qk_normalization(self):
        from statistics import median

        from sglang.srt.models.dory import unit, wide_unit

        def bench(fn, q, k):
            def run():
                return fn(q), fn(k)

            for _ in range(4):
                run()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run()
            # Include both contiguous conversions in the fused variant.
            for _ in range(10):
                graph.replay()
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            times = []
            for _ in range(5):
                start.record()
                for _ in range(100):
                    graph.replay()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end) * 10)
            return out, median(times)

        for n in (1, 2, 4, 5, 8, 16, 20, 40, 80, 128, 1425):
            packed = torch.randn(n, 24, 256, device="cuda", dtype=torch.bfloat16)
            q, k, _ = packed.split([16, 4, 4], dim=1)
            ref, raw_us = bench(unit, q, k)
            actual, fused_us = bench(wide_unit, q, k)
            for a, b in zip(actual, ref, strict=True):
                torch.testing.assert_close(a.float(), b.float(), atol=1e-6, rtol=0.009)
                torch.testing.assert_close(
                    wide_unit(a.new_zeros(a.shape)), torch.zeros_like(a)
                )
            for inp, out in zip((q, k), actual, strict=True):
                torch.testing.assert_close(
                    wide_unit(inp[-1:]), out[-1:], atol=0, rtol=0
                )
            print("QK_us rows native fused", n, raw_us, fused_us, flush=True)

    def test_wide_normalization(self):
        from sglang.srt.models.dory import unit, wide_unit

        for d in (2560, 4096, 7168):
            for dtype in (torch.float32, torch.bfloat16):
                values = torch.randn(7, d, device="cuda", dtype=dtype)
                ref = wide_unit(values)
                torch.testing.assert_close(
                    ref.float(), unit(values).float(), atol=1e-6, rtol=0.009
                )
                for n in (1, 2, 4, 5, 16, 20, 40, 64, 80):
                    # Compare a real row against the same row embedded in a
                    # cohort. No equality reference is taken from a padded row.
                    y = values[-1:].expand(n, d).contiguous()
                    torch.testing.assert_close(
                        wide_unit(y), ref[-1:].expand(n, d), atol=0, rtol=0
                    )

    def test_gqa_window(self):
        for h, kh, d in ((16, 4, 256), (8, 8, 64)):

            def rand(*dims):
                return torch.randn(*dims, device="cuda", dtype=torch.bfloat16)

            b, w, s = 2, 4, 8
            q = rand(b, w + 1, h, d)[:, :w]
            k, v = [rand(self.map.numel(), kh, d) for _ in range(2)]
            vk, vv = [rand(b, w, kh, d) for _ in range(2)]
            mask = torch.ones(b, w, w, device="cuda", dtype=torch.int32).tril()
            partial = torch.empty(b, w, h, s, d, device="cuda")
            lse = torch.empty(b, w, h, s, device="cuda")
            for window in (0, 1024):
                ref = torch.empty_like(q)
                for i in range(b):
                    slots = self.map[
                        self.depth[i], self.table[i + 1, : int(self.prefix[i])]
                    ]
                    for j in range(w):
                        kk, vvv = [
                            torch.cat((tensor[slots], tail[i, : j + 1]))[-window:]
                            .float()
                            .repeat_interleave(h // kh, 1)
                            for tensor, tail in ((k, vk), (v, vv))
                        ]
                        scores = torch.einsum("hd,lhd->hl", q[i, j].float(), kk) * (
                            d**-0.5
                        )
                        ref[i, j] = torch.einsum("hl,lhd->hd", scores.softmax(-1), vvv)
                for paired in (False, True):
                    out = torch.full_like(q, float("nan"))
                    ar_equivalent_verify(
                        q,
                        k,
                        v,
                        self.table,
                        self.owners,
                        self.map,
                        self.prefix,
                        vk,
                        vv,
                        mask,
                        out,
                        partial,
                        lse,
                        s,
                        paired,
                        self.depth,
                        window,
                    )
                    error = float((out - ref).float().abs().max())
                    print("verify", h, kh, d, window, paired, error)
                    torch.testing.assert_close(
                        out.float(), ref.float(), atol=0.004, rtol=0.02
                    )
                    if not paired:
                        single = out.clone()
                    else:
                        torch.testing.assert_close(out, single, rtol=0, atol=0.002)

    def test_paged_private(self):
        positions = self.prefix[:, None] + torch.arange(5, device="cuda")
        tail = torch.arange(2110, 2126, device="cuda").view(2, 8)
        attn = DoryPagedTailAttention(
            2, 5, 16, 4, 256, 1100, "cuda", positions=positions.flatten(), window=1024
        )
        writes = torch.cat((tail[:, :4], tail[:, 4:5]), 1)
        depths = self.depth[:, None].expand(-1, 5)
        wd = depths.clone()
        wd[:, -1] = 0
        mask = torch.ones((2, 5, 8), device="cuda", dtype=torch.bool).tril()
        before = self.table.clone()
        attn.prepare(
            self.table,
            self.owners,
            self.map,
            depths,
            self.prefix,
            tail,
            mask,
            writes,
            wd,
        )
        self.assertTrue(torch.equal(attn.locations, self.map[wd, writes].flatten()))
        self.assertTrue(torch.equal(self.table, before))
        for i in range(2):
            prefix = self.map[self.depth[i], before[i + 1, : int(self.prefix[i])]]
            suffix = self.map[wd[i], writes[i]]
            for r in range(5):
                row = i * 5 + r
                full = torch.cat((prefix, suffix[: r + 1]))
                for ptr, idx, expected in (
                    (attn.indptr, attn.indices, full),
                    (attn.local_ptr, attn.local_indices, full[-1024:]),
                ):
                    a, b = ptr[row : row + 2].tolist()
                    torch.testing.assert_close(idx[a:b], expected)
        counts = torch.tensor([1, 3], device="cuda")
        publish_private_tail(
            self.table, self.owners, self.prefix, tail[:, :4].contiguous(), counts
        )
        for i, n in enumerate((1, 3)):
            offset = int(self.prefix[i])
            before[i + 1, offset : offset + n] = tail[i, :n]
        self.assertTrue(torch.equal(self.table, before))
        # Draft planes and rejected logical slots remain unreachable.
        self.assertFalse(
            torch.isin(self.table, torch.cat((tail[0, 1:], tail[1, 3:]))).any()
        )

    def test_policies(self):
        for name, loops, width, private in (
            ("dory", 4, 4, True),
            ("ouro", 4, 4, False),
            ("huginn_raven", 32, 8, True),
        ):
            policy = model_policy(
                SimpleNamespace(model_type=name, total_ut_steps=loops)
            )
            self.assertEqual((policy.block_width, policy.private_kv), (width, private))
            self.assertEqual(policy.stages * policy.loops_per_stage, loops)


if __name__ == "__main__":
    sys.exit(not unittest.main(exit=False, verbosity=2).result.wasSuccessful())
