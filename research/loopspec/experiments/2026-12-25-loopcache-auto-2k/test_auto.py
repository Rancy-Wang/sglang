"""Run state tests on CPU. Run CUDA tests only in the supervised gate."""

import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/sglang/srt/speculative"))
from loopcache.method_config import auto_method, resolve_config
from loopcache.pipeline import CyclicState, plan_cyclic, slide_cyclic, update_cyclic
from loopcache.routing import RoutedKV, routed_depths


class Cohort(unittest.TestCase):
    def test_thresholds(self):
        for name, threshold in (("ouro-1.4b", 16384), ("ouro-2.6b", 8192)):
            for suffix in ("", "-thinking"):
                self.assertEqual(
                    resolve_config(name + suffix, length=threshold - 1)["method"], 1
                )
                self.assertEqual(
                    resolve_config(name + suffix, length=threshold)["method"], 3
                )
            self.assertEqual(auto_method(name, 20, 16, 16384, min_kv_tokens=16385), 1)
            self.assertEqual(auto_method(name, 20, 16, 16385, min_kv_tokens=16385), 3)
            self.assertEqual(auto_method(name, 20, 1, 32768, min_batch=1), 1)
            self.assertEqual(auto_method(name, 20, 3, 50, min_batch=4), 1)
            self.assertEqual(
                auto_method(name, 20, 4, 50, min_batch=4, min_kv_tokens=50), 3
            )
            self.assertEqual(auto_method(name, 12, min_tokens=12), 3)
            for m in (1, 2, 3):
                self.assertEqual(resolve_config(name, m, 32768)["method"], m)
            for bad in (0, -1, True, 1.0):
                for key in ("min_tokens", "min_batch", "min_kv_tokens"):
                    with self.assertRaises(ValueError):
                        auto_method(name, 1, **{key: bad})

    def test_calibration(self):
        for model in ("ouro-2.6b", "ouro-1.4b"):
            self.assertEqual(auto_method(model, 100, 2, 1024), 1)
            self.assertEqual(auto_method(model, 2048, 2, 4096), 3)
            self.assertEqual(auto_method(model, 128, 8, 1024), 3)
        self.assertEqual(auto_method("ouro-2.6b", 128, 4, 512), 1)
        self.assertEqual(auto_method("ouro-2.6b", 512, 4, 2048), 3)
        self.assertEqual(auto_method("ouro-1.4b", 128, 4, 512), 3)

    def test_reference_shapes(self):
        from loopcache.pipeline import ReferenceProjections

        x = torch.randn(40, 32)
        w = torch.randn(12, 32)
        target = torch.cat([torch.nn.functional.linear(row, w) for row in x.split(4)])
        with ReferenceProjections(4):
            y = torch.nn.functional.linear(x, w)
        self.assertTrue(torch.equal(target, y))
        self.assertEqual(y.shape, (40, 12))

    def test_route_gate(self):
        self.assertEqual(routed_depths((0, 1), 0, 4), ())
        self.assertEqual(routed_depths((0, 2), 3, 4), (0, 1))
        self.assertEqual(routed_depths((1, 1), 2, 4), (0, 1, 3))
        self.assertEqual(routed_depths((0, 0), 0, 4), ())

    def test_tag_isolation(self):
        pool = SimpleNamespace(
            repeats=4, get_key_buffer=lambda layer: torch.empty(1, 1, 8)
        )
        bank = RoutedKV(pool, 5, 4, 5, resolve_config("ouro-1.4b", 3)["options"])
        rows = torch.tensor([1, 0, 3, 0])
        self.assertEqual(bank.bank_rows(rows).tolist(), [1, 6, 3, 8])
        for _, _, tags in bank.pools:
            tags[:] = torch.arange(25)
        bank.invalidate(rows, torch.tensor([7, 0, 11, 4]))
        bank.clear(3)
        for _, _, tags in bank.pools:
            self.assertEqual(
                (tags >= 0).sum(1).tolist(), [25, 7, 25, 0, 25, 25, 0, 25, 4]
            )

    def test_rejected_suffix(self):
        lanes = torch.arange(5)
        tokens = lanes[None] + 1
        valid = torch.ones_like(tokens, dtype=torch.bool)
        hidden = torch.zeros(1, 5, 8)
        state = CyclicState(
            tokens,
            valid,
            ~valid,
            torch.full_like(tokens, 3),
            valid,
            valid,
            hidden,
            hidden,
        )
        plan = plan_cyclic(state, torch.tensor([100]), lanes, 3, 4)
        logits = torch.zeros(1, 10, 16)
        logits[0, 0, 9] = 1
        result, cut, pred, count = update_cyclic(
            state,
            plan,
            torch.zeros(1, 10, 8),
            logits,
            lanes,
            torch.tensor([10]),
            3,
            4,
            resolve_config("ouro-1.4b", 3)["options"],
        )
        self.assertEqual((cut.item(), count.item()), (0, 1))
        next_state = slide_cyclic(result, lanes, pred, count)
        self.assertEqual(next_state.tokens[next_state.valid].tolist(), [9])
        self.assertEqual(next_state.spec_depth[0, 0].item(), 0)
        self.assertTrue(next_state.fresh[0, 0])


@unittest.skipUnless(
    os.environ.get("LOOPCACHE_KERNEL_GATE") == "1", "requires an exclusive GPU"
)
class PagedKernels(unittest.TestCase):
    def test_paged_exact_and_shared(self):
        from loopcache.attention import CyclicAttention, CyclicMetadata
        from sglang.kernels.ops.attention.ouro_attention import ouro_attention

        torch.manual_seed(29)
        dev = "cuda"
        batch, width, heads, dim = 4, 5, 16, 128
        cap = 4096
        rows = torch.tensor([2, 1, 3, 0], device=dev)
        length = torch.tensor([31, 1079, 2067, 0], device=dev)
        slots = torch.arange(1, batch * width + 1, device=dev).view(batch, width)
        slots[-1].zero_()
        size = 4096
        ids = torch.randperm(size - 32, device=dev)[:3177] + 32
        table = torch.zeros(4, 65536, device=dev, dtype=torch.int32)
        prefix = torch.nn.functional.pad(length.cumsum(0, dtype=torch.int32), (1, 0))
        for row, l, start in zip(rows.tolist(), length.tolist(), prefix.tolist()):
            table[row, :l] = ids[start : start + l].int()
        planes = (
            torch.arange(cap + 1, device=dev)[None]
            + torch.arange(4, device=dev)[:, None] * cap
        )
        planes[:, 0] = 0

        def rand(*shape):
            return torch.randn(*shape, device=dev, dtype=torch.bfloat16)

        ck, cv = rand(4 * size + 1, heads, dim), rand(4 * size + 1, heads, dim)
        pool = SimpleNamespace(
            timeline=SimpleNamespace(maps={"core": planes}),
            get_key_buffer=lambda _: ck,
            get_value_buffer=lambda _: cv,
        )
        layer = SimpleNamespace(
            tp_k_head_num=heads,
            tp_q_head_num=heads,
            qk_head_dim=dim,
            scaling=dim**-0.5,
            layer_id=0,
        )
        for phase in range(4):
            q, k, v = rand(2 * batch * width, 3, heads, dim).unbind(1)
            lane = torch.arange(width, device=dev)
            valid = lane[None] < torch.tensor([5, 3, 1, 0], device=dev)[:, None]
            spec = (lane[None] >= valid.sum(1)[:, None]) & (rows[:, None] > 0)
            mask = (
                spec[:, :, None] & spec[:, None, :] & (lane[None, :] <= lane[:, None])
            )
            ends = torch.where(spec, (length + valid.sum(1) - 1)[:, None], -1)
            meta = CyclicMetadata(
                rows,
                length,
                slots,
                valid,
                ends,
                mask,
                phase,
                torch.zeros_like(slots),
                spec,
            )
            exact = CyclicAttention(pool, table, meta, {}, optimized=False)
            shared = CyclicAttention(pool, table, meta, {}, optimized=True)
            untouched = ck[planes[:, 0]].clone()
            a = exact.forward(q, k, v, layer, None).view(batch, 2, width, heads, dim)
            b = shared.forward(q, k, v, layer, None).view_as(a)
            self.assertTrue(torch.equal(untouched, ck[planes[:, 0]]))
            tq, tk, tv = [
                x.view(batch, 2, width, heads, dim)[:, 0].flatten(0, 1).contiguous()
                for x in (q, k, v)
            ]
            expected = torch.empty_like(tq)
            ouro_attention(
                tq,
                tk,
                tv,
                ck,
                cv,
                expected,
                prefix,
                planes[phase, ids].int(),
                torch.arange(batch + 1, device=dev, dtype=torch.int32) * width,
                batch,
                width,
                layer.scaling,
            )
            torch.testing.assert_close(
                a[:, 0][valid],
                expected.view(batch, width, heads, dim)[valid],
                atol=0,
                rtol=0,
            )
            # One independent FP32 dense reference per request, including
            # the speculative suffix and partial trusted window.
            for r in range(3):
                s = planes[phase, table[rows[r], : length[r]]]
                qs, ks, vs = [
                    x.view(batch, 2 * width, heads, dim)[r].transpose(0, 1).float()
                    for x in (q, k, v)
                ]
                keys = torch.cat([ck[s].transpose(0, 1).float(), ks], 1)
                vals = torch.cat([cv[s].transpose(0, 1).float(), vs], 1)
                score = qs @ keys.transpose(1, 2) * layer.scaling
                visible = (
                    torch.arange(keys.size(1), device=dev)[None, :]
                    <= shared.ends[r, :, None]
                )
                visible[:, -5:] |= shared.mask[r]
                ref = (
                    score.masked_fill(~visible, -torch.inf).softmax(-1).nan_to_num()
                    @ vals
                )
                torch.testing.assert_close(
                    b[r].view(10, heads, dim).transpose(0, 1).float(),
                    ref,
                    atol=0.012,
                    rtol=0.012,
                )
            self.assertEqual(b[-1].count_nonzero().item(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
