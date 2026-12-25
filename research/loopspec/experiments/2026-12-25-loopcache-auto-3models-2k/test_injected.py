import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "python/sglang/srt/speculative"))
from loopcache.config import checkpoint
from loopcache.dynamic import DynamicState, readout_indices, update_dynamic
from loopcache.method_config import resolve_config


class Contract(unittest.TestCase):
    def test_configuration(self):
        for name, gap, active, interval, policy in [
            ("huginn-3.5b", 4, 16, 4, "always"),
            ("raven-llama-3.2", 1, 8, 8, "patience"),
            ("dory-4b", 1, 5, 1, "always"),
        ]:
            opts = resolve_config(name, 1)["options"]
            self.assertEqual((opts["draft_depth"], opts["policy"]), (gap, policy))
            opts = resolve_config(name, 2)["options"]
            self.assertEqual(
                (
                    opts["max_active"],
                    opts["readout_interval"],
                    opts["draft_full_layers"],
                ),
                (active, interval, 0),
            )
            self.assertEqual(
                resolve_config(name, "auto", batch=1, min_batch=1)["method"], 2
            )
        d = SimpleNamespace(
            architectures=["DoryForCausalLM"],
            total_ut_steps=4,
            recurrent_kv_cache_mode="per_loop",
            post_kv_repeats=1,
        )
        self.assertEqual(checkpoint(d), "dory-4b")
        d.recurrent_kv_cache_mode = "last_loop"
        with self.assertRaises(ValueError):
            checkpoint(d)

    def test_select(self):
        valid = torch.ones(1, 33, dtype=torch.bool)
        depths = torch.arange(32, -1, -1)[None, :]
        child = valid.clone()
        child[:, -1] = False
        current = torch.arange(33.0)[None, :, None]
        opts = resolve_config("raven-llama-3.2", 1)["options"]
        out = readout_indices(
            current, torch.ones_like(current), valid, depths, child, 32, opts
        )
        self.assertEqual(out.tolist(), [[0, *range(18, 33)]])

    def test_retired_suffix(self):
        t = torch.tensor([[2, 4, 3, 2]])
        old = DynamicState(
            t, t > 0, torch.tensor([[3, 2, 1, 0]]), t, t, torch.zeros(1, 4, 3)
        )
        carry = [torch.ones_like(old.hidden), torch.ones_like(old.hidden)]
        logits = torch.zeros(1, 2, 6)
        logits[0, 0, 5] = 10
        next_state, pred, final = update_dynamic(
            old,
            old.hidden,
            logits,
            torch.arange(4),
            torch.tensor([10]),
            torch.tensor([4]),
            4,
            {"draft_depth": 1, "policy": "always"},
            indices=torch.tensor([[0, 3]]),
            carry=carry,
        )
        self.assertTrue(final.item())
        self.assertEqual(pred.item(), 5)
        self.assertEqual(next_state.valid.tolist(), [[True, False, False, False]])
        self.assertEqual(next_state.tokens[0, 0].item(), 5)
        for tensor in carry:
            self.assertEqual(tensor[0, 0].sum().item(), 0)


@unittest.skipUnless(os.getenv("LOOPCACHE_KERNEL_GATE") == "1", "supervised CUDA")
class Window(unittest.TestCase):
    def test_paged_window(self):
        from sglang.kernels.ops.attention.loopcache_attention import (
            IndexedView,
            exact_trusted,
            loopcache_shared_prefix,
        )

        torch.manual_seed(42)
        for prefix in (1022, 1350):
            device = "cuda"

            def rand(*sz, device=device):
                return torch.randn(sz, device=device, dtype=torch.bfloat16)

            b, h, k, w, d = 2, 16, 4, 5, 256
            n = prefix + w
            order = torch.randperm(n * b, device=device).view(b, n) + 1
            table = order[:, :prefix].contiguous()
            rows = torch.arange(b, device=device)
            base = torch.full_like(rows, prefix)
            plane = torch.arange(n * b + 1, device=device)
            slots = order[:, prefix:].contiguous()
            q = rand(b, h, w, d)
            ck, cv = rand(b * n + 1, k, d), rand(b * n + 1, k, d)
            pos = base[:, None] + torch.arange(w, device=device)
            mask = torch.ones(b, w, w, dtype=torch.bool, device=device).tril()
            view = IndexedView(
                table,
                rows,
                base,
                slots,
                plane[None],
                torch.zeros_like(pos),
                pos + 1,
                8,
                1024,
            )
            for window in (0, 1024):
                exact = exact_trusted(
                    q.transpose(1, 2),
                    None,
                    None,
                    ck,
                    cv,
                    table,
                    rows,
                    None,
                    None,
                    d**-0.5,
                    window,
                    indexed=view,
                )
                y = loopcache_shared_prefix(
                    q,
                    ck,
                    cv,
                    base[:, None].expand_as(pos) - 1,
                    ck[slots].transpose(1, 2),
                    cv[slots].transpose(1, 2),
                    mask,
                    table,
                    rows,
                    base,
                    slots,
                    plane,
                    window_size=window,
                )
                keys = torch.arange(n, device=device)
                visible = keys <= pos[..., None]
                if window:
                    visible &= keys > pos[..., None] - window
                expected = torch.nn.functional.scaled_dot_product_attention(
                    q.float(),
                    ck[order].transpose(1, 2).repeat_interleave(4, 1).float(),
                    cv[order].transpose(1, 2).repeat_interleave(4, 1).float(),
                    attn_mask=visible[:, None],
                )
                for actual in (exact.transpose(1, 2), y):
                    torch.testing.assert_close(
                        actual.float(), expected, atol=0.003, rtol=0.025
                    )


if __name__ == "__main__":
    unittest.main()
