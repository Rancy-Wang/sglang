import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

root = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(root / "python/sglang/srt/speculative"))
from loopcache.config import checkpoint, method_config
from loopcache.dynamic import DynamicState, readout_indices, update_dynamic
from loopcache.method_config import resolve_config


class Contract(unittest.TestCase):
    def test_configuration(self):
        for name, gap, policy in [
            ("huginn-3.5b", 4, "always"),
            ("raven-llama-3.2", 1, "patience"),
            ("dory-4b", 1, "always"),
        ]:
            opts = resolve_config(name, 1)["options"]
            self.assertEqual((opts["draft_depth"], opts["policy"]), (gap, policy))
            for length, expected in ((1, 1), (8191, 1), (8192, 2), (12000, 2)):
                self.assertEqual(
                    resolve_config(name, "auto", length, batch=16, kv_tokens=100000)[
                        "method"
                    ],
                    expected,
                )
        d = SimpleNamespace(
            architectures=["DoryForCausalLM"],
            total_ut_steps=4,
            recurrent_kv_cache_mode="per_loop",
            post_kv_repeats=1,
        )
        self.assertEqual(checkpoint(d), "dory-4b")
        spec = SimpleNamespace(
            loopcache_profile="tuned",
            loopcache_confidence_margin=None,
            loopcache_loop_gap=None,
            loopcache_shallow_layers=None,
        )
        self.assertEqual(method_config(d, spec, "auto", 8191, batch=16)["method"], 1)
        for policy in ("auto", "2", "3"):
            with self.assertRaisesRegex(ValueError, "M2/M3"):
                method_config(d, spec, policy, 8192)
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
        old.injected = torch.ones_like(old.hidden)
        old.anchor = torch.ones_like(old.hidden)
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
        )
        self.assertTrue(final.item())
        self.assertEqual(pred.item(), 5)
        self.assertEqual(next_state.valid.tolist(), [[True, False, False, False]])
        self.assertEqual(next_state.tokens[0, 0].item(), 5)
        for tensor in (next_state.injected, next_state.anchor):
            self.assertEqual(tensor[0, 0].sum().item(), 0)

    def test_request_isolation(self):
        device = "cuda" if os.getenv("LOOPCACHE_KERNEL_GATE") == "1" else "cpu"
        lanes = torch.arange(5, device=device)
        states = []
        for i in (1, 2):
            hidden = torch.full((5, 3), i, device=device)
            states.append(
                DynamicState(
                    lanes, lanes == 0, lanes, lanes, lanes, hidden, hidden.clone()
                )
            )
        batch = DynamicState.stack(states)
        row = batch.at(1)
        batch.injected.zero_()
        self.assertIsNone(row.anchor)
        self.assertTrue(torch.all(row.injected == 2))
        self.assertTrue(torch.all(states[0].injected == 1))


if __name__ == "__main__":
    unittest.main()
