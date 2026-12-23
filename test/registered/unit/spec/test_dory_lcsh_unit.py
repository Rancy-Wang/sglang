import unittest
from types import SimpleNamespace

import torch

from sglang.srt.configs.dory import DoryConfig
from sglang.srt.models.dory import DoryBackbone
from sglang.srt.speculative.lcs_info import _inject_head_context
from sglang.srt.speculative.lcs_utils import (
    SharedPagedTailAttention,
    strict_hybrid_head,
    validate_dflash2_config,
)


class _DummyLayer(torch.nn.Module):
    def __init__(self, idx, layer_type, slot_ids=()):
        super().__init__()
        self.idx = idx
        self.dory_mlp_only = layer_type == "mlp"
        if not self.dory_mlp_only:
            self.mixer = SimpleNamespace(
                attn=[SimpleNamespace(layer_id=sid) for sid in slot_ids]
            )

    def forward(self, x, positions, groups):
        return x + (self.idx + 1) * 0.01


class TestDoryLCSHUnit(unittest.TestCase):
    def test_dory_config_allows_lcsh(self):
        cfg = DoryConfig(
            n_input_layers=16,
            n_recurrent_layers=40,
            n_output_layers=16,
            n_recurrent_loops=4,
            recurrent_kv_cache_mode="per_loop",
            post_kv_repeats=4,
        )
        cfg.configure_speculation("LCSH", {})
        self.assertEqual(cfg.post_kv_repeats, 1)

        cfg_bad = DoryConfig(
            n_input_layers=16,
            n_recurrent_layers=40,
            n_output_layers=16,
            n_recurrent_loops=4,
            recurrent_kv_cache_mode="per_loop",
            post_kv_repeats=4,
        )
        with self.assertRaises(ValueError):
            cfg_bad.configure_speculation("LCSH", {"post_kv_repeats": 4})

    def test_validate_dflash2_config_uses_logical_attention_layers(self):
        target = DoryConfig(
            n_input_layers=16,
            n_recurrent_layers=40,
            n_output_layers=16,
            n_recurrent_loops=4,
            recurrent_kv_cache_mode="per_loop",
            post_kv_repeats=1,
        )
        self.assertEqual(target.num_hidden_layers, 72)
        self.assertEqual(target.logical_attention_layers, 96)

        draft = SimpleNamespace(
            hidden_size=target.hidden_size,
            vocab_size=target.vocab_size,
            is_causal=False,
            sliding_window=2048,
            num_hidden_layers=5,
            layer_types=["sliding_attention"] * 5,
            dflash_config={
                "block_size": 8,
                "selector_rank": 256,
                "selector_top_k": 32,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "target_layer_ids": [7, 47, 67, 87, 94],
            },
        )
        validate_dflash2_config(draft, target)

        bad_draft = SimpleNamespace(**vars(draft))
        bad_draft.dflash_config = dict(
            draft.dflash_config, target_layer_ids=[7, 47, 67, 87, 96]
        )
        with self.assertRaises(ValueError):
            validate_dflash2_config(bad_draft, target)

    def test_strict_hybrid_head_without_context(self):
        count = torch.tensor([1, 2])
        correction = torch.tensor([10, 20])
        columns = torch.arange(4)
        saved = (
            torch.tensor([1, 0]),
            torch.tensor([3, 0]),
            torch.tensor([[10, 11, 12, 0], [0, 0, 0, 0]]),
            None,
            None,
        )
        live = (
            torch.tensor([1, 2]),
            torch.tensor([2, 3]),
            torch.tensor([[10, 99, 0, 0], [20, 21, 22, 0]]),
            None,
            None,
        )
        tokens, width, ctx, valid = strict_hybrid_head(
            count, correction, columns, (saved, live), inject_context=False
        )
        self.assertIsNone(ctx)
        self.assertIsNone(valid)
        self.assertEqual(width.tolist(), [2, 3])
        self.assertEqual(tokens.tolist(), [[10, 99, 0, 0], [20, 21, 22, 0]])

    def test_ouro_ablation_preserves_empty_feature_buffers(self):
        branch = (torch.tensor([1]), torch.tensor([2]), torch.tensor([[4, 8]]),
                  torch.ones(1, 2, 4), torch.ones(1, 2, dtype=torch.bool))
        _, _, features, valid = strict_hybrid_head(
            branch[0], torch.tensor([4]), torch.arange(2), [branch], False
        )
        self.assertEqual(features.shape, branch[3].shape)
        self.assertFalse(valid.any())
        self.assertFalse(features.any())

    def test_inject_head_context_gate(self):
        dory_hybrid = SimpleNamespace(use_shallow_head_context=False, dflash2=True)
        ouro_hybrid = SimpleNamespace(use_shallow_head_context=True, dflash2=True)
        self.assertFalse(_inject_head_context(dory_hybrid, greedy=True))
        self.assertFalse(_inject_head_context(dory_hybrid, greedy=False))
        self.assertTrue(_inject_head_context(ouro_hybrid, greedy=False))
        self.assertFalse(_inject_head_context(None, greedy=True))

    def test_shared_paged_tail_attention_dory_tile(self):
        lcs5 = SharedPagedTailAttention(
            batch=4, rows=5, heads=16, kv_heads=4, dim=256, max_length=64, device="cpu"
        )
        lcs9 = SharedPagedTailAttention(
            batch=4, rows=9, heads=16, kv_heads=4, dim=256, max_length=64, device="cpu"
        )
        self.assertEqual(lcs5.tile["group"], 4)
        self.assertEqual(lcs9.tile["group"], 2)
        # Both stay within br=32 (5*4=20 <= 32, 9*2=18 <= 32)
        self.assertLessEqual(5 * lcs5.tile["group"], 32)
        self.assertLessEqual(9 * lcs9.tile["group"], 32)

    def test_dory_backbone_section_tap_capture(self):
        cfg = DoryConfig(
            n_input_layers=4,
            n_recurrent_layers=4,
            n_output_layers=4,
            n_recurrent_loops=4,
            recurrent_kv_cache_mode="per_loop",
            post_kv_repeats=1,
            hidden_size=16,
            intermediate_size=32,
            head_dim=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=64,
            num_hidden_layers=12,
            layer_types=[
                "mlp" if i % 2 else "sliding_attention" for i in range(12)
            ],
        )
        # Build lightweight backbone bypassing GPU/distributed layer init
        backbone = object.__new__(DoryBackbone)
        torch.nn.Module.__init__(backbone)
        mapping = [[] for _ in cfg.layer_types]
        for slot, i in enumerate(cfg.attention_order):
            mapping[i].append(slot)
        backbone.layers = torch.nn.ModuleList(
            _DummyLayer(i, cfg.layer_types[i], mapping[i]) for i in range(12)
        )
        backbone.dflash_layer_ids = (1, 3, 5, 7, 9, 10)
        backbone.dflash_tap_depths = {}
        backbone.dflash_features = {}
        backbone._dflash_capture_active = True
        backbone._dflash_capture_depth = None
        backbone._dflash_capture_rows = None
        backbone._dflash_capture_all_depths = False
        backbone.capture_recurrent_taps = True

        x = torch.zeros(2 * 9, 4)
        # Pure DFLASH mode: depth read from groups[0][0]
        backbone.dflash_features = {}
        out = backbone.section(4, 8, x, None, [(1, 0, len(x), None, None)])
        self.assertIn(5, backbone.dflash_features)
        self.assertNotIn(3, backbone.dflash_features)
        self.assertEqual(backbone.dflash_features[5].shape, (18, 4))
        # Physical layer 6 owns slots (3, 5, 7, 9); capture happens after MLP layer 7:
        # (4+1)+(5+1)+(6+1)+(7+1) = 0.26
        self.assertTrue(torch.allclose(backbone.dflash_features[5], torch.full((18, 4), 0.26)))

        # Depth + row-slice mode (verify rows [:8] out of width=9)
        backbone.dflash_features = {}
        backbone._dflash_capture_depth = 2
        backbone._dflash_capture_rows = (2, 9, 0, 8)
        backbone.section(4, 8, x, None, [(0, 0, len(x), None, None)])
        self.assertIn(7, backbone.dflash_features)
        self.assertEqual(backbone.dflash_features[7].shape, (2, 8, 4))
        self.assertTrue(torch.allclose(backbone.dflash_features[7], torch.full((2, 8, 4), 0.26)))

        # All-depths mode (mixed-phase decode graph)
        backbone.dflash_features = {}
        backbone._dflash_capture_depth = None
        backbone._dflash_capture_all_depths = True
        backbone._dflash_capture_rows = (2, 9, 0, 8)
        backbone.section(4, 8, x, None, [(0, 0, len(x), None, None)])
        for lid in (3, 5, 7, 9):
            self.assertIn(lid, backbone.dflash_features)
            self.assertEqual(backbone.dflash_features[lid].shape, (2, 8, 4))
        # All core taps share the same captured tensor object (captured once)
        self.assertIs(backbone.dflash_features[3], backbone.dflash_features[9])
        # Out tensor matches final layer output
        self.assertEqual(out.shape, x.shape)


if __name__ == "__main__":
    unittest.main()
