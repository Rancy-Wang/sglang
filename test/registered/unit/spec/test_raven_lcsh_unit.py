"""CPU contracts for the R32 DFlash2 and legacy LCSH paths."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch
from sglang.srt.configs.raven import RavenConfig
from sglang.srt.models.raven import RavenForCausalLM
from sglang.srt.speculative.lcs_utils import (
    HybridDraft,
    SharedPagedTailAttention,
    model_policy,
    reject_sample,
    validate_dflash2_config,
)
from sglang.srt.speculative.lcs_worker import LCSWorker

RAVEN = {
    1: ("pre", 0),
    50: ("core", 7),
    99: ("core", 15),
    148: ("core", 24),
    197: ("post", 0),
}
HUGINN = {
    1: ("pre", 0),
    33: ("core", 7),
    65: ("core", 15),
    97: ("core", 23),
    129: ("core", 31),
}


def target(taps):
    cfg = (
        RavenConfig(
            n_embd=2048,
            n_heads=32,
            num_key_value_heads=8,
            vocab_size=128256,
            n_layers=14,
            n_layers_in_prelude=4,
            n_layers_in_recurrent_block=6,
            n_layers_in_coda=4,
            tie_embeddings=False,
            init_values={"embed_scale": 1.0},
        )
        if taps == RAVEN
        else RavenConfig(qk_bias=True)
    )
    model = object.__new__(RavenForCausalLM)
    torch.nn.Module.__init__(model)
    model.config = cfg
    offset = 0
    for role, (count, repeats) in cfg.recurrent_kv_layout.items():
        blocks = [
            NS(
                self_attn=NS(
                    attn=[NS(layer_id=offset + i + d * count) for d in range(repeats)]
                )
            )
            for i in range(count)
        ]
        setattr(model, role, blocks)
        offset += count * repeats
    model.lm_head = torch.nn.Identity()
    model.dflash_features = {}
    model._dflash_capture_active = True
    model._dflash_capture_depth = model._dflash_capture_rows = None
    model._dflash_capture_all_depths = False
    return model


def config(cfg, taps):
    return {
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": cfg.hidden_size,
        "vocab_size": cfg.vocab_size,
        "is_causal": False,
        "sliding_window": 2048,
        "use_sliding_window": True,
        "num_hidden_layers": 5,
        "num_attention_heads": 32 if taps == RAVEN else 40,
        "num_key_value_heads": 8,
        "head_dim": 64 if taps == RAVEN else 128,
        "layer_types": ["sliding_attention"] * 5,
        "dflash_config": {
            "block_size": 8,
            "selector_rank": 256,
            "mask_token_id": 128002 if taps == RAVEN else 65516,
            "selector_top_k": 32 if taps == RAVEN else 16,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "target_layer_ids": list(taps),
        },
    }


class EmptyDraft(torch.nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = []

    def load_weights(self, weights):
        assert not list(weights)

    def set_block_size(self, width):
        self.width = width


class TestRavenLCSH(unittest.TestCase):
    def test_logical_slots(self):
        for taps, total in [(RAVEN, 200), (HUGINN, 132)]:
            model = target(taps)
            cfg = model.config
            self.assertEqual(cfg.logical_attention_layers, total)
            self.assertEqual(model_policy(cfg).stages, 8)
            draft = NS(**config(cfg, taps))
            validate_dflash2_config(draft, cfg)
            model.set_dflash_layers_to_capture(list(taps))
            self.assertEqual(model.dflash_tap_depths, taps)
            self.assertEqual(model.dflash_layer_ids, tuple(taps))
            for bad in [-1, total]:
                draft.dflash_config["target_layer_ids"][-1] = bad
                with self.assertRaises(ValueError):
                    validate_dflash2_config(draft, cfg)
                with self.assertRaises(ValueError):
                    model.set_dflash_layers_to_capture([bad])
            model.pre[1].self_attn.attn[0].layer_id = 0
            with self.assertRaisesRegex(ValueError, "Missing"):
                model.set_dflash_layers_to_capture(list(taps))

    def test_capture_modes(self):
        x = torch.arange(18 * 4).view(18, 4)
        for taps in [RAVEN, HUGINN]:
            model = target(taps)
            model.set_dflash_layers_to_capture(list(taps))
            for lid, (role, depth) in taps.items():
                blocks = getattr(model, role)
                block = next(
                    b for b in blocks if b.self_attn.attn[depth].layer_id == lid
                )
                model.dflash_features.clear()
                model._dflash_capture_depth = model._dflash_capture_rows = None
                model._dflash_capture_all_depths = False
                group = [(31 if role == "post" else depth, 0, len(x), None, None)]
                model._capture_dflash_block(block, x, group)
                self.assertEqual(list(model.dflash_features), [lid])
                self.assertTrue(torch.equal(model.dflash_features[lid], x))
                self.assertNotEqual(model.dflash_features[lid].data_ptr(), x.data_ptr())
                model.dflash_features.clear()
                model._dflash_capture_depth = depth
                model._dflash_capture_rows = (2, 9, 1, 8)
                group = [(0, 0, len(x), None, None)]
                model._capture_dflash_block(block, x, group)
                self.assertEqual(list(model.dflash_features), [lid])
                self.assertTrue(
                    torch.equal(model.dflash_features[lid], x.view(2, 9, 4)[:, 1:8])
                )
                model.dflash_features.clear()
                model._dflash_capture_depth = None
                model._dflash_capture_rows = (2, 9, 0, 8)
                model._dflash_capture_all_depths = True
                model._capture_dflash_block(block, x, group)
                expected = {a.layer_id for a in block.self_attn.attn} & taps.keys()
                self.assertEqual(set(model.dflash_features), expected)
                for key in expected:
                    self.assertIs(
                        model.dflash_features[key], model.dflash_features[lid]
                    )
                    self.assertTrue(
                        torch.equal(model.dflash_features[key], x.view(2, 9, 4)[:, :8])
                    )

    def test_r32_draft_routing(self):
        with tempfile.TemporaryDirectory() as folder:
            args = NS(
                lcs_draft_variant="dflash2",
                lcs_draft_checkpoint=None,
                speculative_draft_model_path=folder,
            )
            path = Path(folder) / "config.json"
            for taps in (RAVEN, HUGINN):
                model = target(taps)
                runner = NS(device="cpu", model=model, spec_aux_config=NS())
                worker = NS(model_runner=runner, policy=model_policy(model.config))
                raw = config(model.config, taps)
                path.write_text(json.dumps(raw))
                with (
                    patch("sglang.srt.runtime_context.get_spec", return_value=args),
                    patch("sglang.srt.models.dflash.DFlash2DraftModel", EmptyDraft),
                    patch("safetensors.torch.load_file", return_value={}),
                ):
                    worker.hybrid = hybrid = HybridDraft(worker)
                    self.assertTrue(hybrid.r32 and hybrid.dflash2)
                    self.assertFalse(
                        hybrid.legacy_r32 or hybrid.use_shallow_head_context
                    )
                    self.assertTrue(model.capture_recurrent_taps)
                    self.assertEqual(
                        hybrid.embedding_scale, model.get_dflash_noise_embedding_scale()
                    )
                    self.assertIs(hybrid.model.lm_head, model.lm_head)
                    self.assertEqual(model.dflash_tap_depths, taps)
                    self.assertIsNone(
                        LCSWorker.capture_prefill_features(worker, None, None, 7)
                    )
                    raw["architectures"] = ["DFlashDraftModel"]
                    path.write_text(json.dumps(raw))
                    with self.assertRaisesRegex(
                        ValueError, "R32 LCSH requires DFlash2"
                    ):
                        HybridDraft(worker)
            args.lcs_draft_checkpoint = str(Path(folder) / "legacy.pt")
            args.lcs_draft_variant = "dflash"
            path.unlink()
            with patch("sglang.srt.runtime_context.get_spec", return_value=args):
                torch.save({}, args.lcs_draft_checkpoint)
                with self.assertRaisesRegex(ValueError, "trained R32 checkpoint"):
                    HybridDraft(worker)
                torch.save({"cfg": {"d_model": 1}}, args.lcs_draft_checkpoint)
                with self.assertRaisesRegex(ValueError, "dimensions differ"):
                    HybridDraft(worker)
                d = model.config.hidden_size
                arch = {
                    "d_model": d,
                    "vocab_size": model.config.vocab_size,
                    "d_draft": 8,
                    "interm": 16,
                    "n_layers": 1,
                    "n_heads": 1,
                    "n_kv_heads": 1,
                    "head_dim": 8,
                    "rope_theta": 50000.0,
                    "use_qk_norm": True,
                }
                state = {
                    "mask_emb": torch.zeros(8),
                    "slot_pos_emb": torch.ones(8, 8),
                    "emb_in.weight": torch.zeros(8, d),
                    "head_out.weight": torch.zeros(d, 8),
                    "fc.weight": torch.zeros(8, 5 * d),
                }
                torch.save(
                    {"cfg": arch, "state_dict": state}, args.lcs_draft_checkpoint
                )
                with (
                    patch("sglang.srt.models.dflash.DFlashDraftModel", EmptyDraft),
                    patch.object(EmptyDraft, "load_weights"),
                ):
                    worker.hybrid = legacy = HybridDraft(worker)
                    self.assertTrue(legacy.r32 and legacy.legacy_r32)
                    self.assertFalse(legacy.dflash2)
                    self.assertFalse(legacy.slot_embedding[0].any())
                    prev = NS(features=None, injected=torch.tensor([2]))
                    feats = LCSWorker.capture_prefill_features(
                        worker, prev, torch.tensor([3]), 7
                    )
                    self.assertEqual([t.item() for t in feats], [2, 3])

    def test_private_shapes(self):
        for heads, kv, dim in ((32, 8, 64), (55, 55, 96)):
            for rows in (1, 5, 8, 9):
                attn = SharedPagedTailAttention(2, rows, heads, kv, dim, 128, "cpu")
                self.assertEqual(attn.output.shape, (2, rows, heads, dim))

    def test_accept_residual_law(self):
        # Deterministic stratification over proposal, acceptance, and correction.
        p = torch.tensor([0.5, 0.3, 0.2, 0.0])
        q = torch.tensor([0.2, 0.6, 0.0, 0.2])
        u = (torch.arange(20) + 0.5) / 20
        a, b, c = torch.cartesian_prod(u, u, u).T.contiguous()
        token = torch.searchsorted(q.cumsum(0), a)
        accepted, sample = reject_sample(
            p.expand(len(a), -1), q.expand(len(a), -1), token, b, c
        )
        self.assertAlmostEqual(accepted.float().mean().item(), 0.5)
        torch.testing.assert_close(sample.bincount(minlength=4) / len(a), p)


if __name__ == "__main__":
    unittest.main()
