"""CPU checks for the raw alternating layout and GPU admission policy."""

import sys
import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

from devices import parse

spec = spec_from_file_location(
    "dory_config",
    Path(__file__).resolve().parents[4] / "python/sglang/srt/configs/dory.py",
)
mod = module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
Config = mod.DoryConfig


class Layout(unittest.TestCase):
    def test_speculation(self):
        for algo, slots in (("LCS", 96), ("LOOPSPEC", 120)):
            c = Config(n_recurrent_loops=4)
            c.configure_speculation(algo, {})
            self.assertEqual(c.logical_attention_layers, slots)
            c.recurrent_kv_cache_mode = "last_loop"
            with self.assertRaisesRegex(ValueError, "per_loop"):
                c.configure_speculation(algo, {})
            for loops in (1, 2, 3):
                c = Config(n_recurrent_loops=loops)
                with self.assertRaisesRegex(ValueError, "four loops"):
                    c.configure_speculation(algo, {})
        with self.assertRaises(ValueError):
            Config(n_recurrent_loops=4).configure_speculation(
                "LOOPSPEC", {"post_kv_repeats": 1}
            )

    def test_depth_mapping(self):
        for loops in range(1, 5):
            for mode in ("per_loop", "last_loop"):
                c = Config.from_dict(
                    {
                        "model_type": "dory",
                        "n_recurrent_loops": loops,
                        "recurrent_kv_cache_mode": mode,
                    }
                )
                core = loops if mode == "per_loop" else 1
                self.assertEqual(c.logical_attention_layers, 16 + core * 20)
                self.assertEqual(
                    c.attention_order,
                    list(range(0, 16, 2))
                    + list(range(16, 56, 2)) * core
                    + list(range(56, 72, 2)),
                )
                self.assertEqual(
                    c.layer_ids("full_attention"),
                    list(range(3, c.logical_attention_layers, 4)),
                )
                self.assertEqual(c.num_hidden_layers, 72)
                self.assertEqual(c.total_ut_steps, loops)
                self.assertEqual(
                    Config.from_dict(c.to_dict()).attention_order, c.attention_order
                )

    def test_late_overrides(self):
        c = Config()
        c.n_recurrent_loops = 4
        self.assertEqual(c.logical_attention_layers, 96)
        c.post_kv_repeats = 4
        self.assertEqual(c.logical_attention_layers, 120)
        c.recurrent_kv_cache_mode = "invalid"
        with self.assertRaises(ValueError):
            c.validate_layout()

    def test_invalid(self):
        for kw in (
            {"n_input_layers": 17},
            {"layer_types": ["mlp"] * 72},
            {"n_recurrent_loops": 0},
            {"n_recurrent_loops": 5},
            {"n_recurrent_loops": True},
            {"n_recurrent_loops": 2.5},
            {"recurrent_kv_cache_mode": "shared"},
            {"post_kv_repeats": 4},
        ):
            with self.assertRaises(ValueError, msg=str(kw)):
                Config(**kw)


class Admission(unittest.TestCase):
    def test_rules(self):
        def check(host="a13", card=3, mem=10, util=0, apps="", pmon="3 - - -"):
            return parse(
                f"{card}, NVIDIA A100-SXM4-80GB, GPU-123, {mem}, {util}",
                apps,
                pmon,
                host,
                card,
            )

        self.assertEqual(check(mem=32), "GPU-123")
        self.assertEqual(check(host="a11", mem=4), "GPU-123")
        for kw in (
            {"card": 0, "mem": 0, "pmon": "0 - -"},
            {"host": "a11", "mem": 5},
            {"mem": 33},
            {"util": 1},
            {"apps": "GPU-123, 43"},
            {"pmon": "3 112 C"},
            {"pmon": ""},
            {"pmon": "3 - -\n3 12 G"},
        ):
            with self.assertRaises((BlockingIOError, PermissionError)):
                check(**kw)


if __name__ == "__main__":
    unittest.main()
