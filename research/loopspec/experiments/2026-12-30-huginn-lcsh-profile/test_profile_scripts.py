"""CPU unit test for summarize.py log parsing and aggregation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import summarize


class TestProfileSummary(unittest.TestCase):
    def test_synthetic_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            micro = {
                "device": {"name": "MockA100", "capability": [8, 0], "total_mem_gb": 80.0},
                "torch": "2.14.1",
                "rows": [
                    {
                        "test": "gemm",
                        "op": "qkv",
                        "m": 8,
                        "k": 5280,
                        "n": 15840,
                        "per_cycle_ref": 132,
                        "ms": 0.1,
                        "lo": 0.09,
                        "hi": 0.11,
                        "ai_flops_per_byte": 8.0,
                        "tflops": 13.4,
                        "pct_peak_tflops": 4.3,
                        "gbs": 1673.0,
                        "pct_peak_gbs": 82.0,
                    },
                    {
                        "test": "attn_private_mq",
                        "b": 1,
                        "r": 9,
                        "length": 256,
                        "splits": 8,
                        "bn": 64,
                        "ms": 0.05,
                        "lo": 0.04,
                        "hi": 0.06,
                        "kv_bytes": 1000.0,
                        "gbs": 20.0,
                        "pct_peak_gbs": 1.0,
                        "regs": 64,
                        "spills": 0,
                    },
                    {"test": "prob", "kind": "p", "b": 1, "v": 65536, "r": 9, "ms": 0.3},
                ],
            }
            (root / "micro.json").write_text(json.dumps(micro))
            runs = root / "runs"
            rdir = runs / "huginn-greedy-lcsh-dflash2"
            rdir.mkdir(parents=True)
            (rdir / "origin.json").write_text(
                json.dumps(
                    {
                        "tag": "huginn-greedy-lcsh-dflash2",
                        "model": "Huginn-3.5B",
                        "mode": "greedy",
                        "method": "lcsh-dflash2",
                    }
                )
            )
            log_lines = []
            for p in range(8):
                ms = {
                    "pre_fn": 0.5,
                    "pre_attn_0": 0.1,
                    "pre_attn_1": 0.1,
                    "core_0": 2.0,
                    "core_1": 2.0,
                    "core_2": 2.0,
                    "core_3": 2.0,
                    "core_attn_0": 0.5,
                    "post": 0.8,
                    "post_attn_0": 0.1,
                    "lm_head": 0.4,
                    "verify_commit": 0.2 if p == 7 else 0.0,
                    "replay": 10.0,
                }
                log_lines.append(
                    "LCS_GPU_PROFILE "
                    + json.dumps(
                        {
                            "graph": "R32CycleGraph",
                            "batch": 1,
                            "active_rows": 1,
                            "phase": p,
                            "ms": ms,
                        }
                    )
                )
            log_lines.append(
                "LCS_GPU_PROFILE "
                + json.dumps(
                    {
                        "graph": "HybridTailGraph",
                        "batch": 1,
                        "active_rows": 1,
                        "phase": None,
                        "ms": {"replay": 2.0, "tail_layers": 1.5, "tail_selector": 0.4},
                    }
                )
            )
            log_lines.append(
                "LCS_HOST "
                + json.dumps({"bs": 1, "control_ms": 1.2, "wait_ms": 9.0, "total_ms": 10.2})
            )
            log_lines.append('AUDIT_PLAY ["R32CycleGraph",0,1,true,1]')
            payload = ("\n".join(log_lines) + "\n").encode()
            (rdir / "service.log").write_bytes(payload)
            (rdir / "b1-t0.json").write_text(
                json.dumps(
                    {
                        "trial": 0,
                        "batch": 1,
                        "start": 0,
                        "end": len(payload),
                        "whole_decode_tok_s": 60.0,
                        "accept_length": 6.0,
                        "num_retractions": 0,
                    }
                )
            )
            summarize.main(str(root))
            for fn in ("micro.csv", "stages.csv", "costs.csv", "report.md"):
                self.assertTrue((root / fn).exists(), fn)
            report = (root / "report.md").read_text()
            self.assertIn("82.0", report)
            self.assertIn("huginn-greedy-lcsh-dflash2", report)
            # Check exact sum across 8 phases + 2.0 tail = 82.0
            costs_txt = (root / "costs.csv").read_text()
            self.assertIn("82.0", costs_txt)


if __name__ == "__main__":
    unittest.main()
