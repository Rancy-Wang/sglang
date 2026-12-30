"""Run after CPU pytest. Issue one revision-bound receipt. No model execution on CUDA."""

import netrc
import os
import re
import sys

from admit import HOLDOUT_SHA, WARM_SHA
from audit import ROOT, TARGET, read, save, sha
from contract import SPEC_SHA, legacy, provenance
from holdout import check_seed
from serve import OLD_STAGE1, cli, pilot_ids


def test_receipt(name, pattern):
    logs = ROOT / "logs"
    assert name.startswith("ol30-") and "/" not in name
    rc = (logs / f"{name}.rc").read_text().strip()
    log = logs / f"{name}.log"
    text = log.read_text()
    assert rc == "0" and re.search(pattern, text) and " skipped" not in text
    return sha(log)


def full_width_cpu():
    """Repeat the real BF16 shape regression before issuing a relay receipt."""
    import torch
    from specforge.algorithms.objectives.lcsh import phases

    from contract import load_draft
    from probe import tail

    torch.manual_seed(1)
    model, obj = load_draft()
    model.eval()
    ids = torch.arange(21, 33)[None]
    batch = {
        "input_ids": ids,
        "loss_mask": torch.ones_like(ids),
        "attention_mask": torch.ones_like(ids, dtype=torch.bool),
        "hidden_states": torch.randn(1, 12, 10240, dtype=torch.bfloat16),
        "anchors": torch.tensor([[3]]),
        "anchor_keep": torch.tensor([[True]]),
    }
    cases = []
    with torch.no_grad():
        shallow = torch.randn(1, 1, 3, 10240, dtype=torch.bfloat16)
        for h in (1, 2, 3, 4):
            outputs = []
            for w in (7, 8):
                batch.update(lcsh_h=torch.tensor([[h]]), lcsh_w=torch.tensor([[w]]))
                batch.update(lcsh_valid=phases(batch["lcsh_h"]) > 0)
                kv = []
                x = tail(model, batch, "replay", shallow, kv)
                assert len(kv) == 5 and x.shape == (7, 2048) and x.isfinite().all()
                assert all(
                    t.isfinite().all() and t.shape == (2, 3, 16, 128) for t in kv
                )
                run = obj(
                    dict(
                        batch,
                        lcsh_shallow=shallow,
                        lcsh_slots=torch.arange(0 if h == 1 else 3),
                    ),
                    step=0,
                    total_steps=256,
                )
                assert (
                    torch.isfinite(run.loss)
                    and int(run.ratios["first_tail_acc"][1]) == 1
                )
                assert int(run.ratios["tail_recall_at_k"][1]) == w - h
                case = {"h": h, "W": w, "loss": float(run.loss)}
                if h == 1 and w == 8:
                    pure = obj(
                        {k: v for k, v in batch.items() if not k.startswith("lcsh_")},
                        step=0,
                        total_steps=256,
                    )
                    torch.testing.assert_close(run.loss, pure.loss, rtol=0, atol=0)
                    for key in pure.ratios:
                        torch.testing.assert_close(
                            run.ratios[key], pure.ratios[key], rtol=0, atol=0
                        )
                    case["pure_loss"] = float(pure.loss)
                outputs.append(x)
                cases.append(case)
                print(case, flush=True)
            assert torch.equal(*outputs)
    return cases


def certify():
    import torch
    from specforge.algorithms.objectives.lcsh import plan
    from tokenizers import Tokenizer

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and not torch.cuda.is_initialized()
    source = provenance()
    assert (
        source["sglang"] == os.environ["OL30_PIN"] and source["specforge"] == SPEC_SHA
    )
    assert netrc.netrc(os.environ["NETRC"]).authenticators("api.wandb.ai")
    assert (
        sha(ROOT / "evidence/holdout.json") == HOLDOUT_SHA
        and sha(ROOT / "evidence/warm-start.json") == WARM_SHA
    )
    for p in (
        "model.pt",
        "complete.json",
        "canonical/config.json",
        "canonical/model.safetensors",
    ):
        path = ROOT / "seed-checkpoints/step-0013961" / p
        assert path.stat().st_mode & 0o777 == 0o400
        assert sha(path) == read(ROOT / "evidence/gate0.json")["checkpoint"][p]
    assert sha(TARGET / "tokenizer.json") == legacy().TOKENIZER_JSON_SHA
    raw = Tokenizer.from_file(str(TARGET / "tokenizer.json"))
    assert raw.decode([3, 198], skip_special_tokens=False) == "<think>\n"
    groups = pilot_ids(192)
    assert len({g for g, _ in groups}) == 192 and all(
        ids[-2:] == [3, 198] for _, ids in groups
    )
    ids = torch.tensor([[5, 5, 5, 5, 5, 5, 5, 5]])
    assert (
        plan(
            {"input_ids": ids, "loss_mask": torch.ones_like(ids)},
            ["warmup"],
            0,
            head=4,
            width=8,
        )["anchor_keep"].sum()
        == 4
    )
    for version in ("AR", "Pure", "LCS", "V1", "V3", "Baseline"):
        cmd = cli(version, None if version in ("AR", "LCS") else OLD_STAGE1, 1, 29861)
        assert "sglang.launch_server" in cmd
    logs = {
        sys.argv[1]: test_receipt(sys.argv[1], r"\b64 passed\b"),
        sys.argv[2]: test_receipt(sys.argv[2], r"\b\d+ passed\b"),
    }
    assert source["sglang"] in (ROOT / f"logs/{sys.argv[2]}.log").read_text()
    assert source["specforge"] in (ROOT / f"logs/{sys.argv[1]}.log").read_text()
    binding = check_seed()
    cases = full_width_cpu()
    assert not torch.cuda.is_initialized() and provenance() == source
    result = {
        "source": source,
        "passed": True,
        "gpu_tests": 0,
        "cpu_logs": logs,
        "seed": binding,
        "real_cpu_cases": cases,
        "groups": len(groups),
    }
    save(ROOT / f"evidence/gate1-{source['sglang']}.json", result)
    print(result)


if __name__ == "__main__":
    certify()
