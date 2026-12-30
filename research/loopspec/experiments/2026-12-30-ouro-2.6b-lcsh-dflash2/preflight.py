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
        sys.argv[1]: test_receipt(sys.argv[1], r"\b63 passed\b"),
        sys.argv[2]: test_receipt(sys.argv[2], r"\b\d+ passed\b"),
    }
    assert source["sglang"] in (ROOT / f"logs/{sys.argv[2]}.log").read_text()
    binding = check_seed()
    assert not torch.cuda.is_initialized() and provenance() == source
    result = {
        "source": source,
        "passed": True,
        "gpu_tests": 0,
        "cpu_logs": logs,
        "seed": binding,
        "groups": len(groups),
    }
    save(ROOT / "evidence/gate1.json", result)
    print(result)


if __name__ == "__main__":
    certify()
