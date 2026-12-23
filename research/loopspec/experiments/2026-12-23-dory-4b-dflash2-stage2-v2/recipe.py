"""Common fail-closed inputs for the isolated 2026-12-23 experiment."""

import os
from pathlib import Path
import subprocess
import sys

from common import (
    ROOT,
    STAGE1,
    STAGE2,
    hashes,
    read,
    sha,
    provenance,
    revision,
    require_environment,
)
from phase0_diag import EXPECTED_SHAS, PREV_ROOT, STAGE2_V2, OUT_DIR

TASK = Path(__file__).resolve().parent
DRIVER = Path(os.environ["D2_DRIVER"])
POOLS = PREV_ROOT / "prompts/pools"
LEGACY = PREV_ROOT / "datasets/epoch1"
V1 = PREV_ROOT / "datasets/onpolicy100k"
SEED = PREV_ROOT / "seed-checkpoints/epoch1"
SEED_SHA = "7d87ac9b03a8fb25581ee39fff5ac4554776031636d6e772e3fcc72a75122972"
DATA = ROOT / "datasets/onpolicy100k-v2"
RUNTIME = "97d8b5daa8043218b29951de23b255d33997280a"


def sources():
    require_environment()
    assert ROOT.name == TASK.name == "2026-12-23-dory-4b-dflash2-stage2-v2"
    assert ROOT.resolve() == Path.home() / "experiments/loopspec" / TASK.name
    assert PREV_ROOT.resolve() == ROOT.parent / "2026-12-19-dory-4b-dflash2"
    assert STAGE2_V2 == STAGE1.with_name(STAGE1.name + "-onpolicy-20261223")
    assert TASK.is_relative_to(DRIVER) and not sys.flags.optimize
    assert (
        subprocess.check_output(
            ["git", "-C", str(DRIVER), "branch", "--show-current"]
        ).strip()
        == b"loopspec-test"
    )
    assert not subprocess.check_output(
        ["git", "-C", str(DRIVER), "status", "--porcelain"]
    )
    src = provenance()
    assert src["sglang_sha"] == RUNTIME
    return dict(src, driver_sha=revision(DRIVER), driver=str(TASK))


def protected(*, published=False):
    from gate_train import check_files

    if not published and os.path.lexists(STAGE2_V2):
        raise FileExistsError(STAGE2_V2)
    a, b = [read(PREV_ROOT / "evidence" / f"stage{i}-export.json") for i in (1, 2)]
    assert (
        hashes(SEED) == read(SEED.with_suffix(".sha256.json")) == a["seed"] == b["seed"]
    )
    assert a["seed"]["model.pt"] == SEED_SHA
    assert check_files(SEED)["weight_tensor_sha256"] == a["weights"]
    for model, report in [(STAGE1, a), (STAGE2, b)]:
        assert hashes(model) == report["published"]
        assert (
            report["published"]["model.safetensors"]
            == EXPECTED_SHAS[model / "model.safetensors"]
        )
    for path, digest in EXPECTED_SHAS.items():
        if path.parent not in (STAGE1, STAGE2):
            assert sha(path) == digest
    return dict(
        weights=a["weights"],
        protected={str(k): v for k, v in EXPECTED_SHAS.items()},
        seed=SEED_SHA,
        seed_manifest=sha(SEED / "complete.json"),
    )


def q8(gpu, name):
    from service import supervised

    work = OUT_DIR / name
    assert not work.exists() and work.parent == OUT_DIR
    ref = read(OUT_DIR / "verify-audit.json")
    assert ref["source"]["sglang_sha"] == sources()["sglang_sha"]
    cmd = [
        sys.executable,
        "-u",
        str(TASK / "phase0_diag.py"),
        "one-batch-audit",
        "--input",
        str(OUT_DIR / "verify-audit/one_batch_input.json"),
        "--output",
        str(work / "result.json"),
    ]
    with supervised(work, gpu, 27591, cmd) as (proc, guard, device):
        assert device["uuid"] == ref["uuid"]
        rc = proc.wait()
        guard.ready()
        if rc:
            raise SystemExit(rc)
    for k, r in read(work / "result.json").items():
        print(k, r["verify_q8"], flush=True)
        assert r["verify_q8"]["ok"]
        assert (
            r["verify_q8"]["logits"]["argmax"]
            == ref["server_comparisons"]["onpolicy_graph"][k]["token_at_pos"]
        )


if __name__ == "__main__":
    q8(int(sys.argv[1]), sys.argv[2])
