"""Phase 0 target capture + temporary DFlash2 real SGLang reload gate."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from common import HERE, get_spec, provenance, read, save
from preflight import prepare
from service import server


def reload_model(model_key, draft_path, folder, inputs, gpu, expected_uuid=None):
    spec = get_spec(model_key)
    cap = 16384 if model_key == "raven" else 16384
    ctx = 4096
    with server(
        model_key,
        folder,
        gpu,
        "dflash2",
        draft_path,
        bs=1,
        capacity=cap,
        context=ctx,
        expected=expected_uuid,
    ) as (run, device):
        rows = {}
        for key in ("short", "1025", "2049"):
            for sample in (False, True):
                out = run([inputs[key]], 24, sample)[0]
                assert out["output_ids"] and out["meta"]["spec_verify_ct"] > 0
                rows[f"{key}-{sample}"] = dict(
                    len=len(out["output_ids"]),
                    spec_verify_ct=out["meta"]["spec_verify_ct"],
                    spec_accept_length=out["meta"].get("spec_accept_length"),
                    finish=out["meta"].get("finish_reason"),
                )
    save(
        folder / "reload.json",
        dict(model_key=model_key, uuid=device["uuid"], rows=rows, passed=True),
    )
    return device["uuid"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", choices=["raven", "huginn"], required=True)
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--dest", type=Path, required=True)
    a = p.parse_args()
    spec = get_spec(a.model_key)
    dest = a.dest
    dest.mkdir(parents=True, exist_ok=True)
    pre = prepare(a.model_key, dest / "preflight")
    inputs_path = dest / "preflight/inputs.json"
    inputs = read(inputs_path)
    # Run capture_worker --diagnose on the assigned GPU.
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu))
    for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        env.pop(k, None)
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(HERE / "capture_worker.py"),
            "--model-key",
            a.model_key,
            "--directory",
            str(dest / "diagnose"),
            "--max-length",
            str(spec["max_length"]),
            "--port",
            str(27800 + 20 * a.gpu),
            "--diagnose",
            str(inputs_path),
        ],
        env=env,
        check=True,
    )
    diag = read(dest / "diagnose/capture-diagnose.json")
    assert diag["passed"] is True
    uuid = reload_model(
        a.model_key,
        Path(pre["export_dir"]),
        dest / "reload",
        inputs,
        a.gpu,
    )
    report = dict(
        model_key=a.model_key,
        uuid=uuid,
        source=provenance(),
        preflight=pre["passed"],
        diagnose=diag,
        reload=read(dest / "reload/reload.json"),
        passed=True,
    )
    save(dest / "gate-target.json", report)
    print("gate_target PASSED", a.model_key, uuid, flush=True)


if __name__ == "__main__":
    main()
