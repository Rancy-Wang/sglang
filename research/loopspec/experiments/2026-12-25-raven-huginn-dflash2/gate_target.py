"""Phase 0 target capture + temporary DFlash2 real SGLang reload gate."""

import argparse
from pathlib import Path
import sys

from common import HERE, get_spec, provenance, read, save
from preflight import prepare
from service import server, supervised


def reload_model(model_key, draft_path, folder, inputs, gpu, expected_uuid=None):
    cap = 16384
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
                assert out["meta"]["spec_num_proposed_drafts"] == 7 * out["meta"]["spec_verify_ct"]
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
    dest.mkdir(parents=True, exist_ok=False)
    pre = prepare(a.model_key, dest / "preflight")
    inputs_path = dest / "preflight/inputs.json"
    inputs = read(inputs_path)
    # Run capture_worker --diagnose on the assigned GPU.
    with supervised(
        dest / "diagnose", a.gpu, 27800 + 20 * a.gpu,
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
    ) as (proc, guard, device):
        rc = proc.wait()
        guard.ready()
        if rc:
            raise RuntimeError(("capture_worker", rc, dest / "diagnose/service.log"))
    diag = read(dest / "diagnose/capture-diagnose.json")
    assert diag["passed"] is True
    assert set(diag["cases"]) == {"short", "1025", "2049"}
    uuid = reload_model(
        a.model_key,
        Path(pre["export_dir"]),
        dest / "reload",
        inputs,
        a.gpu,
        expected_uuid=device["uuid"],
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
