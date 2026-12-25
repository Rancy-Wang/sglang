"""Isolated native TP1 prefill capture for Raven-Llama-3.2 / Huginn-3.5B (R=32)."""

import argparse
from array import array
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import traceback

import numpy as np
import torch
from common import (
    OVERRIDES,
    get_spec,
    provenance,
    read,
    require_environment,
    check_stops,
    save,
)


def load(spec, max_length, port):
    from sglang.benchmark import one_batch as b
    from sglang.srt.server_args import prepare_server_args

    context = min(4096, max_length) if spec["model_key"] == "huginn" else max_length + 64
    opts = prepare_server_args(
        [
            "--model-path",
            str(spec["target"]),
            "--port",
            str(port),
            "--json-model-override-args",
            json.dumps(OVERRIDES),
            "--dtype",
            "bfloat16",
            "--attention-backend",
            "triton",
            "--sampling-backend",
            "pytorch",
            "--sampling-defaults",
            "model",
            "--max-running-requests",
            "1",
            "--page-size",
            "1",
            "--disable-overlap-schedule",
            "--disable-radix-cache",
            "--chunked-prefill-size",
            "-1",
            "--cuda-graph-backend-decode",
            "disabled",
            "--cuda-graph-backend-prefill",
            "disabled",
            "--context-length",
            str(context),
            "--max-total-tokens",
            str(context),
            "--mem-fraction-static",
            str(spec["capture_mem_fraction"]),
            "--triton-attention-num-kv-splits",
            "8",
            "--random-seed",
            "0",
        ]
    )
    opts.resolve_once()
    b._set_envs_and_config(opts)
    ports = b.PortArgs.init_new(opts)
    b.publish(
        opts,
        role="scheduler",
        ranks=b.SpawnRanks(
            world_rank=b.spawn_world_rank(opts, tp_rank=0, pp_rank=0), gpu_id=0
        ),
    )
    b._init_process_global_configs()
    from sglang.srt.utils.hf_transformers.recurrent import patch_recurrent_tokenizer
    from transformers import PreTrainedTokenizerFast

    bench, tok = b.load_model(opts, ports, 0, 0)
    assert isinstance(tok, PreTrainedTokenizerFast)
    # one_batch bypasses Scheduler.init_tokenizer and the TP worker.
    effective = bench.torch_runner.model_config
    patch_recurrent_tokenizer(effective, tok)
    check_stops(spec, effective)
    model = bench.torch_runner.model
    assert model.config.mean_recurrence == 32
    assert model.config.post_kv_repeats == 1
    assert model.config.recurrent_init_mode == "position"
    assert abs(float(model.get_dflash_noise_embedding_scale()) - spec["embed_scale"]) < 1e-6
    model.set_dflash_layers_to_capture(spec["taps"])
    return bench, model


def run(bench, ids):
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    bench.clear()
    req = Req(
        rid="capture",
        origin_input_text="",
        origin_input_ids=array("q", ids),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    req.full_untruncated_fill_ids = req.origin_input_ids
    req.logprob_start_len = -1
    req.extend_end = len(ids)
    return bench.extend([req])[1].detach().clone()


def features(model, spec):
    taps = spec["taps"]
    dim = len(taps) * spec["hidden_size"]
    assert tuple(model.dflash_features) == tuple(taps)
    value = torch.cat([model.dflash_features[i] for i in taps], dim=-1).cpu().contiguous()
    assert value.dtype == torch.bfloat16 and value.shape[1] == dim and torch.isfinite(value).all()
    return value


def diagnose(bench, model, spec, folder, inputs):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    taps = spec["taps"]
    logical = spec["logical_layers"]
    for bad in ([], [logical], [-1], [taps[0], taps[0]], [True]):
        try:
            model.set_dflash_layers_to_capture(bad)
        except ValueError:
            continue
        raise AssertionError(bad)
    model.set_dflash_layers_to_capture(taps)

    results = {}
    for name, ids in inputs.items():
        if name not in ("short", "1025", "2049"):
            continue
        before = run(bench, ids)
        value = features(model, spec)
        # Re-run with capture disabled and verify exact logit invariance.
        model.dflash_layer_ids = ()
        after = run(bench, ids)
        model.set_dflash_layers_to_capture(taps)
        assert torch.equal(before, after), (name, "logits changed with capture")
        # Determinism check for position-keyed R32 init.
        repeat = run(bench, ids)
        value2 = features(model, spec)
        assert torch.equal(before, repeat), (name, "R32 position init nondeterministic")
        assert torch.equal(value, value2), (name, "R32 captured features nondeterministic")
        # Verify scaled embed table matches SpecForge convention on token sample.
        sample_ids = torch.tensor(ids[:16], device=model.embed_tokens.weight.device)
        sgl_emb = model.embed_tokens(sample_ids) * float(model.get_dflash_noise_embedding_scale())
        assert torch.isfinite(sgl_emb).all()
        results[name] = dict(
            shape=list(value.shape),
            norm=float(value.float().norm().item()),
            logits_invariant=True,
            deterministic=True,
        )
        print("diagnose", spec["model_key"], name, results[name], flush=True)

    # Compare against SpecForge TargetWeights embed_tokens & lm_head on GPU tensor copy.
    from specforge.checkpoint.target import TargetWeights

    table = TargetWeights(spec["target"])
    scale = float(model.get_dflash_noise_embedding_scale())
    emb_ref = table.resolve("embed_tokens").read((slice(0, 64), slice(None))).to(torch.bfloat16)
    emb_actual = (
        model.embed_tokens.weight[:64].detach().cpu().float() * scale
    ).to(torch.bfloat16)
    head_ref = table.resolve("lm_head").read((slice(0, 64), slice(None))).to(torch.bfloat16)
    head_actual = model.lm_head.weight[:64].detach().cpu().to(torch.bfloat16)
    assert torch.equal(head_ref, head_actual), "lm_head mismatch vs SpecForge"
    emb_exact = bool(torch.equal(emb_ref, emb_actual))
    emb_rel_l2 = float(
        (emb_ref.float() - emb_actual.float()).norm().item()
        / max(emb_ref.float().norm().item(), 1e-12)
    )
    if scale == 1.0:
        assert emb_exact, f"embed_tokens mismatch vs SpecForge (rel_l2={emb_rel_l2})"
    else:
        torch.testing.assert_close(emb_ref, emb_actual, rtol=0.01, atol=0.0625)
        assert emb_rel_l2 < 0.005, f"scaled embed_tokens rel_l2 too high: {emb_rel_l2}"

    report = dict(
        model_key=spec["model_key"],
        taps=taps,
        embed_scale=scale,
        stops=check_stops(spec, bench.torch_runner.model_config),
        embed_exact_match=emb_exact,
        embed_rel_l2=emb_rel_l2,
        head_exact_match=True,
        cases=results,
        passed=True,
    )
    save(folder / "capture-diagnose.json", report)
    print("capture-diagnose PASSED", spec["model_key"], flush=True)


def main():
    require_environment()
    parent = os.getppid()
    if (
        ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0
        or os.getppid() != parent
    ):
        raise RuntimeError("Lost parent")
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", required=True, choices=["raven", "huginn"])
    p.add_argument("--fd", type=int)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--port", type=int, default=27560)
    p.add_argument("--diagnose", type=Path)
    a = p.parse_args()
    spec = get_spec(a.model_key)
    dim = len(spec["taps"]) * spec["hidden_size"]
    info = provenance()
    bench, model = load(spec, a.max_length, a.port)
    with torch.inference_mode():
        if a.diagnose:
            diagnose(bench, model, spec, a.directory, read(a.diagnose))
            return
        with socket.socket(fileno=a.fd) as sock, sock.makefile("rw") as control:
            info.update(
                ready=True,
                pid=os.getpid(),
                model_key=a.model_key,
                R=32,
                physical_layers=spec["physical_layers"],
                logical_layers=spec["logical_layers"],
                taps=spec["taps"],
                feature_dim=dim,
            )
            print(json.dumps(info), file=control, flush=True)
            for line in control:
                request = json.loads(line)
                if request.get("close"):
                    break
                try:
                    rows, width = request["input_ids"], request["padded_length"]
                    assert 0 < width <= a.max_length
                    result = np.lib.format.open_memmap(
                        a.directory / "features.npy",
                        mode="w+",
                        dtype=np.uint16,
                        shape=(len(rows), width, dim),
                    )
                    result[:] = 0
                    for i, ids in enumerate(rows):
                        assert 0 < len(ids) <= width
                        run(bench, ids)
                        feats = features(model, spec)
                        result[i, : len(ids)] = feats.view(torch.uint16).numpy()
                    result.flush()
                    del result
                    print(json.dumps({"ok": True}), file=control, flush=True)
                except BaseException as exc:
                    traceback.print_exc()
                    print(
                        json.dumps({"ok": False, "error": repr(exc)}),
                        file=control,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
