"""Isolated native TP1 prefill. Only the test invocation installs hooks."""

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
    MODEL,
    OVERRIDES,
    RAW,
    TAPS,
    provenance,
    read,
    require_environment,
    save,
)


def load(length, port):
    from sglang.benchmark import one_batch as b
    from sglang.srt.server_args import prepare_server_args

    opts = prepare_server_args(
        [
            "--model-path",
            str(RAW),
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
            str(length + 64),
            "--max-total-tokens",
            str(length + 64),
            "--mem-fraction-static",
            "0.25",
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
    bench, _ = b.load_model(opts, ports, 0, 0)
    model = bench.torch_runner.model
    assert model.loaded_tensor_count == 507 and len(model.model.layers) == 72
    assert (
        model.config.total_ut_steps == 4 and model.config.logical_attention_layers == 96
    )
    model.set_dflash_layers_to_capture(TAPS)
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


def features(model):
    assert tuple(model.model.dflash_features) == tuple(TAPS)
    value = (
        torch.cat([model.model.dflash_features[i] for i in TAPS], dim=-1)
        .cpu()
        .contiguous()
    )
    assert (
        value.dtype == torch.bfloat16
        and value.shape[1] == 12800
        and torch.isfinite(value).all()
    )
    return value


def diagnose(bench, model, folder, inputs):
    from specforge.checkpoint.target import TargetWeights
    from common import VIEW

    for ids in ([], [95], [96], [-1], [7, 7], [47, 7], [True]):
        try:
            model.set_dflash_layers_to_capture(ids)
        except ValueError:
            continue
        raise AssertionError(ids)
    table = TargetWeights(VIEW)
    head = model.get_dflash_lm_head()
    ptr = head.weight.data_ptr()
    model._refresh_dflash_head()
    assert (
        ptr == head.weight.data_ptr()
        and not head.state_dict()
        and head.org_vocab_size == 131072
    )
    ref = table.resolve("lm_head").read()
    scalar = model.lm_head.logit_scale.float() / (0.0177 * 2560**0.5)
    old = (model.lm_head.weight.float() * scalar[:, None]).bfloat16().cpu()
    counts = dict(
        scalar_div=int((old != ref).sum()), actual=int((head.weight.cpu() != ref).sum())
    )
    print("BF16 head differences", counts, flush=True)
    assert counts["actual"] == 0
    del old, ref
    for name, ids in inputs.items():
        if name not in ("short", "1025", "2049"):
            continue
        observed = {i: [] for i in (15, 55, 69, 71)}
        handles = [
            model.model.layers[i].register_forward_hook(
                lambda m, args, out, i=i: observed[i].append(out.clone())
            )
            for i in observed
        ]
        try:
            before = run(bench, ids)
        finally:
            for handle in handles:
                handle.remove()
        value = features(model)
        assert [len(x) for x in observed.values()] == [1, 4, 1, 1]
        gold = torch.cat([observed[15][0], *observed[55][1:], observed[69][0]], -1)
        assert torch.equal(value, gold.cpu())
        torch.save(value, folder / f"{name}.pt")
        post = observed[71][0][-32:]
        native = model.logits_processor._compute_lm_head(post, model.lm_head)
        h = post.float() * 2560**0.5
        folded = torch.nn.functional.linear(h.bfloat16(), head.weight).float()
        raw = torch.nn.functional.linear(post.float(), model.lm_head.weight.float()) * (
            model.lm_head.logit_scale.float() / 0.0177
        )
        identity = torch.nn.functional.linear(h, model.lm_head.weight.float()) * (
            model.lm_head.logit_scale.float() / (0.0177 * 2560**0.5)
        )
        assert torch.isfinite(folded).all() and torch.allclose(
            raw, identity, atol=0.001, rtol=1e-4
        )
        diff = (folded - native).float()
        top1 = (native.argmax(-1) == folded.argmax(-1)).float().mean().item()
        left, right = (x.topk(32).indices for x in (native, folded))
        overlap = (left[:, :, None] == right[:, None, :]).any(-1).float().mean().item()
        rmse = diff.square().mean().sqrt().item()
        stats = dict(
            rmse=rmse,
            max_abs=diff.abs().max().item(),
            top1=top1,
            top32=overlap,
            fp32_max=(raw - identity).abs().max().item(),
            shape=list(value.shape),
        )
        print(name, stats, flush=True)
        save(folder / f"{name}.json", stats)
        assert overlap >= 0.85 and top1 >= 0.8 and rmse < 0.35
        model.model.dflash_layer_ids = ()
        assert torch.equal(before, run(bench, ids))
        model.set_dflash_layers_to_capture(TAPS)
    try:
        model.load_weights([])
    except RuntimeError as e:
        assert "Rebuild" in str(e)
    else:
        raise AssertionError("hot reload allowed")
    save(
        folder / "evidence.json",
        dict(
            taps=TAPS,
            heads_equal=True,
            differences=counts,
            hook_exact=True,
            logits_unchanged=True,
        ),
    )


def main():
    require_environment()
    parent = os.getppid()
    if (
        ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) != 0
        or os.getppid() != parent
    ):
        raise RuntimeError("Lost parent")
    p = argparse.ArgumentParser()
    p.add_argument("--model-key", default=MODEL, choices=[MODEL])
    p.add_argument("--fd", type=int)
    p.add_argument("--directory", type=Path, required=True)
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--port", type=int, default=27460)
    p.add_argument("--diagnose", type=Path)
    a = p.parse_args()
    info = provenance()
    bench, model = load(a.max_length, a.port)
    with torch.inference_mode():
        if a.diagnose:
            diagnose(bench, model, a.directory, read(a.diagnose))
            return
        with socket.socket(fileno=a.fd) as sock, sock.makefile("rw") as control:
            info.update(ready=True, pid=os.getpid(), R=4, physical_layers=72, taps=TAPS)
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
                        shape=(len(rows), width, 12800),
                    )
                    result[:] = 0
                    for i, ids in enumerate(rows):
                        assert 0 < len(ids) <= width
                        run(bench, ids)
                        result[i, : len(ids)] = (
                            features(model).view(torch.uint16).numpy()
                        )
                    result.flush()
                    del result
                    print('{"ok":true}', file=control, flush=True)
                except Exception:
                    print(
                        json.dumps(dict(ok=False, error=traceback.format_exc())),
                        file=control,
                        flush=True,
                    )


if __name__ == "__main__":
    main()
