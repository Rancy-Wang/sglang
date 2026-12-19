"""Validate full-depth native ModelRunner decode against an independent reference."""

import hashlib
import json
import os
import sys
from array import array
from pathlib import Path

import sglang
import torch
from reference import Reference
from sglang.benchmark import one_batch as bench
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    compute_attention_and_moe_layers,
)
from sglang.srt.server_args import prepare_server_args

M = Path(os.environ["M"])
SIZES = (1, 2, 4, 8, 16)


def render(tok, question):
    text = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
    )
    return tok.encode(text, add_special_tokens=False)


def examples(tok):
    dates = "\n".join(f"Shipment {i} arrived on day {i + 2}." for i in range(115))
    small = render(tok, "What is 17 + 25? Return only the number.")
    big = render(
        tok, dates + "\nOn which day did shipment 93 arrive? Give only the number."
    )
    assert len(small) < 1024 < len(big) < 2040, (len(small), len(big))
    return [small, big]


def native(port, loops, mode):
    opts = {"n_recurrent_loops": loops, "recurrent_kv_cache_mode": mode}
    args = prepare_server_args(
        [
            "--model-path",
            str(M),
            "--port",
            str(port),
            "--dtype",
            "bfloat16",
            "--json-model-override-args",
            json.dumps(opts),
            "--context-length",
            "2048",
            "--max-running-requests",
            "17",
            "--max-total-tokens",
            "8192",
            "--mem-fraction-static",
            "0.68",
            "--attention-backend",
            "triton",
            "--sampling-backend",
            "pytorch",
            "--sampling-defaults",
            "model",
            "--random-seed",
            "0",
            "--disable-radix-cache",
            "--page-size",
            "1",
            "--disable-overlap-schedule",
            "--chunked-prefill-size",
            "-1",
            "--cuda-graph-backend-decode",
            "full",
            "--cuda-graph-bs-decode",
            *map(str, SIZES),
            "--cuda-graph-backend-prefill",
            "disabled",
        ]
    )
    args.resolve_once()
    bench._set_envs_and_config(args)
    ports = bench.PortArgs.init_new(args)
    bench.publish(
        args,
        role="scheduler",
        ranks=bench.SpawnRanks(
            world_rank=bench.spawn_world_rank(args, tp_rank=0, pp_rank=0), gpu_id=0
        ),
    )
    bench._init_process_global_configs()
    bench.configure_logger(args, prefix=" Dory")
    return bench.load_model(args, ports, 0, 0)


@torch.inference_mode()
def run(model, ids, bs, graph):
    r = model.torch_runner
    actual = r.decode_cuda_graph_runner
    forward = r.forward
    flags = []
    observed = []
    handle = None
    if not graph:
        attn = next(
            layer.mixer for layer in r.model.model.layers if not layer.dory_mlp_only
        )
        handle = attn.qkv_proj.register_forward_pre_hook(
            lambda _module, args: observed.append(len(args[0]))
        )

    def observe(*a, **kw):
        out = forward(*a, **kw)
        flags.append(bool(out.can_run_graph))
        return out

    try:
        r.forward = observe
        if not graph:
            r.decode_cuda_graph_runner = None
        model.clear()
        reqs = []
        for i in range(bs):
            req = bench.Req(
                rid=i,
                origin_input_text="",
                origin_input_ids=array("q", ids),
                sampling_params=bench.SamplingParams(temperature=0, max_new_tokens=4),
            )
            req.full_untruncated_fill_ids = req.origin_input_ids
            req.logprob_start_len = -1
            req.extend_end = len(ids)
            reqs.append(req)
        token, logits, batch = model.extend(reqs)
        rows = [logits.float().cpu()]
        generated = [token.cpu().tolist()]
        for _ in range(2):
            token, logits = model.decode(token, batch)
            rows.append(logits.float().cpu())
            generated.append(token.cpu().tolist())
        if not graph:
            # SGLang receives the actual prompt and batch rows, including B=1.
            assert observed == [bs * len(ids), bs, bs], observed
        assert flags == [False, graph, graph], flags
        data = torch.stack(rows)
        assert list(data.shape) == [3, bs, 131072] and data.isfinite().all()
        assert generated == data.argmax(-1).tolist(), generated
        return data, flags
    finally:
        if handle is not None:
            handle.remove()
        r.decode_cuda_graph_runner = actual
        r.forward = forward


def compare(x, y):
    delta = (x - y).float()
    return {
        "max_abs": delta.abs().max().item(),
        "rmse": delta.square().mean().sqrt().item(),
        "ids": x.argmax(-1).tolist(),
        "expected": y.argmax(-1).tolist(),
        "same": torch.equal(x.argmax(-1), y.argmax(-1)),
    }


def verify(folder, port, loops, mode):
    assert (
        Path(sglang.__file__)
        .resolve()
        .is_relative_to(Path(os.environ["REPO"]).resolve() / "python")
    )
    model, tok = native(port, loops, mode)
    r = model.torch_runner
    mc = r.model_config
    config = mc.hf_config
    layers = compute_attention_and_moe_layers(r.model.model)
    slots = 16 + 20 * (loops if mode == "per_loop" else 1)
    assert config.n_recurrent_loops == loops and config.recurrent_kv_cache_mode == mode
    assert mc.get_default_sampling_params()["top_k"] == -1, (
        mc.get_default_sampling_params()
    )
    assert mc.hf_eos_token_id == {2, 11}, mc.hf_eos_token_id
    assert r.model.loaded_tensor_count == 507
    assert r.layer_info.num_effective_layers == slots and r.layer_info.end_layer == 72
    assert [a.layer_id for a in layers.attention_layers] == list(range(slots))
    assert len(layers.mha_companion_layers) == slots
    assert sum(a.dory_window == 1024 for a in layers.attention_layers) == slots * 3 // 4
    assert r.decode_cuda_graph_runner is not None
    assert set(SIZES) <= set(r.decode_cuda_graph_runner.capture_bs)
    template = (M / "chat_template.jinja").read_text()
    assert tok.chat_template == template
    inputs = examples(tok)
    evidence = {
        "source": sglang.__file__,
        "torch": torch.__version__,
        "loops": loops,
        "mode": mode,
        "slots": slots,
        "weights": r.model.loaded_tensor_count,
        "template_sha256": hashlib.sha256(template.encode()).hexdigest(),
        "capture_bs": list(r.decode_cuda_graph_runner.capture_bs),
        "eos": sorted(mc.hf_eos_token_id),
        "defaults": mc.get_default_sampling_params(),
        "prompt_ids": inputs,
        "reference": [],
        "graphs": [],
    }
    ref = Reference(M, loops, mode)
    for ids in inputs:
        ref.reset()
        scores = [ref.forward(ids)]
        for _ in range(2):
            scores.append(ref.forward([int(scores[-1].argmax())]))
        target = torch.stack(scores).cpu()
        for bs in SIZES if len(ids) < 1024 else (1,):
            eager, _ = run(model, ids, bs, False)
            graph, flags = run(model, ids, bs, True)
            row = dict(length=len(ids), bs=bs, replays=flags, **compare(graph, eager))
            evidence["graphs"].append(row)
            if bs == 1:
                for step in range(3):
                    evidence["reference"].append(
                        dict(
                            length=len(ids),
                            step=step,
                            **compare(graph[step, 0], target[step]),
                        )
                    )
                torch.save(
                    {"reference": target, "native": graph, "eager": eager},
                    folder / f"logits-{len(ids)}.pt",
                )
            (folder / "progress.json").write_text(json.dumps(evidence))
            print("graph", row["length"], bs, row["max_abs"], row["same"], flush=True)
    for row in evidence["reference"] + evidence["graphs"]:
        print(
            "check",
            row["length"],
            row.get("step"),
            row["max_abs"],
            row["rmse"],
            row["same"],
        )
    assert all(
        row["same"] and row["max_abs"] <= 2 and row["rmse"] <= 0.35
        for row in evidence["reference"] + evidence["graphs"]
    )
    assert all(row["max_abs"] == 0 for row in evidence["graphs"])
    bench.destroy_model_parallel()
    bench.destroy_distributed_environment()
    (folder / "evidence.json").write_text(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    verify(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
