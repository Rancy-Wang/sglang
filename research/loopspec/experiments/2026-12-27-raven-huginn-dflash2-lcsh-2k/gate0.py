"""GPU differential checks. Invoked as a supervised, single-UUID child."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import protocol as p
from protocol import require


def equal(x, y, name):
    require(
        x.shape == y.shape and x.dtype == y.dtype,
        (name, x.shape, y.shape, x.dtype, y.dtype),
    )
    diff = (x.float() - y.float()).abs().max().item()
    print(name, "max_abs_diff", diff, flush=True)
    require(diff == 0, (name, diff))
    return diff


def prefill(mr, prompt, report):
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
    )
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    model, rr, device = mr.model, mr.recurrent_runner, mr.device
    n = len(prompt)
    locs = torch.arange(1, n + 1, device=device)
    mr.req_to_token_pool.req_to_token[1, :n].copy_(locs)
    lengths = torch.tensor([n], dtype=torch.int32, device=device)
    fb = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.tensor(prompt, device=device),
        req_pool_indices=torch.tensor([1], device=device),
        seq_lens=lengths,
        seq_lens_sum=n,
        out_cache_loc=locs,
        positions=locs - 1,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        extend_seq_lens=lengths.clone(),
        extend_prefix_lens=torch.zeros_like(lengths),
        extend_start_loc=torch.zeros_like(lengths),
        extend_num_tokens=n,
        extend_seq_lens_cpu=[n],
        extend_prefix_lens_cpu=[0],
    )
    fb.attn_backend = mr.attn_backend
    mr.attn_backend.init_forward_metadata(fb)
    model.capture_recurrent_taps = False
    ref = model(fb.input_ids, fb.positions, fb).next_token_logits.clone()
    taps = [model.dflash_features[i].clone() for i in model.dflash_layer_ids]
    model.capture_recurrent_taps = True
    rows = torch.zeros_like(locs)
    state = rr.prepare(fb, token_rows=rows)
    for d in range(32):
        depths = torch.tensor([d], device=device)
        state = rr.advance(fb, state, depths, token_rows=rows)
    out = rr.finish(fb, state, depths, token_rows=rows)
    report["prefill"] = {
        i: equal(x, y, f"prefill-{i}")
        for i, x, y in zip(model.dflash_layer_ids, taps, state.features, strict=True)
    }
    report["target_logits"] = equal(ref, out.next_token_logits, "target logits")
    return fb, taps, state.features, ref[-1].argmax()


def decode(worker, fb, report, mixed):
    """Oracle uses the actual block output and unrolled index, independent of capture flags."""
    from sglang.srt.speculative.lcs_info import R32CycleGraph

    mr, bank = worker.model_runner, worker.bank
    model, dev = mr.model, mr.device
    ids, n = model.dflash_layer_ids, len(fb.input_ids)
    slots = torch.arange(n + 1, n + 33, device=dev)
    model.timeline_runtime.ensure_prefill(slots, {32})
    bank.private_slots[1:3].copy_(slots.view(2, 16))
    owners = torch.tensor([1, 2], device=dev)
    worker.req_to_token_pool.req_to_token[2, :n].copy_(fb.out_cache_loc)
    graph = R32CycleGraph(worker, 2, True, capture=False)
    graph.req_rows.copy_(owners)
    graph.bank_ids.copy_(owners)
    graph.lengths = torch.full_like(owners, n)
    graph.chain = torch.zeros((2, 8), device=dev, dtype=torch.long)
    graph.spec_len = torch.ones_like(owners)
    graph.tokens = fb.input_ids[:16].reshape(2, 8)
    graph.width = torch.full_like(owners, 8)
    graph.tail_mask = torch.zeros((2, 9, 16), device=dev, dtype=torch.bool)
    graph.tail_mask[:, :, :8] = torch.ones(9, 8, device=dev, dtype=torch.bool).tril()
    graph.positions = n + torch.arange(9, device=dev).expand(2, -1)
    batch = graph.forward_batches[9]
    batch.positions.copy_(graph.positions.flatten())
    hidden = torch.zeros(
        2, 9, model.config.hidden_size, dtype=torch.bfloat16, device=dev
    )
    graph.injected = torch.zeros_like(hidden[:, :8])
    graph.hybrid_features = torch.full_like(
        hidden[:, :8, None].expand(-1, -1, 5, -1), -123
    )
    oracle = graph.hybrid_features.clone()
    counts = [[0] * 5 for _ in range(2)]
    blocks = {
        blk: (role, i)
        for role in ("pre", "core", "post")
        for i, blk in enumerate(getattr(model, role))
    }
    original = model._capture_dflash_block
    pre, core = len(model.pre), len(model.core)

    def observe(block, x, groups):
        role, index = blocks[block]
        step = visits.get(block, 0)
        visits[block] = step + 1
        for row, phase in enumerate(phases):
            if role == "pre" and phase != 0 or role == "post" and phase != 7:
                continue
            offset = {
                "pre": 0,
                "core": pre + (4 * phase + step) * core,
                "post": pre + 32 * core,
            }
            if offset[role] + index in ids:
                col = ids.index(offset[role] + index)
                oracle[row, :, col].copy_(x.view(2, 9, -1)[row, :8])
                counts[row][col] += 1
        original(block, x, groups)

    errors = []
    with patch.object(model, "_capture_dflash_block", observe):
        for phase in range(9 if mixed else 8):
            phases = [phase % 8, max(0, phase - 1) if mixed else phase]
            graph.phases = torch.tensor(phases, device=dev)
            graph.fixed_phase = None if mixed else phase
            visits = {}
            carried, _ = graph.advance_model(hidden, batch, graph.phases == 0)
            hidden[:, :8].copy_(carried.view_as(hidden)[:, :8])
            errors.append(
                equal(oracle, graph.hybrid_features, f"mixed={mixed} {phases}")
            )
    require(all(min(row) >= 1 for row in counts), counts)
    report["mixed" if mixed else "fixed"] = {"per_phase": errors, "writes": counts}


def draft_step(args, worker, path, fb, taps, features, anchor, report):
    """Hold paged attention geometry fixed to isolate config, load, RoPE and tail math."""
    from safetensors.torch import load_file
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.layers.rotary_embedding import factory
    from sglang.srt.models.dflash import DFlash2DraftModel
    from sglang.srt.speculative.lcs_info import HybridTailGraph

    mr, h = worker.model_runner, worker.hybrid
    cfg = ModelConfig.from_server_args(
        args, model_path=str(path), is_draft_model=True
    ).hf_config
    # Avoid a false equality from get_rope returning the same memoized module.
    with patch.dict(factory._ROPE_DICT, clear=True), torch.device(mr.device):
        pure = DFlash2DraftModel(cfg)
    ropes = [layer.self_attn.rotary_emb for layer in pure.layers]
    tables = [rope.cos_sin_cache for rope in ropes]
    pure.to(dtype=torch.bfloat16).eval()
    report["rope"] = []
    for rope, table, layer in zip(ropes, tables, h.model.layers, strict=True):
        rope.cos_sin_cache = table
        actual = layer.self_attn.rotary_emb.cos_sin_cache
        require(table.data_ptr() != actual.data_ptr(), "aliased tables")
        report["rope"].append(equal(table, actual, "RoPE"))
    report["rope_parameters"] = cfg.rope_parameters
    pure.load_weights(load_file(str(path / "model.safetensors")).items())
    pure.set_block_size(8)
    pure.lm_head = mr.model.lm_head
    ref = pure.project_target_hidden(torch.cat(taps, -1))
    projected = h.project(features)
    report["projection"] = equal(ref, projected, "projection")
    h.allocate_context(worker)
    h.append_context(projected, fb.positions, fb.out_cache_loc)
    bank = worker.bank
    n = len(fb.input_ids)
    bank.lengths[1] = n
    bank.tokens[1, 0] = anchor
    tail = HybridTailGraph(worker, 1, True, capture=False)
    tail.bank_ids.fill_(1)
    noise = bank.tokens[1].clone()
    noise[1:] = cfg.dflash_config["mask_token_id"]
    embeddings = (
        mr.model.get_input_embeddings()(noise)
        * mr.model.get_dflash_noise_embedding_scale()
    )
    pos = n + tail.columns
    report["context_kv"] = []

    def attention(layer, i):
        attn = layer.self_attn
        k, v = attn.kv_proj_only(pure.prepare_context_hidden_for_kv(layer, ref))
        k = attn.apply_k_rope(fb.positions, attn.apply_k_norm(k))
        for tensor, cached in ((k, h.context_k[i]), (v, h.context_v[i])):
            report["context_kv"].append(
                equal(
                    tensor.reshape(n, -1),
                    cached[fb.out_cache_loc].reshape(n, -1),
                    f"context {i}",
                )
            )
        mask = torch.zeros((1, 8, 16), device=mr.device, dtype=torch.bool)
        mask[:, :, :8] = True

        def apply(q, k, v, batch):
            tail.noise_k.copy_(k.view_as(tail.noise_k))
            tail.noise_v.copy_(v.view_as(tail.noise_v))
            tail.attention(
                q.view_as(tail.output),
                h.context_k[i],
                h.context_v[i],
                tail.table,
                tail.bank_ids,
                h.identity_map,
                bank.lengths[1:2],
                tail.noise_k,
                tail.noise_v,
                tail.head_k,
                tail.head_v,
                mask,
                tail.output,
            )
            return tail.output.reshape(8, -1)

        return apply

    for i, layer in enumerate(pure.layers):
        layer.self_attn.attn.forward = attention(layer, i)
    reference = pure(noise, pos, fb, input_embeds=embeddings).hidden_states[1:]
    observed = []
    original = h.model.compute_candidates

    def capture(x):
        observed.append(x.clone())
        return original(x)

    with patch.object(h.model, "compute_candidates", capture):
        tail.run()
    report["draft_hidden"] = equal(reference, observed[0], "draft hidden")

    def logits(x):
        return torch.nn.functional.linear(x, pure.lm_head.weight)

    report["draft_logits"] = equal(
        logits(reference), logits(observed[0]), "draft logits"
    )
    a, b = pure.compute_candidates(reference)
    x, y = original(observed[0])
    require(torch.equal(a, x), "candidate IDs")
    report["candidate_scores"] = equal(b, y, "selector unary")
    report["selector_k"] = a.shape[-1]


def main(folder, model_name, port):
    import sglang
    from runner import cli
    from sglang.benchmark import one_batch as ob
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.speculative.lcs_info import RequestBank
    from sglang.srt.speculative.lcs_utils import HybridDraft, model_policy

    require(
        Path(sglang.__file__).resolve() == p.REPO / "python/sglang/__init__.py",
        "package",
    )
    path = p.draft(model_name)
    args = cli(model_name, "lcsh-dflash2", 4, port, 4096)
    args = args[args.index("sglang.launch_server") + 1 :]
    del args[
        args.index("--cuda-graph-bs-decode") : args.index(
            "--cuda-graph-backend-prefill"
        )
    ]
    args[args.index("--cuda-graph-backend-decode") + 1] = "disabled"
    args += ["--max-total-tokens", "4096"]
    opts = prepare_server_args(args)
    opts.resolve_once()
    ob._set_envs_and_config(opts)
    ports = ob.PortArgs.init_new(opts)
    ob.publish(
        opts,
        role="scheduler",
        ranks=ob.SpawnRanks(
            world_rank=ob.spawn_world_rank(opts, tp_rank=0, pp_rank=0), gpu_id=0
        ),
    )
    ob._init_process_global_configs()
    loaded, _ = ob.load_model(opts, ports, 0, 0)
    mr = loaded.torch_runner
    model = mr.model
    require(
        model.config.total_ut_steps == 32
        and model.config.recurrent_init_mode == "position",
        "R32",
    )
    worker = NS(
        model_runner=mr,
        policy=model_policy(model.config),
        req_to_token_pool=mr.req_to_token_pool,
        stages=8,
        block_width=8,
        decoupled_layers=0,
        embedding_table=model.embed_tokens.weight,
    )
    worker.hybrid = HybridDraft(worker)
    worker.bank = RequestBank(4, model.config.vocab_size, mr.device, 8, 8, True)
    worker.bank.hybrid_hidden_size = worker.hybrid.hidden_size
    worker.bank.hybrid_num_taps = 5
    roles = (
        [("pre", 0), ("core", 7), ("core", 15), ("core", 24), ("post", 0)]
        if model_name == p.m.RAVEN
        else [("pre", 0)] + [("core", d) for d in (7, 15, 23, 31)]
    )
    require(
        model.dflash_tap_depths == dict(zip(p.TAPS[model_name], roles)), "tap mapping"
    )
    root = Path(os.environ["R32_ROOT"])
    spec = p.manifest(root)["models"][model_name]
    prompt = p.inputs(spec, model_name, "MATH-500")[0]["input_ids"][:64]
    report = {
        "model": model_name,
        "prompt": prompt,
        "taps": model.dflash_tap_depths,
        "uuid": os.environ["CUDA_VISIBLE_DEVICES"],
        "package": sglang.__file__,
        "draft_backend": "shared PagedMQAttention, independent Pure forward and HybridTailGraph",
    }
    fb, taps, features, anchor = prefill(mr, prompt, report)
    for mixed in (False, True):
        decode(worker, fb, report, mixed)
    draft_step(opts, worker, path, fb, taps, features, anchor, report)
    p.save(folder / "parity.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    folder, model_name, port = sys.argv[1:]
    folder = Path(folder)
    pre = p.read(folder / "preflight.json")
    require(
        pre["host"] == p.HOST == "a13"
        and pre["index"] in p.CARDS["a13"]
        and os.environ["CUDA_VISIBLE_DEVICES"] == pre["uuid"]
        and p.read(p.BASE / "locks" / pre["uuid"] / "owner.json")["pid"]
        == os.getppid(),
        "expected supervised GPU",
    )
    import torch

    with torch.no_grad():
        main(folder, model_name, int(port))
