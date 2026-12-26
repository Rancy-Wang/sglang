"""Run full-depth native SGLang AR. Use a fresh process per model."""
import argparse
import csv
import json
import os
import subprocess
import sys

from collect_d import OUT, inputs

import torch
from sglang.benchmark import one_batch as ob
from sglang.srt.layers.radix_attention import RadixAttention


def load(key, path, port, timing):
    args = f"""--model-path {path} --dtype bfloat16 --port {port}
    --max-running-requests {33 if timing else 2} --context-length {8192 if timing else 4096}
    --page-size 1 --mem-fraction-static 0.85 --disable-overlap-schedule
    --disable-radix-cache --attention-backend triton --sampling-backend pytorch
    --cuda-graph-backend-decode disabled --cuda-graph-backend-prefill disabled
    --random-seed 0 --chunked-prefill-size 4096""".split()
    if key != "raven":
        args += ["--trust-remote-code"]
    if key == "ouro26":
        args += "--enable-fp32-lm-head --ouro-fused-sandwich --ouro-decode-profile optimized".split()
    else:
        cfg = (dict(n_recurrent_loops=4, recurrent_kv_cache_mode="per_loop", post_kv_repeats=1)
               if key == "dory" else dict(recurrent_init_mode="position"))
        args += ["--json-model-override-args", json.dumps(cfg)]
    if timing and key == "dory":
        args += ["--max-total-tokens", "69632"]
    if timing:
        args += ["--triton-attention-num-kv-splits", "8"]
    parser = argparse.ArgumentParser()
    ob.ServerArgs.add_cli_args(parser)
    sa = ob.ServerArgs.from_cli_args(parser.parse_args(args))
    sa.resolve_once()
    ob._set_envs_and_config(sa)
    ports = ob.PortArgs.init_new(sa)
    ob.publish(sa, role="scheduler", ranks=ob.SpawnRanks(world_rank=0, gpu_id=0))
    ob._init_process_global_configs()
    engine, _ = ob.load_model(sa, ports, 0, 0)
    assert not hasattr(engine.torch_runner.model, "timeline_runtime")
    print(key, args, engine.torch_runner.model.config, flush=True)
    return engine


def extend(engine, rows):
    engine.clear()
    reqs = ob.prepare_synthetic_inputs_for_latency_test(len(rows), len(rows[0]), rows)
    return engine.extend(reqs)


def run_b(key, engine, ids):
    def assert_exclusive():
        pids = subprocess.check_output(["nvidia-smi","-i",os.environ["CUDA_VISIBLE_DEVICES"],
            "--query-compute-apps=pid","--format=csv,noheader"],text=True).split()
        print("GPU clients",pids,flush=True)
        if pids != [str(os.getpid())]:
            raise BlockingIOError("GPU occupancy changed during the timing sweep")

    # Record all layer events inside the same replay. Model input is the
    # actual first AR token after prefill. Overwrite its own slot on replay.
    model = engine.torch_runner.model
    original = model.forward
    attention = RadixAttention.forward
    rows = []
    lengths = (256,512,1024,2048,4096)
    batches = (1,2,4,8,16,32)
    grid = {(b,2048) for b in batches} | {(16,n) for n in lengths}
    if key == "ouro26":
        grid -= {(32,2048),(16,4096)}
        grid |= {(b,1024) for b in batches} | {(8,n) for n in lengths}
    for bs, context in sorted(grid):
        assert_exclusive()
        if bs * context > engine.torch_runner.max_total_num_tokens:
            raise RuntimeError(("KV capacity", bs, context, engine.torch_runner.max_total_num_tokens))
        prompts = [(p * ((context+len(p)-1)//len(p)))[:context-1] for p in ids[:bs]]
        assert len(prompts) == bs and len(prompts[0]) == context-1
        token, _, batch = extend(engine, prompts)
        events = []

        def event():
            return torch.cuda.Event(enable_timing=True, external=True)

        def instrument(layer, *args, **kwargs):
            start, end = event(), event()
            start.record()
            result = attention(layer, *args, **kwargs)
            end.record()
            window = layer.sliding_window_size
            length = context if window <= 0 else min(context, window+1)
            byte_count = bs * length * layer.tp_k_head_num * (layer.head_dim + layer.v_head_dim) * 2
            events.append((start, end, byte_count))
            return result

        def replay(*args, **kwargs):
            for _ in range(4):
                reference = original(*args, **kwargs)
            graph = torch.cuda.CUDAGraph()
            begin, end = event(), event()
            stream = torch.cuda.current_stream()
            RadixAttention.forward = instrument
            try:
                with torch.cuda.graph(graph, stream=stream):
                    begin.record()
                    measured = original(*args, **kwargs)
                    end.record()
            finally:
                RadixAttention.forward = attention
            assert events
            for rep in range(-5, 30):
                graph.replay()
                end.synchronize()
                if rep == -1:
                    torch.testing.assert_close(reference.next_token_logits, measured.next_token_logits, atol=0, rtol=0)
                if rep < 0:
                    continue
                total = begin.elapsed_time(end)
                attn = sum(a.elapsed_time(b) for a,b,_ in events)
                assert 0 < attn < total
                rows.append([key,bs,context,rep,len(events),sum(x[2] for x in events),attn,total-attn,total])
            return reference

        model.forward = replay
        try:
            engine.decode(token, batch)
        finally:
            model.forward = original
        assert_exclusive()
        print(rows[-1], flush=True)
        with (OUT / f"B_{key}_exclusive.csv").open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["model","batch","context","rep","layers","logical_kv_bytes","attention_ms","other_ms","total_ms"])
            writer.writerows(rows)


def capture(model, key, positions):
    # All positions are part of one causal, zero-prefix prefill. A provisional
    # coda reads only this pass. The final coda rewrites all slots before use.
    state = dict(active=False)
    items = {name: [] for name in ("K", "V", "Hidden")}
    logits = []
    hooks = []
    if key == "ouro26":
        owner, method = model.model, "advance_loop"
        blocks = owner.layers
    else:
        owner, method = model, "advance_recurrent"
        blocks = (model.model.layers[model.first+1:model.last:2] if key == "dory"
                  else model.core)
    original = getattr(owner, method)
    attn = RadixAttention.forward

    def keep(name, tensor):
        if state["active"]:
            items[name].append(tensor[positions].flatten(1).clone())

    def wrapped(layer, q, k, v, *args, **kwargs):
        keep("K", k)
        keep("V", v)
        return attn(layer, q, k, v, *args, **kwargs)

    def advance(*args, **kwargs):
        state["active"] = True
        hidden = original(*args, **kwargs)
        state["active"] = False
        end = hidden if key == "ouro26" else model.post_hidden(hidden, args[1], args[2])
        out = model.logits_processor._compute_lm_head(end[positions], model.lm_head)
        logits.append(out[:, :model.config.vocab_size].float().clone())
        return hidden

    if key in ("raven","huginn"):
        record = model._capture_dflash_block
        def block_hook(block, hidden, groups):
            keep("Hidden", hidden)
            return record(block, hidden, groups)
        model._capture_dflash_block = block_hook
    else:
        for layer in blocks:
            hooks.append(layer.register_forward_hook(lambda mod, inp, out: keep("Hidden", out)))
    RadixAttention.forward = wrapped
    setattr(owner, method, advance)

    def finish():
        RadixAttention.forward = attn
        setattr(owner, method, original)
        if key in ("raven","huginn"):
            model._capture_dflash_block = record
        for handle in hooks:
            handle.remove()
        assert all(len(v) == len(blocks)*len(logits) for v in items.values())
        return items, torch.stack(logits), len(blocks)
    return finish


def run_ac(key, engine, ids, meta):
    # First-turn MT-Bench. Prefix at assistant start plus up to 15 generated
    # tokens. Score all these positions in one full forward per trajectory.
    model = engine.torch_runner.model
    depth = meta["depth"]
    assert model.config.total_ut_steps == depth
    base = OUT / ("ac-"+key)
    base.mkdir(exist_ok=True)
    a, c = [], []
    for q, prompt in enumerate(ids):
        tok, _, batch = extend(engine, [prompt])
        generation = []
        for j in range(16):
            token = int(tok.item())
            generation.append(token)
            if token in meta["stop_token_ids"] or j == 15:
                break
            tok, _ = engine.decode(tok, batch)
        seq = prompt + generation[:-1]
        pos = slice(len(prompt)-1, None)
        done = capture(model, key, pos)
        _, native, _ = extend(engine, [seq])
        items, z, layers = done()
        assert len(z) == depth
        assert int(z[-1,-1].argmax()) == int(native[0].argmax()), "full-depth replay readout"
        (base / f"{q:02}.json").write_text(json.dumps(dict(input_ids=prompt, generated=generation,
            stop_ids=meta["stop_token_ids"], replay=z[-1].argmax(-1).tolist())))
        for name, tensors in items.items():
            x = torch.stack(tensors).view(depth, layers, len(generation), -1).permute(1,2,0,3).float()
            gram = x @ x.transpose(-1,-2)
            norms = gram.diagonal(dim1=-2, dim2=-1)
            cosine = gram / (norms[...,None]*norms[...,None,:]).sqrt().clamp_min(1e-20)
            l2 = ((norms[...,None]+norms[...,None,:]-2*gram).clamp_min(0) /
                  norms[...,None,:].clamp_min(1e-20)).sqrt()
            assert torch.isfinite(cosine).all() and torch.isfinite(l2).all()
            assert (cosine.diagonal(dim1=-2,dim2=-1)-1).abs().max() < 1e-4
            a.append(torch.stack([cosine.sum(1),l2.sum(1)],-1).cpu())
        target = z[-1].argmax(-1)
        p = z.softmax(-1)
        stats = torch.stack([(z.argmax(-1)==target).float(),
            (z.topk(5).indices==target[:,None]).any(-1).float(),
            torch.minimum(p,p[-1]).sum(-1)],-1)
        assert torch.allclose(stats[-1],torch.ones_like(stats[-1]),atol=1e-5)
        for i, metrics in enumerate(stats.sum(1).tolist()):
            c.append([key,q,i+1,len(generation),*metrics])
        print(key,q,len(generation),flush=True)
    n = sum(r[3] for r in c if r[2]==1)
    mean = torch.stack(a).view(len(ids),3,layers,depth,depth,2).double().sum(0)/n
    with (OUT / f"A_{key}.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["model","tensor","layer","loop_i","loop_j","tokens","cosine","relative_l2"])
        for tensor, values in zip(items,mean.tolist()):
            for l,matrix in enumerate(values,1):
                for i,row in enumerate(matrix,1):
                    for j,(cosine,l2) in enumerate(row,1):
                        w.writerow([key,tensor,l,i,j,n,round(cosine,8),round(l2,8)])
    with (OUT / f"C_{key}.csv").open("w") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(["model","prompt","loop","tokens","top1_hits","top5_hits","overlap_sum"])
        w.writerows(c)


if __name__ == "__main__":
    job, key, port = sys.argv[1:]
    assert job in ("B","AC") and not os.environ.get("SGLANG_RECURRENT_AR_CDB") == "1"
    ids, meta = inputs(key,"MT-Bench")
    with torch.no_grad():
        engine = load(key,meta["path"],port,job=="B")
        torch.cuda.synchronize()
        with torch.cuda.stream(torch.cuda.Stream()):
            if job == "B":
                run_b(key,engine,ids)
            else:
                run_ac(key,engine,ids,meta)
