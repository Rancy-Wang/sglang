"""Invoke immutable standalone implementations with explicit inputs and provenance.

Normal runs do not install hooks. --profile runs separate diagnostic invocations;
its CUDA events measure replay stream intervals, not exclusive kernel time.
"""

import argparse
import contextlib
import gc
import hashlib
import inspect
import importlib.util
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
EXPERIMENTS = Path("/homes/ruoxi07/experiments")
LB = EXPERIMENTS / "loopburst-20261201/scripts"
OURO = EXPERIMENTS / "ouro-hybrid-dflash-20261202/scripts"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ReplayEvents:
    def __init__(self, torch):
        self.torch, self.records = torch, []

    def __enter__(self):
        torch = self.torch
        self.original = torch.cuda.CUDAGraph.replay
        records, original = self.records, self.original

        def replay(graph):
            frame = inspect.currentframe().f_back
            row = {"function": frame.f_code.co_name, "line": frame.f_lineno,
                   "graph": id(graph), "cycle": frame.f_locals.get("n_cycles"),
                   "committed_before": list(frame.f_locals.get("committed", []))}
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            label = f"standalone_replay::{len(records)}::{row['function']}"
            with torch.profiler.record_function(label):
                start.record()
                original(graph)
                end.record()
            records.append((row, start, end))
            del frame

        torch.cuda.CUDAGraph.replay = replay
        return self

    def __exit__(self, *unused):
        self.torch.cuda.CUDAGraph.replay = self.original

    def results(self):
        self.torch.cuda.synchronize()
        return [{**row, "gpu_stream_ms": start.elapsed_time(end)}
                for row, start, end in self.records]


def ouro_runner(torch, prompts):
    sys.path[:0] = [str(OURO), str(LB)]
    import p14_profile_dflash_ouro as p14
    import p12_hybrid_v2_ouro as p12
    import bench_lcs_hybrid_and_k8_e2e as bh

    bundle = bh.load_model_bundle("B3b_DSparkMarkov", bh._LightWrap(p14.embed_w, p14.lm_w))
    kv, df, nts, deltas, prefills = [], [], [], [], []
    for ids in prompts:
        torch.cuda.synchronize()
        begin = time.perf_counter()
        k, v, dk, dv, nt, dh = bh.prefill_for_bundle(ids, bundle)
        torch.cuda.synchronize()
        prefills.append(1000 * (time.perf_counter() - begin))
        kv.append((k.cpu(), v.cpu()))
        df.append((dk.cpu(), dv.cpu()))
        nts.append(nt)
        deltas.append(dh.cpu())
        del k, v, dk, dv, dh
    gc.collect()
    torch.cuda.empty_cache()

    def run(method, batch, count, record):
        length, max_ctx = len(prompts[0]), len(prompts[0]) + count + 48
        indices = [b % len(prompts) for b in range(batch)]
        lens = [length] * batch
        tokens = torch.tensor([nts[i] for i in indices], device="cuda", dtype=torch.long)
        if method == "ar":
            k, v = p12.alloc_ar_kv(kv, lens, max_ctx)
            output = [[nts[i]] for i in indices] if record else None
            result = p14.ns["run_ar_bf16_from_caches"](k, v, lens, tokens, count, max_ctx, output)
            result = {**result, "gamma": 1., "toks": output}
            del k, v
        else:
            caches = p14.ns["alloc_and_fill_caches"]("BF16", kv, lens, max_ctx,
                                                    need_bbox=method == "lcs")
            if method == "lcs":
                result = p12.run_ouro_hybrid_v2(caches, lens, tokens, count, max_ctx,
                    Q_VER=4, use_quest=False, adaptive_tail=False, fixed_tail=0, record_toks=record)
            else:
                delta = torch.stack([deltas[i] for i in indices]).cuda()
                result = bh.run_ouro_lcs_diffusion_hybrid_e2e(bundle, caches, lens,
                    nts, delta, df, count, max_ctx, Q_VER=8, inject_ut0_ctx=True, record_toks=record)
            del caches
        gc.collect()
        torch.cuda.empty_cache()
        return result

    return run, {"prefill_ms_per_unique_prompt": prefills,
                 "prefill_scope": "target plus draft feature projection/context; not target-only prefill",
                 "recurrence": 4, "draft": "B3b_DSparkMarkov",
                 "sources": {str(p): sha(p) for p in [
                     Path(m.__file__) for m in (p14, p12, bh)] + [
                     LB / "p7_e2e_48layer_benchmark.py", LB / "p9_hybrid_pipe_bf16.py",
                     OURO / "ouro_hybrid_models.py"]}}


def r32_runner(torch, kind, prompts):
    sys.path[:0] = [str(LB), str(LB / "r32_ref"),
                   str(EXPERIMENTS / "three-models-6methods-20261202/scripts")]
    from transformers import AutoModelForCausalLM
    import p10_r32_all_methods_bf16 as p10
    import p12_hybrid_v2_r32 as p12
    # The versioned c4 driver contains the recorded bounds/interface corrections.
    import importlib.util
    path = HERE.parent / "three-models-6methods-20261202/scripts/bench_r32_6methods.py"
    spec = importlib.util.spec_from_file_location("r32_c4_reference", path)
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    from train_r32_dflash import R32DFlashModel

    model_path = Path("/homes/ruoxi07/models") / ("Raven-Llama-3.2" if kind == "raven" else "Huginn-3.5B")
    model = AutoModelForCausalLM.from_pretrained(str(model_path), torch_dtype=torch.bfloat16,
                                               trust_remote_code=True).cuda().eval()
    engine = p10.Engine(model)
    if engine.huginn and model.freqs_cis.shape[1] < 4608:
        model.freqs_cis = engine.module.precompute_freqs_cis(
            engine.cfg.n_embd // engine.cfg.num_attention_heads, 4608, engine.cfg.rope_base, 1).cuda()
    torch.manual_seed(20261201)
    torch.cuda.manual_seed_all(20261201)
    states = model.initialize_state(torch.empty((len(prompts), 4608, engine.cfg.n_embd),
                                               device="cuda", dtype=torch.bfloat16))
    checkpoint = torch.load(EXPERIMENTS / "three-models-6methods-20261202/checkpoints" /
                            f"dflash_{kind}/checkpoint.pt", map_location="cpu")
    draft = R32DFlashModel(**checkpoint["cfg"]).cuda().to(torch.bfloat16)
    draft.load_state_dict(checkpoint["state_dict"], strict=True)
    draft.eval()
    kv, df, nts, prefills = [], [], [], []
    for i, ids in enumerate(prompts):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        k, v, nt = p10.prefill_r32(engine, ids, states[i:i + 1])
        dk, dv = ref.prefill_df_context(engine, draft, ids, states[i:i + 1])
        torch.cuda.synchronize()
        prefills.append(1000 * (time.perf_counter() - begin))
        kv.append((k.cpu(), v.cpu()))
        df.append((dk.cpu(), dv.cpu()))
        nts.append(nt)
        del k, v, dk, dv
    gc.collect()
    torch.cuda.empty_cache()

    def run(method, batch, count, record):
        lens = [len(prompts[0])] * batch
        max_ctx = lens[0] + count + 192
        state = states[torch.tensor([b % len(prompts) for b in range(batch)], device="cuda")]
        if method == "ar":
            result = p10.run_r32_ar(engine, kv, nts, state, lens, count, max_ctx, record_toks=record)
            result["gamma"] = 1.
        elif method == "lcs":
            result = p12.run_r32_hybrid_v2(engine, kv, nts, state, lens, count, max_ctx,
                Q_VER=8, d_head=4, d_tail=4, use_quest=False, top_p=12, share_mode="none",
                full_check_groups=1, fast_coda=True, adaptive_tail=False, fixed_tail=0,
                record_toks=record)
        else:
            result = ref.run_r32_lcs_dflash_hybrid_e2e(draft, engine, p10, p12, kv,
                nts, df, state, lens, count, max_ctx, Q_VER=8, d_depth=4, record_toks=record)
        gc.collect()
        torch.cuda.empty_cache()
        return result

    return run, {"prefill_ms_per_unique_prompt": prefills,
                 "prefill_scope": "target plus separate draft-context prefill",
                 "recurrence": 32, "latent_policy": "original explicit state pool seed20261201",
                 "sources": {m.__file__: sha(m.__file__) for m in (p10, p12, ref)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ouro", "raven", "huginn"), required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", nargs="+", type=int, required=True)
    parser.add_argument("--methods", nargs="+", choices=("ar", "lcs", "hybrid"), default=["ar", "lcs", "hybrid"])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--gen-len", type=int, default=128)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--events", action="store_true", help="Separate CUDA-event pass without CUPTI")
    parser.add_argument("--extension", type=Path, help="Explicit Python/Torch-compatible rebuild of the unmodified reference extension")
    args = parser.parse_args()
    if args.profile and args.events:
        parser.error("Choose either --profile or --events")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.extension:
        args.extension = args.extension.resolve(strict=True)
        original_spec = importlib.util.spec_from_file_location
        original_extension = LB.parent / "cuda_build_v4/lcs_cuda_mq_v4_ext.so"

        def extension_spec(name, location, *positional, **keywords):
            if name == "lcs_cuda_mq_v4_ext" and Path(location) == original_extension:
                location = str(args.extension)
            return original_spec(name, location, *positional, **keywords)

        importlib.util.spec_from_file_location = extension_spec
    for name in ("SPECVQ_INVARIANT_MATH", "SPECVQ_GEMM_FULL_PRECISION", "SGLANG_LCS_DEBUG_INVARIANT_LINEAR"):
        if os.environ.get(name) not in (None, "0"):
            raise RuntimeError(f"Unexpected invariant setting: {name}")
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    snapshot = subprocess.check_output(["nvidia-smi", "-i", gpu,
        "--query-gpu=index,uuid,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    if any(int(row.split(",")[3]) for row in snapshot.strip().splitlines()):
        raise RuntimeError(f"Selected GPU must start at 0 MiB: {snapshot}")
    fixture = json.loads(args.fixture.read_text())
    prompts = fixture["input_ids"]["2048"]
    assert len(prompts) == 4 and all(len(ids) == 2048 for ids in prompts)
    save(args.output / "fixture.json", fixture)
    import torch
    import transformers
    import triton
    provenance = {"command": sys.argv, "python": sys.executable, "host": socket.gethostname(),
        "gpu": snapshot, "torch": torch.__version__, "cuda": torch.version.cuda,
        "triton": triton.__version__, "transformers": transformers.__version__,
        "driver_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True).strip(),
        "extension": {"path": str(args.extension), "sha256": sha(args.extension)} if args.extension else None,
        "fixture_sha256": sha(args.fixture), "diagnostic_profile": args.profile,
        "diagnostic_events": args.events,
        "stop_policy": "original function: speculative sum(committed)>=B*gen_len; AR fixed steps; ignore EOS",
        "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "LD_LIBRARY_PATH", "PYTHONPATH")}}
    save(args.output / "provenance.json", provenance)
    with torch.inference_mode():
        run, setup = ouro_runner(torch, prompts) if args.model == "ouro" else r32_runner(torch, args.model, prompts)
        save(args.output / "setup.json", setup)
        for batch in args.batches:
            reference = None
            for method in args.methods:
                cell = args.output / f"B{batch}-{method}"
                cell.mkdir()
                # Separate, explicit token ledger; performance does not include recording.
                quality = run(method, batch, args.gen_len, True)
                save(cell / "quality.json", quality)
                tokens = quality["toks"]
                if method == "ar":
                    reference = tokens
                parity = None if reference is None else [
                    {"row": i, "reference_count": len(a), "candidate_count": len(b),
                     "compared": min(len(a), len(b), args.gen_len),
                     "first_diff": next((j for j, (x, y) in enumerate(zip(a[:args.gen_len], b[:args.gen_len])) if x != y), None)}
                    for i, (a, b) in enumerate(zip(reference, tokens))]
                save(cell / "parity.json", parity)
                if args.profile or args.events:
                    profiler = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False, with_stack=False) if args.profile else contextlib.nullcontext()
                    with ReplayEvents(torch) as replay, profiler as profile:
                        result = run(method, batch, args.gen_len, False)
                    if args.profile:
                        profile.export_chrome_trace(str(cell / "trace.json"))
                    save(cell / "replays.json", replay.results())
                    measurements = [result]
                else:
                    measurements = [run(method, batch, args.gen_len, False) for _ in range(args.repeats)]
                result = {"batch": batch, "method": method, "measurements": measurements,
                          "profiled": args.profile, "event_only": args.events, "parity": parity}
                save(cell / "result.json", result)
                print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
