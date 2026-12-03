"""Read-only official LoopCache/Floodgates acquisition, one GPU and process per B.

Exit status describes acquisition, not token parity. Every cell retains its
outputs and parity ledger; an official numerical mismatch is never hidden.
LoopCache timing has no monkey patches. Its unexposed batch replay count is
collected in a separate statistics pass, never from in-flight replacements.
"""
import argparse
from contextlib import contextmanager
import hashlib
import inspect
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import traceback

import bench_sglang_4methods as bench

HERE = Path(__file__).resolve().parent
MODEL_NAMES = {"ouro": "ouro-2.6b-thinking", "raven": "raven-llama-3.2", "huginn": "huginn-3.5b"}
RUN_NAMES = {"ouro": "floodgates-Ouro-2.6B-Thinking",
             "raven": "floodgates-Recurrent-Llama-3.2-train-recurrence-32",
             "huginn": "floodgates-huginn-0125"}


def git(repo, *args):
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def paired(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError("Different paired request counts")
    rows = []
    for index, (left, right) in enumerate(zip(reference, candidate)):
        first = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), None)
        if first is None and len(left) != len(right):
            first = min(len(left), len(right))
        rows.append(dict(row=index, first_difference=first,
                         reference_tokens=len(left), candidate_tokens=len(right)))
    return dict(passed=all(r["first_difference"] is None for r in rows), rows=rows,
                criterion="exact token IDs, exactly 128 tokens, EOS ignored")


def check_tokens(rows, batch, count=128):
    if len(rows) != batch or any(len(row) != count for row in rows):
        raise AssertionError(dict(batch=batch, expected=count, lengths=list(map(len, rows))))


@contextmanager
def replay_statistics(torch):
    """Count only the official batching generation loop, not capture warmup."""
    original, counter = torch.cuda.CUDAGraph.replay, {"graph_replays": 0}

    def replay(graph):
        frame = inspect.currentframe().f_back
        try:
            if frame.f_code.co_name == "generate_batch" and frame.f_globals.get("__name__") == "loopcache.batching":
                counter["graph_replays"] += 1
        finally:
            del frame
        return original(graph)

    torch.cuda.CUDAGraph.replay = replay
    try:
        yield counter
    finally:
        torch.cuda.CUDAGraph.replay = original


def loopcache(args, prompts, torch):
    from loopcache.model import LoopCacheModel
    from loopcache.runtime import generate
    from loopcache.batching import generate_batch, load_batch_model
    from loopcache.config import resolve_config

    single = args.batch == 1
    name = MODEL_NAMES[args.model_kind]
    adapter = (LoopCacheModel(name, str(args.model), device="cuda:0", dtype=torch.bfloat16) if single else
               load_batch_model(name, str(args.model), devices=["cuda:0"], batch_size=args.batch,
                                dtype=torch.bfloat16))
    assert adapter.total_depth == (4 if args.model_kind == "ouro" else 32)
    common = dict(profile="tuned", seed=1234, eos_ids=())
    ar = None
    if single:
        # Untimed full-target reference, same official request-bank and capacity.
        # This eager quality check is not published as a CUDA-graph AR speed.
        with torch.inference_mode(), adapter.attention_context():
            cache = adapter.prepare_request(len(prompts[0]) + 128, 1234)
            ids = torch.tensor(prompts[0], device=adapter.device, dtype=torch.long)
            token = int(adapter.prefill(ids, cache, 512).argmax())
            output = [token]
            for position in range(len(prompts[0]), len(prompts[0]) + 127):
                token = int(adapter.full_forward(torch.tensor([token], device=adapter.device),
                                                position, cache, last_only=True).argmax())
                output.append(token)
            ar = [output]
            del cache
        bench.save(args.output / "paired-ar-quality.json", {"token_ids": ar,
                   "timing": "unmeasured; eager official full-depth quality reference",
                   "seed": 1234, "capacity": len(prompts[0])+128})
        torch.cuda.empty_cache()

    def run(method, count=128):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        with torch.inference_mode():
            result = (generate(adapter, prompts[0], method=method, max_new_tokens=count,
                               prefill_chunk_size=512, **common) if single else
                      generate_batch(adapter, prompts, count, method=method, prefill_chunk=256, **common))
        torch.cuda.synchronize()
        result["synchronized_call_seconds"] = time.perf_counter()-begin
        tokens = [result["token_ids"]] if single else result["token_ids"]
        check_tokens(tokens, args.batch, count)
        result["token_ids"] = tokens
        result["decode_tokens_per_second"] = result["decode_tokens"] / result["decode_seconds"]
        result["e2e_excluding_graph_setup_seconds"] = result["prefill_seconds"] + result["decode_seconds"]
        result["e2e_excluding_graph_setup_tok_s"] = count*args.batch / result["e2e_excluding_graph_setup_seconds"]
        return result

    summaries = []
    methods = {"auto": "auto", "cyclic": 3 if args.model_kind == "ouro" else 2}
    for label in args.loopcache_methods:
        method = methods[label]
        directory = args.output / label
        directory.mkdir()
        config = resolve_config(name, method, 2048, "tuned")
        if label == "auto":
            assert config["method"] == 1
        bench.save(directory / "configuration.json", {"requested": method, "resolved": config,
                   "entrypoint": "loopcache.runtime.generate" if single else "loopcache.batching.generate_batch",
                   "graph_enabled": True, "seed": 1234, "eos_ids": [], "max_new_tokens": 128,
                   "latent_policy": "official request-bank" if args.model_kind != "ouro" else "token embedding"})
        bench.save(directory / "warmup.json", run(method))
        timed = []
        for repeat in range(args.repeats):
            row = run(method)
            assert row["method"] == config["method"]
            if not single:
                assert row["cuda_graph"]
            row["parity"] = paired(ar, row["token_ids"]) if ar is not None else None
            row["quality_scope"] = "paired AR B1" if ar is not None else "AR parity not exported by official batch API"
            bench.save(directory / f"rep{repeat}.json", row)
            timed.append(row)
        if single:
            stats = run(method)
            replays = stats["graph_replays"]
        else:
            with replay_statistics(torch) as counter:
                stats = run(method)
            replays = counter["graph_replays"]
        assert replays > 0
        stats.update(graph_replays=replays, diagnostic_only=True,
                     matches_timing_outputs=stats["token_ids"] == timed[0]["token_ids"],
                     gamma=stats["decode_tokens"] / (args.batch*replays),
                     cycle_unit="one dynamic tick" if config["method"] == 1 else "one full cyclic graph replay",
                     gamma_per_depth_equivalent_cycle=(stats["decode_tokens"]*adapter.total_depth/(args.batch*replays)
                                                       if config["method"] == 1 else None),
                     accept_rate="N/A (official unexposed)")
        bench.save(directory / "statistics.json", stats)
        summaries.append(dict(method=f"loopcache-{label}", resolved_method=config["method"],
                              measurements=timed, statistics=stats))
        bench.save(args.output / "results.json", summaries)
    return summaries


def floodgates(args, prompts, torch):
    run_path = args.reference / "runs" / RUN_NAMES[args.model_kind]
    config = json.loads((run_path / "args.json").read_text())
    weight_path = run_path / "drafter.pt"
    bench.save(args.output / "drafter.json", {"path": str(weight_path), "args": config,
               "sha256": hashlib.sha256(weight_path.read_bytes()).hexdigest()})
    single_ouro = args.model_kind == "ouro" and args.batch == 1
    if args.model_kind == "ouro":
        from floodgates.models.ouro_min import OuroMin
        from floodgates.drafters.drafter import LoopFlowDrafter
        from floodgates.engines.engine import Engine
        from floodgates.engines.engine_batch import BatchEngine
        model = OuroMin(str(args.model))
        drafter = LoopFlowDrafter(model, k=config["k"], rank=config["rank"], kappa=config["kappa"],
            use_state=not config["no_state"], use_noise=not config["no_noise"],
            flowmap=config.get("flowmap", False), shift=config.get("shift", False),
            feedback=config.get("feedback", False), markov_rank=config.get("markov_rank", 0),
            ctx_loop=config.get("ctx_loop"))
        prefix = "ouro."
    else:
        from floodgates.models.raven_min import RavenMin
        from floodgates.drafters.drafter_raven import RavenSelfDrafter
        from floodgates.engines.raven_engine_batch import RavenBatchEngine
        model = RavenMin(str(args.model))
        drafter = RavenSelfDrafter(model, k=config["k"], rank=config["rank"],
            shift=config.get("shift", False), feedback=config.get("feedback", False),
            iters=config.get("iters", 1), carry=config.get("carry", False), causal=config.get("causal", False))
        prefix = "m."
    missing, unexpected = drafter.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True), strict=False)
    assert not unexpected and all(k.startswith(prefix) or k == "draft_emb" for k in missing), (missing, unexpected)
    drafter.eval().requires_grad_(False)
    assert model.R == (4 if args.model_kind == "ouro" else 32)
    torch.cuda.synchronize()
    begin = time.perf_counter()
    if single_ouro:
        engine = Engine(model, drafter, n_rounds=1, tmax=2304, graphs=True, S=1)
        engine.warmup(2048 + 128 + drafter.k + 3)
        modes = ("plain", "fixed")
    elif args.model_kind == "ouro":
        engine = BatchEngine(model, drafter, B=args.batch, tmax=2304)
        modes = ("plain", "fixed", "cost")
        engine.prepare(args.batch, modes, Lcal=2048)
    else:
        # Official Triton elementwise path explicitly rejects Huginn RoPE.
        elt = "inductor" if model.interleaved or model.core[0].qk_bias is not None else None
        engine = RavenBatchEngine(model, drafter, B=args.batch, tmax=2304, det=False, elt=elt)
        modes = ("plain", "fixed", "cost")
        for width in engine.ladder():
            engine.prepare(width, modes, Lcal=2048)
    torch.cuda.synchronize()
    bench.save(args.output / "configuration.json", {"graph_setup_seconds": time.perf_counter()-begin,
               "graph_count": len(engine.graphs), "engine": type(engine).__name__, "tmax": 2304,
               "cost_calibration_prefix": None if single_ouro else 2048,
               "modes": modes, "det": False, "elt": getattr(engine, "elt", None),
               "gemm": getattr(engine, "gemm_kind", None), "fp32p": os.environ.get("FP32P"),
               "max_new_tokens": 128, "ignore_eos": True,
               "latent_policy": "official per-position seed0" if args.model_kind != "ouro" else "token embedding"})
    assert engine.graphs

    def run(mode, count=128):
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.inference_mode():
            if single_ouro:
                if mode == "plain":
                    output, decode = engine.generate_plain(prompts[0], count, lambda _: False)
                    cycles = None
                else:
                    output, cycles, decode = engine.generate_spec(prompts[0], count, lambda _: False)
                # Official single engine returns overshoot; count only budget.
                result = dict(outs=[output[:count]], raw_output_lengths=[len(output)],
                              t_decode=decode, t_prefill=None, cycles=cycles)
            elif args.model_kind == "ouro":
                result = engine.run_wave(prompts, mode, count, lambda _: False)
            else:
                result = engine.run_continuous(prompts, mode, count, lambda _: False)
        torch.cuda.synchronize()
        wall = time.perf_counter()-started
        check_tokens(result["outs"], args.batch, count)
        decoded = args.batch*(count-1)
        result.update(synchronized_call_seconds=wall, decode_tokens=decoded,
                      official_decode_tok_s=decoded/result["t_decode"],
                      fully_drained_e2e_tok_s=args.batch*count/wall)
        if result["t_prefill"] is not None:
            drained = wall-result["t_prefill"]
            result.update(outer_wall_minus_reported_prefill_seconds=drained,
                          outer_wall_minus_reported_prefill_tok_s=decoded/drained,
                          unaccounted_call_seconds=wall-result["t_prefill"]-result["t_decode"])
        else:
            result["prefill_and_drain_unseparated_seconds"] = wall-result["t_decode"]
        cycle_count = len(result["cycles"]) if result["cycles"] is not None else count-1
        result.update(gamma=decoded/(args.batch*cycle_count), cycle_unit="official outer decode iteration",
                      accept_rate="N/A (unexposed final tested slots)")
        return result

    summaries, reference = [], None
    for mode in modes:
        directory = args.output / mode
        directory.mkdir()
        bench.save(directory / "warmup.json", run(mode, 32))
        timed = []
        for repeat in range(args.repeats):
            row = run(mode)
            if mode == "plain" and reference is None:
                reference = row["outs"]
            row["parity"] = paired(reference, row["outs"])
            bench.save(directory / f"rep{repeat}.json", row)
            timed.append(row)
        summaries.append(dict(method=f"floodgates-{mode}", measurements=timed))
        bench.save(args.output / "results.json", summaries)
        if single_ouro:
            original_prefill, prefill_times = engine.prefill, []

            def measured_prefill(prompt):
                torch.cuda.synchronize()
                started = time.perf_counter()
                token = original_prefill(prompt)
                torch.cuda.synchronize()
                prefill_times.append(time.perf_counter()-started)
                return token

            engine.prefill = measured_prefill
            try:
                diagnostic = run(mode)
            finally:
                engine.prefill = original_prefill
            assert len(prefill_times) == 1
            drained = diagnostic["synchronized_call_seconds"] - prefill_times[0]
            diagnostic.update(diagnostic_only=True, prefill_seconds=prefill_times[0],
                              outer_wall_minus_measured_prefill_seconds=drained,
                              outer_wall_minus_measured_prefill_tok_s=diagnostic["decode_tokens"]/drained,
                              matches_timing_outputs=diagnostic["outs"] == timed[0]["outs"])
            bench.save(directory / "boundary-diagnostic.json", diagnostic)
    return summaries


def worker(args):
    # Controller has inspected the physical card before any CUDA import.
    sys.path.insert(0, str(args.reference))
    import torch
    import triton
    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    assert fixture["model_path"] == str(args.model)
    ids = fixture["input_ids"]["2048"]
    assert all(len(x) == 2048 for x in ids)
    prompts = [ids[i % len(ids)] for i in range(args.batch)]
    torch.manual_seed(0)
    bench.save(args.output / "provenance.json", {"host": socket.gethostname(), "command": sys.argv,
        "driver_sha": git(HERE, "rev-parse", "HEAD"), "reference_sha": git(args.reference, "rev-parse", "HEAD"),
        "reference_status": git(args.reference, "status", "--short"), "torch": torch.__version__,
        "triton": triton.__version__, "torch_cuda": torch.version.cuda, "model": str(args.model),
        "fixture": str(args.fixture), "fixture_sha256": hashlib.sha256(raw).hexdigest(), "input_ids": prompts,
        "fixture_metadata": {k:v for k,v in fixture.items() if k != "input_ids"},
        "environment": {k:os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "CUDA_HOME", "LD_LIBRARY_PATH",
            "PYTHONPATH", "DET", "FP32P", "GEMM", "PREFILL", "SHARE", "EXACT1", "TORCHINDUCTOR_CACHE_DIR")}})
    results = loopcache(args, prompts, torch) if args.framework == "loopcache" else floodgates(args, prompts, torch)
    bench.save(args.output / "results.json", results)


def controller(args):
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for batch in args.batches:
        directory = args.output / f"B{batch}"
        directory.mkdir()
        snapshot = bench.require_idle(args.gpu)
        bench.save(directory / "preflight.json", {"gpu": snapshot, "host": socket.gethostname(),
            "memory": subprocess.check_output(["free", "-b"], text=True),
            "processes": subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_memory", "--format=csv,noheader"], text=True),
            "ports": subprocess.check_output(["ss", "-ltn"], text=True)})
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--batch", str(batch),
                   "--framework", args.framework, "--reference", str(args.reference), "--model", str(args.model),
                   "--model-kind", args.model_kind, "--fixture", str(args.fixture), "--output", str(directory),
                   "--repeats", str(args.repeats), "--gpu", args.gpu,
                   "--loopcache-methods", *args.loopcache_methods]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, OMP_NUM_THREADS="4", PYTHONDONTWRITEBYTECODE="1",
                   DET="0", SHARE="0", FP32P="1", FUSED="1", PIPE="1", PREFILL="eager", PREFIX="0",
                   GEMM="triton", EXACT1="1", CALIB="0", GEMM_TMAX="64",
                   TORCH_EXTENSIONS_DIR=str(args.output / "extensions"),
                   TORCHINDUCTOR_CACHE_DIR=str(args.output / "inductor-cache"))
        for key in ("SPECVQ_GEMM_FULL_PRECISION", "SPECVQ_INVARIANT_MATH", "SGLANG_LCS_DEBUG_INVARIANT_LINEAR",
                    "SGLANG_LCS_AR_EQUIVALENT_VERIFY", "RAVEN_R", "ELT", "ADAPT_MAX", "RAVEN_PRE_CODA_NORM"):
            env.pop(key, None)
        bench.save(directory / "launch.json", {"command": command, "gpu": snapshot,
                   "environment": {k:env[k] for k in env if k in ("DET", "SHARE", "FP32P", "FUSED", "PIPE", "PREFILL", "PREFIX", "CUDA_VISIBLE_DEVICES")}})
        process = None
        try:
            with (directory / "worker.log").open("w") as log:
                process = subprocess.Popen(command, cwd=args.output, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, start_new_session=True)
            bench.save(directory / "process.json", {"pid": process.pid})
            code = process.wait(timeout=14400)
        finally:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=30)
            bench.save(directory / "gpu-after.json", {"snapshot": bench.wait_idle(args.gpu), "idle_verified": True})
        result = dict(B=batch, exit_code=code, framework=args.framework, model=args.model_kind)
        if (directory / "results.json").exists():
            result["results"] = json.loads((directory / "results.json").read_text())
        if (directory / "failure.json").exists():
            result["failure"] = json.loads((directory / "failure.json").read_text())
        summaries.append(result)
        bench.save(args.output / "summary.json", summaries)
        print(json.dumps({k:v for k,v in result.items() if k != "results"}), flush=True)
    return int(any(row["exit_code"] not in (0, 2) for row in summaries))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--framework", choices=("loopcache", "floodgates"), required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--model-kind", choices=tuple(MODEL_NAMES), required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--batches", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    p.add_argument("--batch", type=int)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--loopcache-methods", nargs="+", choices=("auto", "cyclic"),
                   default=["auto", "cyclic"], help="Official modes to acquire independently")
    p.add_argument("--worker", action="store_true")
    args = p.parse_args()
    if len(set(args.loopcache_methods)) != len(args.loopcache_methods):
        p.error("LoopCache methods must be unique")
    args.output, args.reference = args.output.resolve(), args.reference.resolve()
    if args.repeats < 1 or any(b not in (1, 2, 4, 8, 16) for b in args.batches):
        p.error("Expected positive repeats and B in 1/2/4/8/16")
    if not args.worker:
        return controller(args)
    if args.batch not in (1, 2, 4, 8, 16):
        p.error("Worker requires one supported --batch")
    try:
        worker(args)
    except BaseException as exc:
        message = traceback.format_exc()
        oom = "out of memory" in message.lower()
        bench.save(args.output / "failure.json", {"error": repr(exc), "traceback": message,
                   "status": "cuda_oom" if oom else "failed"})
        print(message, file=sys.stderr, flush=True)
        return 2 if oom else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
