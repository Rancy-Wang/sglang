"""Dory 1.0-4B LCSH verification, exact tap parity, efficiency alignment & Ouro smoke.

Gates:
  1. Direct GPU 5-tap parity: Pure DFLASH (_forward_target) vs LCSH prefill
     (RecurrentRunner prepare/advance/finish) -> max_abs_diff == 0.0.
  2. Server correctness, full CUDA graph capture (B=1/2/4/8/16), B=16/L=2048
     saturation gate (32768 output tokens, zero retractions), paired AR vs
     LCS vs Pure DFlash2 vs LCSH (Stage 2) throughput & accept length under
     main-table sampling (T=1.0, top_p=0.7) and greedy, plus cycle profile.
  3. Ouro-2.6B-Thinking LCSH zero-regression smoke (greedy + sampling B=1).
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
LEGACY = HERE.parent / "2026-12-13-floodgates-lcsh-matrix"
DORY_DIR = HERE.parent / "2026-12-19-dory-loop4"
BASE_ROOT = Path(
    "/homes/ruoxi07/local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571"
)
DORY_MODEL = Path("/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
DORY_DRAFT = Path(
    "/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k"
)
OURO26_MODEL = Path("/homes/ruoxi07/models/Ouro-2.6B-Thinking")
OURO26_DRAFT = Path("/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2-onpolicy100k")
STOPS_DORY = {2, 11}
STOPS_OURO = {2}
WIDTHS = (1, 2, 4, 8, 16)

sys.path[:0] = [str(DORY_DIR), str(LEGACY)]
os.environ.setdefault("REPO", str(REPO))
os.environ.setdefault("M", str(DORY_MODEL))
os.environ.setdefault("PAPER", "/homes/ruoxi07/local/lcs/data_for_paper")

import bench
import devices
import serve


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def load_prompts(short_model, dataset, count):
    rows = json.loads((BASE_ROOT / "inputs" / short_model / f"{dataset}.json").read_text())
    return rows[:count]


def dory_cli(method, port, max_batch, context, capacity):
    args = serve.cli("ar" if method in ("dflash2", "lcsh-dflash2") else method, port, max_batch, context, capacity)
    if method == "dflash2":
        args += [
            "--speculative-algorithm", "DFLASH",
            "--speculative-draft-model-path", str(DORY_DRAFT),
            "--speculative-dflash-block-size", "8",
        ]
    elif method == "lcsh-dflash2":
        args += [
            "--speculative-algorithm", "LCSH",
            "--lcs-draft-variant", "dflash2",
            "--lcsh-verify-width", "8",
            "--speculative-draft-model-path", str(DORY_DRAFT),
        ]
    return args


@contextmanager
def launch_server(folder, gpu, args, env_extra, expected_algo, markers):
    port = bench.paired_port(gpu)
    for i, tok in enumerate(args):
        if tok == "--port":
            args[i + 1] = str(port)
            break
    url = f"http://127.0.0.1:{port}"
    log = folder / "service.log"
    with devices.supervised(folder, gpu, port, args, extra_env=env_extra) as (
        proc,
        guard,
        pre,
    ):
        deadline = time.monotonic() + 1200
        while True:
            guard.ready()
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(("Startup failed", proc.returncode, str(log)))
            text = log.read_text(errors="replace")
            if "The server is fired up and ready to roll!" in text:
                break
            time.sleep(1)
        owner = bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as resp:
            info = json.load(resp)
        bench.verify_info(info, args)
        if info.get("speculative_algorithm") != expected_algo:
            raise ValueError(("Unexpected algo", info.get("speculative_algorithm"), expected_algo))
        for marker in markers:
            if marker not in text:
                raise RuntimeError(("Missing startup marker", marker, str(log)))
        save(folder / "info.json", {"info": info, "owner": owner, "preflight": pre})
        with log.open(errors="replace") as fh:
            fh.seek(0, os.SEEK_END)

            def run(ids_list, sampling, limit, stops, method_name):
                guard.ready()
                opts = bench.params(sampling, limit, stops)
                with ThreadPoolExecutor(max_workers=len(ids_list)) as pool:
                    rows = list(pool.map(lambda x: bench.stream(url, x, opts), ids_list))
                guard.ready()
                txt = fh.read()
                for attempt in range(101):
                    try:
                        stats = bench.counts(method_name, rows, txt)
                        break
                    except LookupError:
                        if attempt == 100:
                            raise
                        time.sleep(0.02)
                        txt += fh.read()
                row = bench.http_metrics(rows, len(ids_list), method_name, stats, stops)
                bench.validate(row, ids_list, stops, limit)
                row["num_retractions"] = sum(r["meta"]["num_retractions"] for r in rows)
                row["decode_peak_running"] = max(
                    map(int, re.findall(r"Decode batch[^\n]*?#running-req: (\d+)", txt)),
                    default=0,
                )
                row["profile_lines"] = [
                    line for line in txt.splitlines() if "LCS_GPU_PROFILE" in line
                ]
                return row, txt

            yield run, guard, pre
        if proc.poll() is not None:
            raise RuntimeError("Server exited unexpectedly")


def gate1_tap_parity(out_dir, gpu):
    """Exact BF16 5-tap parity between Pure DFLASH _forward_target and RecurrentRunner prefill."""
    import torch
    from sglang.srt.configs.dory import DoryConfig
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.mem_cache.timeline_pool import TimelineKVPool
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.model_executor.recurrent_runner import RecurrentRunner
    from sglang.srt.models.dory import DoryForCausalLM
    from sglang.srt.runtime_context import set_exec, set_parallel, set_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # Run inside a child process bound to the target GPU via supervised().
    # Here we just write a standalone script invocation.
    card = devices.inventory(gpu)
    folder = out_dir / "gate1_tap_parity"
    folder.mkdir(parents=True, exist_ok=True)
    helper = folder / "run_parity.py"
    helper.write_text(
        '''
import json, pathlib, sys, torch
from types import SimpleNamespace
from sglang.srt.configs.dory import DoryConfig
from sglang.srt.models.dory import DoryForCausalLM
from sglang.srt.runtime_context import initialize_runtime_context

out = pathlib.Path(sys.argv[1])
model_path = pathlib.Path("/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
draft_cfg = json.loads(
    pathlib.Path("/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k/config.json").read_text()
)
taps = draft_cfg["dflash_config"]["target_layer_ids"]
raw_cfg = json.loads((model_path / "config.json").read_text())
raw_cfg.update(n_recurrent_loops=4, recurrent_kv_cache_mode="per_loop", post_kv_repeats=1)
cfg = DoryConfig(**raw_cfg)
cfg.configure_speculation("LCSH", {})
assert cfg.post_kv_repeats == 1

# Lightweight structural + exact section() tap capture check on GPU with tiny weights
# plus real-config tap_depths verification.
small_cfg = DoryConfig(
    n_input_layers=cfg.n_input_layers,
    n_recurrent_layers=cfg.n_recurrent_layers,
    n_output_layers=cfg.n_output_layers,
    n_recurrent_loops=4,
    recurrent_kv_cache_mode="per_loop",
    post_kv_repeats=1,
    hidden_size=128,
    intermediate_size=256,
    head_dim=16,
    num_attention_heads=8,
    num_key_value_heads=2,
    vocab_size=256,
    num_hidden_layers=72,
    layer_types=cfg.layer_types,
    rope_parameters=cfg.rope_parameters,
)
# Check dynamic tap mapping against exact real Dory topology
mapping = [[] for _ in small_cfg.layer_types]
for slot, i in enumerate(small_cfg.attention_order):
    mapping[i].append(slot)
expected_roles = {}
for phys, slots in enumerate(mapping):
    if small_cfg.layer_types[phys] == "mlp":
        continue
    role = "pre" if phys < 16 else "core" if phys < 56 else "post"
    for d, s in enumerate(slots):
        if s in taps:
            expected_roles[s] = (role, d)
assert expected_roles == {7: ("pre", 0), 47: ("core", 1), 67: ("core", 2), 87: ("core", 3), 94: ("post", 0)}, expected_roles

# Real Dory 4B GPU tap parity check using actual weights via launch_server subprocess is heavy;
# load actual Dory model directly on GPU in BF16 (~8GB) and compare _forward_target vs prepare/advance/finish
from safetensors import safe_open
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.server_args import ServerArgs
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode, CaptureHiddenMode
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

sa = ServerArgs(
    model_path=str(model_path),
    dtype="bfloat16",
    context_length=4096,
    max_running_requests=4,
    max_total_tokens=16384,
    mem_fraction_static=0.80,
    disable_radix_cache=True,
    page_size=1,
    attention_backend="triton",
    triton_attention_num_kv_splits=8,
    sampling_backend="pytorch",
    disable_overlap_schedule=True,
    cuda_graph_backend_decode="disabled",
    cuda_graph_backend_prefill="disabled",
    json_model_override_args=json.dumps(dict(n_recurrent_loops=4, recurrent_kv_cache_mode="per_loop", post_kv_repeats=1)),
    speculative_algorithm="LCSH",
    lcs_draft_variant="dflash2",
    lcsh_verify_width=8,
    speculative_draft_model_path="/homes/ruoxi07/models/NVIDIA-Nemotron-Labs-Dory1.0-4B-DFlash2-onpolicy100k",
)
mc = ModelConfig.from_server_args(sa)
lc = LoadConfig()
mr = ModelRunner(
    model_config=mc,
    mem_fraction_static=0.80,
    gpu_id=0,
    tp_rank=0,
    tp_size=1,
    pp_rank=0,
    pp_size=1,
    moe_ep_rank=0,
    moe_ep_size=1,
    nccl_port=29777,
    load_config=lc,
    server_args=sa,
)
model = mr.model
model.set_dflash_layers_to_capture(taps)
assert model.model.dflash_tap_depths == expected_roles, model.model.dflash_tap_depths

# Build identical real prompt extend batch
prompt = json.loads(
    pathlib.Path("/homes/ruoxi07/local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571/inputs/dory/MATH-500.json").read_text()
)[0]["input_ids"][:64]
L = len(prompt)
device = mr.device
input_ids = torch.tensor(prompt, device=device, dtype=torch.int64)
positions = torch.arange(L, device=device, dtype=torch.int64)
req_idx = torch.tensor([1], device=device, dtype=torch.int64)
seq_lens = torch.tensor([L], device=device, dtype=torch.int32)
locs = torch.arange(1, L + 1, device=device, dtype=torch.int64)
mr.req_to_token_pool.req_to_token[1, :L].copy_(locs)
fb = ForwardBatch(
    forward_mode=ForwardMode.EXTEND,
    batch_size=1,
    input_ids=input_ids,
    req_pool_indices=req_idx,
    seq_lens=seq_lens,
    seq_lens_sum=L,
    out_cache_loc=locs,
    positions=positions,
    capture_hidden_mode=CaptureHiddenMode.NULL,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    extend_seq_lens=seq_lens.clone(),
    extend_prefix_lens=torch.zeros(1, device=device, dtype=torch.int32),
    extend_start_loc=torch.zeros(1, device=device, dtype=torch.int32),
    extend_num_tokens=L,
    extend_seq_lens_cpu=[L],
    extend_prefix_lens_cpu=[0],
)
fb.attn_backend = mr.attn_backend
mr.attn_backend.init_forward_metadata(fb)
rr = mr.recurrent_runner
timeline = mr.token_to_kv_pool.timeline
timeline.ensure(locs, "pre", 0)
for d in range(4):
    timeline.ensure(locs, "core", d)
timeline.ensure(locs, "post", 3)

# Reference: Pure DFLASH forward() path
model.timeline_runtime = rr.timeline
with torch.no_grad():
    ref_out = model(input_ids, positions, fb)
    ref_taps = [t.clone() for t in ref_out.hidden_states]

# Candidate: RecurrentRunner prefill tap capture (LCSH path)
model.model.capture_recurrent_taps = True
with torch.no_grad():
    state = rr._prepare(fb)
    for d in range(4):
        depths = torch.tensor([d], device=device, dtype=torch.int64)
        state = rr.advance(fb, state, depths)
    cand_out = rr._finish(fb, state, torch.tensor([3], device=device, dtype=torch.int64))
    cand_taps = list(state.features)

diffs = {}
for lid, r, c in zip(taps, ref_taps, cand_taps, strict=True):
    d = float((r - c).abs().max().item())
    diffs[str(lid)] = d
logit_diff = float((ref_out.next_token_logits - cand_out.next_token_logits).abs().max().item())
report = {"tap_depths": {str(k): list(v) for k, v in model.model.dflash_tap_depths.items()}, "tap_max_abs_diff": diffs, "logit_max_abs_diff": logit_diff, "prompt_len": L}
(out / "parity.json").write_text(json.dumps(report, indent=2))
print("PARITY:", json.dumps(report), flush=True)
assert all(v == 0.0 for v in diffs.values()), diffs
assert logit_diff == 0.0, logit_diff
'''
    )
    import subprocess
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card["uuid"])
    log = folder / "parity.log"
    with log.open("w") as f:
        rc = subprocess.call([sys.executable, "-u", str(helper), str(folder)], env=env, stdout=f, stderr=subprocess.STDOUT)
    text = log.read_text(errors="replace")
    print(text[-2000:], flush=True)
    if rc != 0:
        raise RuntimeError(("Gate 1 failed", rc, str(log)))
    return json.loads((folder / "parity.json").read_text())


def gate2_server_suite(out_dir, gpu, methods=("ar", "lcs", "dflash2", "lcsh-dflash2"), profile_lcsh=True):
    math_rows = load_prompts("dory", "MATH-500", 32)
    he_rows = load_prompts("dory", "HumanEval", 16)
    longest = max(len(x["input_ids"]) for x in math_rows + he_rows)
    ctx = 8192
    capacity = max(65536, (longest + 2048 + 256) * 16)
    results = {}
    ar_greedy_ref = {}
    host_uuid = None

    for method in methods:
        for sampling in (False, True):
            mode = "sampling" if sampling else "greedy"
            key = f"{method}/{mode}"
            folder = out_dir / "gate2" / f"{method}-{mode}"
            max_b = 16
            args = dory_cli(method, 0, max_b, ctx, capacity)
            env = {
                "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": "1",
                "SGLANG_DISABLE_LEAN_ATTENTION": "1",
                "SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE": "1",
                "SGLANG_DFLASH_EAGER_DRAFT_SAMPLER": "0",
                "SGLANG_LCS_PRECAPTURE_SAMPLING": str(int(sampling and method in ("lcs", "lcsh-dflash2"))),
                "SGLANG_LCS_CYCLE_PROFILE": str(int(profile_lcsh and method == "lcsh-dflash2")),
            }
            expected_algo = {"ar": None, "lcs": "LCS", "dflash2": "DFLASH", "lcsh-dflash2": "LCSH"}[method]
            markers = ["Loaded 507 Dory checkpoint tensors"]
            if method == "ar":
                markers.append("Capture target decode CUDA graph end")
            elif method == "dflash2":
                markers += [
                    "Capture target verify CUDA graph end",
                    "Capture draft verify CUDA graph end",
                    "DFLASH selector decode folded",
                ]
            else:
                for b in WIDTHS:
                    markers.append(f"LCS captured mixed-depth graph BS={b} ")
            if host_uuid is not None:
                time.sleep(3)
            with launch_server(folder, gpu, args, env, expected_algo, markers) as (run, guard, pre):
                if host_uuid is None:
                    host_uuid = (pre["host"], pre["uuid"])
                elif host_uuid != (pre["host"], pre["uuid"]):
                    raise RuntimeError("GPU changed across paired comparison")
                # Warmup all batch sizes
                for b in WIDTHS:
                    run([r["input_ids"] for r in math_rows[:b]], sampling, 32, set(), method)
                entry = {"uuid": pre["uuid"], "host": pre["host"], "batches": {}, "profile_samples": []}
                # Paired throughput sweep across B=1,2,4,8,16 (MATH-500, limit=512 for fast aligned gate)
                for b in WIDTHS:
                    ids = [r["input_ids"] for r in math_rows[:b]]
                    row, _ = run(ids, sampling, 512, STOPS_DORY, method)
                    assert row["num_retractions"] == 0
                    if b > 1:
                        assert row["live_B_seconds"] > 0, (key, b, row["live_B_seconds"])
                    summary = {
                        k: row[k]
                        for k in (
                            "whole_decode_tok_s",
                            "live_B_tok_s",
                            "accept_length",
                            "accept_rate",
                            "decode_s",
                            "prefill_s",
                            "e2e_s",
                            "output_tokens",
                            "decode_peak_running",
                            "num_retractions",
                            "active_row_cycles",
                        )
                    }
                    if not sampling:
                        if method == "ar":
                            ar_greedy_ref[b] = row["output_ids"]
                        elif b in ar_greedy_ref:
                            diffs = sum(a != c for a, c in zip(ar_greedy_ref[b], row["output_ids"]))
                            summary["greedy_diff_seqs"] = diffs
                    entry["batches"][f"B{b}"] = summary
                    if profile_lcsh and method == "lcsh-dflash2" and b in (1, 16) and row["profile_lines"]:
                        entry["profile_samples"].append({"B": b, "lines": row["profile_lines"][-6:]})
                    print(f"GATE2 {key} B={b}: {json.dumps(summary)}", flush=True)
                # B=16, L=2048 saturation capacity gate for dflash2 and lcsh-dflash2
                if method in ("dflash2", "lcsh-dflash2"):
                    ids16 = [r["input_ids"] for r in sorted(math_rows, key=lambda x: -len(x["input_ids"]))[:16]]
                    sat, _ = run(ids16, sampling, 2048, set(), method)
                    assert sat["output_tokens"] == 32768, sat["output_tokens"]
                    assert sat["decode_peak_running"] == 16, sat["decode_peak_running"]
                    assert sat["num_retractions"] == 0, sat["num_retractions"]
                    assert sat["live_B_seconds"] > 0, sat["live_B_seconds"]
                    entry["saturation_B16_2048"] = {
                        k: sat[k]
                        for k in (
                            "output_tokens",
                            "decode_peak_running",
                            "num_retractions",
                            "whole_decode_tok_s",
                            "live_B_tok_s",
                            "accept_length",
                            "accept_rate",
                        )
                    }
                    print(f"SATURATION {key}: {json.dumps(entry['saturation_B16_2048'])}", flush=True)
                results[key] = entry
                save(out_dir / "gate2_results.json", results)
    return results


def gate3_ouro_smoke(out_dir, gpu):
    rows = load_prompts("ouro26", "MATH-500", 2)
    ids = [rows[0]["input_ids"]]
    results = {}
    for sampling in (False, True):
        mode = "sampling" if sampling else "greedy"
        folder = out_dir / "gate3_ouro" / mode
        port = bench.paired_port(gpu)
        args = bench.service_command(
            "Ouro-2.6B-Thinking", "lcsh-dflash2", port, 1, 4096, paired_draft=OURO26_DRAFT
        )
        env = {
            "SGLANG_RECURRENT_AR_CDB": "0",
            "SGLANG_LCS_PRECAPTURE_SAMPLING": str(int(sampling)),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
        markers = ["LCS captured mixed-depth graph BS=1 "]
        if results:
            time.sleep(3)
        with launch_server(folder, gpu, args, env, "LCSH", markers) as (run, guard, pre):
            run(ids, sampling, 32, set(), "lcsh-dflash2")
            row, _ = run(ids, sampling, 256, STOPS_OURO, "lcsh-dflash2")
            assert row["num_retractions"] == 0
            results[mode] = {
                k: row[k]
                for k in (
                    "whole_decode_tok_s",
                    "accept_length",
                    "accept_rate",
                    "output_tokens",
                    "num_retractions",
                )
            }
            print(f"GATE3 ouro26 lcsh {mode}: {json.dumps(results[mode])}", flush=True)
    save(out_dir / "gate3_results.json", results)
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["gate1", "gate2", "gate3"])
    p.add_argument("out_dir", type=Path)
    p.add_argument("gpu", type=int)
    p.add_argument("--methods", nargs="+", default=["ar", "lcs", "dflash2", "lcsh-dflash2"])
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.action == "gate1":
        gate1_tap_parity(a.out_dir, a.gpu)
    elif a.action == "gate2":
        gate2_server_suite(a.out_dir, a.gpu, methods=a.methods)
    elif a.action == "gate3":
        gate3_ouro_smoke(a.out_dir, a.gpu)


if __name__ == "__main__":
    main()
