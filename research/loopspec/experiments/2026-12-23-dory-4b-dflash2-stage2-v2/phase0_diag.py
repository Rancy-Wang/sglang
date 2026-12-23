"""Phase 0 pre-retrain diagnostics for Dory1.0-4B DFlash2 Stage 2 v2 (2026-12-23).

Subcommands:
  verify-audit  Server graph/eager logprob check + one_batch q_len=1 vs q_len=8 hidden/logits diff
  gen-probe     200-prompt stratified AR rollout comparing T=0 vs T=0.6/top_p=0.9
  eval-topp     Same-GPU suite48 paired eval of Stage 2 v1 at top_p=0.7 and T=0.6/top_p=0.95
  all           Run verify-audit -> gen-probe -> eval-topp sequentially
"""

import argparse
from array import array
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from threading import Barrier

import numpy as np

PREV_ROOT = Path(os.environ["D2_PREV_ROOT"])
ROOT = Path(os.environ["D2_ROOT"])
OUT_DIR = ROOT / "results" / "phase0"
RAW = Path(os.environ["M"])
STAGE1 = Path(os.environ["D2_STAGE1_MODEL"])
STAGE2_V1 = Path(os.environ["D2_STAGE2_V1_MODEL"])
STAGE2_V2 = Path(os.environ["D2_STAGE2_V2_MODEL"])

EXPECTED_SHAS = {
    RAW
    / "model.safetensors": "207483664dfef54c4c4438863260d3ba423bf3d6009b43fe84264b281e9fda23",
    STAGE1
    / "model.safetensors": "66763489ad9b3e246c35f219131869286155fc37e67792c2a4c0364ef7aef79e",
    STAGE2_V1
    / "model.safetensors": "6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754",
}

DOMAINS = ("math", "code", "reasoning", "chat")
STOPS = [2, 11]
MASK = 18
OVERRIDES = dict(
    n_recurrent_loops=4, recurrent_kv_cache_mode="per_loop", post_kv_repeats=1
)


def verify_protected():
    from common import sha

    assert not STAGE2_V2.exists(), f"Refusing to touch existing {STAGE2_V2}"
    verified = {}
    for path, expected in EXPECTED_SHAS.items():
        actual = sha(path)
        assert actual == expected, (str(path), actual, expected)
        verified[str(path)] = actual
    return verified


def suite48_cases(tok):
    from common import prompt
    from prepare_prompts import load_eval_texts

    texts = load_eval_texts()
    cases = []
    for d in ("MATH-500", "HumanEval", "GSM8K"):
        for i in range(16):
            q = texts[d][i]
            ids = prompt(tok, [dict(role="user", content=q)])
            cases.append(dict(name=f"{d}#{i}", domain=d, index=i, input_ids=ids))
    return cases


def paired_bootstrap_ratio(left, right, seed=20261223, resamples=10000):
    assert len(left) == len(right) and len(left) > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(left), size=(resamples, len(left)))
    xl = np.array([[r["whole_decode_tokens"], r["decode_s"]] for r in left], dtype=np.float64)
    xr = np.array([[r["whole_decode_tokens"], r["decode_s"]] for r in right], dtype=np.float64)
    sl = xl[idx].sum(1)
    sr = xr[idx].sum(1)
    ratios = (sr[:, 0] / sr[:, 1]) / (sl[:, 0] / sl[:, 1])
    total_l = xl[:, 0].sum() / xl[:, 1].sum()
    total_r = xr[:, 0].sum() / xr[:, 1].sum()
    return dict(
        ratio=float(total_r / total_l),
        ci95=[float(q) for q in np.quantile(ratios, [0.025, 0.975])],
        resamples=resamples,
        seed=seed,
    )


def summarize_stream_rows(rows):
    tot = lambda k: sum(r[k] for r in rows)
    cycles = tot("active_row_cycles")
    verified = tot("verified_draft_tokens")
    accepted = tot("accepted_draft_tokens")
    decode_tokens = tot("decode_tokens")
    whole_tokens = tot("whole_decode_tokens")
    decode_s = tot("decode_s")
    e2e_s = tot("e2e_s")
    return dict(
        cases=len(rows),
        output_tokens=tot("output_tokens"),
        decode_tokens=decode_tokens,
        whole_decode_tokens=whole_tokens,
        prefill_s=tot("prefill_s"),
        ttft_s=tot("ttft_s"),
        decode_s=decode_s,
        e2e_s=e2e_s,
        decode_tok_s=whole_tokens / decode_s if decode_s else None,
        e2e_tok_s=tot("output_tokens") / e2e_s if e2e_s else None,
        retractions=tot("retractions"),
        cycles=cycles if verified else None,
        accepted=accepted if verified else None,
        verified=verified if verified else None,
        accept_rate=(accepted / verified) if verified else None,
        accept_length=(decode_tokens / cycles) if (verified and cycles) else None,
        stop=sum(r["stop_reasons"][0] == "stop" for r in rows),
        length_limit=sum(r["stop_reasons"][0] == "length" for r in rows),
        contains_think_close=sum(13 in r["output_ids"][0] for r in rows),
    )


def run_eval_topp(gpu):
    from common import read, save, tokenizer, provenance
    from service import server, bench

    src = provenance()
    protected = verify_protected()
    tok = tokenizer()
    cases = suite48_cases(tok)
    regimes = {
        "top_p_07": dict(
            temperature=1.0,
            top_p=0.7,
            top_k=-1,
            max_new_tokens=512,
            stop_token_ids=STOPS,
            ignore_eos=False,
            no_stop_trim=True,
        ),
        "t06_p095": dict(
            temperature=0.6,
            top_p=0.95,
            top_k=-1,
            max_new_tokens=512,
            stop_token_ids=STOPS,
            ignore_eos=False,
            no_stop_trim=True,
        ),
    }
    base = OUT_DIR / "eval-topp"
    base.mkdir(parents=True, exist_ok=True)
    raw = {reg: {"ar": [], "onpolicy_v1": []} for reg in regimes}
    uuid = host = None

    for key, draft in [("ar", None), ("onpolicy_v1", STAGE2_V1)]:
        folder = base / key
        if uuid is not None:
            time.sleep(4)
        with server(
            folder,
            gpu,
            "dflash2" if draft else "ar",
            draft,
            bs=1,
            context=8192,
            capacity=16384,
            expected=uuid,
        ) as (_, device):
            assert host in (None, device["host"])
            host, uuid = device["host"], device["uuid"]
            port = read(folder / "server.json")["info"]["port"]
            url = f"http://127.0.0.1:{port}"
            algo = "dflash2" if draft else "ar"

            # Warmup both greedy and sampling
            for sp in [
                dict(
                    temperature=0.0,
                    top_k=1,
                    top_p=1.0,
                    max_new_tokens=32,
                    stop_token_ids=STOPS,
                    ignore_eos=False,
                    no_stop_trim=True,
                ),
                dict(regimes["top_p_07"], max_new_tokens=32),
                dict(regimes["t06_p095"], max_new_tokens=32),
            ]:
                bench.stream(url, cases[0]["input_ids"], sp)

            with (folder / "records.jsonl").open("w") as logf:
                for reg_name, sp in regimes.items():
                    for c in cases:
                        rec = bench.stream(url, c["input_ids"], sp)
                        stats = bench.counts(algo, [rec], "")
                        data = bench.http_metrics([rec], 1, algo, stats, set(STOPS))
                        bench.validate(data, [c["input_ids"]], set(STOPS), 512)
                        data.update(
                            name=c["name"],
                            domain=c["domain"],
                            regime=reg_name,
                            method=key,
                            retractions=rec["meta"].get("num_retractions", 0),
                        )
                        assert data["retractions"] == 0
                        raw[reg_name][key].append(data)
                        print(json.dumps(data), file=logf, flush=True)
                    s = summarize_stream_rows(raw[reg_name][key])
                    print(f"[eval-topp] {key} {reg_name}: {s}", flush=True)

    summary = {}
    for reg_name in regimes:
        ar_rows = raw[reg_name]["ar"]
        op_rows = raw[reg_name]["onpolicy_v1"]
        domains = {}
        for d in ("MATH-500", "HumanEval", "GSM8K"):
            ar_d = [r for r in ar_rows if r["domain"] == d]
            op_d = [r for r in op_rows if r["domain"] == d]
            domains[d] = dict(
                ar=summarize_stream_rows(ar_d),
                onpolicy_v1=summarize_stream_rows(op_d),
                ratio_vs_ar=paired_bootstrap_ratio(ar_d, op_d),
            )
        summary[reg_name] = dict(
            sampling_params=regimes[reg_name],
            ar=summarize_stream_rows(ar_rows),
            onpolicy_v1=summarize_stream_rows(op_rows),
            ratio_vs_ar=paired_bootstrap_ratio(ar_rows, op_rows),
            by_domain=domains,
        )

    out = dict(
        source=src,
        protected=protected,
        host=host,
        uuid=uuid,
        model_v1=str(STAGE2_V1),
        results=summary,
    )
    save(OUT_DIR / "eval-topp.json", out)
    print("[eval-topp] SAVED", OUT_DIR / "eval-topp.json", flush=True)


def run_verify_audit_server(gpu):
    from common import read, save, tokenizer, provenance
    from service import server, bench

    src = provenance()
    protected = verify_protected()
    tok = tokenizer()
    cases = {c["name"]: c for c in suite48_cases(tok)}
    probes = [
        dict(name="HumanEval#14", focus_pos=7, pair=[12270, 2000]),
        dict(name="HumanEval#1", focus_pos=14, pair=[9960, 21734]),
    ]
    sp = dict(
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        max_new_tokens=32,
        stop_token_ids=STOPS,
        ignore_eos=False,
        no_stop_trim=True,
    )
    base = OUT_DIR / "verify-audit"
    base.mkdir(parents=True, exist_ok=True)
    server_obs = {}
    uuid = host = None

    configs = [
        ("ar_graph", None, "graph"),
        ("ar_eager", None, "eager"),
        ("onpolicy_graph", STAGE2_V1, "graph"),
        ("onpolicy_eager", STAGE2_V1, "eager"),
    ]
    for label, draft, mode in configs:
        folder = base / label
        if uuid is not None:
            time.sleep(4)
        with server(
            folder,
            gpu,
            "dflash2" if draft else "ar",
            draft,
            mode=mode,
            bs=1,
            context=8192,
            capacity=16384,
            expected=uuid,
        ) as (_, device):
            assert host in (None, device["host"])
            host, uuid = device["host"], device["uuid"]
            port = read(folder / "server.json")["info"]["port"]
            url = f"http://127.0.0.1:{port}"
            obs = {}
            for p in probes:
                ids = cases[p["name"]]["input_ids"]
                payload = dict(
                    input_ids=ids,
                    sampling_params=sp,
                    return_logprob=True,
                    logprob_start_len=-1,
                    top_logprobs_num=8,
                    return_output_ids=True,
                )
                with bench.http(url, "/generate", payload) as resp:
                    reply = json.load(resp)
                out_ids = reply["output_ids"]
                pos = p["focus_pos"]
                top = reply["meta_info"]["output_top_logprobs"][pos]
                emitted = reply["meta_info"]["output_token_logprobs"][pos]
                scores = {idx: val for val, idx, *_ in top}
                obs[p["name"]] = dict(
                    output_ids=out_ids,
                    focus_pos=pos,
                    token_at_pos=out_ids[pos],
                    emitted_logprob=emitted,
                    top8=top,
                    pair_scores=[scores.get(t) for t in p["pair"]],
                )
            server_obs[label] = obs
            print(
                f"[verify-audit server] {label}:",
                {
                    k: (v["token_at_pos"], v["pair_scores"])
                    for k, v in obs.items()
                },
                flush=True,
            )

    ref_he14 = server_obs["ar_graph"]["HumanEval#14"]["output_ids"]
    comparisons = {}
    for label in server_obs:
        comp = {}
        for p in probes:
            name = p["name"]
            ref = server_obs["ar_graph"][name]["output_ids"]
            cur = server_obs[label][name]["output_ids"]
            diff_pos = next(
                (i for i, (a, b) in enumerate(zip(ref, cur)) if a != b),
                None if len(ref) == len(cur) else min(len(ref), len(cur)),
            )
            comp[name] = dict(
                exact_vs_ar_graph=(ref == cur),
                first_diff=diff_pos,
                pair_scores=server_obs[label][name]["pair_scores"],
                prefix_matches_ar_graph=(
                    cur[: p["focus_pos"]] == ref[: p["focus_pos"]]
                ),
                token_at_pos=server_obs[label][name]["token_at_pos"],
            )
        comparisons[label] = comp

    probe_input = dict(
        prompt_ids=cases["HumanEval#14"]["input_ids"],
        ar_out=ref_he14,
        focus_pos=7,
        pair=[12270, 2000],
        he1_prompt_ids=cases["HumanEval#1"]["input_ids"],
        he1_ar_out=server_obs["ar_graph"]["HumanEval#1"]["output_ids"],
        he1_focus_pos=14,
        he1_pair=[9960, 21734],
    )
    probe_path = base / "one_batch_input.json"
    save(probe_path, probe_input)

    # Run direct layer-by-layer audit in a clean isolated subprocess on the same GPU
    ob_out = base / "one_batch.json"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    cmd = [
        sys.executable,
        "-u",
        __file__,
        "one-batch-audit",
        "--input",
        str(probe_path),
        "--output",
        str(ob_out),
    ]
    print("[verify-audit] running subprocess:", cmd, flush=True)
    proc = subprocess.run(cmd, env=env, text=True, capture_output=True)
    (base / "one_batch.stdout").write_text(proc.stdout)
    (base / "one_batch.stderr").write_text(proc.stderr)
    ob_data = read(ob_out) if (proc.returncode == 0 and ob_out.exists()) else dict(
        rc=proc.returncode,
        stdout_tail=proc.stdout[-2000:],
        stderr_tail=proc.stderr[-3000:],
    )
    result = dict(
        source=src,
        protected=protected,
        host=host,
        uuid=uuid,
        server_comparisons=comparisons,
        server_raw=server_obs,
        one_batch_rc=proc.returncode,
        one_batch=ob_data,
    )
    save(OUT_DIR / "verify-audit.json", result)
    print("[verify-audit] SAVED", OUT_DIR / "verify-audit.json", "ob_rc=", proc.returncode, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"one-batch-audit failed rc={proc.returncode}")


def tensor_stats(a, b):
    import torch

    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    diff = af - bf
    max_abs = float(diff.abs().max().item())
    rmse = float(diff.square().mean().sqrt().item())
    denom = float(af.norm().item() * bf.norm().item())
    cos = float((af @ bf).item() / denom) if denom > 0 else 1.0
    return dict(max_abs=max_abs, rmse=rmse, cosine=cos)


def run_one_batch_audit(input_path, output_path):
    import torch
    from sglang.benchmark import one_batch as b
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import prepare_server_args
    from common import read, save

    inp = read(input_path)
    prompt_ids = inp["prompt_ids"]
    ar_out = inp["ar_out"]
    focus_pos = inp["focus_pos"]
    pair = inp["pair"]

    opts = prepare_server_args(
        [
            "--model-path",
            str(RAW),
            "--port",
            "27591",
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
            "2",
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
            "4096",
            "--max-total-tokens",
            "4096",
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
    bench_obj, _ = b.load_model(opts, ports, 0, 0)
    runner = bench_obj.torch_runner
    model = runner.model
    assert model.loaded_tensor_count == 507 and len(model.model.layers) == 72

    def make_req(ids, rid="audit"):
        req = Req(
            rid=rid,
            origin_input_text="",
            origin_input_ids=array("q", ids),
            sampling_params=SamplingParams(temperature=0, top_k=1, max_new_tokens=1),
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(ids)
        return req

    def capture_hooks(fn):
        captured = {15: [], 55: [], 71: []}
        handles = [
            model.model.layers[idx].register_forward_hook(
                lambda m, args, out, i=idx: captured[i].append(out.detach().clone())
            )
            for idx in captured
        ]
        try:
            logits = fn()
        finally:
            for h in handles:
                h.remove()
        return captured, logits

    def slice_sections(cap, row_idx):
        assert len(cap[15]) == 1 and len(cap[55]) == 4 and len(cap[71]) == 1
        return {
            "pre_l15": cap[15][0][row_idx].cpu(),
            "core_loop0_l55": cap[55][0][row_idx].cpu(),
            "core_loop1_l55": cap[55][1][row_idx].cpu(),
            "core_loop2_l55": cap[55][2][row_idx].cpu(),
            "core_loop3_l55": cap[55][3][row_idx].cpu(),
            "post_l71": cap[71][0][row_idx].cpu(),
        }

    def logit_summary(logits_row, pair_ids):
        lf = logits_row.float()
        lsm = torch.log_softmax(lf, dim=-1)
        top_vals, top_idx = torch.topk(lsm, 8)
        return dict(
            argmax=int(lf.argmax().item()),
            pair_logits=[float(lf[t].item()) for t in pair_ids],
            pair_logprobs=[float(lsm[t].item()) for t in pair_ids],
            logit_diff=float((lf[pair_ids[0]] - lf[pair_ids[1]]).item()),
            top8=[
                [float(v), int(i)]
                for v, i in zip(top_vals.tolist(), top_idx.tolist())
            ],
        )

    def audit_case(tag, p_ids, out_ids, pos, pair_ids):
        with torch.inference_mode():
            # Mode A: full single prefill of prompt + out_ids[:pos]
            bench_obj.clear()
            cap_a, logits_a = capture_hooks(
                lambda: bench_obj.extend([make_req(p_ids + out_ids[:pos], "prefill")])[1]
            )
            sec_a = slice_sections(cap_a, -1)
            log_a = logits_a[0].detach().clone()

            # Mode B: prefill(prompt) + decode q_len=1 for pos steps
            bench_obj.clear()
            _, _, batch = bench_obj.extend([make_req(p_ids, "dec")])
            cap_b = logits_b = None
            for t in range(pos):
                tok_t = torch.tensor([out_ids[t]], dtype=torch.int64, device=runner.device)
                if t == pos - 1:
                    cap_b, logits_b = capture_hooks(lambda: bench_obj.decode(tok_t, batch)[1])
                else:
                    bench_obj.decode(tok_t, batch)
            sec_b = slice_sections(cap_b, 0)
            log_b = logits_b[0].detach().clone()

            # Mode C: prefill(prompt) + TARGET_VERIFY q_len=8 aligned so target pos is included
            mode_c_info = None
            sec_c = log_c = None
            try:
                bench_obj.clear()
                _, _, batch_c = bench_obj.extend([make_req(p_ids, "ver")])
                plen = len(p_ids)
                # Advance with decode up to start of the 8-token block covering pos-1
                block_start = max(0, pos - 7)
                for t in range(block_start):
                    tok_t = torch.tensor([out_ids[t]], dtype=torch.int64, device=runner.device)
                    bench_obj.decode(tok_t, batch_c)
                cur_len = plen + block_start
                block_tokens = out_ids[block_start : block_start + 8]
                if len(block_tokens) < 8:
                    block_tokens = block_tokens + [out_ids[0]] * (8 - len(block_tokens))
                target_slot = (pos - 1) - block_start
                req_pool_idx = batch_c.req_pool_indices[:1]
                out_loc = runner.token_to_kv_pool_allocator.alloc(8)
                assert out_loc is not None and len(out_loc) == 8
                runner.req_to_token_pool.write(
                    (int(req_pool_idx[0].item()), slice(cur_len, cur_len + 8)), out_loc
                )
                pos_t = torch.arange(cur_len, cur_len + 8, dtype=torch.int64, device=runner.device)
                inp_t = torch.tensor(block_tokens, dtype=torch.int64, device=runner.device)
                seq_lens_t = torch.tensor([cur_len + 8], dtype=torch.int64, device=runner.device)
                fb = ForwardBatch(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    batch_size=1,
                    input_ids=inp_t,
                    req_pool_indices=req_pool_idx,
                    seq_lens=seq_lens_t,
                    out_cache_loc=out_loc,
                    seq_lens_sum=cur_len + 8,
                    positions=pos_t,
                    extend_seq_lens=torch.tensor([8], dtype=torch.int64, device=runner.device),
                    extend_prefix_lens=torch.tensor([cur_len], dtype=torch.int64, device=runner.device),
                    extend_seq_lens_cpu=[8],
                    extend_prefix_lens_cpu=[cur_len],
                    extend_num_tokens=8,
                    seq_lens_cpu=torch.tensor([cur_len + 8], dtype=torch.int64, device=runner.device),
                )
                runner.attn_backend.init_forward_metadata(fb)
                cap_c, out_c = capture_hooks(lambda: runner.forward(fb).logits_output.next_token_logits)
                sec_c = slice_sections(cap_c, target_slot)
                log_c = out_c[target_slot].detach().clone()
                mode_c_info = dict(
                    ok=True,
                    block_start=block_start,
                    target_slot=target_slot,
                    cur_len=cur_len,
                    block_tokens=block_tokens,
                    logits=logit_summary(log_c, pair_ids),
                    diff_vs_prefill={k: tensor_stats(sec_a[k], sec_c[k]) for k in sec_a},
                    diff_vs_decode={k: tensor_stats(sec_b[k], sec_c[k]) for k in sec_b},
                    logits_diff_vs_prefill=tensor_stats(log_a, log_c),
                    logits_diff_vs_decode=tensor_stats(log_b, log_c),
                )
            except Exception as e:
                import traceback

                mode_c_info = dict(ok=False, error=repr(e), traceback=traceback.format_exc())

            return dict(
                case=tag,
                prompt_len=len(p_ids),
                focus_pos=pos,
                pair=pair_ids,
                prefill_full=logit_summary(log_a, pair_ids),
                decode_1xN=logit_summary(log_b, pair_ids),
                decode_vs_prefill={k: tensor_stats(sec_a[k], sec_b[k]) for k in sec_a},
                logits_decode_vs_prefill=tensor_stats(log_a, log_b),
                verify_q8=mode_c_info,
            )

    res = {
        "HumanEval#14": audit_case("HumanEval#14", prompt_ids, ar_out, focus_pos, pair),
        "HumanEval#1": audit_case(
            "HumanEval#1",
            inp["he1_prompt_ids"],
            inp["he1_ar_out"],
            inp["he1_focus_pos"],
            inp["he1_pair"],
        ),
    }
    save(output_path, res)
    print("[one-batch-audit] OK", json.dumps(res, indent=2)[:4000], flush=True)


def run_gen_probe(gpu, per_domain=50):
    from common import read, save, tokenizer, provenance
    from service import server, bench
    from build_onpolicy_cache import has_tail_repetition, leak_index

    src = provenance()
    protected = verify_protected()
    tok = tokenizer()
    leaks = leak_index()
    pools_dir = PREV_ROOT / "prompts" / "pools"

    rows = []
    for d in DOMAINS:
        p = pools_dir / f"train-{d}.jsonl"
        with p.open() as f:
            for i in range(per_domain):
                line = f.readline()
                assert line.endswith("\n"), (d, i)
                rows.append(json.loads(line))
    assert len(rows) == per_domain * len(DOMAINS)

    configs = {
        "greedy_t0": dict(
            temperature=0.0,
            top_k=1,
            top_p=1.0,
            max_new_tokens=4096,
            stop_token_ids=STOPS,
            ignore_eos=False,
            no_stop_trim=True,
        ),
        "sample_t06_p09": dict(
            temperature=0.6,
            top_k=-1,
            top_p=0.9,
            max_new_tokens=4096,
            stop_token_ids=STOPS,
            ignore_eos=False,
            no_stop_trim=True,
        ),
    }

    folder = OUT_DIR / "gen-probe"
    folder.mkdir(parents=True, exist_ok=True)
    results = {}

    with server(
        folder / "ar",
        gpu,
        "ar",
        bs=16,
        context=8192,
        capacity=114688,
    ) as (_, device):
        port = read(folder / "ar/server.json")["info"]["port"]
        url = f"http://127.0.0.1:{port}"

        for name, sp in configs.items():
            t0 = time.perf_counter()
            records = []

            def run_one(r):
                payload = dict(
                    rid=f"probe-{name}-{r['prompt_id']}",
                    input_ids=r["prompt_ids"],
                    sampling_params=sp,
                    return_output_ids=True,
                )
                with bench.http(url, "/generate", payload) as resp:
                    data = json.load(resp)
                meta = data["meta_info"]
                out = data["output_ids"]
                full = r["prompt_ids"] + out
                finish = meta["finish_reason"]["type"]
                has_close = 13 in out
                has_eos = finish == "stop" and bool(out) and out[-1] in STOPS
                trunc = finish == "length" and len(out) >= 4096
                rep = has_tail_repetition(out)
                mask_hit = MASK in full
                short = len(out) < 32
                too_long = len(full) > 8192
                leak = bool(leaks.matches(tok.decode(out, skip_special_tokens=True)))
                strict_ok = (
                    has_eos and has_close and not rep and not mask_hit and not short and not too_long and not leak
                )
                return dict(
                    prompt_id=r["prompt_id"],
                    domain=r["domain"],
                    out_len=len(out),
                    finish=finish,
                    has_close=has_close,
                    has_eos=has_eos,
                    trunc_4096=trunc,
                    tail_rep=rep,
                    mask_hit=mask_hit,
                    short=short,
                    too_long=too_long,
                    leak=leak,
                    strict_ok=strict_ok,
                )

            with ThreadPoolExecutor(max_workers=16) as pool:
                pending = {pool.submit(run_one, r) for r in rows}
                while pending:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        records.append(fut.result())

            elapsed = time.perf_counter() - t0
            total_toks = sum(r["out_len"] for r in records)

            def stats_of(rs):
                lens = np.array([r["out_len"] for r in rs], dtype=np.float64)
                n = len(rs)
                return dict(
                    n=n,
                    mean_len=float(lens.mean()),
                    p50_len=float(np.quantile(lens, 0.5)),
                    p95_len=float(np.quantile(lens, 0.95)),
                    max_len=int(lens.max()),
                    trunc_4096_rate=sum(r["trunc_4096"] for r in rs) / n,
                    close_think_rate=sum(r["has_close"] for r in rs) / n,
                    eos_rate=sum(r["has_eos"] for r in rs) / n,
                    tail_rep_rate=sum(r["tail_rep"] for r in rs) / n,
                    short_rate=sum(r["short"] for r in rs) / n,
                    leak_rate=sum(r["leak"] for r in rs) / n,
                    strict_ok_rate=sum(r["strict_ok"] for r in rs) / n,
                )

            by_domain = {d: stats_of([r for r in records if r["domain"] == d]) for d in DOMAINS}
            overall = stats_of(records)
            overall.update(
                elapsed_s=elapsed,
                total_out_tokens=total_toks,
                out_tok_per_s=total_toks / elapsed if elapsed else 0.0,
                est_100k_8gpu_hours=(100000.0 * elapsed / len(records)) / 8.0 / 3600.0,
            )
            results[name] = dict(sampling_params=sp, overall=overall, by_domain=by_domain)
            print(f"[gen-probe] {name}: {overall}", flush=True)
            save(folder / f"{name}.jsonl", records)

        out = dict(
            source=src,
            protected=protected,
            host=device["host"],
            uuid=device["uuid"],
            per_domain=per_domain,
            results=results,
        )
        save(OUT_DIR / "gen-probe.json", out)
        print("[gen-probe] SAVED", OUT_DIR / "gen-probe.json", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("verify-audit", "one-batch-audit", "gen-probe", "eval-topp", "all"))
    p.add_argument("--gpu", type=int)
    p.add_argument("--per-domain", type=int, default=50)
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if a.cmd == "one-batch-audit":
        run_one_batch_audit(a.input, a.output)
    elif a.cmd == "verify-audit":
        run_verify_audit_server(a.gpu)
    elif a.cmd == "gen-probe":
        run_gen_probe(a.gpu, a.per_domain)
    elif a.cmd == "eval-topp":
        run_eval_topp(a.gpu)
    elif a.cmd == "all":
        run_verify_audit_server(a.gpu)
        time.sleep(4)
        run_gen_probe(a.gpu, a.per_domain)
        time.sleep(4)
        run_eval_topp(a.gpu)


if __name__ == "__main__":
    main()
