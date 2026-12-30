"""Summarize Huginn/Raven profiling logs and microbench JSON into CSVs + report.md."""

import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def parse_log_slice(text):
    gpu_profiles = []
    host_rows = []
    pure_rows = []
    play_rows = []
    for line in text.splitlines():
        if "LCS_GPU_PROFILE " in line:
            _, payload = line.split("LCS_GPU_PROFILE ", 1)
            gpu_profiles.append(json.loads(payload))
        elif "LCS_HOST " in line:
            _, payload = line.split("LCS_HOST ", 1)
            host_rows.append(json.loads(payload))
        elif line.startswith("AUDIT_PURE "):
            pure_rows.append(json.loads(line.split("AUDIT_PURE ", 1)[1]))
        elif line.startswith("AUDIT_PLAY "):
            play_rows.append(json.loads(line.split("AUDIT_PLAY ", 1)[1]))
    return gpu_profiles, host_rows, pure_rows, play_rows


def sum_prefix(ms_dict, prefix):
    return sum(v for k, v in ms_dict.items() if k.startswith(prefix))


def summarize_phase_record(ms_dict):
    pre = ms_dict.get("pre_fn", 0.0)
    pre_attn = sum_prefix(ms_dict, "pre_attn_")
    core = sum_prefix(ms_dict, "core_") - sum_prefix(ms_dict, "core_attn_")
    core_attn = sum_prefix(ms_dict, "core_attn_")
    post = ms_dict.get("post", ms_dict.get("post_fn", 0.0))
    post_attn = sum_prefix(ms_dict, "post_attn_")
    lm_head = ms_dict.get("lm_head", 0.0)
    prob = ms_dict.get("draft_q", 0.0) + ms_dict.get("target_p", 0.0) + ms_dict.get("draft_q_append", 0.0)
    verify_commit = ms_dict.get("verify_commit", 0.0)
    replay = ms_dict.get("replay", 0.0)
    return {
        "pre": pre,
        "pre_attn": pre_attn,
        "pre_non_attn": max(0.0, pre - pre_attn),
        "core": core,
        "core_attn": core_attn,
        "core_non_attn": max(0.0, core - core_attn),
        "post": post,
        "post_attn": post_attn,
        "post_non_attn": max(0.0, post - post_attn),
        "lm_head": lm_head,
        "prob": prob,
        "verify_commit": verify_commit,
        "replay": replay,
    }


def mean_dicts(items):
    if not items:
        return {}
    keys = sorted({k for d in items for k in d})
    return {k: sum(d.get(k, 0.0) for d in items) / len(items) for k in keys}


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def summarize_micro(micro_path, out_dir):
    data = json.loads(micro_path.read_text())
    rows = data["rows"]
    fields = [
        "test",
        "op",
        "kind",
        "b",
        "m",
        "k",
        "n",
        "r",
        "v",
        "length",
        "splits",
        "bn",
        "per_cycle_ref",
        "ms",
        "lo",
        "hi",
        "flops",
        "bytes",
        "kv_bytes",
        "ai_flops_per_byte",
        "tflops",
        "pct_peak_tflops",
        "gbs",
        "pct_peak_gbs",
        "regs",
        "spills",
    ]
    write_csv(out_dir / "micro.csv", fields, rows)
    return data


def summarize_runs(runs_dir, out_dir):
    stage_rows = []
    cost_rows = []
    for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        origin = json.loads((run_dir / "origin.json").read_text())
        log_path = run_dir / "service.log"
        if not log_path.exists():
            continue
        log_bytes = log_path.read_bytes()
        by_batch = defaultdict(list)
        for tf in sorted(run_dir.glob("b*-t*.json")):
            rec = json.loads(tf.read_text())
            if rec["trial"] >= 0:
                by_batch[rec["batch"]].append(rec)
        for b, trials in sorted(by_batch.items()):
            gpu_all = []
            host_all = []
            pure_all = []
            play_all = []
            for rec in trials:
                chunk = log_bytes[rec["start"] : rec["end"]].decode(errors="replace")
                g, h, p, pl = parse_log_slice(chunk)
                gpu_all.extend(g)
                host_all.extend(h)
                pure_all.extend(p)
                play_all.extend(pl)

            w_tok_s = sum(t["whole_decode_tok_s"] for t in trials) / len(trials)
            al = sum(t["accept_length"] for t in trials) / len(trials)
            cyc_ms_sse = (b * al / w_tok_s * 1000.0) if w_tok_s > 0 else 0.0
            row = {
                "tag": origin["tag"],
                "model": origin["model"],
                "mode": origin["mode"],
                "method": origin["method"],
                "batch": b,
                "whole_decode_tok_s": round(w_tok_s, 3),
                "accept_length": round(al, 4),
                "sse_ms_per_cycle": round(cyc_ms_sse, 3),
                "graph_total_ms": "",
                "pre_ms": "",
                "pre_attn_ms": "",
                "core_ms": "",
                "core_attn_ms": "",
                "core_non_attn_ms": "",
                "post_ms": "",
                "post_attn_ms": "",
                "lm_head_ms": "",
                "prob_ms": "",
                "verify_commit_ms": "",
                "tail_ms": "",
                "tail_layers_ms": "",
                "tail_selector_ms": "",
                "draft_fwd_ms": "",
                "target_verify_ms": "",
                "host_control_ms": "",
                "host_wait_ms": "",
                "n_play": len(play_all),
                "n_play_captured": sum(1 for x in play_all if x[3] and x[4] > 0),
                "retractions": sum(t["num_retractions"] for t in trials),
            }

            if origin["method"] == "dflash2":
                d_ms = [x[2] for x in pure_all if x[0] == "draft" and x[1] == b]
                t_ms = [x[2] for x in pure_all if x[0] == "target" and x[1] == b]
                if d_ms:
                    row["draft_fwd_ms"] = round(statistics.mean(d_ms), 4)
                if t_ms:
                    row["target_verify_ms"] = round(statistics.mean(t_ms), 4)
                if d_ms and t_ms:
                    row["graph_total_ms"] = round(statistics.mean(d_ms) + statistics.mean(t_ms), 4)

            elif origin["method"] in ("lcs", "lcsh-dflash2"):
                # Keep full-active-row entries matching batch b
                by_phase = defaultdict(list)
                tails = []
                for item in gpu_all:
                    if item.get("active_rows") != b:
                        continue
                    if item["graph"] == "HybridTailGraph":
                        tails.append(item["ms"])
                    elif item["phase"] is not None:
                        by_phase[int(item["phase"])].append(summarize_phase_record(item["ms"]))
                totals = defaultdict(float)
                for phase in sorted(by_phase):
                    avg = mean_dicts(by_phase[phase])
                    srow = {
                        "tag": origin["tag"],
                        "model": origin["model"],
                        "mode": origin["mode"],
                        "method": origin["method"],
                        "batch": b,
                        "phase": phase,
                        "n": len(by_phase[phase]),
                    }
                    for k, v in avg.items():
                        srow[k] = round(v, 4)
                        totals[k] += v
                    stage_rows.append(srow)
                tail_avg = mean_dicts(tails) if tails else {}
                tail_ms = tail_avg.get("replay", 0.0)
                if by_phase:
                    row.update(
                        {
                            "graph_total_ms": round(totals["replay"] + tail_ms, 4),
                            "pre_ms": round(totals["pre"], 4),
                            "pre_attn_ms": round(totals["pre_attn"], 4),
                            "core_ms": round(totals["core"], 4),
                            "core_attn_ms": round(totals["core_attn"], 4),
                            "core_non_attn_ms": round(totals["core_non_attn"], 4),
                            "post_ms": round(totals["post"], 4),
                            "post_attn_ms": round(totals["post_attn"], 4),
                            "lm_head_ms": round(totals["lm_head"], 4),
                            "prob_ms": round(totals["prob"], 4),
                            "verify_commit_ms": round(totals["verify_commit"], 4),
                            "tail_ms": round(tail_ms, 4),
                            "tail_layers_ms": round(tail_avg.get("tail_layers", 0.0), 4),
                            "tail_selector_ms": round(tail_avg.get("tail_selector", 0.0), 4),
                        }
                    )
                if host_all:
                    full_h = [x for x in host_all if x.get("bs") == b]
                    if full_h:
                        row["host_control_ms"] = round(
                            statistics.mean(x["control_ms"] for x in full_h), 4
                        )
                        row["host_wait_ms"] = round(
                            statistics.mean(x["wait_ms"] for x in full_h), 4
                        )
            cost_rows.append(row)

    stage_fields = [
        "tag",
        "model",
        "mode",
        "method",
        "batch",
        "phase",
        "n",
        "pre",
        "pre_attn",
        "pre_non_attn",
        "core",
        "core_attn",
        "core_non_attn",
        "post",
        "post_attn",
        "post_non_attn",
        "lm_head",
        "prob",
        "verify_commit",
        "replay",
    ]
    cost_fields = [
        "tag",
        "model",
        "mode",
        "method",
        "batch",
        "whole_decode_tok_s",
        "accept_length",
        "sse_ms_per_cycle",
        "graph_total_ms",
        "pre_ms",
        "pre_attn_ms",
        "core_ms",
        "core_attn_ms",
        "core_non_attn_ms",
        "post_ms",
        "post_attn_ms",
        "lm_head_ms",
        "prob_ms",
        "verify_commit_ms",
        "tail_ms",
        "tail_layers_ms",
        "tail_selector_ms",
        "draft_fwd_ms",
        "target_verify_ms",
        "host_control_ms",
        "host_wait_ms",
        "n_play",
        "n_play_captured",
        "retractions",
    ]
    write_csv(out_dir / "stages.csv", stage_fields, stage_rows)
    write_csv(out_dir / "costs.csv", cost_fields, cost_rows)
    return cost_rows, stage_rows


def write_report(micro_data, cost_rows, out_dir):
    lines = [
        "# Huginn-3.5B LCSH 算子级拆解与 Roofline Profile 报告",
        "",
        f"- **GPU**: `{micro_data['device']['name']}` (`cap={micro_data['device']['capability']}`, `PyTorch {micro_data['torch']}`)",
        "- **协议**：固定运行树 `5fd83a2299`，`MATH-500`，`warmup=32`，固定 `256` token，`ignore_eos=True`，2 trials；带 `SGLANG_LCS_CYCLE_PROFILE=1` / `SGLANG_LCS_HOST_TIMING=1` / `AUDIT_PROBE=timed`。",
        "",
        "## 一、端到端与图内周期总览（ms / cycle）",
        "",
        "| tag | B | tok/s | AL | SSE ms/cyc | graph_total | pre | core (attn / non-attn) | post | lm_head | prob | verify_commit | tail (layers / sel) | pure (draft / target) | host_ctrl |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in cost_rows:
        core_str = f"{r['core_ms']} ({r['core_attn_ms']} / {r['core_non_attn_ms']})" if r["core_ms"] != "" else "—"
        tail_str = f"{r['tail_ms']} ({r['tail_layers_ms']} / {r['tail_selector_ms']})" if r["tail_ms"] != "" else "—"
        pure_str = f"{r['draft_fwd_ms']} / {r['target_verify_ms']}" if r["draft_fwd_ms"] != "" else "—"
        lines.append(
            f"| `{r['tag']}` | {r['batch']} | {r['whole_decode_tok_s']} | {r['accept_length']} | "
            f"{r['sse_ms_per_cycle']} | {r['graph_total_ms'] or '—'} | {r['pre_ms'] or '—'} | "
            f"{core_str} | {r['post_ms'] or '—'} | {r['lm_head_ms'] or '—'} | {r['prob_ms'] or '—'} | "
            f"{r['verify_commit_ms'] or '—'} | {tail_str} | {pure_str} | {r['host_control_ms'] or '—'} |"
        )

    lines.extend(["", "## 二、Huginn BF16 GEMM Roofline 微测（A100 峰值 312 TFLOP/s / 2039 GB/s）", "", "| op | M | K | N | ms | AI (F/B) | TFLOP/s (%峰) | GB/s (%峰) |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in micro_data["rows"]:
        if r["test"] == "gemm":
            lines.append(
                f"| `{r['op']}` | {r['m']} | {r['k']} | {r['n']} | {r['ms']:.4f} | "
                f"{r['ai_flops_per_byte']:.1f} | {r['tflops']:.1f} ({r['pct_peak_tflops']:.1f}%) | "
                f"{r['gbs']:.0f} ({r['pct_peak_gbs']:.1f}%) |"
            )

    lines.extend(["", "## 三、Huginn `55Q/55KV, head_dim=96` 注意力微测", "", "| kernel | B | rows | L | splits | bn | ms | KV GB/s (%峰) | regs | spills |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for r in micro_data["rows"]:
        if r["test"].startswith("attn_"):
            lines.append(
                f"| `{r['test']}` | {r['b']} | {r['r']} | {r['length']} | {r['splits']} | {r['bn']} | "
                f"{r['ms']:.4f} | {r['gbs']:.0f} ({r['pct_peak_gbs']:.1f}%) | {r['regs'] if r['regs'] is not None else '—'} | {r['spills'] if r['spills'] is not None else '—'} |"
            )

    lines.extend(["", "## 四、Huginn Sampling `probabilities`（`V=65536`）", "", "| kind | B | rows | ms |", "| --- | ---: | ---: | ---: |"])
    for r in micro_data["rows"]:
        if r["test"] == "prob":
            lines.append(f"| `{r['kind']}` | {r['b']} | {r['r']} | {r['ms']:.4f} |")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(log_root):
    root = Path(log_root)
    micro_data = summarize_micro(root / "micro.json", root)
    cost_rows, _ = summarize_runs(root / "runs", root)
    write_report(micro_data, cost_rows, root)
    print(f"Summarized {len(cost_rows)} cost rows into {root}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
