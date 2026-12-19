"""Audit one-step BF16 projection ties before Dory's per-token FP32 scaling."""

import json
import math
import sys
import time
from array import array
from pathlib import Path

from devices import HOST, command, inventory, supervised
from phase2 import greedy_errors
from serve import METHODS, save

WIDTHS = (1, 2, 4, 5, 8, 16)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_projection(detail, samples):
    # Adjacent positive BF16 numbers have consecutive unsigned encodings.
    require([s["width"] for s in samples] == list(WIDTHS), "missing AR cohort")
    one = samples[0]
    pair = detail["ar"] + detail["other"]
    require(len(pair) == 2 and not detail["stop_diff"], "stop conflict")
    require(one["top"] == pair and one["winner"] == pair[0], "AR rank")
    require(
        one["scores"] == [detail["ar_max"], detail["ar_max"] - detail["gap"]],
        "AR scores",
    )
    gain, other_gain = one["gain"]
    require(math.isfinite(gain) and gain > 0 and gain == other_gain, "unequal scale")
    hi, lo = one["bits"]
    require(0 < lo < hi < 0x7F80 and hi - lo == 1, "not adjacent BF16")
    for s in samples:
        # scores are recorded in original AR/candidate order. topk has
        # unspecified ordering on ties, while argmax takes the first index.
        scores = dict(zip(pair, s["scores"], strict=True))
        require(s["gain"] == one["gain"] and s["natural_prefix"], "cohort")
        require(len(scores) == 2 and sorted(s["top"]) == sorted(pair), "AR top two")
        require(all(math.isfinite(x) for x in scores.values()), "non-finite score")
        require(
            all(abs(a - b) <= 1 for a, b in zip(one["bits"], s["bits"], strict=True)),
            "projection drift",
        )
        require(
            (s["bits"][0] == s["bits"][1]) == (scores[pair[0]] == scores[pair[1]]),
            "inconsistent tie",
        )
        winner = max(scores, key=lambda token: (scores[token], -token))
        require(s["winner"] == winner, "AR argmax")
        require(s["prefix_length"] == detail["position"], "incorrect prefix length")
    require(any(s["winner"] == pair[1] for s in samples[1:]), "no pure AR reproduction")


def validate_audit(audit, observations):
    errors = greedy_errors(audit["comparisons"])
    require(audit["stop_diffs"] == 0 and errors == audit["errors"], "unexpected audit")
    require(len(errors) == len(observations) > 0, "missing evidence")
    for (method, d), obs in zip(errors, observations, strict=True):
        require(isinstance(d, dict) and method in METHODS[1:], "rate or method")
        require(
            d.get("audit_rid") and d["gap"] > d["bf16_ulp"] > 0,
            "missing original logits",
        )
        require(
            obs["method"] == method and obs["detail"] == d, "mismatched measurement"
        )
        validate_projection(d, obs["samples"])


def measure(folder, base, port):
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from verify_ar import bench, native, torch

    def read(path):
        return json.loads((base / path).read_text())

    model, _ = native(port, 4, "per_loop")
    runner = model.torch_runner
    # Observe the input of the actual LM head on the divergent step.
    # Eager controls allow hooks. They are never used for timing.
    runner.decode_cuda_graph_runner = None
    processor = runner.model.logits_processor
    require(not processor.use_fp32_lm_head, "unexpected FP32 projection")

    @torch.inference_mode()
    def cohort(ids, history, pair, width):
        model.clear()
        reqs = []
        for i in range(width):
            req = bench.Req(
                rid=i,
                origin_input_text="",
                origin_input_ids=array("q", ids),
                sampling_params=bench.SamplingParams(temperature=0, max_new_tokens=128),
            )
            req.full_untruncated_fill_ids = req.origin_input_ids
            req.logprob_start_len = -1
            req.extend_end = len(ids)
            reqs.append(req)
        tok, _, batch = model.extend(reqs)
        natural = []
        for token in history[:-1]:
            natural.append(tok[0].clone())
            tok, _ = model.decode(torch.full_like(tok, token), batch)
        natural.append(tok[0].clone())
        captured = []

        def observe(layer, args):
            _, x, head = args[:3]
            raw = LogitsProcessor._compute_lm_head(layer, x, head)
            require(
                len(x) == width and raw.dtype == torch.bfloat16,
                "projection dtype or shape",
            )
            captured.append((raw[0, pair], head.logit_scale.float()[pair] / layer.std))

        handle = processor.register_forward_pre_hook(observe)
        try:
            tok, logits = model.decode(torch.full_like(tok, history[-1]), batch)
        finally:
            handle.remove()
        ((raw, gain),) = captured
        scores = logits[0, pair]
        require(
            torch.equal(scores, raw.float() * gain),
            "projection did not reproduce logits",
        )
        return {
            "width": width,
            "prefix_length": len(history),
            "natural_prefix": torch.stack(natural).tolist() == history,
            "winner": int(tok[0]),
            "top": logits[0].topk(2).indices.tolist(),
            "scores": scores.tolist(),
            "gain": gain.tolist(),
            "raw": raw.tolist(),
            "bits": raw.view(torch.int16).tolist(),
        }

    cases = {name: ids for name, ids, _ in read("cases.json")}
    observations = []
    for method, detail in read("audit.json")["errors"]:
        name, lane, pos = detail["case"], detail["lane"], detail["position"]
        a = read("ar/" + name + ".json")
        b = read(method + "/" + name + ".json")
        history = a["output_ids"][lane][:pos]
        require(history and history == b["output_ids"][lane][:pos], "history changed")
        samples = []
        for width in WIDTHS:
            row = cohort(
                cases[name][lane], history, detail["ar"] + detail["other"], width
            )
            print(name, row, flush=True)
            samples.append(row)
        observations.append({"method": method, "detail": detail, "samples": samples})
    save(folder / "samples.json", observations)
    bench.destroy_model_parallel()
    bench.destroy_distributed_environment()


def main(index):
    from paper_matrix import GATE, ROOT, file_hash, read

    rev = command("git", "rev-parse", "HEAD")
    (base,) = (ROOT / GATE / "phase2/greedy").glob("*/audit.json")
    audit = read(base)
    device = inventory(index)
    require(
        HOST == "a11" and audit["binding"] == [HOST, device["uuid"], GATE], "device"
    )
    command("git", "diff", "--exit-code", GATE, rev, "--", "python")
    folder = ROOT / rev / "projection" / str(time.time_ns())
    port = 24700 + index * 20
    argv = [
        sys.executable,
        "-u",
        __file__,
        "measure",
        str(folder),
        str(base.parent),
        str(port),
    ]
    with supervised(folder, index, port, argv) as (proc, guard, env):
        require(
            env["uuid"] == device["uuid"] and env["revision"] == rev, "binding changed"
        )
        require(proc.wait() == 0, "see " + str(folder / "service.log"))
        guard.record(folder / "samples.json")
    validate_audit(audit, read(folder / "samples.json"))
    save(
        folder / "passed.json",
        {"revision": rev, "device": device, "source": file_hash(base)},
    )
    print("Verified", folder, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "measure":
        measure(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]))
    else:
        main(int(sys.argv[1]))
