"""Fail closed on gate, UUID, protocol, trajectory or code drift before dispatch."""

from protocol3 import (
    BENCH,
    CARDS,
    LOG,
    MODELS,
    TRACK,
    cases,
    command,
    d,
    m,
    read,
    require,
)
from replay import replay

TREE = "32e539173fd9186bab84faf017bc49e1cf51e1da"
R2 = "6673c27d2870cae87cf1312d29af45374fdc78d4"
R3 = "0aae226628a043af855d43ca5b7931bee5baf061"


def load_gate(folder, method, case, strict=False):
    done = read(folder / "done.json")
    gpu = read(folder / "card.json")
    revision = gpu["sha"]
    require(
        revision in (R2, R3)
        and gpu["index"] in CARDS.get(gpu["host"], ())
        and done["strict"] == strict
        and done["index"] == gpu["index"]
        and method in done["methods"].split(","),
        "gate binding",
    )
    path = folder / method
    pre = read(path / "server/preflight.json")
    exit_data = read(path / "server/exit.json")
    env = read(path / "server/options.json")["env"]
    require(
        not exit_data["contested"]
        and exit_data["rc"] == 0
        and pre["revision"] == revision
        and all(pre[k] == gpu[k] for k in ("uuid", "index", "host"))
        and env["SGLANG_LOOPCACHE_REFERENCE"] == str(int(strict)),
        ("service", path),
    )
    cmd = read(path / "server/command.json")
    if method != "ar":
        require(
            env["SPECVQ_REQUIRE_CUDA_GRAPH"] == "1"
            and cmd[cmd.index("--speculative-algorithm") + 1] == "LOOPCACHE"
            and cmd[cmd.index("--loopcache-method") + 1]
            == ("1" if method == "margin" else method),
            "not LoopCache",
        )
        if method == "margin":
            require(
                cmd[cmd.index("--loopcache-confidence-margin") + 1] == "0.125", "margin"
            )
    else:
        require("--speculative-algorithm" not in cmd, "AR")
    f = path / (case + ".json")
    result = read(f)
    model = MODELS[done["model"]]
    bank = cases(model, done["b"], done["grid"])[case]
    stops = (
        set(m.STOPS[model])
        if done["grid"] == "audit" and case != "continued"
        else set()
    )
    limit = 64 if done["grid"] == "audit" else 2048
    require(
        done["tokens"] == limit
        and result["input_ids"] == bank
        and result["input_hash"] == m.digest(bank)
        and result["sampling_params"] == BENCH.params(False, limit, stops)
        and result["method"] == method
        and result["num_retractions"] == 0
        and result["clock"] == "http-stream",
        "gate protocol",
    )
    BENCH.validate(result, bank, stops, limit)
    actual = method
    ticks = []
    if method != "ar":
        expect = (
            (2 if done["model"] == "huginn" else 1)
            if method == "auto"
            else (1 if method == "margin" else int(method))
        )
        actual = expect
        for row in result["raw"]:
            s = row.get("loopcache")
            if s is None and len(row["output_ids"]) == 1:
                continue
            require(
                s
                and s["method"] == expect
                and s["m3_steps"] == 0
                and s["steps"] == s["graph_steps"] == s[f"m{expect}_steps"]
                and s["emitted"] == len(row["output_ids"]) - 1
                and 0 <= s["accepted"] <= s["verified"] <= s["emitted"],
                "gate replay",
            )
            ticks.append(s["steps"])
        require(sum(ticks) == result["active_row_cycles"], "request steps")
    if limit == 2048:
        require(
            result["output_tokens"] == 2048 * len(bank)
            and min(ticks) > 0
            and result["decode_peak_running"] == len(bank),
            "saturation",
        )
    summary = {
        **gpu,
        "model": done["model"],
        "batch": len(bank),
        "method": method,
        "selected": actual,
        "path": str(f.relative_to(LOG)),
        "sha256": m.sha(f),
        "max_request_steps": max(ticks, default=None),
        **{
            k: result[k]
            for k in (
                "input_hash",
                "output_tokens",
                "decode_tokens",
                "whole_decode_tok_s",
                "live_B_tok_s",
                "active_row_cycles",
                "num_retractions",
                "accepted_draft_tokens",
                "decode_peak_running",
                "prefill_s",
                "decode_s",
                "e2e_s",
            )
        },
    }
    if ticks and sum(ticks):
        summary.update(
            graph_steps=sum(ticks), gamma_per_tick=result["decode_tokens"] / sum(ticks)
        )
    return result, summary


def check_speed(model, b):
    key = f"{model}-{b}"
    if model == "dory":
        folder = LOG / "r3-dory" / key
        return [
            load_gate(folder, method, f"b{b}")[1] for method in ("1", "2", "margin")
        ]
    moved = key == "raven-8"
    folder = LOG / ("r2-speed" if moved else "r2-cal") / key
    ref = LOG / ("refB" if moved else "ref2048") / key
    spec = read(ref / "spec.json")
    gpu = read(ref / "pass.json")
    require(
        spec["card"] == gpu
        and spec["official_sha"] == d.REF_SHA
        and spec["model"] == MODELS[model]
        and spec["limit"] == 2048,
        "upstream",
    )
    out = []
    for method in ("1", "2"):
        x, summary = load_gate(folder, method, f"b{b}")
        file = ref / f"m{method}-2048.json"
        r = read(file)
        require(
            all(summary[k] == v for k, v in gpu.items())
            and x["input_ids"] == spec["ids"]
            and x["input_hash"] == spec["input_hash"] == r["input_hash"]
            and r["cuda_graph"]
            and r["method"] == int(method)
            and r["decode_tokens"] == x["decode_tokens"] == 2047 * b,
            "reference mismatch",
        )
        ratio = summary["whole_decode_tok_s"] / r["tok_s"]
        require(ratio >= 0.9, ("speed", key, method, ratio))
        summary.update(
            official_sha=d.REF_SHA,
            official_source=str(file.relative_to(LOG)),
            official_sha256=m.sha(file),
            official_tok_s=r["tok_s"],
            official_batch_steps=r["steps"],
            speed_ratio=ratio,
            official_emitted_per_batch_step=r["decode_tokens"] / r["steps"],
        )
        out.append(summary)
    return out


def audit(name, strict):
    tag = ("r3" if name == "raven" else "r2") + ("-strict" if strict else "-fast")
    key = name + "-2"
    folder = LOG / tag / key
    result = []
    gaps = []
    for case in ("short", "continued", "long", "paired"):
        ref, _ = load_gate(folder, "ar", case, strict)
        for method in ("1", "2", "auto"):
            value, row = load_gate(folder, method, case, strict)
            errors = TRACK.compare(ref, value)
            require(errors == read(folder / method / f"{case}-diffs.json"), "AR audit")
            require(not strict or not errors, ("strict divergence", name, method, case))
            if case == "long":
                require(value["prompt_tokens"] == 1280, "long gate")
            row.update(
                case=case,
                strict=strict,
                first_diffs=len(errors),
                stop_diffs=sum(x["stop_diff"] for x in errors),
            )
            for x in errors:
                gaps.append(
                    (case, method, x["index"], x["first"], x["ar"][0], x["observed"][0])
                )
            result.append(row)
    scores = []
    if gaps:
        evidence = read(LOG / "r4-margins" / key / "done.json")
        require(
            evidence["source"] == tag
            and all(result[0][k] == v for k, v in evidence["gpu"].items()),
            "score replay card",
        )
        scores = [{**row, "model": name, **evidence["gpu"]} for row in evidence["rows"]]
        require(
            sorted(gaps)
            == sorted(
                (x["key"], x["method"], x["lane"], x["first"], x["ar"], x["observed"])
                for x in scores
            ),
            "score coverage",
        )
    return result, scores


def certify(names):
    require(
        command("git", "rev-parse", "HEAD:python/sglang") == TREE, "unqualified runtime"
    )
    require(
        command("git", "-C", str(d.OFFICIAL), "rev-parse", "HEAD") == d.REF_SHA
        and not command("git", "-C", str(d.OFFICIAL), "diff", "HEAD", "--name-only"),
        "official revision",
    )
    tests = {}
    for test in ("test_auto", "test_injected"):
        folder = LOG / "r2-k" / test
        status = read(folder / "exit.json")
        pre = read(folder / "preflight.json")
        require(
            status["rc"] == 0 and not status["contested"] and pre["revision"] == R2,
            "kernels",
        )
        tests[test] = m.sha(folder / "service.log")
    schedulers = replay(d.OFFICIAL)
    speed = []
    saturation = []
    diffs = []
    margins = []
    for name in names:
        for strict in (True, False):
            rows, scores = audit(name, strict)
            diffs.extend(rows)
            margins.extend(scores)
        for b in (1, 2, 4, 8) if name == "huginn" else (1, 2, 4, 8, 16):
            speed.extend(check_speed(name, b))
        for b in (4, 8) if name == "huginn" else (16,):
            _, row = load_gate(LOG / "r2-speed" / f"{name}-{b}", "auto", f"b{b}")
            saturation.append(row)
    return {
        "runtime_tree": TREE,
        "source": str(LOG),
        "schedulers": schedulers,
        "kernels": tests,
        "speed": speed,
        "capacity": saturation,
        "audits": diffs,
        "margins": margins,
    }
