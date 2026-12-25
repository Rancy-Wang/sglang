"""Rebuild admission evidence from paired raw HTTP and upstream observations."""

import re
from statistics import median

import diagnose as d

m, require, read = d.m, d.require, d.read
LOG = m.HOME / "experiments/loopspec" / d.HERE.name


def trial(folder, runtime):
    pre = read(folder / "server/preflight.json")
    end = read(folder / "server/exit.json")
    done = read(folder / "complete.json")
    require(
        done["sha"] == pre["revision"] == runtime
        and pre["uuid"] == done["uuid"]
        and m.allowed(pre)
        and end["rc"] == 0
        and not end["contested"],
        ("unverified service", folder),
    )
    return pre["host"], pre["index"], pre["uuid"]


def native(folder, runtime, model, variant):
    card = trial(folder, runtime)
    cmd = read(folder / "server/command.json")
    info = read(folder / "server/info.json")
    profile, method = variant.split("-")
    require(
        cmd[1:3] == ["-m", "sglang.launch_server"]
        and info["model_path"] == str(m.prompts.model_path(model))
        and info["ouro_decode_profile"]
        == ("optimized" if profile == "opt" else "hf_reference")
        and ("--ouro-fused-sandwich" in cmd) == (profile == "opt")
        and "--enable-fp32-lm-head" in cmd
        and "--enable-deterministic-inference" not in cmd
        and info["mem_fraction_static"] == 0.88
        and info["triton_attention_num_kv_splits"] == 8
        and info["speculative_algorithm"] == (None if method == "ar" else "LOOPCACHE")
        and (method == "ar" or str(info["loopcache_method"]) == method),
        ("configuration", folder),
    )
    text = (folder / "server/service.log").read_text(errors="replace")
    require(
        not re.search(
            r"Decode batch[^\n]*cuda graph: False|CUDA out of memory",
            text,
            re.IGNORECASE,
        ),
        ("graph/OOM", folder),
    )
    return card


def checked(folder, case, method, rep=0, tokens=64, natural=True):
    x = read(folder / f"{case['case']}-{rep}.json")
    ids = case["ids"]
    stops = {2} if natural else set()
    require(
        x["input_hash"] == case["input_hash"]
        and x["input_ids"] == ids
        and x["sampling_params"] == d.BENCH.params(False, tokens, stops)
        and x["num_retractions"] == 0
        and x["clock"] == "http-stream",
        "request drift",
    )
    d.BENCH.validate(x, ids, stops, tokens)
    require(
        len(x["raw"]) == len(ids)
        and all(
            not row["meta"]["num_retractions"]
            and row["output_ids"] == out
            and row["meta"]["completion_tokens"] == len(out)
            for row, out in zip(x["raw"], x["output_ids"], strict=True)
        ),
        "raw",
    )
    if method != "ar":
        counts = [r["loopcache"] for r in x["raw"]]
        require(
            x["active_row_cycles"]
            == x["graph_steps"]
            == sum(c["graph_steps"] for c in counts)
            > 0
            and all(
                c["steps"] == c["graph_steps"]
                and c["emitted"] == len(r["output_ids"]) - 1
                and c["method"] in (("1", "3") if method == "auto" else (method,))
                for c, r in zip(counts, x["raw"], strict=True)
            ),
            "graph/tick loss",
        )
    return x


def differences(ar, row):
    out = []
    for i, (left, right) in enumerate(
        zip(ar["output_ids"], row["output_ids"], strict=True)
    ):
        stop = (len(left), ar["stop_reasons"][i]) != (
            len(right),
            row["stop_reasons"][i],
        )
        if left != right or stop:
            k = next(
                (j for j, (x, y) in enumerate(zip(left, right)) if x != y),
                min(len(left), len(right)),
            )
            out.append(
                {
                    "case": ar["case"],
                    "row": i,
                    "first": k,
                    "ar": left[k : k + 1],
                    "other": right[k : k + 1],
                    "ar_length": len(left),
                    "other_length": len(right),
                    "stop_diff": stop,
                }
            )
    return out


def audit(path, runtime, model, profile):
    probes = d.cases(model, "audit")
    root = path / m.SHORT[model]
    ref = root / (profile + "-ar")
    card = native(ref, runtime, model, ref.name)
    results = []
    for method in ("1", "2", "3", "auto"):
        sub = root / (profile + "-" + method)
        require(native(sub, runtime, model, sub.name) == card, "AR pair")
        diffs = []
        steps = total = 0
        for c in probes:
            ar = checked(ref, c, "ar")
            x = checked(sub, c, method)
            diffs.extend(differences(ar, x))
            steps += x["graph_steps"]
            total += len(x["raw"])
        require(
            total == 31 and (profile == "opt" or not diffs),
            ("strict audit", sub, diffs[:3]),
        )
        results.append(
            {
                "profile": profile,
                "model": model,
                "method": method,
                "host": card[0],
                "index": card[1],
                "uuid": card[2],
                "requests": total,
                "graph_steps": steps,
                "first_diffs": len(diffs),
                "stop_diffs": sum(e["stop_diff"] for e in diffs),
                "examples": diffs,
                "path": str(sub),
            }
        )
    return results


def speed(path, upstream, runtime, model):
    dest = path / m.SHORT[model]
    ref = upstream / m.SHORT[model] / "official"
    spec = read(ref / "reference.json")
    card = trial(ref, read(ref / "complete.json")["sha"])
    require(
        spec["revision"] == d.REF_SHA
        and spec["model"] == model
        and spec["tokens"] == 128
        and spec["path"] == str(m.prompts.model_path(model))
        and spec["repeats"] == 3
        and spec["cases"] == d.cases(model, d.GRID),
        "official inputs",
    )
    for variant in ("opt-1", "opt-3"):
        require(
            native(dest / variant, runtime, model, variant) == card, "speed pairing"
        )
    table = []
    for case in spec["cases"]:
        data = {
            "model": model,
            "host": card[0],
            "index": card[1],
            "uuid": card[2],
            "runtime_sha": runtime,
            "official_sha": d.REF_SHA,
            "case": case["case"],
            "input_hash": case["input_hash"],
        }
        for method in ("1", "3"):
            refs = []
            measured = []
            for rep in range(3):
                name = f"m{method}-{case['case']}-{rep}.json"
                v = read(ref / name)
                require(
                    v["method"] == int(method)
                    and v["input_hash"] == case["input_hash"]
                    and v["decode_tokens"] == 127 * len(case["ids"])
                    and (v.get("cuda_graph") or v.get("graph_replays")),
                    name,
                )
                refs.append(v["decode_tokens"] / v["decode_seconds"])
                x = checked(dest / ("opt-" + method), case, method, rep, 128, False)
                require(
                    x["peak"] == len(case["ids"]) and x["live_B_seconds"] > 0,
                    "batch mismatch",
                )
                measured.append(x["whole_decode_tok_s"])
            data["official_m" + method] = median(refs)
            data["native_m" + method] = median(measured)
        data["m3_vs_official"] = data["native_m3"] / data["official_m3"]
        data["m3_vs_m1"] = data["native_m3"] / data["native_m1"]
        require(
            data["m3_vs_official"] >= 0.90
            and (
                case["case"] not in ("b8-l2048", "b16-l2048", "b1-l16384")
                or data["m3_vs_m1"] > 1
            ),
            ("speed gate", data),
        )
        table.append(data)
    return table


def completed(prefix, model, variant):
    # A failed admission remains in its original directory. Never choose
    # among successful reruns by rate or by audit quality.
    names = [LOG / prefix, *LOG.glob(prefix + "-retry*")]
    choices = [
        p / m.SHORT[model] / variant
        for p in names
        if (p / m.SHORT[model] / variant / "complete.json").is_file()
    ]
    require(len(choices) == 1, ("missing/duplicate run", prefix, variant))
    return choices[0]


def speed_pair(tag, suffix, model):
    prefix = f"{tag}-speed{suffix}"
    selected = completed(prefix, model, "opt-3").parents[1]
    # A fresh retry after an interruption includes every comparator on its
    # own device. Do not fall back to any observations from the lost lease.
    upstream = LOG / f"r3-speed{suffix}" if selected.name == prefix else selected
    for path, variant in ((selected, "opt-1"), (upstream, "official")):
        require(
            (path / m.SHORT[model] / variant / "complete.json").is_file(),
            ("partial pair", path),
        )
    return selected, upstream


def evidence(runtime, tag):
    kernel = LOG / (tag + "-kernel") / "ouro26/kernel"
    kernel_card = list(trial(kernel, runtime))
    require(
        "OK" in (kernel / "server/service.log").read_text()
        and read(kernel / "server/exit.json")["rc"] == 0,
        "kernel",
    )
    result = {
        "runtime_sha": runtime,
        "tag": tag,
        "kernel": str(kernel),
        "kernel_card": kernel_card,
        "audits": [],
        "speed": [],
        "capacity": [],
        "switches": [],
    }
    for model, suffix in zip(d.MODELS, ("26", "14"), strict=True):
        for profile in ("hf", "opt"):
            result["audits"].extend(
                audit(LOG / f"{tag}-{suffix}{profile}", runtime, model, profile)
            )
        result["speed"].extend(speed(*speed_pair(tag, suffix, model), runtime, model))
        capacity = completed(f"{tag}-stress{suffix}", model, "opt-auto")
        card = native(capacity, runtime, model, "opt-auto")
        x = checked(
            capacity, d.cases(model, "stress")[0], "auto", tokens=2048, natural=False
        )
        require(
            x["output_tokens"] == 32768
            and x["peak"] == 16
            and x["live_B_seconds"] > 0
            and all(r["loopcache"]["peak_batch"] == 16 for r in x["raw"]),
            "capacity",
        )
        result["capacity"].append(
            {
                "path": str(capacity),
                "model": model,
                "host": card[0],
                "index": card[1],
                "uuid": card[2],
                **{
                    k: x[k]
                    for k in (
                        "num_retractions",
                        "graph_steps",
                        "active_row_cycles",
                        "peak",
                        "output_tokens",
                        "whole_decode_tok_s",
                        "live_B_tok_s",
                    )
                },
            }
        )
        switch = LOG / f"{tag}-switch{suffix}" / m.SHORT[model] / "opt-auto"
        native(switch, runtime, model, "opt-auto")
        grid = [
            (1, 512),
            (1, 8192),
            (1, 16384),
            (2, 512),
            (2, 2048),
            (4, 128),
            (4, 512),
            (8, 128),
            (16, 128),
        ]
        other = "3" if suffix == "26" else "1"
        expected = [
            "1",
            other,
            "3",
            "1",
            "3",
            "1" if suffix == "26" else "3",
            "3",
            "3",
            "3",
        ]
        for c, want in zip(d.cases(model, grid), expected, strict=True):
            x = checked(switch, c, "auto", tokens=64, natural=False)
            require(
                set(x["methods"]) == {want},
                ("selection", c["case"], x["methods"], want),
            )
            result["switches"].append(
                {"model": model, "case": c["case"], "actual": want}
            )
    return result


def baseline():
    """Separate clocks and keep the original M3 in its only supported profile."""
    sha = "a6d24102af1c40b23d68a1185080582fdecfd76f"
    table = []
    for model in d.MODELS:
        path = LOG / "round1" / m.SHORT[model]
        ref = path / "official"
        device = trial(ref, sha)
        grid = d.cases(model, d.GRID)
        spec = read(ref / "reference.json")
        require(
            spec["cases"] == grid
            and spec["revision"] == d.REF_SHA
            and spec["model"] == model
            and spec["tokens"] == 128
            and spec["repeats"] == 3,
            "baseline reference drift",
        )
        variants = ("opt-1", "hf-3")
        if (path / "hf-1/complete.json").is_file():
            variants += ("hf-1",)
        for name in variants:
            require(native(path / name, sha, model, name) == device, "original pair")
        for c in grid:
            row = {
                "model": model,
                "case": c["case"],
                "host": device[0],
                "index": device[1],
                "uuid": device[2],
                "runtime_sha": sha,
                "official_sha": d.REF_SHA,
                "input_hash": c["input_hash"],
            }
            for method in (1, 3):
                refs = [read(ref / f"m{method}-{c['case']}-{i}.json") for i in range(3)]
                require(
                    all(
                        r["method"] == method
                        and r["input_hash"] == c["input_hash"]
                        and r["decode_tokens"] == 127 * len(c["ids"])
                        for r in refs
                    ),
                    "baseline input",
                )
                row[f"official_m{method}"] = median(
                    r["decode_tokens"] / r["decode_seconds"] for r in refs
                )
            for name in variants:
                row["native_" + name.replace("-", "_m")] = median(
                    checked(path / name, c, name[-1], i, 128, False)[
                        "whole_decode_tok_s"
                    ]
                    for i in range(3)
                )
            row.setdefault("native_hf_m1", None)
            row["hf_m3_vs_official"] = row["native_hf_m3"] / row["official_m3"]
            table.append(row)
    return table
