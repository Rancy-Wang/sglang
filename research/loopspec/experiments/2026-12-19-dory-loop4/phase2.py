"""Phase-2 gates. Same GPU and revision for every service in a mode."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from devices import HERE, PREVIOUS, command, inventory, supervised
from serve import METHODS, SIZES, M, save, server


def inputs():
    import sglang.srt.utils.hf_transformers.common  # noqa: F401
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(M)
    assert tok.chat_template == (M / "chat_template.jinja").read_text()

    def render(msg):
        text = tok.apply_chat_template(
            [{"role": "user", "content": msg}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tok.encode(text, add_special_tokens=False)

    def story(n):
        return render(
            "\n".join(f"Shipment {i} arrived on day {i + 2}." for i in range(n))
            + "\nOn which day did shipment 63 arrive? Give only the number."
        )

    short = [
        render(f"What is {17 + i} + {25 + i}? Return only the number.")
        for i in range(16)
    ]
    long = story(115)
    crossing = next(ids for n in range(74, 90) if 1004 <= len(ids := story(n)) <= 1019)
    assert len(long) > 1024
    cases = [("short-" + str(bs), short[:bs], 24) for bs in SIZES]
    cases.extend(
        [
            ("long", [long], 32),
            ("cross", [crossing], 48),
            ("mixed", [short[2], long, crossing, short[4]], 32),
            ("repeat", short[:16], 24),
        ]
    )
    # Keep the initial formal-run failures as long-form regression cases.
    # These are original dataset rows, including the model's chat template.
    from prompts import source

    problems, _ = source("GSM8K")
    for i in (0, 5, 6, 7, 10, 17, 19, 26):
        cases.append((f"gsm8k-{i}", [render(problems[i][0])], 128))
    return cases


def audit_sampling(folder, method, runs):
    import random

    from scipy.stats import kstest

    rng = random.Random(719 + METHODS.index(method))
    path = folder / "trace.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    samples = []
    informative = 0
    for row in runs:
        steps = [
            e
            for e in events
            if e["rid"] == row["rid"]
            and e["source"] == ("ar-reconstructed" if method == "ar" else method)
        ]
        assert len(steps) == len(row["output_ids"]) - 1, (
            method,
            len(steps),
            len(row["output_ids"]),
        )
        for e, token in zip(steps, row["output_ids"][1:], strict=True):
            # Randomized probability integral transform on the logged top 12
            # categories plus one aggregate remainder. Conditional on history
            # a correct draw gives a uniform variate, even for discrete logits.
            assert e["support"] > 0
            offset = 0.0
            for t, _, _, p in e["top"]:
                if t == token:
                    mass = p
                    break
                offset += p
            else:
                assert e["support"] > 12
                mass = 1 - offset
            assert 0 < mass <= 1.000001 and offset + mass <= 1.00001
            if e["support"] > 1:
                informative += 1
                samples.append(offset + rng.random() * mass)
    assert informative >= 32, informative
    test = kstest(samples, "uniform")
    if method == "lcs":
        text = (folder / "service.log").read_text(errors="replace")
        assert all("LCS_NUCLEUS_EXACT " + r["rid"] in text for r in runs)
    return {
        "method": method,
        "steps": len(events),
        "informative": informative,
        "pit": samples,
        "ks": test.statistic,
        "p": test.pvalue,
    }


def exercise(folder, idx, method, sampling, expected, cases):
    print("Starting", method, sampling, folder, flush=True)
    with server(folder, idx, method, sampling, audit=True, expected=expected) as (
        run,
        guard,
        env,
    ):
        for name, ids, limit in cases:
            data = run(ids, limit)
            save(folder / (name + ".json"), data)
            guard.record(folder / (name + ".json"))
            print(
                method, name, data["output_tokens"], data["accept_length"], flush=True
            )
        if sampling:
            rows = []
            for i in range(8):
                data = run([cases[4][1][i]], 64, trace=True)
                rows.append(data["raw"][0])
            save(folder / "sampled.json", rows)
            audit = audit_sampling(folder, method, rows)
            save(folder / "pit.json", audit)
            print("nucleus", method, audit["informative"], audit["p"], flush=True)
        guard.finish()
    save(folder / "complete.json", env)


def read(path):
    return json.loads(path.read_text())


def greedy_errors(rows):
    errors = []
    for method in METHODS:
        selected = [r for r in rows if r["method"] == method]
        tokens = sum(r["tokens"] for r in selected)
        diffs = [d for r in selected for d in r["diffs"]]
        for d in diffs:
            if (
                d["stop_diff"]
                or not d.get("near_tie")
                or not 0 <= d["gap"] <= d["bf16_ulp"]
                or not d["audit_rid"]
            ):
                errors.append([method, d])
        if sum(not d.get("exact_tie") for d in diffs) * 100 > tokens:
            errors.append([method, "over 1% of generated positions"])
    return errors


def compare(folder, sampling, cases):
    from report import classify_first
    from scipy.stats import ks_2samp

    rows = []
    for method in METHODS:
        service = folder / method
        env = read(service / "complete.json")
        rows.append((env["host"], env["uuid"], env["revision"]))
    assert len(set(rows)) == 1
    result = {"binding": rows[0], "comparisons": [], "pvalues": {}, "errors": []}
    # Independent AR cohorts already in the suite (single, mixed and
    # repeated batches) give a second observation at identical prefixes.
    cohorts = {}
    if not sampling:
        for name, ids, _ in cases:
            ar = read(folder / "ar" / (name + ".json"))
            for i, prompt in enumerate(ids):
                cohorts.setdefault(tuple(prompt), []).append(
                    (name, i, ar["output_ids"][i])
                )
    for method in METHODS:
        if sampling:
            measured = read(folder / method / "pit.json")
            base = read(folder / "ar/pit.json")
            result["pvalues"][method] = [
                measured["p"],
                ks_2samp(measured["pit"], base["pit"]).pvalue,
            ]
        for name, ids, limit in cases:
            base = read(folder / "ar" / (name + ".json"))
            out = read(folder / method / (name + ".json"))
            assert base["sampling_params"] == out["sampling_params"]
            diffs = []
            for r, (expected, actual) in enumerate(
                zip(base["output_ids"], out["output_ids"], strict=True)
            ):
                if not sampling and (
                    expected != actual
                    or base["stop_reasons"][r] != out["stop_reasons"][r]
                ):
                    j = next(
                        (j for j, (a, b) in enumerate(zip(expected, actual)) if a != b),
                        min(len(actual), len(expected)),
                    )
                    stop = (
                        len(expected) != len(actual)
                        or base["stop_reasons"][r] != out["stop_reasons"][r]
                    )
                    diffs.append(
                        {
                            "case": name,
                            "lane": r,
                            "position": j,
                            "ar": expected[j : j + 1],
                            "other": actual[j : j + 1],
                            "lengths": [len(expected), len(actual)],
                            "reasons": [
                                base["stop_reasons"][r],
                                out["stop_reasons"][r],
                            ],
                            "stop_diff": stop,
                            "ar_cohorts": [
                                [label, lane]
                                for label, lane, tokens in cohorts[tuple(ids[r])]
                                if len(actual) > j
                                and tokens[: j + 1] == actual[: j + 1]
                            ],
                            **classify_first(base, out, r, j),
                        }
                    )
            result["comparisons"].append(
                {
                    "method": method,
                    "case": name,
                    "bs": len(ids),
                    "tokens": out["output_tokens"],
                    "accept_length": out["accept_length"],
                    "diffs": diffs,
                }
            )
    if not sampling:
        result["errors"] = greedy_errors(result["comparisons"])
        diffs = [d for row in result["comparisons"] for d in row["diffs"]]
        result["first_diffs"] = len(diffs)
        result["stop_diffs"] = sum(d["stop_diff"] for d in diffs)
    save(folder / "audit.json", result)
    assert not result["errors"], result["errors"]
    assert all(min(pair) >= 0.001 for pair in result["pvalues"].values()), result[
        "pvalues"
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=int)
    p.add_argument("suite", choices=["kernel", "greedy", "sampling"])
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    idx = args.index
    revision = command("git", "rev-parse", "HEAD")
    root = Path(os.environ["ROOT"]) / revision / "phase2" / args.suite
    folder = args.resume or root / str(time.time_ns())
    if folder.parent != root:
        raise ValueError("Only resume same suite and revision")
    folder.mkdir(parents=True, exist_ok=args.resume is not None)
    print(folder, flush=True)
    device = inventory(idx)
    expected = (device["host"], device["uuid"], revision)
    if args.suite == "kernel":
        for name, path, flags in (
            ("attention", HERE / "gpu_checks.py", []),
            ("sampler", PREVIOUS / "test_lcs_sampling.py", ["--cuda"]),
        ):
            with supervised(
                folder / name,
                idx,
                24700 + idx * 20,
                [sys.executable, "-u", str(path), *flags],
            ) as (proc, guard, data):
                assert (data["host"], data["uuid"], data["revision"]) == expected
                rc = proc.wait()
                if rc:
                    raise SystemExit(rc)
                guard.record(folder / name / "service.log")
    else:
        sampling = args.suite == "sampling"
        cases = inputs()
        if args.resume:
            assert read(folder / "cases.json") == json.loads(json.dumps(cases))
        else:
            save(folder / "cases.json", cases)
        order = ("ar", "lcs", "loopspec") if sampling else METHODS
        for method in order:
            path = folder / method
            if (path / "complete.json").exists():
                continue
            if path.exists():
                path.rename(folder / (method + "-failed-" + str(time.time_ns())))
            exercise(path, idx, method, sampling, expected, cases)
            # The last utilization sample can still include our retiring GPU
            # context. Keep all four checks in force on the next admission.
            time.sleep(3)
        compare(folder, sampling, cases)
    save(folder / "passed.json", {"device": device, "revision": revision})
    print("PASS", args.suite, flush=True)


if __name__ == "__main__":
    main()
