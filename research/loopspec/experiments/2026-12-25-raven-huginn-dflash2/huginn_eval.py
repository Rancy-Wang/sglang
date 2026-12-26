"""Huginn on one fixed A10: freeze AR/legacy now and pair both exports later."""

import argparse
from collections import defaultdict
import csv
import random
import re
import subprocess
import time

from common import ROOT, hashes, read, save, sha, tokenizer
from huginn_prompts import GPU0, HOST, SPEC, ready, render
from prepare_data import load_eval_texts
from raven_eval import WIDTHS, LIMIT, SEED, distribution, summarize
from raven_prompts import dump, lines

DEST = ROOT / "results/huginn-paired-2k"
METHODS = dict(
    ar=None,
    dflash=SPEC["legacy_dflash"],
    epoch1=SPEC["stage1_export"],
    onpolicy=SPEC["stage2_export"],
)
STOPS = [65505, 65508]
CAPACITY = 19456


def plan(tok):
    rng = random.Random(SEED)
    banks, seen = [], set()
    for name, texts in load_eval_texts().items():
        rows = []
        choices = list(range(0, len(texts), 2 if name == "MT-Bench" else 1))
        rng.shuffle(choices)
        for i in choices:
            if "<|" in texts[i]:
                continue
            ids = render(tok, texts[i])
            if 16 <= len(ids) <= 4096 - LIMIT - 16 and tuple(ids) not in seen:
                seen.add(tuple(ids))
                rows.append(dict(name=f"{name}#{i}", ids=ids))
            if len(rows) == 20:
                break
        assert len(rows) == 20, name
        banks.append(rows)
    assert len(banks) == 7 and LIMIT == 2048
    cases = [r for pack in zip(*banks, strict=True) for r in pack]
    batches = {
        str(b): [cases[i : i + b] for i in range(0, 56 if b == 1 else b * 8, b)]
        for b in WIDTHS
    }
    assert all(
        sum(len(p["ids"]) for p in batch) + 16 * len(batch) < CAPACITY
        for groups in batches.values()
        for batch in groups
    )
    return batches


def check_models(part, source):
    subprocess.run(["sha256sum", "-c", ROOT / "evidence/protected.sha256"], check=True)
    for name, draft in METHODS.items():
        if draft is None or (part == 1 and name != "dflash"):
            continue
        c = read(draft / "config.json")["dflash_config"]
        assert c["block_size"] == (16 if name == "dflash" else 8)
        assert c["target_layer_ids"] == SPEC["taps"] and c["mask_token_id"] == 65516
    if part == 2:
        from huginn_stage2 import protected, GATES

        protected()
        assert read(GATES)["source"] == source and read(GATES)["passed"]
        r = read(ROOT / "evidence/huginn-stage2-export.json")
        assert r["source"] == source and r["stage"] == 2 and r["model_key"] == "huginn"
        assert r["path"] == str(METHODS["onpolicy"]) and r["published"] == hashes(
            r["path"]
        )
        assert (
            r["wandb"]["status"] == "finished"
            and r["wandb"]["wandb_last_uploaded_step"] == 4689
        )
    return {
        k: hashes(p) for k, p in METHODS.items() if p and (part == 2 or k == "dflash")
    }


def measure(run, prompts, method, sampling):
    from service import bench

    records = run(prompts, LIMIT, sampling, top_p=0.7)
    if method == "dflash":
        # A terminal token from prefill did not invoke the verifier.
        counts = [0, 0, 0]
        for r in records:
            if len(r["output_ids"]) == 1:
                continue
            m = r["meta"]
            c, a, n = (
                m["spec_verify_ct"],
                m["spec_num_correct_drafts"],
                m["spec_num_proposed_drafts"],
            )
            assert c > 0 and 0 <= a <= n == 15 * c
            counts = [x + y for x, y in zip(counts, (c, a, n), strict=True)]
    else:
        counts = bench.counts(method, records, "")
    r = bench.http_metrics(records, len(records), method, counts, STOPS)
    bench.validate(r, prompts, set(STOPS), LIMIT)
    if method == "dflash":
        r["counter_source"] = "scheduler"
    r.update(
        input_ids=prompts,
        sampling_params=bench.params(sampling, LIMIT, STOPS),
        uuid=GPU0,
        retractions=sum(x["meta"].get("num_retractions", 0) for x in records),
    )
    assert r["prefill_s"] is not None and r["retractions"] == 0
    return r


def evaluate(name, batches):
    from service import server

    method = name if name in ("ar", "dflash") else "dflash2"
    folder = DEST / name
    with server(
        "huginn",
        folder,
        0,
        method,
        METHODS[name],
        context=4096,
        bs=16,
        capacity=CAPACITY,
        expected=GPU0,
    ) as (run, device):
        assert device["host"] == "a10" and device["uuid"] == GPU0
        with (
            (folder / "service.log").open(errors="replace") as log,
            (folder / "metrics.jsonl").open("x") as f,
        ):
            for sampling in (False, True):
                for width, sets in batches.items():
                    group = f"B{width}/{'sampling' if sampling else 'greedy'}"
                    run([p["ids"] for p in sets[0]], 32, sampling, top_p=0.7)
                    log.seek(0, 2)
                    for i, items in enumerate(sets):
                        prompts = [p["ids"] for p in items]
                        assert len(prompts) == int(width)
                        try:
                            row = measure(run, prompts, method, sampling)
                        except RuntimeError as exc:
                            # Keep a real B=16 capacity failure explicit. No smaller
                            # batch, censored timing or cross-method partial pair.
                            err = exc.args[0] if exc.args else None
                            if not (
                                isinstance(err, tuple)
                                and len(err) == 2
                                and isinstance(err[1], dict)
                                and err[1].get("num_retractions", 0) > 0
                            ):
                                raise
                            row = dict(
                                capacity_failure=True, meta=err[1], input_ids=prompts
                            )
                        graph = bool(
                            re.search(
                                r"Decode batch[^\n]*#running-req: "
                                + width
                                + r",[^\n]*cuda graph: True",
                                log.read(),
                            )
                        )
                        row.update(
                            names=[p["name"] for p in items],
                            group=group,
                            batch=i,
                            graph=graph,
                        )
                        dump(f, row)
                        print(
                            name,
                            group,
                            i,
                            row.get("output_tokens"),
                            row.get("whole_decode_tok_s"),
                            graph,
                            row.get("capacity_failure", False),
                            flush=True,
                        )
        draws = {}
        for item in [x[0] for x in batches["1"] if len(x[0]["ids"]) <= 512][:4]:
            draws[item["name"]] = [
                [r["output_ids"] for r in run([item["ids"]] * 16, 2, True, top_p=0.7)]
                for _ in range(16)
            ]
        assert len(draws) == 4
        save(folder / "untimed-sampling.json", draws)
    return {
        k: sha(folder / k)
        for k in ("metrics.jsonl", "untimed-sampling.json", "server.json")
    }


def finish(key, batches, models):
    data = defaultdict(lambda: defaultdict(list))
    draws, failed = {}, {}
    for name in METHODS:
        folder = DEST / name
        draws[name] = read(folder / "untimed-sampling.json")
        for r in lines(folder / "metrics.jsonl"):
            data[r["group"]][name].append(r)
    for width, sets in batches.items():
        for mode in ("greedy", "sampling"):
            group = f"B{width}/{mode}"
            for name in METHODS:
                rows = data[group][name]
                assert len(rows) == len(sets)
                for i, (r, batch) in enumerate(zip(rows, sets, strict=True)):
                    assert i == r["batch"] and r["input_ids"] == [
                        p["ids"] for p in batch
                    ]
                if any(r.get("capacity_failure") for r in rows):
                    failed.setdefault(group, {})[name] = "KV retraction"
                elif not any(r["graph"] for r in rows) or not any(
                    r["live_B_seconds"] > 0 for r in rows
                ):
                    failed.setdefault(group, {})[name] = "full-width replay unconfirmed"
    result = summarize({k: v for k, v in data.items() if k not in failed})
    consistency = {
        k: {q: distribution(draws["ar"][q], v) for q, v in samples.items()}
        for k, samples in draws.items()
        if k != "ar"
    }
    with (DEST / "paired-metrics.csv").open("x", newline="") as f:
        writer = None
        for group, summary in result.items():
            for method, metrics in summary["metrics"].items():
                row = dict(group=group, method=method, **metrics)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    exact = not failed and all(
        not p["differences"]
        for info in result.values()
        for p in info.get("parity", {}).values()
    )
    save(
        DEST / "summary.json",
        dict(
            key=key,
            models=models,
            groups=result,
            strict_greedy_parity=exact,
            untimed_sampling=consistency,
            failed_groups=failed,
            complete=not failed,
        ),
    )
    if failed:
        raise RuntimeError(("Incomplete groups", failed))
    print("Complete", DEST, "strict greedy parity", exact, flush=True)


def execute(phase):
    source = ready()
    assert HOST == "a10" and SPEC["stops"] == STOPS
    batches = plan(tokenizer("huginn"))
    key = dict(
        source=source,
        uuid=GPU0,
        limit=LIMIT,
        stops=STOPS,
        context=4096,
        protected=sha(ROOT / "evidence/protected.sha256"),
        template="native",
        top_p=0.7,
    )
    print("Plan", key, {k: len(v) for k, v in batches.items()}, flush=True)
    if phase == "plan":
        return
    part = 1 if phase == "part1" else 2
    models = check_models(part, source)
    frozen = DEST / "plan.json"
    if part == 1:
        DEST.mkdir()
        save(frozen, dict(key=key, batches=batches, legacy=models["dflash"]))
    else:
        assert read(frozen) == dict(key=key, batches=batches, legacy=models["dflash"])
        previous = read(DEST / "part1.json")
        assert previous["plan"] == sha(frozen) and set(previous["files"]) == {
            "ar",
            "dflash",
        }
        for name, files in previous["files"].items():
            assert all(sha(DEST / name / k) == v for k, v in files.items())
    files = {}
    for name in ("ar", "dflash") if part == 1 else ("epoch1", "onpolicy"):
        if files:
            time.sleep(
                4
            )  # Clear the utilization sample from this task's previous server.
        files[name] = evaluate(name, batches)
    assert ready() == source and check_models(part, source) == models
    save(DEST / f"part{part}.json", dict(plan=sha(frozen), files=files, models=models))
    if part == 2:
        finish(key, batches, models)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["plan", "part1", "part2"])
    execute(parser.parse_args().phase)
