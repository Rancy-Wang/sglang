"""One A10 UUID, four sequential Raven servers, common R32 inputs and stop IDs."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random
import re
import subprocess
import time

import numpy as np

from common import HERE, ROOT, hashes, provenance, read, revision, save, sha, tokenizer
from prepare_data import load_eval_texts
from raven_prompts import SPEC, S1, OUT, render, dump

RUNTIME = "35afccbaa09e71d1cb5ebca715bb4d78219a7877"
WIDTHS = (1, 2, 4, 8, 16)
LIMIT = 2048
METHODS = {
    "ar": None,
    "dflash": SPEC["legacy_dflash"],
    "epoch1": SPEC["stage1_export"],
    "onpolicy": SPEC["stage2_export"],
}
DEST = ROOT / "results/raven-paired-2k"
SEED = 20261225


def plan(tok, style):
    rng = random.Random(SEED)
    banks = []
    for name, texts in load_eval_texts().items():
        rows = []
        for i in rng.sample(
            range(0, len(texts), 2 if name == "MT-Bench" else 1),
            len(texts) // 2 if name == "MT-Bench" else len(texts),
        ):
            question = texts[i]
            if "<|" in question:
                continue
            ids = render(tok, [dict(role="user", content=question)], style)
            if 16 <= len(ids) <= 4096 - LIMIT - 16 and SPEC["mask_token_id"] not in ids:
                rows.append(dict(name=f"{name}#{i}", ids=ids))
            if len(rows) == 20:
                break
        assert len(rows) == 20, name
        banks.append(rows)
    assert len(banks) == 7
    cases = [r for pack in zip(*banks, strict=True) for r in pack]
    assert len({tuple(r["ids"]) for r in cases}) == len(cases)
    return {
        b: [cases[i : i + b] for i in range(0, 56 if b == 1 else b * 8, b)]
        for b in WIDTHS
    }


def totals(rows):
    def total(k):
        return sum(r[k] for r in rows)

    n = total("active_row_cycles")
    slots = total("verified_draft_tokens")
    good = total("accepted_draft_tokens")
    requests = sum(len(r["input_ids"]) for r in rows)
    return dict(
        batches=len(rows),
        requests=requests,
        prompt_tokens=total("prompt_tokens"),
        output_tokens=total("output_tokens"),
        decode_tokens=total("decode_tokens"),
        whole_decode_tokens=total("whole_decode_tokens"),
        prefill_s=total("prefill_s"),
        ttft_s=total("ttft_s"),
        decode_s=total("decode_s"),
        e2e_s=total("e2e_s"),
        decode_tok_s=total("whole_decode_tokens") / total("decode_s"),
        e2e_tok_s=total("output_tokens") / total("e2e_s"),
        cycles=n,
        accepted=good,
        proposed=slots,
        acceptance=good / slots if slots else None,
        emitted_per_cycle=total("decode_tokens") / n if slots else None,
        full_width_s=total("live_B_seconds"),
        full_width_graph_batches=total("graph"),
        retractions=total("retractions"),
        natural_stops=sum(r["stop_reasons"].count("stop") for r in rows),
    )


def paired(ref, other):
    for a, b in zip(ref, other, strict=True):
        assert all(
            a[k] == b[k]
            for k in ("uuid", "names", "input_ids", "sampling_params", "group")
        )
    indices = np.random.default_rng(SEED).integers(len(ref), size=(10000, len(ref)))
    out = {}
    for label, tokens, seconds in [
        ("decode", "whole_decode_tokens", "decode_s"),
        ("e2e", "output_tokens", "e2e_s"),
    ]:

        def rates(rows):
            xy = np.array([[r[tokens], r[seconds]] for r in rows], dtype=float)
            x, y = xy[indices].sum(1).T
            a, b = xy.sum(0)
            return float(a / b), np.divide(
                x, y, out=np.full_like(x, np.nan), where=y > 0
            )

        base, bs = rates(ref)
        value, vs = rates(other)
        valid = np.isfinite(bs) & np.isfinite(vs) & (bs > 0)
        assert valid.sum() >= 9900
        out[label] = dict(
            ratio=value / base,
            resamples=int(valid.sum()),
            ci95=np.quantile(vs[valid] / bs[valid], [0.025, 0.975]).tolist(),
        )
    return out


def parity(ref, other):
    diffs = []
    count = 0
    for a, b in zip(ref, other, strict=True):
        assert a["names"] == b["names"] and a["input_ids"] == b["input_ids"]
        for name, x, y, u, v in zip(
            a["names"],
            a["output_ids"],
            b["output_ids"],
            a["raw"],
            b["raw"],
            strict=True,
        ):
            count += 1
            reasons = [z["meta"]["finish_reason"] for z in (u, v)]
            if x != y or reasons[0] != reasons[1]:
                pos = next(
                    (j for j, (i, k) in enumerate(zip(x, y)) if i != k),
                    min(len(x), len(y)),
                )
                diffs.append(
                    dict(
                        name=name,
                        pos=pos,
                        lengths=[len(x), len(y)],
                        ar=x[pos : pos + 8],
                        actual=y[pos : pos + 8],
                        finish=reasons,
                    )
                )
    return dict(exact=count - len(diffs), total=count, differences=diffs)


def summarize(data):
    result = {}
    for group, methods in data.items():
        assert set(methods) == set(METHODS)
        stats = {k: totals(v) for k, v in methods.items()}
        assert all(
            s["full_width_s"] > 0
            and s["full_width_graph_batches"] > 0
            and s["retractions"] == 0
            for s in stats.values()
        ), group
        ratios = {
            f"{b}/{a}": paired(methods[a], methods[b])
            for a, b in [
                ("ar", "dflash"),
                ("ar", "epoch1"),
                ("ar", "onpolicy"),
                ("dflash", "onpolicy"),
                ("epoch1", "onpolicy"),
            ]
        }
        info = dict(metrics=stats, paired=ratios)
        if group.endswith("/greedy"):
            info["parity"] = {
                k: parity(methods["ar"], v) for k, v in methods.items() if k != "ar"
            }
        result[group] = info
    return result


def distribution(reference, candidate):
    """Two-token prefix frequencies. Shuffle whole batches, not individual requests."""
    assert len(reference) == len(candidate) == 16
    batches = reference + candidate
    assert all(len(batch) == 16 for batch in batches)
    support = sorted({tuple(seq) for batch in batches for seq in batch})
    bins = {t: i for i, t in enumerate(support)}
    hist = np.array(
        [
            np.bincount([bins[tuple(seq)] for seq in batch], minlength=len(bins))
            for batch in batches
        ]
    )

    def tv(index):
        x = hist[index].sum(0)
        return float(np.abs(2 * x - hist.sum(0)).sum() / 512)

    observed = tv(np.arange(16))
    rng = np.random.default_rng(SEED)
    null = [tv(rng.permutation(32)[:16]) for _ in range(999)]
    return dict(
        tv=observed,
        permutation_p=(1 + sum(t >= observed for t in null)) / 1000,
        samples_per_arm=256,
        batches_per_arm=16,
    )


def check_models(source):
    from raven_stage2 import protected, RUN, GATES

    protected()
    assert read(GATES)["passed"] and read(RUN / "exit.json")["rc"] == 0
    r = read(ROOT / "evidence/raven-stage2-export.json")
    assert r["model_key"] == "raven" and r["stage"] == 2 and r["source"] == source
    assert r["path"] == str(METHODS["onpolicy"]) and hashes(r["path"]) == r["published"]
    assert (
        r["wandb"]["status"] == "finished"
        and r["wandb"]["wandb_last_uploaded_step"] == 4689
    )
    for k, path in METHODS.items():
        if path:
            config = read(path / "config.json")
            expected = 16 if k == "dflash" else 8
            d = config["dflash_config"]
            assert d["block_size"] == expected and d["target_layer_ids"] == SPEC["taps"]
            assert d["mask_token_id"] == SPEC["mask_token_id"]
    return dict(
        epoch1=read(S1)["published"],
        onpolicy=r["published"],
        legacy=hashes(METHODS["dflash"]),
        protected=sha(ROOT / "evidence/protected.sha256"),
    )


def execute(plan_only):
    from raven_rollout import assert_ready, selected, GATE

    assert_ready()
    source = provenance()
    assert source["sglang_sha"] == RUNTIME
    driver = Path(__file__).resolve()
    assert not subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=driver.parent
    )
    style = selected()
    assert style == "raw" and style == read(OUT / "contract.json")["style"]
    batches = plan(tokenizer("raven"), style)
    uuid = read(GATE)["uuid"]
    key = dict(
        driver=revision(driver.parent),
        runtime=str(HERE),
        sha256=sha(driver),
        source=source,
        uuid=uuid,
        style=style,
        limit=LIMIT,
        stops=SPEC["stops"],
    )
    print(key, {k: len(v) for k, v in batches.items()}, flush=True)
    if plan_only:
        return
    from service import server

    models = check_models(source)
    DEST.mkdir(exist_ok=False)
    save(DEST / "plan.json", dict(key=key, models=models, batches=batches))
    data = defaultdict(lambda: defaultdict(list))
    draws = {}
    for name, draft in METHODS.items():
        method = name if name in ("ar", "dflash") else "dflash2"
        folder = DEST / name
        if draft:
            time.sleep(
                4
            )  # Let the utilization sample from this job's last service expire.
        with server(
            "raven",
            folder,
            0,
            method,
            draft,
            bs=16,
            capacity=73728,
            context=4096,
            expected=uuid,
        ) as (run, device):
            assert device["host"] == "a10"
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
                            r = run(prompts, LIMIT, sampling, top_p=0.7, measure=True)
                            assert r["input_ids"] == prompts and r["uuid"] == uuid
                            assert r["prefill_s"] is not None and not r["retractions"]
                            graph = bool(
                                re.search(
                                    r"Decode batch[^\n]*#running-req: "
                                    + str(width)
                                    + r",[^\n]*cuda graph: True",
                                    log.read(),
                                )
                            )
                            r.update(
                                names=[p["name"] for p in items],
                                group=group,
                                batch=i,
                                graph=graph,
                            )
                            dump(f, r)
                            data[group][name].append(r)
                            print(
                                name,
                                group,
                                i,
                                r["output_tokens"],
                                r["whole_decode_tok_s"],
                                graph,
                                flush=True,
                            )
            # These untimed draws include the first post-prefill sampling decision.
            draws[name] = {}
            for items in batches[1][:4]:
                item = items[0]
                repeats = []
                for _ in range(16):
                    recs = run([item["ids"]] * 16, 2, True, top_p=0.7)
                    repeats.append([r["output_ids"] for r in recs])
                draws[name][item["name"]] = repeats
            save(folder / "untimed-sampling.json", draws[name])
    consistency = {
        k: {q: distribution(draws["ar"][q], v) for q, v in samples.items()}
        for k, samples in draws.items()
        if k != "ar"
    }
    assert check_models(source) == models and provenance() == source
    result = summarize(data)
    with (DEST / "paired-metrics.csv").open("x", newline="") as f:
        writer = None
        for group, summary in result.items():
            for method, t in summary["metrics"].items():
                row = dict(group=group, method=method, **t)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
    exact = all(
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
            complete=True,
        ),
    )
    print("Complete", DEST, "strict greedy parity", exact, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    execute(parser.parse_args().plan_only)
