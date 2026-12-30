"""Model selection never uses HumanEval, blind prompts or contaminated on-policy validation."""

import sys
from collections import Counter, defaultdict

import numpy as np
import torch

from admit import HOME, HOST, check_cpu, check_gpu, permitted
from audit import LEGACY, ROOT, TARGET, THINK, read, save, sha
from contract import FINAL, legacy, load_draft
from features import Capture
from measure import paired
from serve import OLD_FINAL, definitions, details, measure, pilot_ids, server
from train import BASE, TRIALS, batch_for


def pilot(name, gpu):
    source = check_cpu()
    assert name in TRIALS and HOST == "a11"
    draft = BASE / name / "pilot-draft"
    evidence = read(ROOT / f"evidence/{name}-export.json")
    assert evidence["source"] == source and evidence["files"][
        "model.safetensors"
    ] == sha(draft / "model.safetensors")
    scores = defaultdict(list)
    for version in ("V1", "V3"):
        data = details(
            HOME / f"pilot-{name}-{gpu}-{version}",
            gpu,
            version,
            draft,
            True,
            pilot_ids(192)[gpu::8],
        )
        for r in data:
            # Net contribution per real tail call, including head failures and EOS clipping.
            events = r["events"]
            assert events
            scores[r["group"]].append(
                sum(max(0, min(e["published"], e["raw"]) - e["h"] + 1) for e in events)
                / len(events)
            )
    assert len(scores) == 24 and all(len(v) == 2 for v in scores.values())
    save(
        HOME / f"pilot-{name}-{gpu}.json",
        {
            "source": source,
            "scores": {str(k): float(np.mean(v)) for k, v in scores.items()},
        },
    )


def full_model():
    evidence = read(ROOT / "evidence/3B-export.json")
    assert evidence["source"] == check_cpu() and evidence["passed"]
    assert sha(FINAL / "model.safetensors") == evidence["files"]["model.safetensors"]
    folder = BASE / "3B/step-0004689"
    assert sha(folder / "complete.json") == evidence["checkpoint_sha"]
    meta = read(folder / "complete.json")
    assert sha(folder / "model.pt") == meta["model_file_sha256"]
    draft, obj = load_draft(backend="flex_attention", device="cuda")
    weights = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    draft.load_state_dict(obj.draft_state(weights), strict=True)
    return obj.eval(), meta["recipe"]["case"]


@torch.inference_mode()
def offline(gpu):
    assert permitted(False)
    uuid = check_gpu(gpu)
    path = LEGACY if HOST == "a10" else THINK
    h, w = gpu % 4 + 1, 7 + gpu // 4
    data = legacy().TokenCache(path, "val")
    folder = HOME / f"offline-{HOST}-{gpu}"
    folder.mkdir()
    cap = Capture(gpu, folder / "capture.log")
    try:
        obj, case = full_model()
        held = read(ROOT / "evidence/holdout.json")
        blind = {i for k in held["groups"]["blind"] for i in k["rows"]}
        other = set(held["eligible_policy_ids"])
        sums = defaultdict(dict)
        counts = Counter()
        for i in range(len(data)):
            item = batch_for(data, i, 0, case, cap, head=h, width=w)
            r = obj(
                {k: v.cuda() for k, v in item.tensors.items()},
                step=4689,
                total_steps=4689,
            )
            ratios = dict(r.ratios, loss=(r.numerator, r.denominator))
            independent = (
                i in blind if path == LEGACY else int(item.sample_ids[0]) in other
            )
            for key in ("all", "independent" if independent else "excluded"):
                counts[key] += 1
                for k, parts in ratios.items():
                    pair = torch.stack([x.float() for x in parts])
                    sums[key][k] = sums[key].get(k, torch.zeros_like(pair)) + pair
        assert counts["all"] == (1232 if path == LEGACY else 1024)
        assert counts["independent"] == (619 if path == LEGACY else 16)
        metrics = {}
        for k, values in sums.items():
            assert {
                "first_tail_acc",
                "tail_recall_at_k",
                "accepted_draft_tokens",
            } <= values.keys()
            metrics[k] = {
                n: {"value": float(a / b) if b > 0 else None, "denominator": float(b)}
                for n, (a, b) in values.items()
            }
        save(
            folder / "report.json",
            {
                "source": check_cpu(),
                "uuid": uuid,
                "path": str(path),
                "counts": dict(counts),
                "metrics": metrics,
                "h": h,
                "W": w,
                "contaminated_full": True,
            },
        )
    finally:
        cap.close()


def paired_test(left, right):
    """Randomize method labels within prompt pairs. Non-rejection alone is not a proof."""

    def tv(a, b):
        diff = Counter(a)
        diff.subtract(b)
        return sum(abs(x) for x in diff.values()) / (2 * len(a))

    assert len(left) == len(right) and left
    left, right = ([tuple(x[:2]) for x in group] for group in (left, right))
    observed = tv(left, right)
    rng = np.random.default_rng(407)
    extreme = 0
    for _ in range(1999):
        flips = rng.integers(2, size=len(left))
        a, b = zip(
            *(
                (x, y) if f else (y, x)
                for x, y, f in zip(left, right, flips, strict=True)
            ),
            strict=True,
        )
        extreme += tv(a, b) >= observed
    return {"tv": observed, "p": (1 + extreme) / 2000}


METHODS = [
    ("AR", None),
    ("LCS", None),
    ("Pure", OLD_FINAL),
    ("Pure", FINAL),
    ("V1", OLD_FINAL),
    ("V1", FINAL),
    ("V3", OLD_FINAL),
    ("V3", FINAL),
    ("Baseline", OLD_FINAL),
]


def inputs():
    import pyarrow.parquet as pq

    b = definitions()
    tok = b.tokenizer(TARGET.name)
    path, key, n = legacy().EVAL_DATASETS["HumanEval"]
    prompts = pq.read_table(path, columns=[key]).column(key).to_pylist()
    human = [b.render(tok, TARGET.name, [x])["input_ids"] for x in prompts]
    assert n == len(human) == 164 and max(map(len, human)) <= 2048
    cache = legacy().TokenCache(LEGACY, "val")
    blind = read(ROOT / "evidence/holdout.json")["groups"]["blind"]
    fixed = []
    for g in blind:
        item = cache[g["rows"][0]]
        ids = item["input_ids"][: int(item["loss_mask"].argmax())].tolist()
        if ids[-2:] == [9531, 198] and len(ids) <= 2032:
            fixed.append(ids + [3, 198])
    assert len(fixed) >= 128
    return {"fixed": fixed[:128], "human": human}


def final(gpu):
    assert HOST == "a10" and gpu == 0 and permitted(False)
    root = ROOT / "results"
    root.mkdir(exist_ok=False)
    src = check_cpu()
    offline_reports = [
        read(HOME / f"offline-{h}-{i}/report.json")
        for h in ("a10", "a11")
        for i in range(8)
    ]
    assert all(r["source"] == src for r in offline_reports)
    save(root / "buckets.json", offline_reports)
    corpus = inputs()
    save(root / "prompts.json", corpus)
    uuid = check_gpu(0)
    table = []
    alerts = []
    for sampling in (True, False):
        for batch in (1, 2, 4, 8, 16):
            baseline = {}
            for idx, (version, draft) in enumerate(METHODS):
                folder = root / f"{int(sampling)}-{batch}-{idx}-{version}"
                with server(folder, gpu, version, draft, batch, sampling) as service:
                    assert service[2] == uuid
                    b = definitions()
                    b.stream(service[0], corpus["fixed"][0], b.params(sampling, 32, []))
                    for task, ids in corpus.items():
                        out = []
                        for start in range(0, len(ids), batch):
                            rows = ids[start : start + batch]
                            m = measure(
                                service,
                                version,
                                rows,
                                sampling,
                                2048,
                                [] if task == "fixed" else [2],
                            )
                            if task == "fixed":
                                assert all(len(o) == 2048 for o in m["output_ids"])
                            save(folder / f"{task}-{start}.json", m)
                            out.append(m)
                        if version == "AR":
                            baseline[task] = out
                        ar = baseline[task]
                        reference = [z for t in ar for z in t["output_ids"]]
                        outputs = [z for t in out for z in t["output_ids"]]
                        assert len(reference) == len(outputs) == len(ids)
                        diagnostics = (
                            paired_test(reference, outputs)
                            if sampling
                            else {
                                "equal": sum(
                                    x == y
                                    for x, y in zip(reference, outputs, strict=True)
                                ),
                                "total": len(ids),
                                "different": [
                                    i
                                    for i, (x, y) in enumerate(
                                        zip(reference, outputs, strict=True)
                                    )
                                    if x != y
                                ],
                            }
                        )
                        if sampling and diagnostics["p"] < 0.05 / (8 * 5 * 2):
                            alerts.append([idx, batch, task])

                        def speed(t):
                            return (
                                t["whole_decode_tok_s"] or t["unaligned_decode_tok_s"]
                            )

                        pairs = [
                            speed(x) / speed(y)
                            for x, y in zip(out, ar, strict=True)
                            if len(x["ids"]) == batch and speed(x) and speed(y)
                        ]
                        assert len(pairs) > 1
                        table.append(
                            {
                                "id": idx,
                                "version": version,
                                "draft": str(draft),
                                "sampling": sampling,
                                "task": task,
                                "B": batch,
                                "uuid": uuid,
                                "decode_vs_ar": paired(pairs),
                                "diagnostics": diagnostics,
                                "e2e_tps": sum(x["output_tokens"] for x in out)
                                / sum(x["e2e_s"] for x in out),
                                "al": sum(x["decode_tokens"] for x in out)
                                / sum(x["active_row_cycles"] for x in out),
                            }
                        )
    for i in (4, 5, 6, 7, 8):
        version, draft = METHODS[i]
        details(
            root / f"support-{i}",
            gpu,
            version,
            draft,
            True,
            list(enumerate(corpus["human"])),
        )
    save(
        root / "report.json",
        {
            "source": src,
            "uuid": uuid,
            "sampling_alerts": alerts,
            "table": table,
            "greedy_diagnostic_only": True,
        },
    )
    if alerts:
        raise RuntimeError("sampling shift; inspect first divergences")


if __name__ == "__main__":
    {"pilot": pilot, "offline": offline, "paired": final}[sys.argv[1]](
        *sys.argv[2:-1], int(sys.argv[-1])
    )
