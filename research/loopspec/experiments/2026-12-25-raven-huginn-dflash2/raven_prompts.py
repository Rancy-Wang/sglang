"""Raven R32 prompt pools for paired formatting probe and on-policy generation."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from common import (
    ROOT,
    SOURCE_JSONL_PATH,
    SOURCE_ROWS,
    SOURCE_SHA,
    TokenCache,
    get_spec,
    read,
    save,
    serialize_prompt,
    sha,
    tokenizer,
)
from prepare_data import BenchmarkLeakIndex, load_eval_texts, messages, normalized

SPEC = get_spec("raven")
LEGACY = ROOT / "datasets/raven-stage1-8192"
SEED = ROOT / "seed-checkpoints/raven-epoch1"
S1 = ROOT / "evidence/raven-stage1-export.json"
S1_SHA = "60300b6edffac8ca800426d207294ab6f3485ecf6d854a191261e5e0bb93a6e3"
POOL = ROOT / "prompts/raven-r32"
OUT = ROOT / "trajectories/raven-r32"
DATA = ROOT / "datasets/raven-onpolicy100k"
PARQUET = Path(
    "/homes/ruoxi07/.cache/huggingface/hub/datasets--mlabonne--open-perfectblend/"
    "snapshots/af60f3c18201652a83a93f46fcfee1b646ba3df7/data"
)
DOMAINS = {
    "meta-math/MetaMathQA": "math",
    "HuggingFaceH4/orca-math-word-problems-200k": "math",
    "theblackcat102/evol-codealpaca-v1": "code",
    "openbmb/UltraInteract_sft": "reasoning",
    "Post-training-Data-Flywheel/AutoIF-instruct-61k": "reasoning",
    "mlabonne/ultrachat_200k_sft": "chat",
    "HuggingFaceH4/ultrafeedback_binarized": "chat",
    "mlabonne/lmsys-arena-human-preference-55k-sharegpt": "chat",
}
TRAIN = dict(math=30000, code=20000, reasoning=25000, chat=25000)
QUOTAS = dict(val={d: 256 for d in TRAIN}, train=TRAIN)
PROBE = {d: 50 for d in TRAIN}


def lines(path):
    with path.open() as stream:
        for line in stream:
            assert line.endswith("\n"), path
            yield json.loads(line)


def dump(f, item):
    print(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=f, flush=True
    )


def leaks():
    return BenchmarkLeakIndex(t for group in load_eval_texts().values() for t in group)


def users(msgs):
    return {
        hashlib.sha256(normalized(m["content"]).casefold().encode()).digest()
        for m in msgs
        if m["role"] == "user"
    }


def render(tok, msgs, style):
    assert msgs[-1]["role"] == "user"
    if style == "chat":
        ids = serialize_prompt("raven", tok, msgs)
        assert ids[-4:] == [128006, 78191, 128007, 271]
        return ids
    assert style == "raw"
    text = "\n\n".join(m["content"] for m in msgs) + "\n\n"
    return [128000] + tok.encode(text, add_special_tokens=False)


def prompt(msgs):
    user = next((m for m in msgs if m["role"] == "user"), None)
    if not user or not user["content"].strip():
        return None
    p = ([msgs[0]] if msgs[0]["role"] == "system" else []) + [user]
    if any("<|" in m["content"] or not m["content"].strip() for m in p):
        return None
    return p


def validate_stage1():
    from cache import verify_stage1
    from common import hashes

    assert sha(S1) == S1_SHA
    s1 = read(S1)
    assert (
        s1["path"] == str(SPEC["stage1_export"])
        and hashes(s1["path"]) == s1["published"]
    )
    assert read(SEED / "complete.json")["recipe"]["data_manifest_sha256"] == sha(
        LEGACY / "manifest.json"
    )
    assert sha(SOURCE_JSONL_PATH) == SOURCE_SHA
    return verify_stage1(LEGACY, "raven")


def prepare(probe_ready=None):
    """Use one conversation per isolated component, even across the Stage 1 split."""
    import pyarrow.parquet as pq
    from common import DEMO_PATH
    from prepare_data import content_hash

    sizes = validate_stage1()
    print("Stage 1 inputs verified", sizes, flush=True)
    legacy = {s: set(map(int, TokenCache(LEGACY, s).index[:, 2])) for s in QUOTAS}
    assert legacy["train"].isdisjoint(legacy["val"])
    demo = set()
    for r in lines(DEMO_PATH):
        demo.update(users(messages(r)))
    paths = sorted(PARQUET.glob("*.parquet"))
    assert len(paths) == 6
    sources = [
        s
        for p in paths
        for s in pq.read_table(p, columns=["source"]).column(0).to_pylist()
    ]
    assert len(sources) == SOURCE_ROWS
    boundaries = {}
    offset = 0
    for path in paths:
        table = pq.ParquetFile(path)
        first = next(
            table.iter_batches(batch_size=1, columns=["conversations"])
        ).to_pylist()[0]
        boundaries[offset] = content_hash(messages(first))
        offset += table.metadata.num_rows
    assert offset == SOURCE_ROWS
    by_domain = defaultdict(list)
    population = Counter()
    for i, r in enumerate(lines(SOURCE_JSONL_PATH)):
        assert r["id"] == i
        msgs = messages(r)
        if i in boundaries:
            assert content_hash(msgs) == boundaries[i], i
        keys = users(msgs)
        population.update(keys)
        if not keys or i in legacy["val"] or not keys.isdisjoint(demo):
            continue
        p = prompt(msgs)
        if not p:
            continue
        split = "train" if i in legacy["train"] else "val"
        by_domain[split, DOMAINS[sources[i]]].append((i, p, keys))
    assert i + 1 == SOURCE_ROWS
    print(
        "candidate counts", {str(k): len(v) for k, v in by_domain.items()}, flush=True
    )
    tok, index = tokenizer("raven"), leaks()
    assert not tok.chat_template and (tok.bos_token_id, tok.eos_token_id) == (
        128000,
        128001,
    )
    rng = random.Random(20261225)
    reserved = set()

    def pick(split, d, limit):
        found = 0
        for i, p, keys in by_domain[split, d]:
            if any(population[k] != 1 for k in keys) or not reserved.isdisjoint(keys):
                continue
            if split == "val" and any(index.matches(m["content"]) for m in p):
                continue
            if not 16 <= len(render(tok, p, "raw")) <= 1280:
                continue
            if len(render(tok, p, "chat")) > 1280:
                continue
            reserved.update(keys)
            yield dict(id=i, domain=d, messages=p, group=sorted(k.hex() for k in keys))
            found += 1
            if found == limit:
                return

    for key in by_domain:
        rng.shuffle(by_domain[key])
    POOL.mkdir(parents=True, exist_ok=False)
    probe = []
    for d, n in PROBE.items():
        part = list(pick("train", d, n))
        assert len(part) == n
        probe.extend(part)
    rng.shuffle(probe)
    save(POOL / "probe.json", probe)
    print("probe ready", sha(POOL / "probe.json"), flush=True)
    if probe_ready:
        probe_ready()
    counts, files = {}, {}
    for split, domains in QUOTAS.items():
        for d, n in domains.items():
            path = POOL / f"{split}-{d}.jsonl"
            count = 0
            with path.open("x") as out:
                for row in pick(split, d, n * 2 if split == "train" else 1536):
                    dump(out, row)
                    count += 1
            print("pool", path.name, count, "required", n, flush=True)
            counts[path.name] = count
            files[path.name] = sha(path)
    assert all(
        counts[f"{s}-{d}.jsonl"] >= n for s, q in QUOTAS.items() for d, n in q.items()
    ), counts
    save(
        POOL / "manifest.json",
        dict(
            files=files,
            counts=counts,
            probe=sha(POOL / "probe.json"),
            source=SOURCE_SHA,
            legacy=sha(LEGACY / "manifest.json"),
            isolated_users=len(reserved),
            stage1_train_in_val=0,
            legacy_val_overlap=0,
            demo_overlap=0,
            passed=True,
        ),
    )


if __name__ == "__main__":
    prepare()
