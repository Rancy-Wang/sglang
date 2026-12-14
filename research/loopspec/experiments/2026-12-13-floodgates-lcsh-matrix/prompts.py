"""Frozen source rows, prompts, and paired MT-Bench history. No GPU required."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ["ROOT"])
INPUTS = ROOT / "inputs-native-v2"
DATA = ROOT / "assets/datasets"
HUB = Path.home() / "experiments/loopvq/2026-11-23-reproduction/cache/huggingface/hub"
MODELS = ["Ouro-2.6B-Thinking", "Ouro-1.4B-Thinking", "Huginn-3.5B", "Raven-Llama-3.2"]
STOPS = dict(zip(MODELS, ([2], [2], [65505, 65508], [128001, 128008])))
DATASETS = {
    "GSM8K": (
        HUB
        / "datasets--openai--gsm8k/snapshots/740312add88f781978c0658806c59bc2815b9866/main/test-00000-of-00001.parquet",
        "question",
        1319,
    ),
    "MATH-500": (
        HUB
        / "datasets--HuggingFaceH4--MATH-500/snapshots/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl",
        "problem",
        500,
    ),
    "AIME25": (
        Path.home()
        / ".cache/huggingface/hub/datasets--math-ai--aime25/snapshots/563bb8404243c5f09de6ec262f2db674fe5bce9b/test.jsonl",
        "problem",
        30,
    ),
    "HumanEval": (
        DATA / "humaneval/openai_humaneval/test-00000-of-00001.parquet",
        "prompt",
        164,
    ),
    "MBPP": (DATA / "mbpp/full/test-00000-of-00001.parquet", "text", 500),
    "BBH": (DATA / "bbh", "input", 6511),
    "MT-Bench": (DATA / "mt-bench.jsonl", "turns", 80),
}


def digest(x):
    return hashlib.sha256(x).hexdigest()


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp-" + str(os.getpid()))
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def model_path(name):
    return (ROOT / "assets" if name == MODELS[1] else Path.home() / "models") / name


def source(name):
    import pyarrow.parquet as pq

    path, key, count = DATASETS[name]
    files = sorted(path.glob("*/test-*.parquet")) if name == "BBH" else [path]
    if name == "BBH" and len(files) != 27:
        raise ValueError("Incomplete BBH")
    texts = []
    for file in files:
        if file.suffix == ".jsonl":
            texts.extend(
                json.loads(line)[key]
                for line in file.read_text().splitlines()
                if line.strip()
            )
        else:
            texts.extend(pq.read_table(file, columns=[key]).column(key).to_pylist())
    if len(texts) != count:
        raise ValueError((name, len(texts), count))
    turns = texts if name == "MT-Bench" else [[t] for t in texts]
    if not all(
        len(row) == (2 if name == "MT-Bench" else 1)
        and all(isinstance(t, str) and t for t in row)
        for row in turns
    ):
        raise ValueError("Malformed turns")
    return turns, {str(f): digest(f.read_bytes()) for f in files}


def tokenizer(name):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if name == MODELS[-1]:
        # AutoConfig in the released remote model assumes transformers 4.x.
        # Load the checkpoint-declared fast tokenizer directly.
        meta = json.loads((model_path(name) / "tokenizer_config.json").read_text())
        if meta["tokenizer_class"] != "PreTrainedTokenizerFast":
            raise ValueError("Unexpected tokenizer")
        tok = PreTrainedTokenizerFast.from_pretrained(
            model_path(name), local_files_only=True
        )
    elif name.startswith("Ouro"):
        # Transformers v5 can replace the checkpoint's pre-tokenizer. Use the
        # same tokenizer repair as the server, including for second turns.
        from sglang.srt.utils.hf_transformers import get_tokenizer

        tok = get_tokenizer(str(model_path(name)), trust_remote_code=True)
    else:
        tok = AutoTokenizer.from_pretrained(
            model_path(name), local_files_only=True, trust_remote_code=True
        )
    if tok.eos_token_id not in STOPS[name] or bool(tok.chat_template) != (
        name != MODELS[-1]
    ):
        raise ValueError((name, tok.eos_token_id))
    c = json.loads((model_path(name) / "config.json").read_text())
    raw_eos = c["eos_token_id"]
    if name == MODELS[-1]:
        # The checkpoint's old config points at an ordinary vocabulary entry.
        # Native SGLang applies patch_recurrent_tokenizer and an extra EOM.
        if raw_eos != 65505 or tok.convert_ids_to_tokens([raw_eos, *STOPS[name]]) != [
            "Ġcreek",
            "<|end_of_text|>",
            "<|eom_id|>",
        ]:
            raise ValueError("Raven tokenizer/config conflict changed")
    elif raw_eos not in STOPS[name]:
        raise ValueError("Unexpected source EOS")
    if (
        c["total_ut_steps"] != 4
        if name.startswith("Ouro")
        else c["mean_recurrence"] != 32
    ):
        raise ValueError("Unexpected target depth or stop")
    return tok


def render(tok, name, turns, history=None):
    messages = [{"role": "user", "content": turns[0]}]
    if history is not None:
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": tok.decode(history, skip_special_tokens=True),
                },
                {"role": "user", "content": turns[1]},
            ]
        )
    if tok.chat_template:
        opts = dict(add_generation_prompt=True, tokenize=False)
        if name.startswith("Ouro"):
            opts["enable_thinking"] = True
        text = tok.apply_chat_template(messages, **opts)
        if name.startswith("Ouro") and not text.endswith("<think>\n"):
            raise ValueError("Missing Thinking generation suffix")
        ids = tok.encode(text, add_special_tokens=False)
    else:
        text = "\n\n".join(m["content"] for m in messages)
        ids = tok.encode(text, add_special_tokens=True)
    if not ids:
        raise ValueError("Empty tokenization")
    return dict(input_ids=ids, text=text, turns=turns, history=history)


FIXTURE = Path("/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json")
FIXTURE_SHA = "47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40"


def fixture(tok, name):
    payload = FIXTURE.read_bytes()
    if digest(payload) != FIXTURE_SHA:
        raise ValueError("Real-prefix fixture changed")
    source = json.loads(payload)
    if (
        name != MODELS[0]
        or source["model_path"] != str(model_path(name))
        or source["chat_template"] != tok.chat_template
    ):
        raise ValueError("Fixture checkpoint/template mismatch")
    prefixes = source.pop("input_ids")["2048"]
    if (
        len(prefixes) != 4
        or len(set(map(tuple, prefixes))) != 4
        or any(len(ids) != 2048 for ids in prefixes)
    ):
        raise ValueError("Expected four different real 2048-token prefixes")
    # Exact trajectory prefixes already include template and reasoning tokens.
    # The text is for inspection only. Token IDs are never decoded/re-encoded for serving.
    rows = [
        dict(
            input_ids=ids,
            text=tok.decode(ids, skip_special_tokens=False),
            source_index=i,
            history=None,
            turns=None,
        )
        for i, ids in enumerate(prefixes)
    ]
    return dict(rows=rows, source=source, source_path=str(FIXTURE), sha256=FIXTURE_SHA)


def build():
    for model in MODELS:
        t = tokenizer(model)
        out = INPUTS / model
        from tokenizers import Tokenizer

        raw = Tokenizer.from_file(str(model_path(model) / "tokenizer.json"))
        save(
            out / "contract.json",
            dict(
                model=str(model_path(model)),
                template=t.chat_template,
                template_sha256=digest((t.chat_template or "").encode()),
                stop_ids=STOPS[model],
                config_eos=json.loads((model_path(model) / "config.json").read_text())[
                    "eos_token_id"
                ],
                tokenizer_eos=t.eos_token_id,
            ),
        )
        for name in DATASETS:
            texts, files = source(name)
            rows = [render(t, model, turns) for turns in texts]
            for index, row in enumerate(rows):
                ids = raw.encode(
                    row["text"], add_special_tokens=model == MODELS[-1]
                ).ids
                if ids != row["input_ids"]:
                    raise ValueError((model, name, index, "checkpoint token mismatch"))
            p = out / (name + ".json")
            save(p, dict(sources=files, rows=rows))
            print(
                model,
                name,
                len(rows),
                max(len(r["input_ids"]) for r in rows),
                digest(p.read_bytes()),
                flush=True,
            )
        if model == MODELS[0]:
            save(out / "2K.json", fixture(t, model))
            print("4 x 2048 real token prefixes verified", FIXTURE_SHA, flush=True)


if __name__ == "__main__":
    build()
