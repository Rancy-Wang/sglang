"""Run unmodified upstream APIs on the same serialized token IDs as /generate."""

import gc
import json
import sys
import time
from pathlib import Path

import loopcache
import torch
import transformers
from loopcache.batching import generate_batch, load_batch_model
from loopcache.model import LoopCacheModel
from loopcache.runtime import generate


def run(path):
    spec = json.loads(path.read_text())
    assert (
        Path(loopcache.__file__).resolve().parent
        == Path(spec["reference"]) / "loopcache"
    )
    assert torch.cuda.device_count() == 1
    print(torch.__version__, transformers.__version__, loopcache.__file__, flush=True)
    # Aliases differ only in loader metadata. Use the tuned Ouro schedule
    # (the native worker also selects it by physical layer count).
    model = spec["model"].lower().removesuffix("-thinking")
    for single in (True, False):
        inputs = [s for s in spec["cases"] if (len(s["ids"]) == 1) == single]
        if not inputs:
            continue
        adapter = (
            LoopCacheModel(model, spec["path"], device="cuda:0", dtype=torch.bfloat16)
            if single
            else load_batch_model(
                model,
                spec["path"],
                devices=["cuda:0"],
                batch_size=16,
                dtype=torch.bfloat16,
            )
        )
        assert adapter.total_depth == 4
        for case in inputs:
            ids = case["ids"]
            for rep in range(-1, spec["repeats"]):
                for method in (1, 3):
                    opts = {
                        "method": method,
                        "profile": "tuned",
                        "max_new_tokens": spec["tokens"],
                        "eos_ids": (),
                        "seed": 0,
                    }
                    start = time.perf_counter()
                    if single:
                        res = generate(adapter, ids[0], prefill_chunk_size=512, **opts)
                        res["token_ids"] = [res["token_ids"]]
                        assert res["graph_replays"] > 0
                    else:
                        res = generate_batch(adapter, ids, prefill_chunk=512, **opts)
                        assert res["cuda_graph"]
                    assert res["method"] == method and res["decode_tokens"] == len(
                        ids
                    ) * (spec["tokens"] - 1)
                    result = {
                        **res,
                        "case": case["case"],
                        "input_hash": case["input_hash"],
                        "rep": rep,
                        "tok_s": res["decode_tokens"] / res["decode_seconds"],
                        "wall": time.perf_counter() - start,
                    }
                    dest = path.parent / f"m{method}-{case['case']}-{rep}.json"
                    dest.write_text(json.dumps(result))
                    print(
                        method, case["case"], rep, round(result["tok_s"], 3), flush=True
                    )
        del adapter
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    run(Path(sys.argv[1]))
