"""Instrument only host-side replay counts around the official batch API."""

import json
import sys
from pathlib import Path

import loopcache
import loopcache.batching as engine
import torch


def main(path):
    spec = json.loads(path.read_text())
    assert Path(loopcache.__file__).resolve().parent == Path(spec["repo"]) / "loopcache"
    assert torch.cuda.device_count() == 1
    model = engine.load_batch_model(
        spec["model"].lower(),
        spec["path"],
        devices=["cuda:0"],
        batch_size=spec["batch"],
        dtype=torch.bfloat16,
    )
    assert model.total_depth == 32
    original = engine.capture
    counts = []

    def observe(model, decoder):
        graph = original(model, decoder)

        class Replay:
            def replay(self):
                counts.append(1)
                graph.replay()

        return Replay()

    engine.capture = observe
    for method in (1, 2):
        for limit in (32, spec["limit"]):
            counts.clear()
            result = engine.generate_batch(
                model,
                spec["ids"],
                limit,
                method=method,
                profile="tuned",
                eos_ids=(),
                seed=0,
                prefill_chunk=512,
            )
            assert (
                result["cuda_graph"]
                and result["decode_tokens"] == (limit - 1) * spec["batch"]
            )
            result.update(
                steps=len(counts) * (32 if method == 2 else 1),
                tok_s=result["decode_tokens"] / result["decode_seconds"],
                input_hash=spec["input_hash"],
            )
            print(method, limit, result["steps"], result["tok_s"], flush=True)
            with (path.parent / f"m{method}-{limit}.json").open("x") as f:
                json.dump(result, f)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
