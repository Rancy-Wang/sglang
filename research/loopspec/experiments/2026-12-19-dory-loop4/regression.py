"""Tiny HTTP probes for the three existing recurrent target families."""

import os
import sys
import time
from pathlib import Path

from devices import command, inventory, lease, preflight
from serve import METHODS, bench, save


def main(index, model):
    from prompts import MODELS, STOPS, render, tokenizer
    from sampling_guard import protect

    if model not in (MODELS[0], MODELS[2], MODELS[3]):
        raise ValueError(model)
    repo = command("git", "rev-parse", "HEAD")
    base = Path(os.environ["ROOT"]) / repo / "regression" / model / str(time.time_ns())
    print(base, flush=True)
    device = inventory(index)
    uuid = device["uuid"]
    tok = tokenizer(model)
    row = render(tok, model, ["How many days are in a week?"])
    save(base / "input.json", row)
    ids = [row["input_ids"]]
    job = {"model": model, "stage": "main", "batch": 1, "sampling": False, "uuid": uuid}
    answers = {}
    for method in METHODS:
        if answers:
            time.sleep(3)
        folder = base / method
        folder.mkdir()
        observed = preflight(folder, index, bench.paired_port(index))
        assert observed["uuid"] == uuid and observed["revision"] == repo
        with (
            lease(Path(os.environ["ROOT"]) / "locks" / uuid),
            protect(folder, uuid, index) as guard,
        ):
            assert inventory(index)["uuid"] == uuid
            os.environ["CUDA_VISIBLE_DEVICES"] = uuid
            try:
                with bench.server(
                    folder,
                    job,
                    method,
                    1024,
                    len(ids[0]),
                    guard=guard,
                    paired_index=index,
                ) as run:
                    result = run(ids, 8, set(STOPS[model]))
                    bench.validate(result, ids, set(STOPS[model]), 8)
                    save(folder / "measured.json", result)
                    guard.record(folder / "measured.json")
                    guard.finish()
                    answers[method] = result["output_ids"]
                    print(model, method, answers[method], flush=True)
            finally:
                os.environ["CUDA_VISIBLE_DEVICES"] = ""
    assert all(answer == answers["ar"] for answer in answers.values()), answers
    save(base / "passed.json", {"revision": repo, "device": device, "outputs": answers})
    print("PASS", model, flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
