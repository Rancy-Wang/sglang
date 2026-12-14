"""Untimed single-request trace of full-depth target distributions."""

import json
import os

import torch

TRACE = os.environ.get("SGLANG_LOOPSPEC_NUCLEUS_AUDIT")


def record(rid, source, logits, retained):
    if not TRACE or not rid.startswith("nucleus-"):
        return
    scores = logits.float().reshape(-1, logits.shape[-1])
    retained = retained.reshape_as(scores)
    values, ids = scores.topk(min(12, scores.shape[-1]), dim=-1)
    triples = torch.stack(
        (values, scores.softmax(-1).gather(-1, ids), retained.gather(-1, ids)), -1
    )
    counts = retained.gt(0).sum(-1)
    with open(TRACE, "a") as stream:
        for tokens, data, support in zip(
            ids.tolist(), triples.tolist(), counts.tolist(), strict=True
        ):
            event = dict(
                rid=rid,
                source=source,
                support=support,
                top=[[token, *row] for token, row in zip(tokens, data, strict=True)],
            )
            stream.write(json.dumps(event, allow_nan=False) + "\n")
