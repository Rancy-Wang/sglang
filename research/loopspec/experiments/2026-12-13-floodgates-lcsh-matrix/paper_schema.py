"""Stage 2 only. The engine revision and both original evidence trees are immutable."""

OURO14 = "Ouro-1.4B-Thinking"
WEIGHT = "b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2"
SEGMENT = "ouro14-dflash2-" + WEIGHT[:12]
V1_LABEL = f"v1 1 epoch 13961 steps sha256={WEIGHT}"
BASE_METHODS = ("ar", "loopspec", "lcs", "fg-fixed", "fg-cost")
METHODS = ("dflash2", "lcsh-dflash2")
POINTS = 720


def split_group(job):
    return job["stage"] == "main" and job["model"] == OURO14


def base_spec(job):
    """Preserve the original binding, job.json, inputs and result digest."""
    if split_group(job):
        return dict(job, methods=list(BASE_METHODS))
    return job
