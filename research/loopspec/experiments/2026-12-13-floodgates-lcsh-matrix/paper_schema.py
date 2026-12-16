"""Stage 2 only. The engine revision and both original evidence trees are immutable."""

OURO14 = "Ouro-1.4B-Thinking"
WEIGHT = "b0425e9305dcb921112d8fd8390f65a3f240c6baae26bc1ac456bc5a269b9ce2"
SEGMENT = "ouro14-dflash2-" + WEIGHT[:12]
V1_LABEL = f"v1 1 epoch 13961 steps sha256={WEIGHT}"
BASE_METHODS = ("ar", "loopspec", "lcs", "fg-fixed", "fg-cost")
METHODS = ("dflash2", "lcsh-dflash2")
POINTS = 720

# Independent comparisons never replace the original seven-method groups.
OURO26 = "Ouro-2.6B-Thinking"
V2_WEIGHT = "a93330778835c7962924a322a62b5f57e3a8fc0d513c5d31e4f027b9a2ca5a6c"
V1_26_WEIGHT = "82de99a05300009e2c8c4d2d75de1cc57d633c81d04b3c74028304b7db44d49e"
V2_SEGMENT = "ouro26-dflash2-" + V2_WEIGHT[:12]
V2_METHOD = "lcsh-dflash2"


def split_group(job):
    return job["stage"] == "main" and job["model"] == OURO14


def base_spec(job):
    """Preserve the original binding, job.json, inputs and result digest."""
    if split_group(job):
        return dict(job, methods=list(BASE_METHODS))
    return job
