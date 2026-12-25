"""Pinned official M1/M2 at the same physical card and input as the service gate."""

import argparse
import sys

from protocol3 import (
    BASE,
    BENCH,
    HERE,
    LOG,
    MODELS,
    card,
    cases,
    command,
    d,
    legacy,
    m,
    manifest,
    require,
    workspace,
)


def baseline(a):
    sha = workspace()
    model = MODELS[a.model]
    require(
        model in (m.HUG, m.RAVEN)
        and a.b in (1, 2, 4, 8, 16)
        and not (a.b == 16 and model == m.HUG),
        "official protocol",
    )
    ids = cases(model, a.b, "speed")[f"b{a.b}"]
    folder = LOG / a.tag / f"{a.model}-{a.b}"
    ref = d.OFFICIAL
    require(
        command("git", "-C", str(ref), "rev-parse", "HEAD") == d.REF_SHA
        and not command("git", "-C", str(ref), "diff", "HEAD", "--name-only"),
        "reference checkout",
    )
    hf = m.HOME / "experiments/loopspec/2026-12-03-lcs-opt-and-6method-2k/profile_r3"
    config = folder / "spec.json"
    gpu = card(a.index)
    with legacy.reservation(BASE, gpu):
        m.once(
            config,
            {
                "driver_sha": sha,
                "repo": str(ref),
                "official_sha": d.REF_SHA,
                "model": model,
                "path": manifest()["models"][model]["path"],
                "batch": a.b,
                "limit": a.limit,
                "ids": ids,
                "input_hash": m.digest(ids),
                "card": gpu,
            },
        )
        env = {
            "PYTHONPATH": f"{ref}:{hf}/hf457-kernels:{hf}/hf457",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        with m.devices.supervised(
            folder / "server",
            a.index,
            BENCH.paired_port(a.index),
            [sys.executable, "-u", str(HERE / "upstream.py"), str(config)],
            extra_env=env,
        ) as (proc, guard, pre):
            require(
                pre["uuid"] == gpu["uuid"] and proc.wait(timeout=10800) == 0,
                "official failure",
            )
            guard.ready()
            for f in folder.glob("m*.json"):
                guard.record(f)
            guard.finish()
        m.once(folder / "pass.json", gpu)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("index", type=int)
    p.add_argument("model")
    p.add_argument("b", type=int)
    p.add_argument("limit", type=int)
    baseline(p.parse_args())
