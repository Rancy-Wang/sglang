"""Withdraw exactly the four alerted attempts from the paused 38ef3afe0 run."""

import argparse
import time

import sampling_queue as q

PAUSE = "Contested run quarantine and interrupt handling check\n"
A13 = "GPU-9fea3133-209f-8ce6-4d9b-b5a323f6318f"
A10 = "GPU-70c9272b-3d2a-e46d-bf9b-411e3f17870c"
ALERTS = {
    "lcs/main__Ouro-2.6B-Thinking__HumanEval__1__sampling/full": (
        A13,
        1797441342351476691,
        2382069,
    ),
    "lcs/main__Raven-Llama-3.2__BBH__1__sampling/full": (
        A13,
        1797441525676626338,
        2405945,
    ),
    "lcs/main__Ouro-1.4B-Thinking__MATH-500__16__sampling/full": (
        A10,
        1797442214034769003,
        1383623,
    ),
    q.V2_SEGMENT + "/main__Ouro-2.6B-Thinking__HumanEval__1__sampling/full": (
        A13,
        1797441111704219583,
        2364778,
    ),
}
HELD = {
    "lcs/main__Huginn-3.5B__HumanEval__1__sampling/full": "GPU-575dd5f1-b403-133c-30e6-0b044cde33d7",
    "lcs/main__Huginn-3.5B__MT-Bench__1__sampling/full": "GPU-e6c98e24-0316-204b-2aa5-a657d5b7a113",
}


def check(condition):
    if not condition:
        raise RuntimeError("Unexpected recovery state")


def paused():
    check(
        q.HOST == "a12"
        and q.BASE.resolve() == q.BASE
        and (q.BASE / "pause").read_text() == PAUSE
    )
    check(not any((q.BASE / "locks").rglob("owner.json")))


def main(apply):
    paused()
    env = q.environment()
    q.require(env)
    dest = q.BASE / "quarantine" / "round53"
    check(not dest.exists())
    tasks = q.tasks()
    moves = []
    evidence = []
    for name in (*ALERTS, *HELD):
        task = tasks[name]
        sub = q.BASE / name
        check(sub.resolve() == sub and q.permitted(task))
        check(q.read(sub / "job.json") == dict(task, env=env, ar_engine=q.SHA))
        check(q.checksum(sub / "cases.json") == task["input_sha256"])
        if name in ALERTS:
            uuid, stamp, client = ALERTS[name]
            marker = sub / task["method"] / f"yield-{stamp}.json"
            check(list(sub.glob("*/yield-*.json")) == [marker])
            rec = q.read(marker)
            check(rec["uuid"] == uuid == task["uuid"] and rec["contested"] == [client])
            path = sub
        else:
            check(task["uuid"] == HELD[name] and not list(sub.glob("*/yield-*.json")))
            check(not (sub / "result.json").exists())
            path = sub / "failure.json"
            check(
                q.read(path)["reason"].endswith(
                    "urllib.error.URLError: <urlopen error [Errno 111] Connection refused>\n"
                )
            )
        rel = path.relative_to(q.BASE)
        moves.append((path, dest / rel))
        evidence.append(
            dict(
                name=str(rel),
                host=task["host"],
                uuid=task["uuid"],
                method=task["method"],
                input_hash=task["input_sha256"],
                hashes={
                    str(p.relative_to(q.BASE)): q.checksum(p)
                    for p in [
                        path,
                        sub / "job.json",
                        sub / "result.json",
                        *sub.glob("*/yield-*.json"),
                    ]
                    if p.is_file()
                },
            )
        )
    check(len(list(q.BASE.glob("*/main*/*/*/yield-*.json"))) == len(ALERTS))
    check(len(list(q.BASE.glob("*/main*/*/failure.json"))) == len(HELD))
    print(
        "Validated", len(ALERTS), "withdrawals and", len(HELD), "interrupted failures"
    )
    if not apply:
        return
    paused()
    dest.mkdir(parents=True)
    q.save(dest / "manifest.json", dict(time=time.time(), sha=q.ENGINE, moves=evidence))
    for f, to in moves:
        paused()
        check(not to.exists())
        to.parent.mkdir(parents=True, exist_ok=True)
        f.rename(to)
        print("Retained", to.relative_to(q.BASE))
    for rec in evidence:
        for p, h in rec["hashes"].items():
            check(q.checksum(dest / p if (dest / p).exists() else q.BASE / p) == h)
    q.save(
        dest / "verified.json",
        dict(time=time.time(), manifest=q.checksum(dest / "manifest.json")),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply", action="store_true")
    main(parser.parse_args().apply)
