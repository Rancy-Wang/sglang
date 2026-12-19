"""Same-device Dory LCS comparison. Independent CUDA timing and HTTP runs."""

import hashlib
import json
import os
import statistics
import sys
import time
from pathlib import Path

from devices import HOST, command, inventory
from serve import SIZES, M, save, server

OLD_SHA = "c277b2cf17700991ff50928ae9bf16300a6ae39e"
LENGTHS = (31, 834, 1425)
ROOT = Path(os.environ["ROOT"])


def prompts():
    import sglang.srt.utils.hf_transformers.common  # noqa: F401
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(M)
    assert tok.chat_template == (M / "chat_template.jinja").read_text()

    def render(content):
        text = tok.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return tok.encode(text, add_special_tokens=False)

    def story(n):
        return (
            "\n".join(f"Shipment {i} arrived on day {i + 2}." for i in range(n))
            + "\nOn which day did shipment 63 arrive? Give only the number."
        )

    words = [
        "Please",
        "check",
        "the",
        "records",
        "carefully",
        "before",
        "you",
        "give",
        "your",
        "final",
        "answer",
    ]
    medium = next(
        ids
        for end in range(1, len(words) + 1)
        if len(ids := render(story(68) + " " + " ".join(words[:end]))) == 834
    )
    result = [
        render("What is 17 + 25? Return only the number."),
        medium,
        render(story(115)),
    ]
    assert tuple(map(len, result)) == LENGTHS
    return result


def profile(text, bs):
    phases = {}
    for line in text.splitlines():
        if "LCS_GPU_PROFILE " not in line:
            continue
        event = json.loads(line.split("LCS_GPU_PROFILE ", 1)[1])
        if event["active_rows"] == bs == event["batch"]:
            phases.setdefault(event["phase"], []).append(event["ms"])
    if all(k in phases for k in range(4)):
        keys = list(range(4))
        mode = "fixed"
    elif None in phases:
        keys = [None] * 4
        mode = "mixed"
    else:
        raise ValueError(("No full-batch phase timing", bs, list(phases)))

    def med(k, name):
        return statistics.median(x[name] for x in phases[k])

    return {
        "phase_mode": mode,
        "counts": [len(phases[k]) for k in keys],
        "model_ms": sum(med(k, "model") for k in keys),
        "replay_ms": sum(med(k, "replay") for k in keys),
        "verify_commit_ms": med(keys[-1], "verify_commit"),
    }


def run_lane(index, batches):
    assert HOST == "a11" and set(batches) <= set(SIZES)
    new = Path(os.environ["REPO"])
    old = Path(os.environ["OLD"])
    sha = command("git", "rev-parse", "HEAD")
    assert new == Path.cwd() and old != new
    assert command("git", "-C", str(old), "rev-parse", "HEAD") == OLD_SHA
    command(
        "git",
        "diff",
        "--exit-code",
        OLD_SHA,
        sha,
        "--",
        "python/sglang/srt/models/dory.py",
    )
    import sglang

    assert Path(sglang.__file__) == new / "python/sglang/__init__.py"
    uuid = inventory(index)["uuid"]
    folder = ROOT / sha / "ab" / str(index)
    folder.mkdir(parents=True, exist_ok=True)
    ids = prompts()
    cases = [(b, x) for b in batches for x in ids]
    for rev, repo, instrument in (
        (OLD_SHA, old, False),
        (sha, new, False),
        (sha, new, True),
        (OLD_SHA, old, True),
    ):
        key = ("old" if rev == OLD_SHA else "new") + (
            "-profile" if instrument else "-throughput"
        )
        path = folder / key
        if (path / "done.json").exists():
            previous = json.loads((path / "done.json").read_text())
            assert previous["uuid"] == uuid and previous["revision"] == rev
            continue
        if path.exists():
            path.rename(folder / f"{key}-interrupted-{time.time_ns()}")
        os.chdir(repo)
        os.environ.update(
            REPO=str(repo),
            PYTHONPATH=str(repo / "python"),
            SGLANG_LCS_CYCLE_PROFILE=str(int(instrument)),
        )
        info = command(sys.executable, "-c", "import sglang;print(sglang.__file__)")
        assert info == str(repo / "python/sglang/__init__.py"), info
        assert os.environ.get("SGLANG_LCS_R32_Q1_DEBUG", "0") != "1"
        print(key, info, rev, index, uuid, flush=True)
        with server(path, index, "lcs", False, expected=(HOST, uuid, rev)) as (
            run,
            guard,
            env,
        ):
            save(path / "warm.json", run([ids[0]] * max(batches), 32, set()))
            results = []
            for bs, prompt in cases:
                batch = [prompt] * bs
                raw = []
                log = path / "service.log"
                with log.open(errors="replace") as f:
                    f.seek(0, 2)
                    for _ in range(1 if instrument else 3):
                        raw.append(run(batch, 48, set()))
                    stats = profile(f.read(), bs) if instrument else {}
                row = {
                    "b": bs,
                    "length": len(prompt),
                    "input_hash": hashlib.sha256(
                        json.dumps(batch).encode()
                    ).hexdigest(),
                    "prompt": prompt,
                    "measurements": raw,
                    "profile": stats,
                }
                p = path / f"b{bs}-{len(prompt)}.json"
                save(p, row)
                guard.record(p)
                speed = statistics.median(r["whole_decode_tok_s"] for r in raw)
                print(key, bs, len(prompt), round(speed, 3), stats, flush=True)
                results.append(p.name)
            guard.finish()
        save(
            path / "done.json",
            {
                "host": HOST,
                "uuid": uuid,
                "revision": rev,
                "index": index,
                "profile": instrument,
                "source": info,
                "files": results,
                "preflight_pid": env["pid"],
            },
        )
        time.sleep(3)


def aggregate(sha):
    root = ROOT / sha / "ab"
    points = {}
    for done in sorted(root.glob("*/*/done.json")):
        record = json.loads(done.read_text())
        label, mode = done.parent.name.split("-")
        expected = OLD_SHA if label == "old" else sha
        assert (
            label in ("old", "new")
            and record["revision"] == expected
            and record["host"] == "a11"
        )
        exit_data = json.loads((done.parent / "exit.json").read_text())
        assert exit_data["rc"] == 0 and exit_data["contested"] is None
        pre = json.loads((done.parent / "preflight.json").read_text())
        assert all(pre[k] == record[k] for k in ("host", "index", "uuid", "revision"))
        assert record["profile"] == (mode == "profile")
        for name in record["files"]:
            x = json.loads((done.parent / name).read_text())
            b, n = x["b"], x["length"]
            assert (
                n == len(x["prompt"])
                and x["input_hash"]
                == hashlib.sha256(json.dumps([x["prompt"]] * b).encode()).hexdigest()
            )
            pair = points.setdefault(
                (b, n),
                {
                    "b": b,
                    "length": n,
                    "host": record["host"],
                    "index": record["index"],
                    "uuid": record["uuid"],
                    "input_hash": x["input_hash"],
                    "old_sha": OLD_SHA,
                    "new_sha": sha,
                },
            )
            assert (pair["uuid"], pair["index"], pair["input_hash"]) == (
                record["uuid"],
                record["index"],
                x["input_hash"],
            )
            if record["profile"]:
                for k, v in x["profile"].items():
                    assert label + "_" + k not in pair
                    pair[label + "_" + k] = v
            else:
                from report import reduce_rows

                runs = x["measurements"]
                assert len(runs) == 3 and all(
                    r["clock"] == "http-stream" and r["output_tokens"] == 48 * b
                    for r in runs
                )
                assert label + "_tok_s" not in pair
                pair[label + "_tok_s"] = statistics.median(
                    r["whole_decode_tok_s"] for r in runs
                )
                pair.update({label + "_" + k: v for k, v in reduce_rows(runs).items()})
    assert set(points) == {(b, n) for b in SIZES for n in LENGTHS}
    rows = [points[k] for k in sorted(points)]
    for r in rows:
        assert r["old_phase_mode"] == r["new_phase_mode"]
        r["throughput_ratio"] = r["new_tok_s"] / r["old_tok_s"]
        r["verify_ratio"] = r["old_model_ms"] / r["new_model_ms"]
    return {
        "revision": sha,
        "base": OLD_SHA,
        "rows": rows,
        "throughput": statistics.geometric_mean(r["throughput_ratio"] for r in rows),
        "verify": statistics.geometric_mean(r["verify_ratio"] for r in rows),
    }


if __name__ == "__main__":
    if sys.argv[1] == "report":
        sha = command("git", "rev-parse", "HEAD")
        data = aggregate(sha)
        save(ROOT / sha / "ab/summary.json", data)
        print("throughput", data["throughput"], "verify", data["verify"])
        assert min(data["throughput"], data["verify"]) > 1
    else:
        run_lane(int(sys.argv[1]), list(map(int, sys.argv[2:])))
