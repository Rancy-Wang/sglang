"""Serial profiler. All methods on one idle UUID, independent of the formal ledgers."""

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "2026-12-20-paper-main-2k"))
import campaign2k as engine
import matrix2k as m
import measure2k as measure
from matrix2k import read, require
from measure2k import bench

CARDS = {"a12": range(8), "a13": range(1, 8)}
m.devices.VALID = CARDS
SHA = "6dbf9f2b457d942716edd130acd6fb00b0c493fc"
RUNTIME = m.HOME / "repo/sglang-dory-dflash2-lcsh-2k-r3"
BASE = m.PAPER / "max2048" / m.BASE_SHA
FD = BASE.parent / ("dory-dflash2-lcsh-" + SHA)
os.environ.update(ROOT=str(BASE), REPO=str(RUNTIME))
LOG = m.HOME / "experiments/loopspec" / HERE.name
TAGS = {"dory": m.DORY_NAME, "ouro26": m.O26}
HOST = m.HOST
DRIVER = HERE.parents[3]


def git(path, *args):
    return m.devices.command("git", "-C", str(path), *args)


def check():
    require(
        HOST in CARDS and m.devices.command("hostname", "-f") == HOST + ".mit.edu",
        "machine",
    )
    for p in (DRIVER, RUNTIME):
        require(
            git(p, "branch", "--show-current") == "loopspec-test"
            and not git(p, "status", "--porcelain"),
            "checkout",
        )
    require(
        git(RUNTIME, "rev-parse", "HEAD") == SHA and Path.cwd() == RUNTIME, "runtime"
    )
    require(
        m.sha(BASE / "manifest.json") == m.BASE_HASH
        and m.sha(FD / "manifest.json") == m.DORY_HASH,
        "manifests",
    )
    pkg = (
        subprocess.check_output(
            [sys.executable, "-c", "import sglang;print(sglang.__file__)"], text=True
        )
        .strip()
        .splitlines()[-1]
    )
    require(
        Path(pkg).resolve() == RUNTIME / "python/sglang/__init__.py", "runtime package"
    )
    print("source", HOST, pkg, SHA, git(DRIVER, "rev-parse", "HEAD"), flush=True)


def template(model, mode, method, source_b=16):
    home = FD if model == "dory" and method != "lcs" else BASE
    key = f"{model}-{mode}-HumanEval-b{source_b}"
    raw = read(home / "jobs" / key / "full" / method / "raw" / measure.name(0, 0))
    path = Path(raw["service"])
    args = read(path / "command.json")
    options = read(path / "options.json")
    require(
        args[0] == sys.executable
        and "sglang.launch_server" in args
        and path.is_relative_to(home),
        "original service",
    )
    require(
        (
            args[args.index("--speculative-algorithm") + 1]
            if "--speculative-algorithm" in args
            else None
        )
        == measure.ALGO[method],
        "method",
    )
    info = read(home / "manifest.json")["models"][TAGS[model]]
    modeldir = Path(args[args.index("--model-path") + 1])
    require(
        str(modeldir) == info["path"]
        and m.sha(modeldir / "config.json") == info["config_sha256"],
        "model",
    )
    if method in ("lcsh-dflash2", "dflash2"):
        draft = Path(args[args.index("--speculative-draft-model-path") + 1])
        expected = (
            "6f2e9b8cdce5349bfa0a721174798ab6b229770f95f6c03968b05a1ef170a754"
            if model == "dory"
            else m.DRAFTS[m.O26]
        )
        require(
            m.sha(draft / "model.safetensors") == options["draft_sha256"] == expected,
            "draft",
        )
    src = BASE / "inputs" / model / "HumanEval.json"
    require(m.sha(src) == info["inputs"]["HumanEval"]["sha256"], "inputs")
    return path, args, dict(options["env"]), [x["input_ids"] for x in read(src)]


def service(job, card, attempt, source_b=16):
    model, mode, method, kind = job
    source, args, env, bank = template(model, mode, method, source_b)
    if source_b == 1:
        require(
            model == "ouro26"
            and method == "lcsh-dflash2"
            and args[args.index("--lcsh-verify-width") + 1] == "8",
            "B1 supplement",
        )
    port = bench.paired_port(card["index"])
    args[args.index("--port") + 1] = str(port)
    url = f"http://127.0.0.1:{port}"
    env.update(
        SGLANG_LCS_HOST_TIMING="1",
        SGLANG_LCS_CYCLE_PROFILE="1",
        SGLANG_CACHE_DIR=str(LOG / "cache" / card["uuid"]),
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        REPO=str(RUNTIME),
    )
    if method != "ar":
        env.update(
            AUDIT_PROBE=kind,
            PYTHONPATH=str(HERE / "hooks") + ":" + str(RUNTIME / "python"),
        )
    if method in ("lcs", "lcsh-dflash2"):
        require(
            env["SGLANG_LCS_PRECAPTURE_SAMPLING"] == str(int(mode == "sampling")),
            "capture",
        )
    with m.devices.supervised(attempt, card["index"], port, args, extra_env=env) as (
        proc,
        guard,
        pre,
    ):
        require(pre["uuid"] == card["uuid"] and pre["revision"] == SHA, "binding")
        m.once(
            attempt / "origin.json",
            {"source": str(source), "env": env, "job": job, "binding": card},
        )
        log = attempt / "service.log"
        deadline = time.monotonic() + 1400
        while True:
            guard.ready()
            require(
                proc.poll() is None and time.monotonic() < deadline, "server failed"
            )
            if "The server is fired up and ready to roll!" in log.read_text(
                errors="replace"
            ):
                break
            time.sleep(1)
        bench.listener(proc, port)
        with bench.http(url, "/get_server_info", timeout=30) as response:
            import json

            info = json.load(response)
        bench.verify_info(info, args)
        m.once(attempt / "info.json", info)
        with log.open(errors="replace") as stream:
            stream.seek(0, 2)
            for b in (1,) if source_b == 1 else (1, 16):
                for trial in (-1, 0, 1):
                    rows = bank[max(0, trial) * 16 : max(0, trial) * 16 + b]
                    limit = 32 if trial < 0 else 256
                    stream.seek(0, 2)
                    begin = stream.tell()
                    metrics = measure.run_batch(
                        proc,
                        guard,
                        stream,
                        url,
                        rows,
                        method,
                        mode == "sampling",
                        limit,
                        set(),
                    )
                    guard.finish()
                    require(
                        metrics["output_tokens"] == limit * b
                        and not metrics["num_retractions"],
                        "length",
                    )
                    metrics.update(
                        start=begin,
                        end=stream.tell(),
                        trial=trial,
                        batch=b,
                        input_hash=m.digest(rows),
                    )
                    path = attempt / f"{b}-{trial}.json"
                    m.once(path, metrics)
                    guard.record(path)
                    print(
                        "row",
                        job,
                        b,
                        trial,
                        round(metrics["whole_decode_tok_s"], 3),
                        metrics["accept_length"],
                        flush=True,
                    )
        guard.finish()
        if method in ("lcs", "lcsh-dflash2"):
            text = log.read_text(errors="replace")
            require(
                all(
                    x in text
                    for x in (
                        "LCS_GPU_PROFILE",
                        "LCS_HOST",
                        "AUDIT_ROWS",
                        "AUDIT_PLAY",
                        '"core":',
                    )
                ),
                "timing hooks",
            )
            if method == "lcsh-dflash2":
                require('"noise_layers":' in text, "tail hooks")
        if method == "dflash2":
            require("AUDIT_PURE" in log.read_text(errors="replace"), "Pure probes")


def roster():
    for method in ("ar", "lcsh-dflash2", "lcs", "dflash2"):
        for mode in ("sampling", "greedy"):
            for model in TAGS:
                yield model, mode, method, "timed"
    for mode in ("sampling", "greedy"):
        for model in TAGS:
            yield model, mode, "lcsh-dflash2", "detail"


def run(root, card, supplement=False):
    if not supplement and not (root / "tiles.json").exists():
        attempt = root / "micro" / str(time.time_ns())
        port = bench.paired_port(card["index"])
        argv = [
            sys.executable,
            "-u",
            str(HERE / "micro.py"),
            str(attempt / "results.json"),
        ]
        with m.devices.supervised(attempt, card["index"], port, argv) as (
            proc,
            guard,
            pre,
        ):
            require(
                pre["uuid"] == card["uuid"] and pre["revision"] == SHA, "micro binding"
            )
            while proc.poll() is None:
                guard.ready()
                time.sleep(0.5)
            require(proc.returncode == 0, "micro failure")
            guard.record(attempt / "results.json")
            guard.finish()
        m.once(root / "tiles.json", read(attempt / "results.json"))
    jobs = [
        j
        for j in roster()
        if not supplement or (j[0] == "ouro26" and j[2] == "lcsh-dflash2")
    ]
    for job in jobs:
        name = "-".join(job)
        directory = root / name
        if (directory / "ok.json").exists():
            continue
        print("start", time.time(), name, card, flush=True)
        attempt = directory / str(time.time_ns())
        service(job, card, attempt, source_b=1 if supplement else 16)
        end = read(attempt / "exit.json")
        require(end["rc"] == 0 and not end["contested"], "unclean exit")
        m.once(directory / "ok.json", {"path": str(attempt), "job": job})
    m.once(root / "finished.json", {"jobs": jobs, "card": card})


def main(tag):
    check()
    root = LOG / tag
    root.mkdir(exist_ok=True, parents=True)
    binding = root / "binding.json"
    supplement = tag == "ouro26-w8"
    if supplement:
        old = LOG / "session5"
        card = read(old / "binding.json")
        require(
            card["host"] == HOST and card["index"] in CARDS[HOST], "original device"
        )
        require(
            read(old / "finished.json")
            == {"card": card, "jobs": [list(j) for j in roster()]},
            "finish primary first",
        )
        if not binding.exists():
            m.once(binding, card)
        require(read(binding) == card, "cross device")

    while not (root / "finished.json").exists():
        if binding.exists() and read(binding)["host"] != HOST:
            return
        for index in CARDS[HOST]:
            if binding.exists() and read(binding)["index"] != index:
                continue
            try:
                used, util = map(
                    int,
                    m.devices.command(
                        "nvidia-smi",
                        "-i",
                        str(index),
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ).split(","),
                )
                if used > (4 if HOST == "a12" else 32) or util:
                    continue
                c = m.devices.inventory(index)
                card = {k: c[k] for k in ("index", "uuid", "host")}
                with engine.reservation(BASE, card):
                    require(m.devices.inventory(index)["uuid"] == card["uuid"], "GPU")
                    with engine.exclusive(root / "select.lock"):
                        if not binding.exists():
                            m.once(binding, card)
                        if read(binding) != card:
                            return
                    run(root, card, supplement)
                    return
            except (BlockingIOError, InterruptedError) as e:
                print("deferred", str(e)[:200], flush=True)
        time.sleep(6)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
        for model, mode, method, kind in list(roster())[:16]:
            source, argv, env, bank = template(model, mode, method)
            print(model, mode, method, len(bank), source.name, flush=True)
    else:
        main(sys.argv[1])
