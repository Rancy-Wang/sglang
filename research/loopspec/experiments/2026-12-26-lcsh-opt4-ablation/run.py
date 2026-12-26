"""HumanEval TP1 worker. One immutable model/mode/batch group per GPU."""

import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_EXCEPTION
from contextlib import contextmanager
import psutil

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "2026-12-26-paper-motivation-figs"
sys.path.insert(0, str(FIG))
from queue_opt import REPO, VERSIONS, RETRY, gpu_env
from dispatch import census, HOST
from collect_d import bench, inputs

ROOT = Path(os.environ["JOB_DIR"])
INDEX = os.environ["GPU_INDEX"]
GPU = os.environ.get("OPT4_GPU_UUID") or os.environ["CUDA_VISIBLE_DEVICES"]
SAVE = bench.save


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def admit(port, folder):
    other = ROOT.parent / ("a12.json" if HOST == "a13" else "a13.json")
    for _ in range(3):
        remote = json.loads(other.read_bytes())
        live = census()
        if (
            abs(time.time() - remote["ts"]) < 10
            and remote.get("sha") == os.environ["EXPECTED_SHA"]
            and live["free"].get(INDEX) == GPU
            and int(live["mem"].splitlines()[1].split()[-1]) > 32000
        ):
            for next_port in range(port, port + 10):
                try:
                    with socket.socket() as sock:
                        sock.bind(("127.0.0.1", next_port))
                except OSError:
                    continue
                SAVE(
                    folder / "admit.json",
                    dict(local=live, remote=remote, port=next_port),
                )
                return next_port
        time.sleep(3)
    raise BlockingIOError("Lost exclusive GPU or peer inventory")


def cli(key, target, draft, version, b, port):
    hybrid = version not in ("AR", "LCS")
    if key == "ouro26":
        cmd = bench.service_command(
            target.name,
            "lcsh-dflash2" if hybrid else version.lower(),
            port,
            b,
            4096,
            paired_draft=draft if hybrid else None,
        )
        if hybrid:
            cmd[cmd.index("--lcsh-verify-width") + 1] = "7" if version == "V3" else "8"
    else:
        os.environ.update(M=str(target), PAPER=str(ROOT))
        sys.path.insert(0, str(HERE.parent / "2026-12-19-dory-loop4"))
        import serve

        cmd = serve.cli("ar" if hybrid else version.lower(), port, b, 4096, 65536)
        if hybrid:
            cmd += [
                "--speculative-algorithm",
                "LCSH",
                "--lcs-draft-variant",
                "dflash2",
                "--lcsh-verify-width",
                "7" if version == "V3" else "8",
                "--speculative-draft-model-path",
                str(draft),
            ]
    assert cmd[cmd.index("--model-path") + 1] == str(target)
    return cmd


def exclusive(proc):
    if proc.poll() is not None:
        raise RuntimeError(("server exited", proc.returncode))
    raw = subprocess.check_output(
        ["nvidia-smi", "-i", GPU, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    )
    for pid in raw.split():
        try:
            if os.getsid(int(pid)) != proc.pid and not any(
                p.pid == proc.pid for p in psutil.Process(int(pid)).parents()
            ):
                raise BlockingIOError(
                    f"External GPU client pid={pid} on {GPU}. Discard this batch."
                )
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue


@contextmanager
def service(key, meta, version, b, port, mode, folder, gate):
    target = Path(meta["path"])
    draft = target.parent / (
        target.name.removesuffix("-BF16") + "-DFlash2-onpolicy100k"
    )
    folder.mkdir(exist_ok=True)
    draft_sha = sha(draft / "model.safetensors")
    port = admit(port + 10 * VERSIONS.index(version), folder)
    cmd = cli(key, target, draft, version, b, port)
    toggled = str(int(version in ("V1", "V2", "V3")))
    flags = dict(
        SGLANG_LCSH_P0_PIVOT=toggled,
        SGLANG_LCSH_SPLIT_APPEND=toggled,
        SGLANG_LCSH_R9_G4=str(int(version == "V2")),
        SGLANG_LCSH_COUNTERS="1",
        SGLANG_LCS_PRECAPTURE_SAMPLING=str(int(mode == "sampling")),
        SGLANG_LCS_CYCLE_PROFILE="0",
        SGLANG_LCS_TRACE_LOGITS=str(int(gate and version != "AR")),
        SGLANG_LOOPSPEC_AR_AUDIT=str(folder / "ar-top.jsonl")
        if gate and version == "AR"
        else "",
        SGLANG_DFLASH_EAGER_DRAFT_SAMPLER="0",
        SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE="1",
        SGLANG_LCS_VALIDATE_AR="1" if gate else "0",
        SGLANG_LOOPSPEC_NUCLEUS_AUDIT=str(folder / "nucleus.jsonl") if gate else "",
    )
    SAVE(
        folder / "launch.json",
        dict(
            cmd=cmd,
            env=flags,
            sha=os.environ["EXPECTED_SHA"],
            driver_sha=os.environ.get("OPT4_DRIVER_SHA", os.environ["EXPECTED_SHA"]),
            model=key,
            version=version,
            mode=mode,
            b=b,
            uuid=GPU,
            host=HOST,
            draft=str(draft),
            draft_sha=draft_sha,
        ),
    )
    log = folder / "server.log"
    url = f"http://127.0.0.1:{port}"
    born = time.time()
    with log.open("w") as out:
        proc = subprocess.Popen(
            cmd,
            env=gpu_env(GPU, **flags),
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        SAVE(folder / "pid.json", dict(pid=proc.pid))
        try:
            for _ in range(500):
                exclusive(proc)
                try:
                    with bench.http(url, "/health", timeout=3) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(2)
            else:
                raise TimeoutError("service startup")
            print(time.ctime(), version, "ready", flush=True)
            yield proc, url, log
        finally:
            # During startup the launcher can exit before its spawned scheduler.
            # All signals are scoped to this Popen's new, private session.
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3 if sys.exc_info()[0] else 25)
                except subprocess.TimeoutExpired:
                    if proc.poll() is None and os.getsid(proc.pid) == proc.pid:
                        os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=15)
            reaped = []
            for child in psutil.process_iter(["uids", "status"]):
                try:
                    if (
                        child.info["uids"].real != os.getuid()
                        or child.info["status"] == "zombie"
                    ):
                        continue
                    if (
                        os.getsid(child.pid) == proc.pid
                        and child.create_time() >= born - 1
                    ):
                        child.terminate()
                        reaped.append(child)
                except (OSError, psutil.Error):
                    continue
            _, alive = psutil.wait_procs(reaped, timeout=3)
            for child in alive:
                try:
                    if child.is_running() and os.getsid(child.pid) == proc.pid:
                        child.kill()
                except (OSError, psutil.Error):
                    continue
            SAVE(
                folder / "server_exit.json",
                dict(
                    returncode=proc.returncode,
                    session=proc.pid,
                    reaped=[p.pid for p in reaped],
                ),
            )


def measure(server, ids, stops, version, sampling, limit, audit=False, trace=False):
    proc, url, log = server
    exclusive(proc)
    opts = bench.params(sampling, limit, stops)
    offset = log.stat().st_size
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        futures = [
            pool.submit(bench.stream, url, x, opts, nucleus=audit, audit=trace)
            for x in ids
        ]
        try:
            while wait(futures, timeout=2, return_when=FIRST_EXCEPTION).not_done:
                exclusive(proc)
                for f in futures:
                    if f.done():
                        f.result()
            rows = [f.result() for f in futures]
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise
    exclusive(proc)
    method = version.lower() if version in ("AR", "LCS") else "lcsh-dflash2"
    for _ in range(101):
        with log.open("rb") as f:
            f.seek(offset)
            text = f.read().decode(errors="replace")
        try:
            stats = bench.counts(method, rows, text)
            break
        except LookupError:
            time.sleep(0.02)
    else:
        raise ValueError("Incomplete worker counters")
    row = bench.http_metrics(rows, len(ids), method, stats, stops)
    bench.validate(row, ids, stops, limit)
    row.pop("raw")
    if trace:
        row["rids"] = [r["rid"] for r in rows]
    row.update(
        num_retractions=sum(r["meta"]["num_retractions"] for r in rows),
        ids=ids,
        params=opts,
        version=version,
        lane_seconds=sum(r["events"][-1][0] - r["events"][0][0] for r in rows),
    )
    assert row["num_retractions"] == 0
    if len(ids) > 1 and min(map(len, row["output_ids"])) >= 32:
        assert row["live_B_seconds"] > 0
    if version != "AR":
        counters = {
            d["rid"]: d
            for d in map(json.loads, re.findall(r"LCS_COUNTERS (\{[^\n]+\})", text))
        }
        stats = [counters[r["rid"]] for r in rows if len(r["output_ids"]) > 1]
        cycles = sum(x["cycles"] for x in stats)
        assert cycles == row["active_row_cycles"]
        row.update(graph_hits=sum(x["captured"] for x in stats), graph_total=cycles)
        if version != "LCS":
            widths = [sum(x["widths"][i] for x in stats) for i in range(4)]
            assert sum(widths) == cycles
            row.update(p1_resets=sum(x["p1_resets"] for x in stats), widths=widths)
        if audit:
            n = sum(map(int, re.findall(r"LCS_NUCLEUS_EXACT \S+ (\d+)", text)))
            assert n == row["decode_tokens"] and n > 0, (n, row["decode_tokens"])
            row["nucleus_exact"] = n
    else:
        graph = re.findall(r"Decode batch[^\n]+cuda graph: (True|False)", text)
        row.update(graph_hits=graph.count("True"), graph_total=len(graph))
    return row


def diffs(ar, row):
    assert ar["ids"] == row["ids"] and ar["params"] == row["params"]
    mismatches = []
    for i, (x, y) in enumerate(zip(ar["output_ids"], row["output_ids"], strict=True)):
        if x != y or ar["stop_reasons"][i] != row["stop_reasons"][i]:
            k = next(
                (j for j, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y))
            )
            mismatches.append(
                dict(
                    lane=i,
                    first=k,
                    expected=x[k : k + 1],
                    got=y[k : k + 1],
                    lengths=[len(x), len(y)],
                )
            )
    return mismatches


def witness(reference, greedy, reference_dir, folder, differences):
    """Only compare logits at the first diverging position, with equal prefix."""
    for err in differences:
        lane, k = err["lane"], err["first"]
        assert reference["output_ids"][lane][:k] == greedy["output_ids"][lane][:k]
        rid = reference["rids"][lane]
        ar = []
        for line in (reference_dir / "AR/ar-top.jsonl").read_text().splitlines():
            ids, winners, tops, values = json.loads(line)
            if rid in ids:
                i = ids.index(rid)
                ar.append((winners[i], list(zip(tops[i], values[i], strict=True))))
        tokens = reference["output_ids"][lane]
        if [t for t, _ in ar] == tokens:
            offset = 0
        elif [t for t, _ in ar] == tokens[1:]:
            offset = 1
        else:
            offset = None
        if offset is not None and offset <= k < len(tokens):
            err["ar_top"] = ar[k - offset][1]
        if folder.name == "AR":
            continue
        for line in (folder / "server.log").read_text(errors="ignore").splitlines():
            if "LCS_TARGET {" not in line:
                continue
            t = json.loads(line.split("LCS_TARGET ", 1)[1])
            if t["rid"] != greedy["rids"][lane]:
                continue
            idx = k - 1 - t["generated"]
            if 0 <= idx < t["count"]:
                err["target_top"] = list(
                    zip(t["top_ids"][idx], t["top_values"][idx], strict=True)
                )
                err["cycle_offset"] = idx
                err["position"] = t["position"]
                break
    return differences


def main(key, mode, b, port):
    import sglang

    assert Path(sglang.__file__).resolve().is_relative_to(REPO / "python")
    assert (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        == os.environ["EXPECTED_SHA"]
    )
    print(sys.executable, sglang.__file__, HOST, GPU, flush=True)
    if mode == "cuda":
        admit(port, ROOT)
        proc = subprocess.Popen(
            [sys.executable, "-u", str(HERE / "cuda_gate.py")],
            env=gpu_env(GPU),
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    if proc.poll() is None:
                        exclusive(proc)
            if proc.returncode:
                raise RuntimeError(("cuda gate", proc.returncode))
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)
        SAVE(
            ROOT / "pass.json",
            dict(sha=os.environ["EXPECTED_SHA"], uuid=GPU, mode=mode),
        )
        return
    ids, meta = inputs(key, "HumanEval")
    stops = set(meta["stop_token_ids"])
    gate = mode.startswith("check")
    assert meta["depth"] == 4 and len(ids) == 164
    SAVE(ROOT / "inputs.json", dict(meta=meta, ids=ids))
    reference_dir = ROOT.parent / f"opt-{key}-checkAR-8"
    if gate:
        versions = (mode.removeprefix("check"),)
        assert versions[0] in VERSIONS
        if versions[0] != "AR":
            for dep in (reference_dir, ROOT.parent / "opt-both-cuda-1"):
                assert (
                    json.loads((dep / "pass.json").read_bytes())["sha"]
                    == os.environ["EXPECTED_SHA"]
                )
    else:
        versions = VERSIONS
        passed = json.loads(
            (ROOT.parent / f"opt-{key}-gate-8" / "checked.json").read_bytes()
        )
        assert passed["sha"] == os.environ["EXPECTED_SHA"]
        assert all(passed["verdicts"][v]["sampling"] == "passed" for v in VERSIONS)
        if mode == "greedy":
            print("Full token and stop diagnostics", passed["verdicts"], flush=True)
    for version in versions:
        folder = ROOT / version
        if not gate and all(
            (folder / f"batch-{start:03}.json").exists()
            for start in range(0, len(ids), b)
        ):
            continue
        with service(key, meta, version, b, port, mode, folder, gate) as server:
            if gate:
                greedy = measure(server, ids[:b], stops, version, False, 32, trace=True)
                SAVE(folder / "greedy.json", greedy)
                if version == "AR":
                    reference = measure(
                        server, ids[:b], stops, version, False, 32, trace=True
                    )
                else:
                    reference = json.loads(
                        (reference_dir / "AR/greedy.json").read_bytes()
                    )
                err = diffs(reference, greedy)
                SAVE(
                    folder / "diff.json",
                    witness(reference, greedy, reference_dir, folder, err),
                )
                sampling = measure(
                    server, ids[:1], stops, version, True, 64, audit=True
                )
                events = [
                    json.loads(line)
                    for line in (folder / "nucleus.jsonl").read_text().splitlines()
                ]
                assert len(events) == sampling["decode_tokens"] > 0
                assert all(
                    r["support"] >= 1 and r["rid"].startswith("nucleus-")
                    for r in events
                )
                SAVE(folder / "sampling.json", sampling)
                print(
                    version,
                    "greedy mismatches",
                    len(err),
                    "exact",
                    sampling.get("nucleus_exact"),
                    flush=True,
                )
                continue
            sampling = mode == "sampling"
            warm = measure(server, ids[:b], stops, version, sampling, 32)
            SAVE(folder / "warmup.json", warm)
            for start in range(0, len(ids), b):
                if (folder / f"batch-{start:03}.json").exists():
                    continue
                row = measure(
                    server, ids[start : start + b], stops, version, sampling, 2048
                )
                name = f"batch-{start:03}.json"
                if version != "AR" and not sampling:
                    ar = json.loads((ROOT / "AR" / name).read_bytes())
                    row["diffs"] = diffs(ar, row)
                SAVE(folder / name, row)
                print(
                    time.ctime(),
                    version,
                    start,
                    row["whole_decode_tok_s"],
                    len(row.get("diffs", [])),
                    flush=True,
                )
    result = dict(sha=os.environ["EXPECTED_SHA"], uuid=GPU, mode=mode)
    if gate:
        if err:
            if version == "AR":
                raise ValueError(("AR repeatability mismatch", err))
            assert sampling["nucleus_exact"] == sampling["decode_tokens"] > 0
            SAVE(
                ROOT / "different.json",
                dict(
                    **result,
                    nucleus_exact=sampling["nucleus_exact"],
                    greedy_differences=err,
                ),
            )
            raise SystemExit(2)
    elif mode == "greedy":
        if any(passed["verdicts"][v]["greedy"] != "passed" for v in VERSIONS) or any(
            json.loads(p.read_bytes()).get("diffs")
            for p in ROOT.glob("*/batch-???.json")
        ):
            SAVE(ROOT / "different.json", result)
            raise SystemExit(2)
    SAVE(ROOT / "pass.json", result)


if __name__ == "__main__":
    key, mode, b, port = sys.argv[1:]
    try:
        main(key, mode, int(b), int(port))
    except BlockingIOError as exc:
        if not str(exc).startswith(("External GPU client", "Lost exclusive GPU")):
            raise
        print(time.ctime(), exc, flush=True)
        sys.exit(RETRY)
