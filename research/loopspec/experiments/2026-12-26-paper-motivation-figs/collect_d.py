"""Two TP1 servers on disjoint, admitted GPUs. Retain per-request cycle evidence."""
import csv
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = Path.home() / "experiments/loopspec"
DATA = Path.home() / "local/lcs/data_for_paper/max2048/d10137c0ea0ea5743f51e4e85d2ecda45e2b0571"
OUT = EXP / HERE.name
LEGACY = HERE.parent / "2026-12-13-floodgates-lcsh-matrix"
os.environ.update(ROOT=str(EXP / LEGACY.name), REPO=str(HERE.parents[3]))
sys.path.insert(0, str(LEGACY))
import bench


def inputs(key, dataset):
    path = DATA / "inputs" / key
    cfg = json.loads((DATA / "manifest.json").read_bytes())
    name = dict(ouro26="Ouro-2.6B-Thinking", dory="NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16",
                raven="Raven-Llama-3.2", huginn="Huginn-3.5B")[key]
    meta = cfg["models"][name]
    target = Path(meta["path"])
    file = path / (dataset + ".json")
    for f, sha in [(file, meta["inputs"][dataset]["sha256"]),
                   (path / "template.json", meta["template_sha256"]),
                   (target / "config.json", meta["config_sha256"]),
                   (target / "tokenizer.json", meta["tokenizer_sha256"])]:
        if hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise ValueError(f)
    rows = json.loads(file.read_bytes())
    assert len(rows) == {"MT-Bench": 80, "HumanEval": 164}[dataset]
    return [r["input_ids"] for r in rows], meta


def collect(kind, port):
    url = f"http://127.0.0.1:{port}"
    ids, meta = inputs("ouro26", "HumanEval")
    stops = meta["stop_token_ids"]
    folder = OUT / kind
    folder.mkdir(exist_ok=True, parents=True)
    log = OUT / (kind + ".log")
    for _ in range(450):
        try:
            with bench.http(url, "/health", timeout=3) as r:
                if r.status == 200:
                    break
        except OSError:
            pass
        time.sleep(2)
    else:
        raise TimeoutError(url)
    for mode in ("greedy", "sampling"):
        params = bench.params(mode == "sampling", 512, stops)
        for start in range(0, len(ids), 16):
            path = folder / f"{mode}-{start:03}.json"
            if not path.exists():
                offset = log.stat().st_size
                with ThreadPoolExecutor(max_workers=16) as pool:
                    rows = list(pool.map(lambda seq: bench.stream(url, seq, params), ids[start:start+16]))
                with log.open("rb") as stream:
                    stream.seek(offset)
                    lines = stream.read().decode(errors="replace").splitlines()
                trace = {}
                for line in lines:
                    if "LCS_TARGET {" in line:
                        item = json.loads(line.split("LCS_TARGET ")[-1])
                        if item["count"] > 0:
                            trace.setdefault(item["rid"], []).append(item["count"])
                for row in rows:
                    row["trace"] = trace.get(row["rid"], [])
                    row["cycles"] = next((int(m.group(1)) for s in lines if
                        (m := re.search("LCS-v2 rid=" + row["rid"] + r" cycles=(\d+)", s))), None)
                bench.save(path, dict(params=params, rows=rows, input_ids=ids[start:start+16]))
            print(path, flush=True)
    summarize(kind)


def summarize(kind):
    # Each bin counts one verified block. Exclude prefill and use the committed
    # count at the EOS/budget boundary. Compare to independent scheduler counts.
    result = []
    for mode in ("greedy", "sampling"):
        requests = 0
        for start in range(0, 164, 16):
            data = json.loads((OUT / kind / f"{mode}-{start:03}.json").read_bytes())
            for j, row in enumerate(data["rows"]):
                meta = row["meta"]
                assert meta["num_retractions"] == 0
                if kind == "LCSH":
                    al = row["trace"]
                    assert len(al) == row["cycles"]
                else:
                    hist = meta["spec_correct_drafts_histogram"]
                    assert sum(hist) == meta["spec_verify_ct"]
                    al = [k+1 for k, n in enumerate(hist) for _ in range(n)]
                    assert sum(al) - len(al) == meta["spec_num_correct_drafts"]
                assert al and min(al) >= 1 and max(al) <= 8
                # The pure verifier may produce extra tokens at a terminal stop.
                # Only use the final partial block when SSE confirms each cycle.
                sse = [n for _, n in row["events"]]
                delta = [b-a for a,b in zip(sse,sse[1:]) if b>a]
                if sum(al) != len(row["output_ids"])-1:
                    assert sse[0] == 1 and len(delta) == len(al)
                    assert sum(al) >= sum(delta) and 1 <= min(delta) <= max(delta) <= 8
                    al = delta
                requests += 1
                for k in range(1, 9):
                    result.append([kind, mode, start+j, 8, k, al.count(k), len(al)])
        assert requests == 164
    with (OUT / f"D_{kind}.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["method","mode","request","width","accept_length","count","cycles"])
        w.writerows(result)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        summarize(sys.argv[1])
    else:
        collect(sys.argv[1], int(sys.argv[2]))
