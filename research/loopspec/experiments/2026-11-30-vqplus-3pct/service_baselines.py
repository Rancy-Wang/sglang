"""Sequential, matched three-arm service baseline using the unchanged evaluator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / "2026-11-27-sglang-accuracy"))
from worker import server_command, serving_env, stop


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--original-book", type=Path, required=True)
    p.add_argument("--residual-book", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpus", required=True)
    p.add_argument("--port", type=int, default=30664)
    p.add_argument("--arms", nargs="+", choices=["vqplus", "loopvq", "bf16"], default=["vqplus", "loopvq", "bf16"])
    p.add_argument("--input-length", type=int, default=2048)
    p.add_argument("--output-length", type=int, default=128)
    p.add_argument("--batches", type=int, nargs="+", default=[16])
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    assert len(a.gpus.split(",")) == 2
    a.out.mkdir(parents=True, exist_ok=False)
    env = serving_env(a.gpus)
    check = HERE.parent / "2026-11-26-vqplus-residual/check_serving.py"
    url = f"http://127.0.0.1:{a.port}"
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    all_results = {"source": source, "gpu_pair": a.gpus, "arms": {}, "passed": False}
    server = None

    def occupied():
        return subprocess.check_output(["nvidia-smi", "-i", a.gpus, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()

    try:
        for arm in a.arms:
            assert not occupied(), "Selected GPU pair is occupied; no process was terminated"
            with socket.socket() as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind(("127.0.0.1", a.port))
            work = a.out / arm
            work.mkdir()
            book = a.residual_book if arm == "vqplus" else a.original_book if arm == "loopvq" else None
            cmd = server_command(a.model, book, arm == "vqplus", a.port, 32768, 1)
            cmd[cmd.index("--max-total-tokens")+1] = "65536"
            cmd[cmd.index("--max-running-requests")+1] = "64"
            i = cmd.index("--cuda-graph-bs-decode") + 1
            j = cmd.index("--cuda-graph-backend-prefill")
            cmd[i:j] = ["1", "2", "4", "8", "16", "32", "64"]
            identity = dict(source=source, command=cmd, model=str(a.model), book=str(book) if book else None,
                            gpu=subprocess.check_output(["nvidia-smi", "-i", a.gpus, "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True))
            if book:
                identity["book_hashes"] = {name: hashlib.sha256((book/name).read_bytes()).hexdigest() for name in ("codebook.pt", "vq_v_codebook.pt")}
            (work/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
            logpath = work/"server.log"
            with logpath.open("w") as log:
                server = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            (work/"server.pid").write_text(str(server.pid)+"\n")
            print(json.dumps(dict(arm=arm, status="starting", pid=server.pid)), flush=True)
            deadline = time.monotonic()+1800
            while time.monotonic() < deadline:
                assert server.poll() is None, f"{arm} server exited {server.returncode}"
                try:
                    with urlopen(url+"/health", timeout=3):
                        break
                except OSError:
                    time.sleep(3)
            else:
                raise TimeoutError("Server startup")
            common = [sys.executable, str(check), "--url", url, "--model", str(a.model),
                      "--server-log", str(logpath), "--method", arm,
                      "--input-length", str(a.input_length)]
            if arm == "vqplus":
                common += ["--expected-layout", "page-head", "--expected-page-kernel", "cuda"]
            with (work/"client.log").open("w") as log:
                subprocess.run(common+["--suite", "lifecycle", "--out", str(work/"lifecycle")], env=env, cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                subprocess.run(common+["--suite", "timing", "--out", str(work/"timing"),
                                       "--batches", *map(str, a.batches), "--output-length", str(a.output_length),
                                       "--repeats", str(a.repeats)], env=env, cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            all_results["arms"][arm] = json.loads((work/"timing/summary.json").read_text())
            (a.out/"summary.json").write_text(json.dumps(all_results, indent=2)+"\n")
            stop(server)
            server = None
            deadline = time.monotonic()+120
            while occupied():
                assert time.monotonic() < deadline, "GPU pair not released after own server stopped"
                time.sleep(2)
            print(json.dumps(dict(arm=arm, status="complete")), flush=True)
        all_results["passed"] = True
        (a.out/"summary.json").write_text(json.dumps(all_results, indent=2)+"\n")
    finally:
        stop(server)


if __name__ == "__main__":
    main()
