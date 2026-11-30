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


CANDIDATES = ("consume256", "combined_pv_b16", "scale_vector_b16")
PRELUDES = ("qrope_rawhp_b16",)


def prelude_hashes():
    from prelude_source import source_identity

    hashes = source_identity()
    paths = {"prelude_hooks/sitecustomize.py": HERE / "prelude_hooks/sitecustomize.py"}
    for name in ("srt/models/ouro.py", "srt/layers/attention/triton_backend.py",
                 "srt/layers/radix_attention.py", "srt/layers/attention/loopvq_backend.py",
                 "srt/mem_cache/loopvq_pool.py", "srt/model_executor/forward_context.py"):
        paths[name] = ROOT / "python/sglang" / name
    hashes.update({name: hashlib.sha256(path.read_bytes()).hexdigest()
                   for name, path in paths.items()})
    return hashes


def verify_prelude(logpath, expected, prelude, main_candidate):
    receipts = [json.loads(line.split("VQ3_PRELUDE_HOOK ", 1)[1])
                for line in logpath.read_text(errors="replace").splitlines()
                if "VQ3_PRELUDE_HOOK " in line]
    prepared, selected = {}, set()
    for item in receipts:
        assert item["candidate"] == prelude and item["main_candidate"] == main_candidate
        if item["phase"] == "prepared":
            assert item["source_hashes"] == expected
            assert item["optimized_batches"] == [16]
            assert item["warmup_index_dtype_pairs"] == 4 and item["prepared_before_capture"]
            prepared[item["pid"]] = item["device_index"]
        elif item["phase"] == "selected":
            assert item["batch"] == 16 and item["save_kv_cache"] is False
            if item["capture"]:
                selected.add(item["pid"])
    assert len(prepared) >= 2 and len(set(prepared.values())) >= 2, "Missing dual-TP prelude preparation"
    assert set(prepared) <= selected, "Missing captured B16 prelude selection for a TP process"
    return receipts


def candidate_hashes(candidate):
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown fixed candidate: {candidate}")
    payload = ROOT / "python/sglang/kernels/ops/loopvq"
    paths = {"sitecustomize.py": HERE / "hooks/sitecustomize.py",
             "consume_source.py": HERE / "consume_source.py",
             "topology_source.py": HERE / "topology_source.py",
             "residual_attention_payload_cuda.py": payload / "residual_attention_payload_cuda.py",
             "residual_context.py": payload / "residual_context.py"}
    if candidate in ("combined_pv_b16", "scale_vector_b16"):
        paths.update({name: HERE / name for name in (
            "combined_source.py", "metadata_source.py", "bfround_source.py")})
    if candidate == "scale_vector_b16":
        paths["scale_source.py"] = HERE / "scale_source.py"
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def verify_hook(logpath, expected, candidate):
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown fixed candidate: {candidate}")
    receipts = []
    for line in logpath.read_text(errors="replace").splitlines():
        if "VQ3_FIXED_HOOK " not in line:
            continue
        item = json.loads(line.split("VQ3_FIXED_HOOK ", 1)[1])
        if item.get("phase") == "prepared":
            assert item["candidate"] == candidate, "Candidate hook selection mismatch"
            assert item["physical_threads"] == 256 and item["logical_threads"] == 512
            assert item["policy_capacity"] == 324 and item["actual_capacity"] > 0
            assert item["source_hashes"] == expected, "Candidate hook/source hash mismatch"
            if candidate in ("combined_pv_b16", "scale_vector_b16"):
                if candidate == "combined_pv_b16":
                    assert item["actual_capacity"] == 648
                assert item["optimized_batches"] == [16]
                assert item["qualified_workload"] == "B16/N2048 measured; short-context performance regression observed"
                assert item["fallback"] == "original512"
                assert item["fallback_physical_threads"] == 512
                assert item["fallback_actual_capacity"] == 324
            receipts.append(item)
    assert len({item["pid"] for item in receipts}) >= 2, "Missing candidate preparation receipt for both TP processes"
    return receipts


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
    p.add_argument("--candidate", choices=CANDIDATES)
    p.add_argument("--prelude", choices=PRELUDES)
    p.add_argument("--reference", type=Path, help="Current VQ+ lifecycle output directory")
    p.add_argument("--wide-reference", type=Path, help="Current VQ+ wide-greedy output directory")
    p.add_argument("--wide-greedy", action="store_true")
    a = p.parse_args()
    assert len(a.gpus.split(",")) == 2
    if (a.candidate or a.prelude or a.reference or a.wide_greedy or a.wide_reference) and "vqplus" not in a.arms:
        p.error("Candidate/reference/wide controls require the vqplus arm")
    if a.wide_reference and not a.wide_greedy:
        p.error("--wide-reference requires --wide-greedy")
    for reference in (a.reference, a.wide_reference):
        if reference is not None and not reference.is_dir():
            p.error(f"Reference directory does not exist: {reference}")
    a.out.mkdir(parents=True, exist_ok=False)
    env = serving_env(a.gpus)
    env.pop("VQ3_FIXED_CANDIDATE", None)
    env.pop("VQ3_PRELUDE_CANDIDATE", None)
    check = HERE.parent / "2026-11-26-vqplus-residual/check_serving.py"
    wide_check = HERE.parent / "2026-11-27-residualquant-profile/wide_greedy.py"
    url = f"http://127.0.0.1:{a.port}"
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    all_results = {"source": source, "gpu_pair": a.gpus, "candidate": a.candidate, "prelude": a.prelude,
                   "arms": {}, "passed": False}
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
            arm_env = env.copy()
            selected_candidate = a.candidate if arm == "vqplus" else None
            selected_prelude = a.prelude if arm == "vqplus" else None
            if selected_candidate:
                arm_env["VQ3_FIXED_CANDIDATE"] = selected_candidate
                arm_env["PYTHONPATH"] = os.pathsep.join((str(HERE / "hooks"), str(HERE), env["PYTHONPATH"]))
            if selected_prelude:
                arm_env["VQ3_PRELUDE_CANDIDATE"] = selected_prelude
                arm_env["PYTHONPATH"] = os.pathsep.join((str(HERE / "prelude_hooks"), str(HERE), env["PYTHONPATH"]))
            book = a.residual_book if arm == "vqplus" else a.original_book if arm == "loopvq" else None
            cmd = server_command(a.model, book, arm == "vqplus", a.port, 32768, 1)
            cmd[cmd.index("--max-total-tokens")+1] = "65536"
            cmd[cmd.index("--max-running-requests")+1] = "64"
            i = cmd.index("--cuda-graph-bs-decode") + 1
            j = cmd.index("--cuda-graph-backend-prefill")
            cmd[i:j] = ["1", "2", "4", "8", "16", "32", "64"]
            identity = dict(source=source, command=cmd, model=str(a.model), book=str(book) if book else None,
                            candidate=selected_candidate, candidate_hook_verified=False,
                            prelude=selected_prelude, prelude_hook_verified=False,
                            lifecycle_reference=str(a.reference) if arm == "vqplus" and a.reference else None,
                            wide_reference=str(a.wide_reference) if arm == "vqplus" and a.wide_reference else None,
                            wide_greedy=bool(arm == "vqplus" and a.wide_greedy),
                            gpu=subprocess.check_output(["nvidia-smi", "-i", a.gpus, "--query-gpu=uuid,name,driver_version", "--format=csv,noheader"], text=True))
            if selected_candidate:
                identity["candidate_source_hashes"] = candidate_hashes(selected_candidate)
                identity["candidate_pythonpath"] = arm_env["PYTHONPATH"]
            if selected_prelude:
                identity["prelude_source_hashes"] = prelude_hashes()
            if book:
                identity["book_hashes"] = {name: hashlib.sha256((book/name).read_bytes()).hexdigest() for name in ("codebook.pt", "vq_v_codebook.pt")}
            (work/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
            logpath = work/"server.log"
            with logpath.open("w") as log:
                server = subprocess.Popen(cmd, cwd=ROOT, env=arm_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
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
            if selected_candidate:
                identity["candidate_hook_receipts"] = verify_hook(
                    logpath, identity["candidate_source_hashes"], selected_candidate)
                identity["candidate_hook_verified"] = True
                (work/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
            if selected_prelude:
                identity["prelude_hook_receipts"] = verify_prelude(
                    logpath, identity["prelude_source_hashes"], selected_prelude, selected_candidate)
                identity["prelude_hook_verified"] = True
                (work/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
            common = [sys.executable, str(check), "--url", url, "--model", str(a.model),
                      "--server-log", str(logpath), "--method", arm,
                      "--input-length", str(a.input_length)]
            if arm == "vqplus":
                common += ["--expected-layout", "page-head", "--expected-page-kernel", "cuda"]
            with (work/"client.log").open("w") as log:
                lifecycle = common+["--suite", "lifecycle", "--out", str(work/"lifecycle")]
                if arm == "vqplus" and a.reference:
                    lifecycle += ["--reference", str(a.reference)]
                subprocess.run(lifecycle, env=arm_env, cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
                identity["lifecycle_passed"] = True
                identity["lifecycle_reference_compared"] = bool(arm == "vqplus" and a.reference)
                if arm == "vqplus" and a.wide_greedy:
                    wide = [sys.executable, str(wide_check), "--url", url, "--model", str(a.model),
                            "--out", str(work/"wide-greedy")]
                    if a.wide_reference:
                        wide += ["--reference", str(a.wide_reference)]
                    subprocess.run(wide, env=arm_env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                    identity["wide_greedy_passed"] = True
                    identity["wide_reference_compared"] = bool(a.wide_reference)
                (work/"identity.json").write_text(json.dumps(identity, indent=2)+"\n")
                subprocess.run(common+["--suite", "timing", "--out", str(work/"timing"),
                                       "--batches", *map(str, a.batches), "--output-length", str(a.output_length),
                                       "--repeats", str(a.repeats)], env=arm_env, cwd=ROOT,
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
