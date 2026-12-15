"""Multi-GPU sharded on-policy <think> generation via SGLang native server."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from common import ROOT, get_spec, require_environment, save


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def http_json(url: str, route: str, payload=None, timeout: int = 1800):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(url + route, data=data, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_server_ready(url: str, proc: subprocess.Popen, log_path: Path, timeout: int = 600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'SGLang server exited {proc.returncode}; inspect {log_path}')
        try:
            with urlopen(url + '/health', timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f'SGLang server timed out waiting for /health ({log_path})')


def generate_one(url: str, row: dict, sampling_params: dict) -> dict:
    t0 = time.perf_counter()
    res = http_json(
        url,
        '/generate',
        {
            'rid': f"onpolicy-{row['prompt_id']}",
            'input_ids': row['prompt_ids'],
            'sampling_params': sampling_params,
            'return_output_ids': True,
        },
        timeout=1800,
    )
    meta = res.get('meta_info', {})
    output_ids = res.get('output_ids') or []
    return {
        'prompt_id': row['prompt_id'],
        'domain': row['domain'],
        'source': row['source'],
        'user_key': row['user_key'],
        'prompt_ids': row['prompt_ids'],
        'output_ids': output_ids,
        'completion_tokens': len(output_ids),
        'finish_reason': (meta.get('finish_reason') or {}).get('type', 'unknown'),
        'elapsed_s': round(time.perf_counter() - t0, 4),
    }


def worker_shard(
    model_key: str,
    gpu: str,
    shard_id: int,
    num_shards: int,
    input_path: Path,
    output_path: Path,
    log_path: Path,
    status_path: Path,
    *,
    limit: int | None,
    concurrency: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    mem_fraction_static: float,
    resume: bool,
):
    spec = get_spec(model_key)
    with input_path.open(encoding='utf-8') as handle:
        all_rows = [json.loads(line) for line in handle if line.strip()]
    if limit is not None:
        all_rows = all_rows[:limit]
    rows = [r for idx, r in enumerate(all_rows) if idx % num_shards == shard_id]

    done_ids = set()
    if resume and output_path.exists():
        with output_path.open(encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    done_ids.add(json.loads(line)['prompt_id'])
        rows = [r for r in rows if r['prompt_id'] not in done_ids]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        save(status_path, {'shard_id': shard_id, 'gpu': gpu, 'done': len(done_ids), 'remaining': 0, 'complete': True})
        return

    port = free_port()
    url = f'http://127.0.0.1:{port}'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    for k in list(env):
        if k in {'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'}:
            env.pop(k)

    cmd = [
        sys.executable, '-m', 'sglang.launch_server',
        '--model-path', spec['target'],
        '--trust-remote-code',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--tp-size', '1',
        '--dtype', 'bfloat16',
        '--context-length', '8192',
        '--max-running-requests', str(max(128, concurrency + 16)),
        '--mem-fraction-static', str(mem_fraction_static),
        '--chunked-prefill-size', '8192',
        '--attention-backend', 'triton',
        '--ouro-decode-profile', 'optimized',
        '--triton-attention-num-kv-splits', '8',
        '--cuda-graph-backend-decode', 'full',
        '--cuda-graph-bs-decode', '1', '2', '4', '8', '16', '32', '64', '128',
        '--cuda-graph-backend-prefill', 'disabled',
        '--return-output-ids',
        '--random-seed', str(42 + shard_id),
    ]
    sampling_params = {
        'temperature': temperature,
        'top_p': top_p,
        'max_new_tokens': max_new_tokens,
        'stop_token_ids': [2],
        'ignore_eos': False,
        'no_stop_trim': True,
    }
    t_start = time.perf_counter()
    completed = 0
    total_tokens = 0
    with log_path.open('w') as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=os.environ['D2_REPO'])
        try:
            wait_server_ready(url, proc, log_path)
            mode = 'a' if (resume and output_path.exists()) else 'w'
            with output_path.open(mode) as out_f, ThreadPoolExecutor(max_workers=concurrency) as pool:
                it = iter(rows)
                inflight = {}
                for _ in range(min(concurrency, len(rows))):
                    r = next(it, None)
                    if r is not None:
                        inflight[pool.submit(generate_one, url, r, sampling_params)] = r['prompt_id']
                while inflight:
                    done_futs, _ = wait(inflight, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        inflight.pop(fut)
                        rec = fut.result()
                        out_f.write(json.dumps(rec) + '\n')
                        completed += 1
                        total_tokens += rec['completion_tokens']
                        nxt = next(it, None)
                        if nxt is not None:
                            inflight[pool.submit(generate_one, url, nxt, sampling_params)] = nxt['prompt_id']
                    if completed % 100 == 0 or not inflight:
                        out_f.flush()
                        elapsed = max(1e-6, time.perf_counter() - t_start)
                        save(status_path, {
                            'shard_id': shard_id,
                            'gpu': gpu,
                            'completed_this_run': completed,
                            'total_done': completed + len(done_ids),
                            'target_rows': len(rows) + len(done_ids),
                            'total_tokens': total_tokens,
                            'rows_per_second': round(completed / elapsed, 3),
                            'tok_per_second': round(total_tokens / elapsed, 2),
                            'elapsed_seconds': round(elapsed, 2),
                            'complete': not inflight,
                        })
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def main():
    require_environment()
    p = argparse.ArgumentParser()
    p.add_argument('--model-key', required=True, choices=['ouro-2.6b', 'ouro-1.4b'])
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--gpus', required=True, help='Comma-separated local GPU indices for this host')
    p.add_argument('--node-shard-offset', type=int, default=0)
    p.add_argument('--total-shards', type=int, required=True)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--concurrency', type=int, default=64)
    p.add_argument('--max-new-tokens', type=int, default=3072)
    p.add_argument('--temperature', type=float, default=0.6)
    p.add_argument('--top-p', type=float, default=0.95)
    p.add_argument('--mem-fraction-static', type=float, default=0.80)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--child-shard', type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument('--child-gpu', type=str, default=None, help=argparse.SUPPRESS)
    a = p.parse_args()

    if a.child_shard is not None:
        worker_shard(
            a.model_key,
            a.child_gpu,
            a.child_shard,
            a.total_shards,
            a.input,
            a.output_dir / f'shard_{a.child_shard:02d}.jsonl',
            a.output_dir / f'server_shard_{a.child_shard:02d}.log',
            a.output_dir / f'status_shard_{a.child_shard:02d}.json',
            limit=a.limit,
            concurrency=a.concurrency,
            max_new_tokens=a.max_new_tokens,
            temperature=a.temperature,
            top_p=a.top_p,
            mem_fraction_static=a.mem_fraction_static,
            resume=a.resume,
        )
        return

    a.output_dir.mkdir(parents=True, exist_ok=True)
    gpus = [g.strip() for g in a.gpus.split(',') if g.strip()]
    procs = []
    for idx, gpu in enumerate(gpus):
        shard_id = a.node_shard_offset + idx
        cmd = [
            sys.executable, '-u', __file__,
            '--model-key', a.model_key,
            '--input', str(a.input),
            '--output-dir', str(a.output_dir),
            '--gpus', gpu,
            '--node-shard-offset', str(a.node_shard_offset),
            '--total-shards', str(a.total_shards),
            '--concurrency', str(a.concurrency),
            '--max-new-tokens', str(a.max_new_tokens),
            '--temperature', str(a.temperature),
            '--top-p', str(a.top_p),
            '--mem-fraction-static', str(a.mem_fraction_static),
            '--child-shard', str(shard_id),
            '--child-gpu', gpu,
        ]
        if a.limit is not None:
            cmd += ['--limit', str(a.limit)]
        if a.resume:
            cmd.append('--resume')
        procs.append((shard_id, subprocess.Popen(cmd)))

    failed = []
    for shard_id, proc in procs:
        rc = proc.wait()
        if rc != 0:
            failed.append((shard_id, rc))
    if failed:
        raise SystemExit(f'Shard generation failed: {failed}')


if __name__ == '__main__':
    main()
