"""Paired single-GPU SGLang <think> comparison: AR vs Epoch-1 DFlash2 vs OnPolicy100k DFlash2."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from common import EVAL_DATASETS, ROOT, get_spec, require_environment, save


def free_port() -> int:
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return int(s.getsockname()[1])


def check_gpu_clean(gpu: str) -> str:
    host = socket.gethostname().split('.')[0].lower()
    allowed_mib = 3500 if (host == 'a11' and str(gpu) in {'4', '5', '6', '7'}) else 50
    snap = subprocess.check_output(
        ['nvidia-smi', '-i', str(gpu), '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'],
        text=True,
    ).strip()
    idx, uuid, mib, util = [x.strip() for x in snap.split(',')]
    if int(mib) > allowed_mib:
        raise RuntimeError(f'GPU {idx} busy ({mib} MiB > {allowed_mib} MiB): {snap}')
    apps = subprocess.check_output(
        ['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid,process_name,used_memory', '--format=csv,noheader'],
        text=True,
    ).strip()
    for line in apps.splitlines():
        if not line.strip():
            continue
        pid = line.split(',')[0].strip()
        ps = subprocess.check_output(['ps', '-o', 'user=,args=', '-p', pid], text=True).strip()
        if not (host == 'a11' and ps.startswith('ruoxi07 ') and 'pipeline/retriever.py' in ps):
            raise RuntimeError(f'Foreign compute app on GPU {gpu}: pid={pid} ({ps})')
    return uuid


def load_benchmark_prompts(tok, target_path: str) -> dict[str, list[dict]]:
    import pyarrow.parquet as pq

    def render(turns, history=None):
        msgs = [{'role': 'user', 'content': turns[0]}]
        if history is not None:
            msgs.extend([
                {'role': 'assistant', 'content': tok.decode(history, skip_special_tokens=True)},
                {'role': 'user', 'content': turns[1]},
            ])
        text = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=True, add_generation_prompt=True)
        assert text.endswith('<think>\n')
        ids = tok.encode(text, add_special_tokens=False)
        assert ids[-2:] == [3, 198]
        return ids

    loaded = {}
    for name, (path, key, _) in EVAL_DATASETS.items():
        files = sorted(path.glob('*/test-*.parquet')) if name == 'BBH' else [path]
        items = []
        for f in files:
            if f.suffix == '.jsonl':
                for line in f.read_text().splitlines():
                    if line.strip():
                        val = json.loads(line)[key]
                        items.append(val if isinstance(val, list) else [val])
            else:
                for val in pq.read_table(f, columns=[key]).column(key).to_pylist():
                    items.append([val])
        loaded[name] = items

    suite_7 = []
    for name in ('GSM8K', 'MATH-500', 'AIME25', 'HumanEval', 'MBPP', 'BBH', 'MT-Bench'):
        turns = loaded[name][0]
        suite_7.append({
            'id': f'{name}#0',
            'dataset': name,
            'turns': turns,
            'input_ids': render(turns),
            'is_mt_turn2_capable': (name == 'MT-Bench'),
        })

    suite_48 = []
    for name in ('MATH-500', 'HumanEval', 'GSM8K'):
        for i in range(16):
            turns = loaded[name][i]
            suite_48.append({
                'id': f'{name}#{i}',
                'dataset': name,
                'turns': turns,
                'input_ids': render(turns),
                'is_mt_turn2_capable': False,
            })

    return {'smoke7': suite_7, 'suite48': suite_48}


def wait_ready(url: str, proc: subprocess.Popen, log_path: Path, timeout: int = 600):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'Server exited {proc.returncode}; see {log_path}')
        try:
            with urlopen(url + '/health', timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f'Server readiness timeout: {log_path}')


def stream_request(url: str, rid: str, input_ids: list[int], sampling_params: dict) -> dict:
    payload = json.dumps({
        'rid': rid,
        'input_ids': input_ids,
        'stream': True,
        'sampling_params': sampling_params,
    }).encode()
    t_sent = time.perf_counter()
    events = []
    out = []
    final = None
    req = Request(url + '/generate', data=payload, headers={'Content-Type': 'application/json'})
    with urlopen(req, timeout=1800) as resp:
        for line in resp:
            if not line.startswith(b'data:'):
                continue
            raw = line[5:].strip()
            if raw == b'[DONE]':
                break
            obj = json.loads(raw)
            if 'error' in obj:
                raise RuntimeError(obj)
            final = obj['meta_info']
            n = final['completion_tokens']
            cur = obj.get('output_ids') or []
            out = cur if len(cur) == n else out + cur
            assert len(out) == n
            if n:
                events.append((time.perf_counter(), n))
    t_end = time.perf_counter()
    assert final and events
    t_first = events[0][0]
    decoded = max(0, len(out) - 1)
    decode_s = max(1e-9, t_end - t_first)
    return {
        'rid': rid,
        'output_ids': out,
        'completion_tokens': len(out),
        'decoded_tokens': decoded,
        'finish_reason': (final.get('finish_reason') or {}).get('type', 'unknown'),
        'ttft_s': t_first - t_sent,
        'decode_s': decode_s,
        'e2e_s': t_end - t_sent,
        'spec_verify_ct': int(final.get('spec_verify_ct', 0)),
        'spec_num_correct_drafts': int(final.get('spec_num_correct_drafts', 0)),
        'spec_num_proposed_drafts': int(final.get('spec_num_proposed_drafts', 0)),
        'num_retractions': int(final.get('num_retractions', 0)),
    }


def summarize_records(records: list[dict], method: str) -> dict:
    total_out = sum(r['completion_tokens'] for r in records)
    total_dec = sum(r['decoded_tokens'] for r in records)
    total_decode_s = sum(r['decode_s'] for r in records)
    total_e2e_s = sum(r['e2e_s'] for r in records)
    total_ttft_s = sum(r['ttft_s'] for r in records)
    out = {
        'requests': len(records),
        'output_tokens': total_out,
        'decoded_tokens': total_dec,
        'decode_tok_s': round(total_dec / max(1e-9, total_decode_s), 2),
        'e2e_tok_s': round(total_out / max(1e-9, total_e2e_s), 2),
        'ttft_s_total': round(total_ttft_s, 3),
        'decode_s_total': round(total_decode_s, 3),
        'e2e_s_total': round(total_e2e_s, 3),
        'retractions': sum(r['num_retractions'] for r in records),
    }
    if method != 'ar':
        cycles = sum(r['spec_verify_ct'] for r in records)
        acc = sum(r['spec_num_correct_drafts'] for r in records)
        prop = sum(r['spec_num_proposed_drafts'] for r in records)
        out.update({
            'verify_cycles': cycles,
            'accepted_draft_tokens': acc,
            'proposed_draft_tokens': prop,
            'accept_length': round(total_dec / cycles, 4) if cycles else 0.0,
            'accept_rate_pct': round(100.0 * acc / prop, 2) if prop else 0.0,
        })
    return out


def run_method(model_key: str, method: str, draft_dir: Path | None, gpu: str, suites: dict, tok, log_dir: Path) -> dict:
    spec = get_spec(model_key)
    uuid = check_gpu_clean(gpu)
    port = free_port()
    url = f'http://127.0.0.1:{port}'
    host = socket.gethostname().split('.')[0].lower()
    mem_frac = '0.80' if (host == 'a11' and str(gpu) in {'4', '5', '6', '7'}) else '0.88'

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    cmd = [
        sys.executable, '-m', 'sglang.launch_server',
        '--model-path', spec['target'],
        '--trust-remote-code',
        '--host', '127.0.0.1',
        '--port', str(port),
        '--tp-size', '1',
        '--dtype', 'bfloat16',
        '--context-length', '4096',
        '--max-running-requests', '4',
        '--mem-fraction-static', mem_frac,
        '--disable-radix-cache',
        '--page-size', '1',
        '--chunked-prefill-size', '4096',
        '--attention-backend', 'triton',
        '--sampling-backend', 'pytorch',
        '--disable-overlap-schedule',
        '--return-output-ids',
        '--incremental-streaming-output',
        '--stream-interval', '1',
        '--random-seed', '0',
        '--cuda-graph-backend-decode', 'full',
        '--cuda-graph-bs-decode', '1', '2', '4',
        '--cuda-graph-backend-prefill', 'disabled',
        '--enable-fp32-lm-head',
        '--ouro-decode-profile', 'optimized',
        '--triton-attention-num-kv-splits', '8',
    ]
    if method != 'ar':
        assert draft_dir and (draft_dir / 'config.json').is_file()
        cmd += [
            '--speculative-algorithm', 'DFLASH',
            '--speculative-draft-model-path', str(draft_dir),
            '--speculative-dflash-block-size', '8',
        ]

    log_path = log_dir / f'{model_key}_{method}_server.log'
    results = {'method': method, 'draft_dir': str(draft_dir) if draft_dir else None, 'host': host, 'gpu': gpu, 'gpu_uuid': uuid, 'suites': {}}
    with log_path.open('w') as log_f:
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=os.environ['D2_REPO'])
        try:
            wait_ready(url, proc, log_path)
            # Warmup 2 short requests.
            for w in range(2):
                stream_request(url, f'warmup-{method}-{w}', suites['smoke7'][0]['input_ids'],
                               {'temperature': 0.0, 'top_k': 1, 'max_new_tokens': 32, 'stop_token_ids': [2], 'no_stop_trim': True})

            for suite_name, max_new in (('smoke7', 256), ('suite48', 512)):
                for mode_name, sp in (
                    ('greedy', {'temperature': 0.0, 'top_k': 1, 'top_p': 1.0, 'max_new_tokens': max_new, 'stop_token_ids': [2], 'no_stop_trim': True}),
                    ('sampling', {'temperature': 1.0, 'top_k': -1, 'top_p': 0.7, 'max_new_tokens': max_new, 'stop_token_ids': [2], 'no_stop_trim': True}),
                ):
                    records = []
                    by_dataset = {}
                    for item in suites[suite_name]:
                        rec = stream_request(url, f"{suite_name}-{mode_name}-{item['id']}", item['input_ids'], sp)
                        rec['dataset'] = item['dataset']
                        rec['id'] = item['id']
                        records.append(rec)
                        by_dataset.setdefault(item['dataset'], []).append(rec)
                        if item.get('is_mt_turn2_capable'):
                            msgs = [
                                {'role': 'user', 'content': item['turns'][0]},
                                {'role': 'assistant', 'content': tok.decode(rec['output_ids'], skip_special_tokens=True)},
                                {'role': 'user', 'content': item['turns'][1]},
                            ]
                            text2 = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=True, add_generation_prompt=True)
                            ids2 = tok.encode(text2, add_special_tokens=False)
                            rec2 = stream_request(url, f"{suite_name}-{mode_name}-MT-Bench#0-t2", ids2, sp)
                            rec2['dataset'] = 'MT-Bench'
                            rec2['id'] = 'MT-Bench#0-t2'
                            records.append(rec2)
                            by_dataset.setdefault('MT-Bench', []).append(rec2)

                    summary = summarize_records(records, method)
                    summary['by_dataset'] = {d: summarize_records(rs, method) for d, rs in by_dataset.items()}
                    results['suites'][f'{suite_name}_{mode_name}'] = {'summary': summary, 'records': records}
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return results


def compare_parity(ar_runs: dict, cand_runs: dict) -> dict:
    parity = {}
    for key in ('smoke7_greedy', 'suite48_greedy'):
        ar_by_id = {r['id']: r for r in ar_runs['suites'][key]['records']}
        cand_by_id = {r['id']: r for r in cand_runs['suites'][key]['records']}
        exact = 0
        mismatches = []
        for rid, a in ar_by_id.items():
            b = cand_by_id[rid]
            if a['output_ids'] == b['output_ids'] and a['finish_reason'] == b['finish_reason']:
                exact += 1
            else:
                first_diff = next(
                    (i for i, (x, y) in enumerate(zip(a['output_ids'], b['output_ids'])) if x != y),
                    min(len(a['output_ids']), len(b['output_ids'])),
                )
                mismatches.append({
                    'id': rid,
                    'first_diff_pos': first_diff,
                    'ar_len': len(a['output_ids']),
                    'cand_len': len(b['output_ids']),
                    'ar_stop': a['finish_reason'],
                    'cand_stop': b['finish_reason'],
                })
        parity[key] = {'matched': exact, 'total': len(ar_by_id), 'mismatches': mismatches[:20]}
    return parity


def main():
    require_environment()
    p = argparse.ArgumentParser()
    p.add_argument('--model-key', required=True, choices=['ouro-2.6b', 'ouro-1.4b'])
    p.add_argument('--gpu', required=True)
    p.add_argument('--output', type=Path, default=None)
    a = p.parse_args()

    spec = get_spec(a.model_key)
    out_dir = a.output or (ROOT / 'results' / f'{a.model_key}-compare')
    out_dir.mkdir(parents=True, exist_ok=True)

    from sglang.srt.utils.hf_transformers import get_tokenizer
    tok = get_tokenizer(spec['target'], trust_remote_code=True)
    suites = load_benchmark_prompts(tok, spec['target'])

    runs = {}
    for method, draft in (
        ('ar', None),
        ('dflash2_epoch1', spec['epoch1_model']),
        ('dflash2_onpolicy100k', spec['export_dir']),
    ):
        runs[method] = run_method(a.model_key, method, draft, a.gpu, suites, tok, out_dir)
        save(out_dir / f'{method}.json', runs[method])

    summary = {
        'model_key': a.model_key,
        'model_name': spec['model_name'],
        'gpu': a.gpu,
        'gpu_uuid': runs['ar']['gpu_uuid'],
        'host': runs['ar']['host'],
        'suites': {},
        'greedy_parity': {
            'dflash2_epoch1': compare_parity(runs['ar'], runs['dflash2_epoch1']),
            'dflash2_onpolicy100k': compare_parity(runs['ar'], runs['dflash2_onpolicy100k']),
        },
    }
    for suite_key in ('smoke7_greedy', 'smoke7_sampling', 'suite48_greedy', 'suite48_sampling'):
        ar_s = runs['ar']['suites'][suite_key]['summary']
        e1_s = runs['dflash2_epoch1']['suites'][suite_key]['summary']
        op_s = runs['dflash2_onpolicy100k']['suites'][suite_key]['summary']
        summary['suites'][suite_key] = {
            'ar': ar_s,
            'dflash2_epoch1': {**e1_s, 'speedup_vs_ar': round(e1_s['decode_tok_s'] / max(1e-9, ar_s['decode_tok_s']), 3)},
            'dflash2_onpolicy100k': {
                **op_s,
                'speedup_vs_ar': round(op_s['decode_tok_s'] / max(1e-9, ar_s['decode_tok_s']), 3),
                'accept_length_delta_vs_epoch1': round(op_s['accept_length'] - e1_s['accept_length'], 4),
                'accept_rate_pct_delta_vs_epoch1': round(op_s['accept_rate_pct'] - e1_s['accept_rate_pct'], 2),
                'tok_s_speedup_vs_epoch1': round(op_s['decode_tok_s'] / max(1e-9, e1_s['decode_tok_s']), 3),
            },
        }
    save(out_dir / 'comparison_summary.json', summary)
    print(json.dumps({k: v for k, v in summary.items() if k != 'suites'}, indent=2))
    print('=== SUMMARY TABLE ===')
    for sk, row in summary['suites'].items():
        print(
            sk,
            'AR_tok/s=', row['ar']['decode_tok_s'],
            'E1_tok/s=', row['dflash2_epoch1']['decode_tok_s'], 'E1_len=', row['dflash2_epoch1']['accept_length'], 'E1_rate%=', row['dflash2_epoch1']['accept_rate_pct'],
            'OP_tok/s=', row['dflash2_onpolicy100k']['decode_tok_s'], 'OP_len=', row['dflash2_onpolicy100k']['accept_length'], 'OP_rate%=', row['dflash2_onpolicy100k']['accept_rate_pct'],
        )


if __name__ == '__main__':
    main()
