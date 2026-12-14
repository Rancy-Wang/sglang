"""CPU/tokenizer, target 5-tap parity, official export, and SGLang DFlash2 serving gates."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
import torch
from common import (
    DATA_DIR,
    FIXTURE_PATH,
    FIXTURE_SHA,
    PHYSICAL_LAYERS,
    ROOT,
    TAPS,
    TARGET,
    TOKENIZER_JSON_SHA,
    make_draft,
    make_objective,
    require_environment,
    save,
    sha,
)


def verify_tokenizer_parity():
    from transformers import AutoTokenizer
    target_path = Path(TARGET)
    assert (target_path / 'tokenizer.json').is_file(), f'Missing {target_path}/tokenizer.json'
    tok_sha = sha(target_path / 'tokenizer.json')
    assert tok_sha == TOKENIZER_JSON_SHA, (tok_sha, TOKENIZER_JSON_SHA)
    tok = AutoTokenizer.from_pretrained(TARGET, trust_remote_code=True)
    assert tok.decode([16]) == '<empty_output>', repr(tok.decode([16]))
    manifest = json.loads((DATA_DIR / 'manifest.json').read_text())
    ids = tok.apply_chat_template(
        [{'role': 'user', 'content': 'Compute 2 + 2.'}],
        tokenize=True,
        enable_thinking=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    assert ids == manifest['thinking_prompt_ids'], (ids, manifest['thinking_prompt_ids'])
    cfg = json.loads((target_path / 'config.json').read_text())
    assert cfg['num_hidden_layers'] == PHYSICAL_LAYERS and cfg['total_ut_steps'] == 4, cfg
    return {
        'tokenizer_json_sha256': tok_sha,
        'thinking_prompt_ids_exact': True,
        'mask_token_16': tok.decode([16]),
        'num_hidden_layers': cfg['num_hidden_layers'],
        'total_ut_steps': cfg['total_ut_steps'],
    }


def load_first_fixture_prompt(length=2048):
    assert sha(FIXTURE_PATH) == FIXTURE_SHA
    data = json.loads(Path(FIXTURE_PATH).read_text())
    inp = data['input_ids']
    seqs = inp[str(length)] if isinstance(inp, dict) else inp
    seq = seqs[0] if isinstance(seqs[0], list) else seqs
    assert len(seq) >= length
    return seq[:length]


def wait_server(port, proc, timeout=240):
    deadline = time.monotonic() + timeout
    url = f'http://127.0.0.1:{port}/health'
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f'SGLang server exited early with code {proc.returncode}')
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1.0)
    raise TimeoutError(f'Timed out waiting for SGLang server on port {port}')


def query_generate(port, prompt_ids, gen_len=16):
    req = urllib.request.Request(
        f'http://127.0.0.1:{port}/generate',
        data=json.dumps({
            'input_ids': prompt_ids,
            'sampling_params': {'temperature': 0.0, 'max_new_tokens': gen_len, 'ignore_eos': True},
        }).encode(),
        headers={'Content-Type': 'application/json'},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode())


def run_serving_check(gpu, draft_dir, output_dir, port=31987, gen_len=16):
    prompt_ids = load_first_fixture_prompt(2048)
    outputs = {}
    for method in ('ar', 'dflash2'):
        cmd = [
            os.environ['D2_PYTHON'], '-m', 'sglang.launch_server',
            '--model-path', TARGET, '--trust-remote-code',
            '--host', '127.0.0.1', '--port', str(port),
            '--tp-size', '1', '--dtype', 'bfloat16',
            '--context-length', '4096', '--max-running-requests', '4',
            '--mem-fraction-static', '0.85', '--disable-radix-cache',
            '--page-size', '1', '--chunked-prefill-size', '8192',
            '--attention-backend', 'triton', '--sampling-backend', 'pytorch',
            '--disable-overlap-schedule', '--return-output-ids',
            '--random-seed', '0',
            '--cuda-graph-backend-decode', 'full', '--cuda-graph-bs-decode', '1',
            '--cuda-graph-backend-prefill', 'disabled',
            '--ouro-decode-profile', 'optimized', '--triton-attention-num-kv-splits', '8',
        ]
        if method == 'dflash2':
            cmd += [
                '--speculative-algorithm', 'DFLASH',
                '--speculative-draft-model-path', str(draft_dir),
                '--speculative-dflash-block-size', '8',
            ]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        log_f = (output_dir / f'serving-{method}.log').open('w')
        proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, cwd=os.environ['D2_REPO'])
        try:
            wait_server(port, proc)
            res = query_generate(port, prompt_ids, gen_len=gen_len)
            outputs[method] = res
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            log_f.close()
    ar_ids = outputs['ar']['output_ids']
    df_ids = outputs['dflash2']['output_ids']
    ar_finish = outputs['ar']['meta_info']['finish_reason']
    df_finish = outputs['dflash2']['meta_info']['finish_reason']
    assert len(ar_ids) == gen_len and ar_ids == df_ids, (ar_ids, df_ids)
    assert ar_finish == df_finish, (ar_finish, df_finish)
    report = {
        'passed': True,
        'gpu': str(gpu),
        'L': 2048,
        'gen_len': gen_len,
        'draft_dir': str(draft_dir),
        'ar_output_ids': ar_ids,
        'dflash2_output_ids': df_ids,
        'finish_reason': ar_finish,
        'spec_verify_ct': outputs['dflash2']['meta_info'].get('spec_verify_ct'),
    }
    save(output_dir / 'serving.json', report)
    print(json.dumps(report), flush=True)


def main():
    require_environment()
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['cpu', 'target', 'serving', 'nccl'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', default='0')
    p.add_argument('--draft-dir', type=Path)
    p.add_argument('--port', type=int, default=31987)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.mode == 'nccl':
        from datetime import timedelta
        import socket
        import torch.distributed as dist
        local = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local)
        dist.init_process_group('nccl', timeout=timedelta(seconds=180))
        rank, world = dist.get_rank(), dist.get_world_size()
        try:
            x = torch.full((16 * 1024 * 1024,), float(rank + 1), device='cuda')
            for _ in range(3):
                x.fill_(rank + 1)
                dist.all_reduce(x)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                x.fill_(rank + 1)
                dist.all_reduce(x)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            assert bool((x == world * (world + 1) / 2).all())
            report = {
                'passed': True,
                'rank': rank,
                'world_size': world,
                'hostname': socket.gethostname(),
                'gpu': torch.cuda.get_device_name(local),
                'seconds_per_64MiB_allreduce': elapsed / 10,
                'socket_ifname': os.environ.get('NCCL_SOCKET_IFNAME'),
                'hca': os.environ.get('NCCL_IB_HCA'),
                'torch': torch.__version__,
                'nccl_version': list(torch.cuda.nccl.version()) if isinstance(torch.cuda.nccl.version(), (tuple, list)) else torch.cuda.nccl.version(),
            }
            save(a.output / f'nccl-rank{rank}.json', report)
            print(json.dumps(report), flush=True)
            dist.barrier()
        finally:
            dist.destroy_process_group()
        return
    if a.mode == 'cpu':
        from specforge.checkpoint.formats.sglang.converters import dflash2
        from specforge.config.draft.codec import parse_draft
        from specforge.modeling import build_draft_model
        config = parse_draft(json.loads(Path(__file__).with_name('ouro-1.4b-dflash2.json').read_text()), target_config=None)
        model = build_draft_model(config, device='meta', dtype=torch.bfloat16)
        converted = dflash2(config)
        assert converted['architectures'] == ['DFlash2DraftModel']
        assert converted['dflash_config']['block_size'] == 8
        assert converted['dflash_config']['target_layer_ids'] == TAPS
        names = {k: list(v.shape) for k, v in model.state_dict().items()}
        assert any('candidate_selector' in n for n in names)
        assert any('conv' in n for n in names)
        tok_report = verify_tokenizer_parity() if Path(TARGET).exists() else {'skipped': 'missing target'}
        report = {'passed': True, 'serving_config': converted, 'weights': names, 'tokenizer': tok_report}
        save(a.output / 'cpu.json', report)
        print(json.dumps({'passed': True, 'tokenizer': tok_report}), flush=True)
    elif a.mode == 'target':
        from capture import Capture
        from specforge.checkpoint.draft_dir import save_draft
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TARGET, trust_remote_code=True)
        ids = tok.apply_chat_template(
            [{'role': 'user', 'content': 'Compute 2 + 2 and explain briefly.'}],
            tokenize=True, enable_thinking=True, add_generation_prompt=True, return_dict=False,
        )
        batch = {'input_ids': torch.tensor([ids]), 'attention_mask': torch.ones(1, len(ids), dtype=torch.long), 'loss_mask': torch.ones(1, len(ids))}
        capture = Capture(a.gpu, a.output / 'capture.log', max_length=8192)
        try:
            features = capture(batch, diagnostic=True)
            reference = capture.diagnostic()
            repeat = capture(batch)
            exact = torch.equal(features[0], reference['features']) and torch.equal(features, repeat)
            draft = make_draft('cuda', backend='flex_attention')
            with torch.no_grad():
                embedding = draft.embed_tokens(batch['input_ids'].cuda())[0].cpu()
                head = draft.lm_head(reference['probe'].cuda()).cpu()
            assert exact and torch.equal(embedding, reference['embedding']) and torch.equal(head, reference['head_projection'])
            objective = make_objective(draft, anchors=8, chunk=8)
            inputs = {k: v.cuda() for k, v in batch.items()}
            inputs['hidden_states'] = features.cuda()
            torch.manual_seed(42)
            result = objective(inputs, step=0, total_steps=100)
            result.loss.backward()
            assert torch.isfinite(result.loss)
            assert all(torch.isfinite(param.grad).all() for param in draft.parameters() if param.grad is not None)
            save_draft(draft, a.output / 'canonical')
            command = [
                os.environ['D2_PYTHON'], '-m', 'specforge.cli', 'export', '--converter', 'sglang',
                '--checkpoint', str(a.output / 'canonical'), '--target-model', TARGET, '--output-dir', str(a.output / 'serving'),
            ]
            subprocess.run(command, check=True, stdout=(a.output / 'export.log').open('w'), stderr=subprocess.STDOUT)
            serving = json.loads((a.output / 'serving/config.json').read_text())
            assert serving['architectures'] == ['DFlash2DraftModel']
            report = {
                'passed': True, 'transport_exact': exact, 'embedding_exact': True, 'head_exact': True,
                'layer_hook_exact': reference['hook_exact'], 'layer_calls': reference['calls'],
                'capture_logits_unchanged': reference['capture_logits_unchanged'], 'taps': TAPS,
                'physical_layers': PHYSICAL_LAYERS, 'total_ut_steps': 4,
                'input_ids': ids, 'smoke_loss': float(result.loss.detach()), 'export_command': command,
                'artifacts': {str(f.relative_to(a.output)): sha(f) for d in ['canonical', 'serving'] for f in (a.output / d).iterdir() if f.is_file()},
            }
            save(a.output / 'target.json', report)
            print(json.dumps(report), flush=True)
        finally:
            capture.close()
    else:
        draft_dir = a.draft_dir or (ROOT / 'evidence/r1-target/serving')
        run_serving_check(a.gpu, draft_dir, a.output, port=a.port)


if __name__ == '__main__':
    main()
