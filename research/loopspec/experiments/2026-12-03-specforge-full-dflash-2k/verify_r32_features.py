"""Single-sentence native/HF capture gate; emit errors without hiding BF16 differences."""
import argparse
from array import array
import json
from pathlib import Path
import subprocess
import torch


def error(a, b):
    a, b = a.float(), b.float()
    delta = a - b
    return {'exact': bool(torch.equal(a, b)), 'max_abs': float(delta.abs().max()),
            'rmse': float(delta.square().mean().sqrt()),
            'relative_rmse': float(delta.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--stage', choices=['native', 'hf', 'compare'], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port', type=int, default=29651)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    raw = json.loads((a.model / 'config.json').read_text())
    full = raw['n_layers_in_prelude'] + 32 * raw['n_layers_in_recurrent_block'] + raw['n_layers_in_coda']
    taps = [round(1 + i * (full - 4) / 4) for i in range(5)]
    if a.stage == 'compare':
        x = torch.load(a.output / 'native.pt', weights_only=True, map_location='cpu')
        y = torch.load(a.output / 'hf.pt', weights_only=True, map_location='cpu')
        assert x['ids'] == y['ids'] and x['taps'] == y['taps']
        report = {'taps': taps, 'input_ids': x['ids'], 'features': [error(f, g) for f, g in zip(x['features'], y['features'])],
                  'last_logits': error(x['logits'], y['logits']), 'embedding': error(x['embedding'], y['embedding']),
                  'head_weight': error(x['head_sample'], y['head_sample']),
                  'native_argmax': int(x['logits'].argmax()), 'hf_argmax': int(y['logits'].argmax()),
                  'native_capture_unchanged': x['capture_unchanged']}
        report['cross_framework_exact'] = all(r['exact'] for r in report['features'])
        report['passed'] = report['cross_framework_exact'] and report['embedding']['exact'] and report['head_weight']['exact'] and x['capture_unchanged'] and report['native_argmax'] == report['hf_argmax']
        (a.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))
        return 0 if report['passed'] else 2
    snapshot = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,memory.used', '--format=csv'], text=True)
    (a.output / f'{a.stage}-gpu-before.txt').write_text(snapshot)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(a.model), trust_remote_code=True)
    ids = tok.encode('The capital of France is Paris. Explain why the sky appears blue.', add_special_tokens=True)
    torch.manual_seed(0)
    if a.stage == 'hf':
        from recurrent_target import RavenDFlashTargetEngine
        engine = RavenDFlashTargetEngine.from_pretrained(str(a.model))
        engine.set_capture_layers(taps)
        tensor = torch.tensor([ids], device='cuda')
        with torch.no_grad():
            output = engine.forward_sentence(tensor)
            features = [engine.capture_features[i][0].cpu() for i in taps]
            logits = output.logits[0, -1].cpu()
            embedding = engine.embed_tokens(tensor)[0].cpu()
            head = engine.lm_head.weight[:64].cpu()
        row = {'features': features, 'logits': logits, 'embedding': embedding, 'head_sample': head}
    else:
        from sglang.benchmark.one_batch import load_model, _init_process_global_configs
        from sglang.srt.models.raven import RavenForCausalLM
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.runtime_context import publish, SpawnRanks
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.server_args import ServerArgs, PortArgs
        # Isolate ordinary full-target forward; production graph capture is a later gate.
        RavenForCausalLM.supports_recurrent_execution = False
        opts = ServerArgs(model_path=str(a.model), trust_remote_code=True, dtype='bfloat16',
                          attention_backend='triton', max_running_requests=1, page_size=1,
                          disable_overlap_schedule=True, disable_radix_cache=True,
                          chunked_prefill_size=-1, disable_cuda_graph=True, context_length=4096,
                          max_total_tokens=4096, mem_fraction_static=.6,
                          json_model_override_args=json.dumps({'recurrent_init_mode':'position','mean_recurrence':32}),
                          random_seed=0, port=a.port)
        ports = PortArgs.init_new(opts)
        publish(opts, role='scheduler', ranks=SpawnRanks(world_rank=0, gpu_id=0))
        _init_process_global_configs()
        bench, _ = load_model(opts, ports, 0, 0)
        runner = bench.torch_runner
        model = runner.model
        def run():
            bench.clear()
            req = Req(rid='feature', origin_input_text='', origin_input_ids=array('q', ids),
                      sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
            req.full_untruncated_fill_ids = req.origin_input_ids
            req.logprob_start_len = -1
            req.extend_end = len(ids)
            return bench.extend([req])[1].detach().cpu().clone()[0]
        model.set_dflash_layers_to_capture(taps)
        logits = run()
        features = [model.dflash_features[i].cpu().clone() for i in taps]
        model.dflash_layer_ids = ()
        plain = run()
        with torch.no_grad():
            embedding = model.get_input_embeddings()(torch.tensor(ids, device='cuda'))
            embedding = (embedding * model.get_dflash_noise_embedding_scale()).cpu()
        row = {'features':features, 'logits':logits, 'embedding':embedding,
               'head_sample':model.lm_head.weight[:64].detach().cpu(),
               'capture_unchanged':bool(torch.equal(plain, logits))}
        assert row['capture_unchanged'], 'Capture altered target logits'
    row.update(ids=ids, taps=taps)
    torch.save(row, a.output / f'{a.stage}.pt')
    print(json.dumps({'stage':a.stage,'taps':taps,'tokens':len(ids),'completed':True}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
