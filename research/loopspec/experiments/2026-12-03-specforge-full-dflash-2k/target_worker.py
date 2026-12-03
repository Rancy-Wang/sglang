"""Isolated full-depth target process. Binary BF16 IPC is local to this host."""
import argparse
from array import array
import json
from pathlib import Path
import socket
import subprocess
import traceback

import numpy as np
import torch


def main():
    from worker_lifecycle import follow_parent_lifetime
    follow_parent_lifetime()
    p = argparse.ArgumentParser()
    p.add_argument('--fd', type=int, required=True)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--taps', type=int, nargs='+', required=True)
    a = p.parse_args()
    control = socket.socket(fileno=a.fd).makefile('rw')
    from sglang.benchmark.one_batch import load_model, _init_process_global_configs
    from sglang.srt.models.raven import RavenForCausalLM
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.runtime_context import publish, SpawnRanks
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import ServerArgs, PortArgs
    RavenForCausalLM.supports_recurrent_execution = False
    opts = ServerArgs(model_path=a.model, trust_remote_code=True, dtype='bfloat16',
                      attention_backend='triton', max_running_requests=1, page_size=1,
                      disable_overlap_schedule=True, disable_radix_cache=True,
                      chunked_prefill_size=-1, disable_cuda_graph=True, context_length=4096,
                      max_total_tokens=4096, mem_fraction_static=.35,
                      json_model_override_args=json.dumps({'recurrent_init_mode':'position','mean_recurrence':32}),
                      random_seed=0)
    ports = PortArgs.init_new(opts)
    publish(opts, role='scheduler', ranks=SpawnRanks(world_rank=0, gpu_id=0))
    _init_process_global_configs()
    bench, _ = load_model(opts, ports, 0, 0)
    model = bench.torch_runner.model
    model.set_dflash_layers_to_capture(a.taps)
    control.write(json.dumps({'ready':True, 'pid':__import__('os').getpid(),
                              'torch':torch.__version__, 'model':a.model,
                              'taps':a.taps, 'source_sha':subprocess.check_output(
                                  ['git','rev-parse','HEAD'], text=True).strip()})+'\n')
    control.flush()
    for line in control:
        request = json.loads(line)
        if request.get('close'):
            break
        try:
            ids_batch = request['input_ids']
            maximum = request['padded_length']
            result = np.lib.format.open_memmap(a.directory/'features.npy', mode='w+', dtype=np.uint16,
                                               shape=(len(ids_batch), maximum, len(a.taps)*model.config.hidden_size))
            result[:] = 0
            for b, ids in enumerate(ids_batch):
                if not 0 < len(ids) <= maximum <= 4096:
                    raise ValueError('Invalid target sequence length')
                bench.clear()
                req = Req(rid=f'train-{b}', origin_input_text='', origin_input_ids=array('q', ids),
                          sampling_params=SamplingParams(temperature=0, max_new_tokens=1))
                req.full_untruncated_fill_ids = req.origin_input_ids
                req.logprob_start_len = -1
                req.extend_end = len(ids)
                logits = bench.extend([req])[1]
                features = [model.dflash_features[i] for i in a.taps]
                value = torch.cat(features, dim=-1).detach().cpu().contiguous()
                assert value.dtype == torch.bfloat16 and torch.isfinite(value).all()
                result[b, :len(ids)] = value.view(torch.uint16).numpy()
                if request.get('diagnostic'):
                    assert len(ids_batch) == 1
                    with torch.no_grad():
                        embedding = model.get_input_embeddings()(torch.tensor(ids,device='cuda'))
                        embedding = embedding * model.get_dflash_noise_embedding_scale()
                        head_probe = torch.arange(model.config.hidden_size, device='cuda').float().sin().to(torch.bfloat16)[None]
                        head_projection = torch.nn.functional.linear(head_probe, model.lm_head.weight)
                    torch.save({'ids':ids, 'taps':a.taps, 'features':[f.cpu() for f in features],
                                'logits':logits[0].detach().cpu(), 'embedding':embedding.cpu(),
                                'head_sample':model.lm_head.weight[:64].detach().cpu(),
                                'head_probe':head_probe.cpu(), 'head_projection':head_projection.cpu()}, a.directory/'diagnostic.pt')
            result.flush()
            del result
            control.write(json.dumps({'ok':True})+'\n')
        except Exception:
            control.write(json.dumps({'ok':False, 'error':traceback.format_exc()})+'\n')
        control.flush()


if __name__ == '__main__':
    main()
