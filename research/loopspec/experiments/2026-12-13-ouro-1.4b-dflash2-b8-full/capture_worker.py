"""Full R4 Ouro-1.4B-Thinking capture in an isolated SGLang TP1 interpreter."""
import argparse
from array import array
import ctypes
import json
import os
from pathlib import Path
import signal
import socket
import traceback
import numpy as np
import torch
from common import PHYSICAL_LAYERS, TAPS, TOTAL_UT_STEPS, require_environment


def main():
    require_environment()
    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0 or os.getppid() != parent:
        raise RuntimeError('Cannot bind capture lifetime to its own parent')
    p = argparse.ArgumentParser()
    p.add_argument('--fd', type=int, required=True)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--max-length', type=int, default=8192)
    a = p.parse_args()
    sock = socket.socket(fileno=a.fd)
    control = sock.makefile('rw')
    from sglang.benchmark.one_batch import _init_process_global_configs, load_model
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.models.ouro import OuroForCausalLM
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.server_args import PortArgs, ServerArgs
    OuroForCausalLM.supports_recurrent_execution = False
    opts = ServerArgs(
        model_path=a.model,
        trust_remote_code=True,
        dtype='bfloat16',
        attention_backend='triton',
        max_running_requests=1,
        page_size=1,
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        chunked_prefill_size=-1,
        disable_cuda_graph=True,
        context_length=a.max_length + 64,
        max_total_tokens=a.max_length + 64,
        mem_fraction_static=0.25,
        random_seed=0,
    )
    ports = PortArgs.init_new(opts)
    publish(opts, role='scheduler', ranks=SpawnRanks(world_rank=0, gpu_id=0))
    _init_process_global_configs()
    bench, _ = load_model(opts, ports, 0, 0)
    model = bench.torch_runner.model
    assert model.config.total_ut_steps == TOTAL_UT_STEPS and len(model.model.layers) == PHYSICAL_LAYERS
    model.set_dflash_layers_to_capture(TAPS)
    control.write(json.dumps({
        'ready': True,
        'pid': os.getpid(),
        'torch': torch.__version__,
        'R': TOTAL_UT_STEPS,
        'physical_layers': PHYSICAL_LAYERS,
        'taps': TAPS,
    }) + '\n')
    control.flush()

    def run(ids):
        bench.clear()
        req = Req(
            rid='capture',
            origin_input_text='',
            origin_input_ids=array('q', ids),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.full_untruncated_fill_ids = req.origin_input_ids
        req.logprob_start_len = -1
        req.extend_end = len(ids)
        return bench.extend([req])[1].detach().clone()

    with torch.inference_mode():
        for line in control:
            request = json.loads(line)
            if request.get('close'):
                break
            try:
                rows = request['input_ids']
                width = request['padded_length']
                diagnostic = request.get('diagnostic', False)
                assert 0 < width <= a.max_length
                result = np.lib.format.open_memmap(
                    a.directory / 'features.npy',
                    mode='w+',
                    dtype=np.uint16,
                    shape=(len(rows), width, len(TAPS) * 2048),
                )
                result[:] = 0
                for b, ids in enumerate(rows):
                    assert 0 < len(ids) <= width
                    captured = {}
                    calls = {}
                    handles = []

                    def hook(i):
                        def capture(module, args, out):
                            captured[i] = out.detach().clone()
                            calls[i] = calls.get(i, 0) + 1
                        return capture

                    if diagnostic:
                        handles = [model.model.layers[i].register_forward_hook(hook(i)) for i in TAPS]
                    try:
                        logits = run(ids)
                    finally:
                        for h in handles:
                            h.remove()
                    features = [model.model.dflash_features[i].detach().clone() for i in TAPS]
                    value = torch.cat(features, dim=-1).cpu().contiguous()
                    assert value.dtype == torch.bfloat16 and torch.isfinite(value).all()
                    result[b, :len(ids)] = value.view(torch.uint16).numpy()
                    if diagnostic:
                        assert len(rows) == 1 and calls == dict.fromkeys(TAPS, TOTAL_UT_STEPS)
                        assert all(torch.equal(captured[i], f) for i, f in zip(TAPS, features))
                        model.model.dflash_layer_ids = ()
                        try:
                            without = run(ids)
                        finally:
                            model.set_dflash_layers_to_capture(TAPS)
                        assert torch.equal(logits, without), 'Capture changed target logits'
                        probe = torch.arange(2048, device='cuda').float().sin().to(torch.bfloat16)[None]
                        torch.save({
                            'input_ids': ids,
                            'features': value,
                            'hook_exact': True,
                            'calls': calls,
                            'capture_logits_unchanged': True,
                            'logits': logits.cpu(),
                            'embedding': model.model.embed_tokens(torch.tensor(ids, device='cuda')).cpu(),
                            'probe': probe.cpu(),
                            'head_projection': torch.nn.functional.linear(probe, model.lm_head.weight).cpu(),
                        }, a.directory / 'diagnostic.pt')
                result.flush()
                del result
                control.write(json.dumps({'ok': True}) + '\n')
            except Exception:
                control.write(json.dumps({'ok': False, 'error': traceback.format_exc()}) + '\n')
            control.flush()


if __name__ == '__main__':
    main()
