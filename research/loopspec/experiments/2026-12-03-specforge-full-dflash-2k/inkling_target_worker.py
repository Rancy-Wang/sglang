"""Read-only adapter to the independently validated 48-visit Inkling engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import traceback

import numpy as np
import torch

ENGINE_DIR = Path('/homes/ruoxi07/experiments/inkling2-lcs-20261203/scripts')
TAPS = [5, 17, 23, 41, 48]


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda:f.read(8<<20), b''):
            h.update(data)
    return h.hexdigest()


def main():
    from worker_lifecycle import follow_parent_lifetime
    follow_parent_lifetime()
    p = argparse.ArgumentParser()
    p.add_argument('--fd', type=int, required=True)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--taps', type=int, nargs='+', required=True)
    a = p.parse_args()
    assert a.taps == TAPS
    control = socket.socket(fileno=a.fd).makefile('rw')
    sys.path.insert(0, str(ENGINE_DIR))
    import inkling2_standalone_engine as eng
    # Force a fresh norm fold from the original model, rather than trusting a
    # potentially stale historical target_io cache.
    weights = eng.load_inkling2_weights(a.model, 'cuda:0', io_path=str(a.directory/'absent-io.pt'))
    old_io = torch.load(ENGINE_DIR.parent/'target_io.pt', map_location='cpu', weights_only=True)
    embedding = weights.embed_w.cpu()
    head = weights.lm_head_w.cpu()
    io_checks = {'embedding_exact':torch.equal(embedding, old_io['embed_tokens']),
                 'head_exact':torch.equal(head, old_io['lm_head'])}
    if not all(io_checks.values()):
        raise RuntimeError(f'Fresh original model I/O differs from validated standalone I/O: {io_checks}')
    torch.save({'embed_tokens':embedding, 'lm_head':head}, a.directory/'target_io.pt')
    del old_io, embedding, head
    control.write(json.dumps({'ready':True, 'pid':os.getpid(), 'model':a.model,
        'torch':torch.__version__, 'taps':TAPS, 'io_checks':io_checks,
        'io_path':str(a.directory/'target_io.pt'), 'engine_path':str(ENGINE_DIR/'inkling2_standalone_engine.py'),
        'engine_sha256':digest(ENGINE_DIR/'inkling2_standalone_engine.py'),
        'model_config_sha256':digest(Path(a.model)/'config.json'),
        'feature_semantics':'visit INPUT at 5/17/23/41; final normalized OUTPUT at 48'})+'\n')
    control.flush()
    for line in control:
        request = json.loads(line)
        if request.get('close'):
            break
        try:
            ids_batch, maximum = request['input_ids'], request['padded_length']
            result = np.lib.format.open_memmap(a.directory/'features.npy', mode='w+',
                dtype=np.uint16, shape=(len(ids_batch), maximum, 5*2304))
            result[:] = 0
            for b, ids in enumerate(ids_batch):
                assert 0 < len(ids) <= maximum <= 4096
                with torch.inference_mode():
                    output = eng.prefill_prompt_with_taps(weights, ids, capture_taps=True)
                features = output['taps_5'].transpose(0, 1).reshape(len(ids), 5*2304).contiguous()
                assert features.dtype == torch.bfloat16 and torch.isfinite(features).all()
                result[b, :len(ids)] = features.view(torch.uint16).numpy()
                if request.get('diagnostic'):
                    assert len(ids_batch) == 1
                    with torch.inference_mode():
                        ids_tensor = torch.tensor(ids, device='cuda')
                        probe = torch.arange(2304, device='cuda').float().sin().to(torch.bfloat16)[None]
                        projection = 30.0*torch.tanh(torch.nn.functional.linear(probe, weights.lm_head_w).float()/30.0)
                        last = output['taps_5'][-1,-1:].cuda()
                        logits = 30.0*torch.tanh(torch.nn.functional.linear(last, weights.lm_head_w).float()/30.0)
                        torch.save({'ids':ids, 'taps':TAPS, 'features':list(output['taps_5']),
                            'embedding':torch.nn.functional.embedding(ids_tensor, weights.embed_w).cpu(),
                            'head_sample':weights.lm_head_w[:64].cpu(), 'head_probe':probe.cpu(),
                            'head_projection':projection.cpu(), 'logits':logits[0].cpu(),
                            'prefill_next_token':output['next_tok']}, a.directory/'diagnostic.pt')
                del output, features
            result.flush(); del result
            control.write('{"ok":true}\n')
        except Exception:
            control.write(json.dumps({'ok':False, 'error':traceback.format_exc()})+'\n')
        control.flush()


if __name__ == '__main__':
    main()
