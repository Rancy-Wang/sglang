"""Bounded, same-host BF16 feature transport for independent target GPUs.

Each trainer has at most one current and one prefetched batch. Requests are
atomic files in a private /dev/shm directory; producers atomically claim rows.
Results are consumed in submitted order regardless of producer completion.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
import uuid


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + uuid.uuid4().hex)
    temporary.write_text(json.dumps(value) + '\n')
    os.replace(temporary, path)


def wait_file(path, root, timeout=1800):
    deadline = time.monotonic() + timeout
    path, root = Path(path), Path(root)
    while not path.exists():
        errors = list(root.glob('fatal-*.json'))
        if errors:
            raise RuntimeError(errors[0].read_text())
        if (root/'STOP').exists():
            raise RuntimeError('Feature producer pool stopped')
        if time.monotonic() > deadline:
            raise TimeoutError(f'Waiting for feature artifact {path}')
        time.sleep(.01)


class PoolTargetEngine:
    def __init__(self, root, rank, taps):
        self.root, self.rank = Path(root), rank
        info = json.loads((self.root/'pool.json').read_text())
        if info['taps'] != list(taps):
            raise ValueError('Producer/trainer capture contract differs')
        for i in range(info['producers']):
            wait_file(self.root/f'ready-{i}.json', self.root)
        self.provenance = json.loads((self.root/'ready-0.json').read_text())
        self.provenance = dict(self.provenance, topology='disaggregated',
                               producers=info['producers'], transport='BF16 local shared-memory files')
        self.proc = True
        self.last_diagnostic = None

    def generate_dflash_data(self, input_ids, attention_mask, loss_mask, diagnostic=False):
        import torch
        from specforge.inference.target_engine.dflash_target_model import DFlashTargetOutput
        rows = []
        for ids, attention in zip(input_ids.cpu(), attention_mask.cpu()):
            n = int(attention.sum())
            if n < 1 or not bool((attention[:n] == 1).all()) or bool(attention[n:].any()):
                raise ValueError('Expected nonempty right-padded input')
            token = f'{time.time_ns():020d}-{self.rank}-{uuid.uuid4().hex}'
            request = {'id':token, 'input_ids':ids[:n].tolist(), 'diagnostic':diagnostic}
            atomic_json(self.root/(token+'.job'), request)
            rows.append((token, n))
        features = []
        for token, n in rows:
            ready = self.root/(token+'.ready')
            wait_file(ready, self.root)
            reply = json.loads(ready.read_text())
            if reply.get('id') != token or not reply.get('ok'):
                raise RuntimeError(f'Producer failed: {reply}')
            result = torch.load(self.root/(token+'.pt'), map_location='cpu', weights_only=True)
            hidden = result['features']
            if hidden.dtype != torch.bfloat16 or hidden.shape[:2] != (1,n):
                raise ValueError('Corrupted feature response shape/dtype')
            features.append(hidden[0])
            if diagnostic:
                self.last_diagnostic = result['diagnostic']
            (self.root/(token+'.pt')).unlink()
            ready.unlink()
        hidden = torch.zeros((len(rows), input_ids.shape[1], features[0].shape[-1]), dtype=torch.bfloat16)
        for i, value in enumerate(features):
            hidden[i,:len(value)] = value
        return DFlashTargetOutput(hidden.to(input_ids.device), input_ids, attention_mask, loss_mask)

    def diagnostic(self):
        return self.last_diagnostic

    def close(self):
        # The controller, not an individual trainer, owns the shared producers.
        pass


class FeaturePrefetch:
    """One-batch lookahead; only CPU tensors and the pool client enter a thread."""
    def __init__(self, batches, engine):
        self.batches, self.engine = iter(batches), engine
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.future = None

    def _fetch(self, item):
        index, batch = item
        ids, attention, mask = batch
        features = self.engine.generate_dflash_data(ids, attention, mask).hidden_states
        return index, batch, features

    def __iter__(self):
        try:
            item = next(self.batches, None)
            if item is None:
                return
            self.future = self.executor.submit(self._fetch, item)
            while self.future is not None:
                current = self.future.result()
                item = next(self.batches, None)
                self.future = self.executor.submit(self._fetch, item) if item is not None else None
                yield current
        finally:
            self.close()

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


def worker():
    import traceback
    import signal
    import torch
    from native_target import RavenDFlashTargetEngine, InklingDFlashTargetEngine
    from worker_lifecycle import follow_parent_lifetime
    follow_parent_lifetime()
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--worker', type=int, required=True)
    p.add_argument('--gpu', required=True)
    p.add_argument('--kind', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--target-python', required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--log', type=Path, required=True)
    a = p.parse_args()
    def interrupted(signum, frame):
        raise SystemExit(f'Producer received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    engine = None
    try:
        info = json.loads((a.root/'pool.json').read_text())
        engine_type = InklingDFlashTargetEngine if a.kind == 'inkling' else RavenDFlashTargetEngine
        engine = engine_type(a.model, a.target_python, a.gpu, a.log, a.repo)
        engine.set_capture_layers(info['taps'])
        atomic_json(a.root/f'ready-{a.worker}.json', engine.provenance)
        while not (a.root/'STOP').exists():
            claimed = None
            for path in sorted(a.root.glob('*.job')):
                claimed = path.with_suffix(f'.working-{a.worker}')
                try:
                    path.rename(claimed)
                    break
                except FileNotFoundError:
                    claimed = None
            if claimed is None:
                time.sleep(.01)
                continue
            request = json.loads(claimed.read_text())
            token = request['id']
            try:
                ids = torch.tensor([request['input_ids']], dtype=torch.long)
                ones = torch.ones_like(ids)
                output = engine.generate_dflash_data(ids, ones, ones, diagnostic=request['diagnostic'])
                result = {'features':output.hidden_states.cpu()}
                if request['diagnostic']:
                    result['diagnostic'] = engine.diagnostic()
                temporary = a.root/(token+'.partial')
                torch.save(result, temporary)
                os.replace(temporary, a.root/(token+'.pt'))
                atomic_json(a.root/(token+'.ready'), {'ok':True,'id':token,'worker':a.worker})
                del output, result
            except Exception:
                atomic_json(a.root/(token+'.ready'), {'ok':False,'id':token,'error':traceback.format_exc()})
                raise
            finally:
                claimed.unlink(missing_ok=True)
    except BaseException:
        atomic_json(a.root/f'fatal-{a.worker}.json', {'worker':a.worker,'error':traceback.format_exc()})
        raise
    finally:
        if engine is not None:
            engine.close()


if __name__ == '__main__':
    worker()
