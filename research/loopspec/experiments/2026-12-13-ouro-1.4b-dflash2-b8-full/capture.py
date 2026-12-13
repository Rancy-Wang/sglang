"""Bounded per-rank capture IPC, BF16 bit-preserving host-local shared memory."""
import atexit
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import numpy as np
import torch
from common import TARGET, require_environment


class Capture:
    def __init__(self, gpu, log_path, max_length=8192):
        require_environment()
        self.directory = tempfile.TemporaryDirectory(prefix='ouro14b-dflash2-', dir='/dev/shm')
        self.proc = None
        self.control = None
        self.log = None
        self.socket = None
        atexit.register(self.close)
        parent, child = socket.socketpair()
        parent.settimeout(1800)
        self.socket = parent
        self.control = parent.makefile('rw')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
        for key in list(env):
            if key in {
                'RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE',
                'MASTER_ADDR', 'MASTER_PORT', 'GROUP_RANK', 'ROLE_RANK', 'ROLE_WORLD_SIZE',
            } or key.startswith('TORCHELASTIC_'):
                env.pop(key)
        env['SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE'] = 'file://' + self.directory.name + '/rendezvous'
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        self.log = Path(log_path).open('w')
        try:
            self.proc = subprocess.Popen(
                [sys.executable, '-u', str(Path(__file__).with_name('capture_worker.py')),
                 '--fd', str(child.fileno()), '--directory', self.directory.name,
                 '--model', TARGET, '--max-length', str(max_length)],
                env=env,
                pass_fds=(child.fileno(),),
                stdout=self.log,
                stderr=subprocess.STDOUT,
                cwd=os.environ['D2_REPO'],
            )
            child.close()
            self.provenance = self.read()
            if not self.provenance.get('ready'):
                raise RuntimeError(self.provenance)
        except BaseException:
            child.close()
            self.close()
            raise

    def read(self):
        line = self.control.readline()
        if not line:
            raise RuntimeError('Capture exited; inspect capture log')
        return json.loads(line)

    def __call__(self, batch, diagnostic=False):
        ids = batch['input_ids']
        mask = batch['attention_mask']
        rows = []
        for row, m in zip(ids, mask):
            n = int(m.sum())
            assert bool((m[:n] == 1).all()) and not bool(m[n:].any())
            rows.append(row[:n].tolist())
        self.control.write(json.dumps({
            'input_ids': rows,
            'padded_length': ids.shape[1],
            'diagnostic': diagnostic,
        }) + '\n')
        self.control.flush()
        response = self.read()
        if not response.get('ok'):
            raise RuntimeError(response)
        values = np.load(Path(self.directory.name) / 'features.npy', mmap_mode='r').copy()
        result = torch.from_numpy(values).view(torch.bfloat16)
        (Path(self.directory.name) / 'features.npy').unlink()
        return result

    def diagnostic(self):
        return torch.load(Path(self.directory.name) / 'diagnostic.pt', map_location='cpu', weights_only=True)

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.poll() is None:
                    try:
                        self.control.write('{"close":true}\n')
                        self.control.flush()
                    except (OSError, ValueError):
                        pass
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
            self.proc = None
        for obj in [self.control, self.socket, self.log]:
            if obj:
                try:
                    obj.close()
                except (OSError, ValueError):
                    pass
        self.control = self.socket = self.log = None
        self.directory.cleanup()
