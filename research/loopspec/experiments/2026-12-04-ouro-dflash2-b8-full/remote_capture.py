"""A12 actively connects to A10; only raw binary tensors cross IB TCP.

One outstanding request per connection. No cross-node process group or NFS
feature files. Existing host-local Capture owns and cleans its bounded SHM.
"""
import argparse
import hashlib
import hmac
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import time

PREFIX = struct.Struct('!Q')
HEADER = struct.Struct('!4sBQIII32s')
MAX_FRAME = HEADER.size + 2 * 8192 * 10240 * 2
HELLO, TOKENS, FEATURES, CLOSE, ACK, ERROR = range(1, 7)


def receive_exact(sock, count):
    result = bytearray(count)
    view = memoryview(result)
    offset = 0
    while offset < count:
        n = sock.recv_into(view[offset:])
        if n == 0:
            raise EOFError(f'Connection ended after {offset}/{count} bytes')
        offset += n
    return result


def send_frame(sock, kind, seq, shape, payload=b''):
    view = memoryview(payload).cast('B')
    n = HEADER.size + len(view)
    if not HEADER.size <= n <= MAX_FRAME:
        raise ValueError('Frame size outside protocol bounds')
    sock.sendall(PREFIX.pack(n))
    sock.sendall(HEADER.pack(b'ODF2', kind, seq, *shape, hashlib.sha256(view).digest()))
    sock.sendall(view)


def receive_frame(sock):
    n, = PREFIX.unpack(receive_exact(sock, PREFIX.size))
    if not HEADER.size <= n <= MAX_FRAME:
        raise ValueError(f'Invalid frame length {n}')
    magic, kind, seq, b, width, channels, digest = HEADER.unpack(receive_exact(sock, HEADER.size))
    if magic != b'ODF2' or kind not in range(1, 7):
        raise ValueError('Invalid protocol header')
    size = n - HEADER.size
    if kind in (TOKENS, FEATURES):
        if not 1 <= b <= 2 or not 1 <= width <= 8192:
            raise ValueError('Invalid tensor shape')
        expected = (b + b * width) * 4 if kind == TOKENS else b * width * 10240 * 2
        if size != expected or channels != (1 if kind == TOKENS else 10240):
            raise ValueError('Tensor size/shape mismatch')
    elif size > 65536:
        raise ValueError('Control frame too large')
    payload = receive_exact(sock, size)
    if hashlib.sha256(payload).digest() != digest:
        raise ValueError('Frame checksum mismatch')
    return kind, seq, (b, width, channels), payload


def tune(sock, timeout):
    sock.settimeout(timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    for option in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        sock.setsockopt(socket.SOL_SOCKET, option, 8 << 20)


def identity():
    from common import sha
    here = Path(__file__)
    return dict(host=socket.gethostname().split('.')[0], protocol_sha256=sha(here),
                capture_sha256=sha(here.with_name('capture_worker.py')),
                sglang_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=os.environ['D2_REPO'],text=True).strip())


class RemoteCapture:
    """A10 trainer owns the listening side, A12 owns connection initiation."""
    def __init__(self, rank, base_port, token_file, timeout=900):
        self.sock = None; self.seq = 0; self.bytes_received = 0
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.settimeout(timeout)
        try:
            self.listener.bind(('10.0.1.170', base_port + rank)); self.listener.listen(1)
            print(f'capture_listener rank={rank} port={base_port+rank}', flush=True)
            self.sock, peer = self.listener.accept(); tune(self.sock, timeout)
            assert peer[0] == '10.0.1.172', peer
            kind, seq, shape, body = receive_frame(self.sock)
            hello = json.loads(body)
            assert kind == HELLO and seq == 0 and hello['rank'] == rank
            assert hmac.compare_digest(hello.pop('token'), Path(token_file).read_text().strip())
            local = identity()
            assert hello['host'] == 'a12'
            for key in ('protocol_sha256','capture_sha256','sglang_sha'):
                assert hello[key] == local[key], key
            self.provenance = hello
            send_frame(self.sock, ACK, 0, (0,0,0))
            self.listener.close(); self.listener = None
        except BaseException:
            self.close(); raise

    def __call__(self, batch):
        import numpy as np
        import torch
        ids = batch['input_ids'].cpu().numpy().astype('<u4')
        mask = batch['attention_mask'].cpu().numpy()
        lengths = mask.sum(axis=1).astype('<u4')
        assert (mask == (np.arange(ids.shape[1])[None,:] < lengths[:,None])).all()
        body = lengths.tobytes() + ids.tobytes()
        self.seq += 1
        send_frame(self.sock, TOKENS, self.seq, (*ids.shape,1), body)
        kind, seq, shape, payload = receive_frame(self.sock)
        if kind == ERROR:
            raise RuntimeError(payload.decode())
        assert kind == FEATURES and seq == self.seq and shape == (*ids.shape,10240)
        self.bytes_received += len(payload)
        values = np.frombuffer(payload, dtype='<u2').reshape(shape)
        # Keep the bytearray alive through tensor ownership; no mmap or disk.
        return torch.from_numpy(values).view(torch.bfloat16)

    def close(self):
        if self.sock is not None:
            try:
                self.sock.settimeout(20)
                send_frame(self.sock, CLOSE, self.seq, (0,0,0))
                kind, seq, _, _ = receive_frame(self.sock)
                assert kind == ACK and seq == self.seq
            except (OSError, EOFError, ValueError, AssertionError):
                pass
            self.sock.close(); self.sock = None
        if self.listener is not None:
            self.listener.close(); self.listener = None


def worker(a):
    import numpy as np
    import torch
    from capture import Capture
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sock = None
    capture = None
    try:
        deadline = time.monotonic() + a.timeout
        while True:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM); tune(sock, min(5, a.timeout))
            try:
                sock.connect(('10.0.1.170', a.base_port + a.rank)); break
            except (ConnectionRefusedError, ConnectionAbortedError, TimeoutError):
                sock.close()
                if time.monotonic() >= deadline: raise
                time.sleep(1)
        sock.settimeout(a.timeout)
        capture = Capture(str(a.rank), a.output/f'capture-rank{a.rank}.log')
        hello = dict(identity(), rank=a.rank, token=a.token_file.read_text().strip(), target=capture.provenance)
        send_frame(sock, HELLO, 0, (0,0,0), json.dumps(hello).encode())
        assert receive_frame(sock)[0] == ACK
        expected = 1
        while True:
            kind, seq, shape, payload = receive_frame(sock)
            if kind == CLOSE:
                capture.close(); capture = None
                send_frame(sock, ACK, seq, (0,0,0)); break
            assert kind == TOKENS and seq == expected
            b, width, _ = shape
            lengths = np.frombuffer(payload, dtype='<u4', count=b)
            ids = np.frombuffer(payload, dtype='<u4', offset=b*4).reshape(b,width).astype(np.int64)
            assert (lengths > 0).all() and (lengths <= width).all()
            batch = {'input_ids':torch.from_numpy(ids),
                     'attention_mask':torch.from_numpy((np.arange(width)[None,:] < lengths[:,None]).astype(np.int64))}
            features = capture(batch).contiguous().view(torch.uint16).numpy()
            assert features.dtype == np.dtype('<u2')
            send_frame(sock, FEATURES, seq, (b,width,10240), features)
            expected += 1
    finally:
        if capture is not None: capture.close()
        if sock is not None:sock.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rank',type=int)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--base-port',type=int,default=29760)
    p.add_argument('--token-file',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--timeout',type=int,default=900)
    a = p.parse_args()
    from common import require_environment, ROOT, save
    require_environment(); assert a.output.is_relative_to(ROOT)
    assert socket.gethostname().split('.')[0] == 'a12'
    a.output.mkdir(parents=True,exist_ok=True)
    if a.rank is not None:
        worker(a); return
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    children=[]; logs=[]
    try:
        for rank in range(a.workers):
            log=(a.output/f'worker-rank{rank}.log').open('w'); logs.append(log)
            args=[sys.executable,'-u',__file__,*sys.argv[1:],'--rank',str(rank)]
            children.append(subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT))
        while any(c.poll() is None for c in children):
            failed=[(i,c.returncode) for i,c in enumerate(children) if c.returncode not in (None,0)]
            if failed: raise RuntimeError(f'Capture worker failed: {failed}')
            time.sleep(1)
        assert all(c.returncode == 0 for c in children)
    finally:
        for c in children:
            if c.poll() is None: c.terminate()
        for c in children:
            try:c.wait(timeout=35)
            except subprocess.TimeoutExpired:c.kill();c.wait()
        for log in logs:log.close()
        save(a.output/'workers-exit.json',dict(host=socket.gethostname(),pids=[c.pid for c in children],exit_codes=[c.returncode for c in children]))


if __name__ == '__main__': main()
