"""One watchdog per exclusive Sampling worker. Only its own Popen is controllable."""

from contextlib import contextmanager
import os
from pathlib import Path
import signal
import subprocess
import threading
import time

from prompts import save


def query(*args):
    return subprocess.check_output(
        ["nvidia-smi", *args], text=True, timeout=4
    ).splitlines()


def other_clients(clients, pid):
    other = []
    for client in clients:
        try:
            if (
                os.getpgid(client) != pid
                or os.getsid(client) != pid
                or (Path("/proc") / str(client)).stat().st_uid != os.getuid()
            ):
                other.append(client)
        except (ProcessLookupError, FileNotFoundError):
            # The process is gone. Never use the numeric PID as a signal target.
            continue
    return other


def competition(uuid, index, pid):
    clients = set()
    for line in query(
        "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"
    ):
        gpu, worker = map(str.strip, line.split(","))
        if gpu == uuid:
            clients.add(int(worker))
    other = other_clients(clients, pid)
    if other:
        return other
    rows = [
        r.split()
        for r in query("pmon", "-c", "1", "-i", str(index))
        if r.strip() and not r.lstrip().startswith("#")
    ]
    if not rows or any(len(r) < 3 or r[0] != str(index) for r in rows):
        raise ValueError("No pmon evidence")
    return other_clients({int(r[1]) for r in rows if r[1] != "-"}, pid)


class Guard:
    def __init__(self, folder, uuid, index):
        self.folder, self.uuid, self.index = folder, uuid, index
        self.stop = threading.Event()
        self.failed = threading.Event()
        self.thread = None
        self.outputs = []
        self.safe = 0
        self.marker = folder / f"yield-{time.time_ns()}.json"
        self.reason = None

    def bind(self, proc):
        if (
            self.thread is not None
            or proc.poll() is not None
            or proc.pid != os.getsid(proc.pid)
            or proc.pid != os.getpgid(proc.pid)
        ):
            raise RuntimeError("Expected a fresh private service session")
        self.proc = proc
        self.thread = threading.Thread(target=self.watch, daemon=True)
        self.thread.start()

    def watch(self):
        while not self.stop.is_set():
            observed = len(self.outputs)
            try:
                other = competition(self.uuid, self.index, self.proc.pid)
                if not other:
                    self.safe = observed
                    self.stop.wait(0.2)
                    continue
                reason = dict(contested=other)
            except Exception as exc:
                reason = dict(inventory_error=repr(exc))
            if self.stop.is_set():
                return
            self.reason = dict(
                time=time.time(), uuid=self.uuid, service=self.proc.pid, **reason
            )
            self.failed.set()
            # No signals to PIDs obtained from inventory. Popen owns an
            # unreaped direct child in a separate session. Stop new requests
            # even when the parent shell started us with SIGINT ignored.
            try:
                if self.proc.poll() is None:
                    self.proc.terminate()
            finally:
                if not self.stop.is_set():
                    os.kill(os.getpid(), signal.SIGINT)
            return

    def ready(self):
        if self.failed.is_set():
            raise InterruptedError("Lost GPU exclusivity")

    def record(self, path):
        self.ready()
        self.outputs.append(path)

    def finish(self):
        # Require a complete clean poll after recording the final request.
        # Otherwise a late event during service teardown can escape reporting.
        while self.safe < len(self.outputs):
            self.ready()
            if self.thread is None or not self.thread.is_alive():
                self.reason = dict(
                    time=time.time(), uuid=self.uuid, inventory_error="monitor stopped"
                )
                self.failed.set()
                self.ready()
            time.sleep(0.05)
        self.ready()

    def close(self):
        self.stop.set()
        if self.thread:
            self.thread.join()
        if self.failed.is_set():
            save(self.marker, self.reason)
            # Never let an output still awaiting a clean inventory be resumed.
            reject = self.marker.with_suffix(".rejected")
            reject.mkdir()
            for path in self.outputs[self.safe :]:
                if path.exists():
                    path.rename(reject / path.name)
            self.marker.rename(reject / "yield.json")
            save(
                self.folder.parent / ("deferred-" + reject.name + ".json"), self.reason
            )
            raise InterruptedError("Sampling service yielded")


@contextmanager
def protect(folder, uuid, index):
    # A non-interactive shell running 'nohup ... &' ignores SIGINT. Python
    # inherits SIG_IGN, even in a fresh session created by the controller.
    guard = Guard(folder, uuid, index)

    def interrupt(sig, frame):
        if not guard.stop.is_set():
            signal.default_int_handler(sig, frame)

    old = signal.signal(signal.SIGINT, interrupt)
    mask = signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
    try:
        yield guard
    finally:
        try:
            guard.close()
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, mask)
            signal.signal(signal.SIGINT, old)
