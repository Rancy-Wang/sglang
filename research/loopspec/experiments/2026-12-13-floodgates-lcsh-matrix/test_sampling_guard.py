"""CPU tests and one explicitly selected GPU drill for the Sampling watchdog."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import sampling_guard as guard


def sleeper(code="", env=None):
    return subprocess.Popen(
        [sys.executable, "-c", "import time;" + code + "time.sleep(45)"],
        env=env,
        start_new_session=True,
    )


def exercise(folder, uuid, index, mode, env=None):
    ready = folder / "cuda-ready"
    child = None
    external = sleeper()
    old = signal.getsignal(signal.SIGINT)
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, set())
    inject = threading.Event()
    real = guard.competition

    def simulate(*args):
        if mode == "cuda":
            others = real(*args)
            if others:
                return others
        if not inject.is_set():
            return []
        if mode == "error":
            raise ValueError("pmon disappeared")
        return [external.pid]

    first = folder / "first.json"
    last = folder / "last.json"
    try:
        code = ""
        if mode == "cuda":
            code = f'import torch,pathlib; x=torch.ones(1,device="cuda"); torch.cuda.synchronize(); pathlib.Path({str(ready)!r}).touch();'
        with patch.object(guard, "competition", side_effect=simulate):
            try:
                with guard.protect(folder, uuid, index) as g:
                    child = sleeper(code, env)
                    g.bind(child)
                    deadline = time.monotonic() + 25
                    while mode == "cuda" and not ready.exists():
                        if time.monotonic() > deadline or child.poll() is not None:
                            raise AssertionError("CUDA allocation failed")
                        time.sleep(0.05)
                    g.record(first)
                    first.write_text("ok")
                    g.finish()
                    start = time.monotonic()
                    inject.set()
                    g.record(last)
                    last.write_text("contested")
                    time.sleep(12)
                    raise AssertionError("missed interruption")
            except InterruptedError as exc:
                if str(exc) != "Sampling service yielded":
                    raise
        if (
            child is None
            or child.wait(timeout=5) != -signal.SIGTERM
            or external.poll() is not None
        ):
            raise AssertionError("Unexpected process exit")
        delay = time.monotonic() - start
        (evidence,) = folder.glob("yield-*.rejected")
        marker = json.loads((evidence / "yield.json").read_text())
        if mode == "error":
            assert "pmon disappeared" in marker["inventory_error"]
        else:
            assert marker["contested"] == [external.pid]
        assert first.exists() and not last.exists() and (evidence / last.name).exists()
        assert not list(folder.glob("yield-*.json"))
        assert (
            signal.getsignal(signal.SIGINT) == old
            and signal.pthread_sigmask(signal.SIG_BLOCK, set()) == mask
        )
        assert delay < 6
        print(
            json.dumps(
                dict(
                    mode=mode,
                    uuid=uuid,
                    seconds=delay,
                    child=child.pid,
                    decoy_alive=True,
                    ignored=old == signal.SIG_IGN,
                    blocked=signal.SIGINT in mask,
                )
            ),
            flush=True,
        )
    finally:
        for proc in (child, external):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def drill(index):
    import sampling_queue as q

    env = q.environment()
    q.require(env)
    if q.HOST != "a13" or not (q.BASE / "pause").exists():
        raise RuntimeError("Requires paused A13")
    uuid = q.idle(index)
    if not uuid:
        raise RuntimeError("GPU busy")
    with q.lease(q.ROOT / "locks" / uuid) as mine:
        if not mine:
            raise RuntimeError("GPU lease busy")
        folder = q.BASE / "diagnostics" / f"guard-{time.time_ns()}" / "service"
        folder.mkdir(parents=True)
        q.precheck(folder, env, index, uuid)
        if q.idle(index) != uuid:
            raise RuntimeError("Lost idle check")
        exercise(folder, uuid, index, "cuda", q.fast_env(uuid))
        for _ in range(12):
            if q.idle(index) == uuid:
                print("empty after drill", uuid)
                return
            time.sleep(0.3)
        raise RuntimeError("Recheck GPU inventory")


class GuardTest(unittest.TestCase):
    def test_inherited_ignore_and_block(self):
        for mode in ("foreign", "error"):
            with self.subTest(mode=mode):
                out = subprocess.check_output(
                    [sys.executable, __file__, "--cpu", mode], text=True, timeout=20
                )
                info = json.loads(out)
                self.assertTrue(
                    info["blocked"] and info["ignored"] and info["decoy_alive"]
                )

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as path:
            with self.assertRaisesRegex(InterruptedError, "yielded"):
                with guard.protect(Path(path) / "test", "uuid", 0) as g:
                    g.record(Path(path) / "x")
                    g.finish()

    def test_pmon_clients(self):
        with patch.object(
            guard, "other_clients", side_effect=lambda ids, pid: sorted(ids - {pid})
        ):
            with patch.object(
                guard,
                "query",
                side_effect=[
                    ["GPU-1, 2", "GPU-2, 99"],
                    ["# gpu pid", " 1 2 C", " 1 3 G"],
                ],
            ):
                self.assertEqual(guard.competition("GPU-1", 1, 2), [3])
            with patch.object(guard, "query", side_effect=[[], []]):
                with self.assertRaises(ValueError):
                    guard.competition("GPU-1", 1, 2)

    def test_session_ownership(self):
        with tempfile.TemporaryDirectory() as path:
            with guard.protect(Path(path), "gpu", 1) as g:
                with patch.object(os, "getsid", return_value=500):
                    with self.assertRaises(RuntimeError):
                        from unittest.mock import Mock

                        g.bind(Mock(pid=499, poll=lambda: None))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--cuda"]:
        drill(int(sys.argv[2]))
    elif sys.argv[1:2] == ["--cpu"]:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT})
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path) / "service"
            folder.mkdir()
            exercise(folder, "GPU-mock", 0, sys.argv[2])
    else:
        unittest.main()
