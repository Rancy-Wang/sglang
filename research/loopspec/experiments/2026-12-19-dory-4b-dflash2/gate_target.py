"""Execute the unmodified independent AR reference and local target-side checks."""

import argparse
from pathlib import Path
import sys

from common import DORY, HERE, provenance, read, save

sys.path.insert(0, str(DORY))
from devices import supervised


def checked(folder, gpu, port, command):
    print("begin", folder, flush=True)
    with supervised(folder, gpu, port, command) as (proc, guard, data):
        code = proc.wait()
        guard.ready()
        if code:
            raise RuntimeError((command, code, folder / "service.log"))
        guard.record(folder / "evidence.json")
    print("passed", folder, data["uuid"], flush=True)
    return data["uuid"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("gpu", type=int)
    a = p.parse_args()
    root = a.folder
    assert read(root / "cpu.json")["specforge_sha"] == provenance()["specforge_sha"]
    port = 27460 + a.gpu * 20

    def command(script, *args):
        return [sys.executable, "-u", str(script), *map(str, args)]

    gpu = checked(
        root / "ar",
        a.gpu,
        port,
        command(DORY / "verify_ar.py", root / "ar", port, 4, "per_loop"),
    )
    assert (
        checked(
            root / "capture",
            a.gpu,
            port,
            command(
                HERE / "capture_worker.py",
                "--directory",
                root / "capture",
                "--diagnose",
                root / "inputs.json",
                "--port",
                port,
            ),
        )
        == gpu
    )
    save(root / "target.json", dict(uuid=gpu, **provenance()))
