import sys

from protocol3 import BASE, BENCH, HERE, LOG, card, legacy, m, require, workspace


def run(tag, index):
    workspace()
    gpu = card(index)
    with legacy.reservation(BASE, gpu):
        for path in (
            HERE.parent / "2026-12-25-loopcache-auto-2k/test_auto.py",
            HERE / "test_injected.py",
        ):
            with m.devices.supervised(
                LOG / tag / path.stem,
                index,
                BENCH.paired_port(index),
                [sys.executable, str(path), "-v"],
                extra_env={"LOOPCACHE_KERNEL_GATE": "1"},
            ) as (proc, guard, pre):
                require(
                    pre["uuid"] == gpu["uuid"] and proc.wait(timeout=900) == 0,
                    "kernel failure",
                )
                guard.ready()


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
