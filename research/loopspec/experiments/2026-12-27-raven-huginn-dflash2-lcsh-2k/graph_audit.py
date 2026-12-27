"""Gate-only assertions for replay paths not separated by /metrics."""

import os
import sys


def install():
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
    from sglang.srt.speculative.lcs_info import HybridTailGraph, R32CycleGraph

    def watch(cls, attr, flag=None):
        original = getattr(cls, attr)
        key = cls.__name__ + "." + attr
        seen = False

        def checked(self, *args, **kwargs):
            nonlocal seen
            result = original(self, *args, **kwargs)
            replayed = getattr(result, flag) if flag else self.capture and self.graphs
            if not replayed:
                raise RuntimeError("Eager fallback in " + key)
            if not seen:
                print("R32_REPLAY", key, flush=True)
                seen = True
            return result

        setattr(cls, attr, checked)

    watch(DFlashWorkerV2, "_profile_draft_forward", "can_run_graph")
    watch(DFlashWorkerV2, "_profile_target_verify", "can_run_cuda_graph")
    watch(HybridTailGraph, "replay")
    watch(R32CycleGraph, "replay")


if __name__ == "__mp_main__":
    install()
elif __name__ == "__main__":
    from sglang.launch_server import (
        kill_process_tree,
        load_plugins,
        prepare_server_args,
        run_server,
    )

    load_plugins()
    args = prepare_server_args(sys.argv[1:])
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
