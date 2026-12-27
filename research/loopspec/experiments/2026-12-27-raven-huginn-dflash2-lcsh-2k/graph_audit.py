"""Gate-only assertions for replay paths not separated by /metrics."""

import json
import mmap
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
    if os.environ.get("R32_GREEDY_AUDIT"):
        greedy_probe(DFlashWorkerV2, R32CycleGraph)


def greedy_probe(dflash, cycle):
    """Snapshot only committed target rows in a serial, untimed B=1 replay."""
    from sglang.srt.speculative.lcs_worker import LCSWorker

    marker = os.environ["R32_GREEDY_AUDIT"]
    with open(marker, "rb") as f:
        active = mmap.mmap(f.fileno(), 1, access=mmap.ACCESS_READ)

    def write(position, scores):
        values, ids = scores.topk(8, dim=-1)
        event = [
            int(position),
            scores.argmax(-1).tolist(),
            ids.tolist(),
            values.tolist(),
        ]
        with open(f"{marker}.{active[0]}.jsonl", "a") as f:
            f.write(json.dumps(event, allow_nan=False) + "\n")

    accept = dflash._accept_block

    def accepted(self, **kwargs):
        result = accept(self, **kwargs)
        if active[0]:
            n = int(result[1][0])
            logits = kwargs["next_token_logits"]
            write(kwargs["prefix_lens"][0], logits.reshape(-1, logits.size(-1))[:n])
        return result

    dflash._accept_block = accepted

    advance = cycle.advance_model

    def capture(self, *args, **kwargs):
        hidden, logits = advance(self, *args, **kwargs)
        if self.fixed_phase in (None, self.stages - 1):
            # Keep a private graph output. A later graph kernel may reuse logits.
            self._audit_scores = logits.view(self.batch, -1, self.vocab)[
                :, : self.block_width
            ].clone()
        return hidden, logits

    cycle.advance_model = capture

    publish = LCSWorker._publish_cycle

    def published(self, planned, graph, accepted, host_output, on_publish):
        if active[0] and accepted[0]:
            write(planned[0][1].length, graph._audit_scores[0, : accepted[0]])
        return publish(self, planned, graph, accepted, host_output, on_publish)

    LCSWorker._publish_cycle = published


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
