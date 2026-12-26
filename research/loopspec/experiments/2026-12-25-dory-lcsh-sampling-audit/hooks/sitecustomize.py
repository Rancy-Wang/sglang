"""Observation only. Installed via PYTHONPATH in an isolated profiling child.

Use CPython's local monitoring events, leaving function implementations intact.
Line numbers bind to 6dbf9f2b457d942716edd130acd6fb00b0c493fc only.
"""

import importlib.machinery
import inspect
import json
import os
import sys
from collections import deque

hooks = {}
marks = {}
pending = deque()
timers = {}
detail = os.getenv("AUDIT_PROBE") == "detail"
graph = None
conditions = {}
m = sys.monitoring if hasattr(sys, "monitoring") else None


def emit(name, x):
    print("AUDIT_" + name, json.dumps(x, separators=(",", ":")), flush=True)


def instrument(module):
    import torch

    def stamp(label, start):
        if (
            graph is None
            or graph.timing is None
            or (not start and (label, True) not in marks)
        ):
            return
        events = graph.timing.events
        if label not in events:
            events[label] = tuple(
                torch.cuda.Event(enable_timing=True, external=True) for _ in range(2)
            )
        if (label, start) not in marks:
            events[label][0 if start else 1].record()
            marks[label, start] = True

    def start(code, offset):
        global graph
        name = hooks[code]
        if name in ("draft", "target"):
            f = sys._getframe(1).f_locals
            while pending and pending[0][3].query():
                typ, bs, t0, t1, captured = pending.popleft()
                emit("PURE", [typ, bs, t0.elapsed_time(t1), captured])
            t = torch.cuda.Event(enable_timing=True)
            t.record()
            timers[name] = int(f["forward_batch"].batch_size), t
        elif name in ("cycle", "tail"):
            graph = sys._getframe(1).f_locals["self"]
            marks.clear()
            if name == "tail":
                stamp("noise_layers", True)
        elif name == "scale" and graph is not None:
            stamp("scaled_head", True)
        elif name == "mq" and ("core", True) in marks and ("core", False) not in marks:
            f = sys._getframe(1).f_locals
            label = (
                "mq_first_window"
                if getattr(f["layer"], "dory_window", 0) > 0
                else "mq_first_full"
            )
            stamp(label, True)
        elif name == "replay":
            g = sys._getframe(1).f_locals["self"]
            # This line runs only in the real replay path, not during capture.
            emit(
                "PLAY",
                [
                    type(g).__name__,
                    getattr(g, "fixed_phase", None),
                    g.batch,
                    bool(g.capture),
                    len(g.graphs),
                ],
            )
        elif name == "output":
            f = sys._getframe(1).f_locals
            g = f["graph"]
            w = f["self"]
            b = g.batch
            host = f["host_output"].tolist()
            diag = conditions[id(g)].tolist() if detail and id(g) in conditions else []
            out = []
            for i, (_, c) in enumerate(f["planned"]):
                if c.phase != w.stages - 1:
                    continue
                out.append(
                    [
                        c.req.rid,
                        c.cycles,
                        c.head_width if w.hybrid else None,
                        host[(w.block_width + 2) * b + i] if w.hybrid else None,
                        host[i - 2 * b],
                        host[i - b],
                        f["accepted"][i],
                        c.tail_calls,
                        diag[i] if diag else [],
                    ]
                )
            emit("ROWS", out)

    def end(code, offset, result):
        global graph
        name = hooks[code]
        if name in ("draft", "target"):
            stop = torch.cuda.Event(enable_timing=True)
            stop.record()
            bs, t = timers[name]
            pending.append(
                (
                    name,
                    bs,
                    t,
                    stop,
                    getattr(
                        result,
                        "can_run_graph",
                        getattr(result, "can_run_cuda_graph", None),
                    ),
                )
            )
        elif name in ("cycle", "tail"):
            graph = None
        elif name == "mq":
            stamp("mq_first_window", False)
            stamp("mq_first_full", False)
        elif name == "publish":
            stamp("proposal_write", False)
        elif name == "scale":
            stamp("scale", False)
            stamp("scaled_head", False)
        elif name == "prob" and ("scatter", True) in marks:
            stamp("scatter", False)
        elif name == "prob" and ("renorm", True) in marks:
            stamp("renorm", False)

    def line(code, n):
        name = hooks[code]
        if graph is None:
            return
        if name == "cycle" and n == 982:
            logits = sys._getframe(1).f_locals["logits"]
            emit(
                "SHAPE",
                [
                    type(graph).__name__,
                    graph.fixed_phase,
                    graph.batch,
                    list(logits.shape),
                ],
            )
        elif name == "advance":
            if n == 1104:
                stamp("pre", True)
            if n == 1126:
                stamp("pre", False)
            if n == 1149:
                stamp("core", True)
            if n == 1194:
                stamp("core", False)
        elif name == "ouro":
            if n == 867:
                stamp("core", True)
            if n == 869:
                stamp("core", False)
        elif name == "prob":
            if n == 116:
                stamp("renorm", True)
            if n == 120:
                stamp("sort", True)
            if n == 121:
                stamp("sort", False)
                stamp("prefix_norm", True)
            if n == 123:
                stamp("prefix_norm", False)
                stamp("scatter", True)
        elif name == "scale":
            if n == 164:
                stamp("scale", True)
        elif name == "tail":
            if n == 1371:
                stamp("noise_layers", False)
            if n == 1373 and not graph.greedy:
                stamp("proposal_read", True)
            if n == 1374:
                if not graph.greedy:
                    stamp("proposal_read", False)
                stamp("lattice", True)
        elif name == "selector":
            if n == 473:
                stamp("lattice", False)
            if n == 479:
                stamp("protect_head", True)
            if n == 480:
                stamp("protect_head", False)
                stamp("mask", True)
            if n == 481:
                stamp("mask", False)
                stamp("bank_scatter", True)
            if n == 482 and not graph.greedy:
                stamp("bank_scatter", False)
        elif name == "publish" and n == 1404:
            stamp("proposal_write", True)
        elif name == "finish":
            if n == 652:
                stamp("publish_chain", True)
            if n == 654 and ("publish_chain", True) in marks:
                stamp("publish_chain", False)
            # Extra gathers run only in the separate, untimed trace process.
            if detail and n == 556 and graph.fixed_phase == 3 and graph.worker.hybrid:
                f = sys._getframe(1).f_locals
                g = graph
                values = [g.start.float(), g.pivot.float()]
                if not g.greedy:
                    values.append(f["reuse"].float())
                    tok = g.tokens[:, 1:]
                    edges = torch.arange(tok.shape[1], device=tok.device)
                    values.extend(
                        (
                            f["law"][:, :-1].gather(2, tok.unsqueeze(-1)).squeeze(-1),
                            g.proposals[g.bank_ids[:, None], edges[None, :], tok],
                        )
                    )
                conditions[id(g)] = torch.cat([v.view(g.batch, -1) for v in values], 1)

    if not hooks:
        m.use_tool_id(3, "read-only-lcsh")
        for evt, cb in [
            (m.events.PY_START, start),
            (m.events.PY_RETURN, end),
            (m.events.LINE, line),
        ]:
            m.register_callback(3, evt, cb)

    def add(func, name, lines=False):
        code = inspect.unwrap(func).__code__
        hooks[code] = name
        m.set_local_events(
            3,
            code,
            m.events.PY_START | m.events.PY_RETURN | (m.events.LINE if lines else 0),
        )

    if module.__name__.endswith("lcs_worker"):
        from sglang.srt.speculative import lcs_info as x

        add(module.LCSWorker._publish_cycle, "output")
        add(x.CycleGraph.replay, "replay")
        from sglang.srt.speculative.lcs_utils import SharedPagedTailAttention

        add(SharedPagedTailAttention.__call__, "mq")
        add(x.MixedCycleGraph.run, "cycle", True)
        add(x.MixedCycleGraph.advance_model, "ouro", True)
        add(x.R32CycleGraph.advance_model, "advance", True)
        add(x.CycleGraph.finish, "finish", True)
        add(x.HybridTailGraph.run, "tail", True)
        add(x.HybridTailGraph._publish, "publish", True)
        add(x.selector_tail, "selector", True)
        add(x.probabilities, "prob", True)
    elif module.__name__.endswith("dory"):
        add(module.DoryLogitsProcessor._compute_lm_head, "scale", True)
    else:
        add(module.DFlashWorkerV2._profile_draft_forward, "draft")
        add(module.DFlashWorkerV2._profile_target_verify, "target")
    emit("HOOK", [module.__file__, os.getpid()])


class Observer:
    def find_spec(self, fullname, path, target=None):
        if fullname not in (
            "sglang.srt.speculative.lcs_worker",
            "sglang.srt.speculative.dflash_worker_v2",
            "sglang.srt.models.dory",
        ):
            return
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        orig = spec.loader.exec_module

        def load(mod):
            orig(mod)
            instrument(mod)

        spec.loader.exec_module = load
        return spec


if os.getenv("AUDIT_PROBE") and m:
    sys.meta_path.insert(0, Observer())
