"""Non-invasive PY_START/PY_RETURN CUDA event observer for Huginn/Raven profiling.

Loaded ONLY via PYTHONPATH in isolated profiling child processes.
Uses zero line numbers: attaches strictly to function entry/exit via sys.monitoring.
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
active_graph = None
section = None
core_idx = 0
attn_counts = {}
m = sys.monitoring if hasattr(sys, "monitoring") else None


def emit(name, payload):
    print("AUDIT_" + name, json.dumps(payload, separators=(",", ":")), flush=True)


def instrument(module):
    import torch

    def stamp(label, is_start):
        if active_graph is None or active_graph.timing is None:
            return
        if not is_start and (label, True) not in marks:
            return
        events = active_graph.timing.events
        if label not in events:
            events[label] = (
                torch.cuda.Event(enable_timing=True, external=True),
                torch.cuda.Event(enable_timing=True, external=True),
            )
        if (label, is_start) not in marks:
            events[label][0 if is_start else 1].record()
            marks[label, is_start] = True

    def on_start(code, offset):
        global active_graph, section, core_idx
        name = hooks[code]
        if name in ("draft", "target"):
            f = sys._getframe(1).f_locals
            while pending and pending[0][3].query():
                typ, bs, t0, t1, captured = pending.popleft()
                emit("PURE", [typ, bs, t0.elapsed_time(t1), captured])
            t = torch.cuda.Event(enable_timing=True)
            t.record()
            timers[name] = (int(f["forward_batch"].batch_size), t)
        elif name == "cycle":
            active_graph = sys._getframe(1).f_locals["self"]
            marks.clear()
            attn_counts.clear()
            section = None
            core_idx = 0
        elif name == "tail":
            active_graph = sys._getframe(1).f_locals["self"]
            marks.clear()
            attn_counts.clear()
            section = "tail"
            stamp("tail_layers", True)
        elif name == "selector" and active_graph is not None:
            stamp("tail_layers", False)
            stamp("tail_selector", True)
        elif name == "prepare_recurrent" and active_graph is not None:
            section = "pre"
            stamp("pre_fn", True)
        elif name == "advance_recurrent" and active_graph is not None:
            section = "core"
            stamp(f"core_{core_idx}", True)
        elif name == "post_hidden" and active_graph is not None:
            section = "post"
            stamp("post_fn", True)
        elif name == "mq" and active_graph is not None and section in ("pre", "core", "post"):
            idx = attn_counts.get(section, 0)
            attn_counts[section] = idx + 1
            stamp(f"{section}_attn_{idx}", True)
        elif name == "replay":
            g = sys._getframe(1).f_locals["self"]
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

    def on_return(code, offset, result):
        global active_graph, section, core_idx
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
        elif name == "cycle":
            active_graph = None
            section = None
        elif name == "tail":
            stamp("tail_layers", False)
            active_graph = None
            section = None
        elif name == "selector" and active_graph is not None:
            stamp("tail_selector", False)
        elif name == "prepare_recurrent" and active_graph is not None:
            stamp("pre_fn", False)
            section = None
        elif name == "advance_recurrent" and active_graph is not None:
            stamp(f"core_{core_idx}", False)
            core_idx += 1
            section = None
        elif name == "post_hidden" and active_graph is not None:
            stamp("post_fn", False)
            section = None
        elif name == "mq" and active_graph is not None and section in ("pre", "core", "post"):
            idx = attn_counts.get(section, 1) - 1
            stamp(f"{section}_attn_{idx}", False)

    if not hooks:
        m.use_tool_id(3, "huginn-lcsh-profile")
        m.register_callback(3, m.events.PY_START, on_start)
        m.register_callback(3, m.events.PY_RETURN, on_return)

    def add(func, name):
        code = inspect.unwrap(func).__code__
        hooks[code] = name
        m.set_local_events(3, code, m.events.PY_START | m.events.PY_RETURN)

    if module.__name__.endswith("lcs_worker"):
        from sglang.srt.speculative import lcs_info as x
        from sglang.srt.speculative.lcs_utils import SharedPagedTailAttention

        add(x.CycleGraph.replay, "replay")
        add(x.MixedCycleGraph.run, "cycle")
        add(x.HybridTailGraph.run, "tail")
        add(x.selector_tail, "selector")
        add(SharedPagedTailAttention.__call__, "mq")
    elif module.__name__.endswith("models.raven"):
        cls = module.RavenForCausalLM
        add(cls.prepare_recurrent, "prepare_recurrent")
        add(cls.advance_recurrent, "advance_recurrent")
        add(cls.post_hidden, "post_hidden")
    elif module.__name__.endswith("dflash_worker_v2"):
        add(module.DFlashWorkerV2._profile_draft_forward, "draft")
        add(module.DFlashWorkerV2._profile_target_verify, "target")
    emit("HOOK", [module.__file__, os.getpid()])


class Observer:
    TARGETS = (
        "sglang.srt.speculative.lcs_worker",
        "sglang.srt.speculative.dflash_worker_v2",
        "sglang.srt.models.raven",
    )

    def find_spec(self, fullname, path, target=None):
        if fullname not in self.TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return None
        orig = spec.loader.exec_module

        def load(mod):
            orig(mod)
            instrument(mod)

        spec.loader.exec_module = load
        return spec


if os.getenv("AUDIT_PROBE") and m is not None:
    sys.meta_path.insert(0, Observer())
