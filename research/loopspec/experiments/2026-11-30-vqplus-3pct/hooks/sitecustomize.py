"""Opt-in F02 validation hook. No torch/SGLang import occurs at startup."""
import os
import sys


if os.environ.get("VQ3_FIXED_CANDIDATE") == "consume256":
    import functools
    import hashlib
    import importlib.abc
    import importlib.machinery
    import json
    from pathlib import Path

    _TARGET = "sglang.kernels.ops.loopvq.residual_attention_payload_cuda"
    _TASK = Path(__file__).resolve().parents[1]
    _ROOT = _TASK.parents[3]
    _MARKER = "VQ3_FIXED_HOOK "
    _RECEIPTS = set()
    if str(_TASK) not in sys.path:
        sys.path.insert(0, str(_TASK))

    def _source_hashes():
        payload = _ROOT / "python/sglang/kernels/ops/loopvq"
        paths = {"sitecustomize.py": Path(__file__).resolve(),
                 "consume_source.py": _TASK / "consume_source.py",
                 "topology_source.py": _TASK / "topology_source.py",
                 "residual_attention_payload_cuda.py": payload / "residual_attention_payload_cuda.py",
                 "residual_context.py": payload / "residual_context.py"}
        return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}

    def _receipt(**values):
        print(_MARKER + json.dumps(dict(candidate="consume256", pid=os.getpid(), **values),
                                  sort_keys=True), file=sys.stderr, flush=True)

    def _patch(module):
        original = module.prepare
        if getattr(original, "_vq3_fixed_candidate", None) == "consume256":
            return

        @functools.wraps(original)
        def prepare(device, max_context_len=32768):
            # Deferred until the normal caller prepares the already imported module.
            from consume_source import prepare as consume_prepare

            extension, actual_capacity = consume_prepare(
                device, threads=256, max_context_len=max_context_len)
            if actual_capacity <= 0:
                raise RuntimeError("F02 returned an invalid physical resident capacity")
            key = (os.getpid(), str(device), max_context_len, actual_capacity)
            if key not in _RECEIPTS:
                _receipt(phase="prepared", device=str(device), physical_threads=256,
                         logical_threads=512, actual_capacity=int(actual_capacity),
                         policy_capacity=324, max_context_len=max_context_len,
                         extension=getattr(extension, "__name__", type(extension).__name__),
                         source_hashes=_source_hashes())
                _RECEIPTS.add(key)
            # R13's split topology is keyed to its logical capacity, not F02 occupancy.
            return extension, 324

        prepare._vq3_fixed_candidate = "consume256"
        module.prepare = prepare
        module._vq3_fixed_candidate = "consume256"

    class _PayloadLoader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            method = getattr(self.original, "create_module", None)
            return method(spec) if method else None

        def exec_module(self, module):
            self.original.exec_module(module)
            _patch(module)

    class _PayloadFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != _TARGET:
                return None
            # Bypass this finder while obtaining the ordinary source-file loader.
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot locate F02 validation target {fullname}")
            spec.loader = _PayloadLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _PayloadFinder())
    _receipt(phase="installed", task_root=str(_TASK))
