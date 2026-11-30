"""Opt-in fixed-format validation hook; no torch/SGLang import at startup."""
import os
import sys


_CANDIDATE = os.environ.get("VQ3_FIXED_CANDIDATE")
if _CANDIDATE in ("consume256", "combined_pv_b16", "scale_vector_b16"):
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
        if _CANDIDATE in ("combined_pv_b16", "scale_vector_b16"):
            paths.update({name: _TASK / name for name in (
                "combined_source.py", "metadata_source.py", "bfround_source.py")})
        if _CANDIDATE == "scale_vector_b16":
            paths["scale_source.py"] = _TASK / "scale_source.py"
        return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}

    def _receipt(**values):
        print(_MARKER + json.dumps(dict(candidate=_CANDIDATE, pid=os.getpid(), **values),
                                  sort_keys=True), file=sys.stderr, flush=True)

    class _B16PayloadProxy:
        """Capture-static B16 specialization with the frozen payload fallback."""

        __name__ = "vq3_combined_pv_b16_proxy"

        def __init__(self, candidate, baseline):
            self.candidate = candidate
            self.baseline = baseline

        def residual_cuda(self, q, *args, **kwargs):
            extension = self.candidate if q.shape[0] == 16 else self.baseline
            return extension.residual_cuda(q, *args, **kwargs)

    def _patch(module):
        original = module.prepare
        if getattr(original, "_vq3_fixed_candidate", None) == _CANDIDATE:
            return

        @functools.wraps(original)
        def prepare(device, max_context_len=32768):
            # Deferred until the normal caller prepares the already imported module.
            metadata = {}
            if _CANDIDATE in ("combined_pv_b16", "scale_vector_b16"):
                if _CANDIDATE == "scale_vector_b16":
                    from scale_source import prepare as candidate_prepare
                    variant = "vector"
                else:
                    from combined_source import prepare as candidate_prepare
                    variant = "pv"
                extension, actual_capacity = candidate_prepare(
                    device, variant=variant, max_context_len=max_context_len)
                # Invoke the captured function, never the now-wrapped module.prepare.
                baseline, baseline_capacity = original(
                    device, max_context_len=max_context_len)
                if baseline_capacity != 324:
                    raise RuntimeError("B16 candidate requires the frozen payload policy capacity 324")
                result = _B16PayloadProxy(extension, baseline)
                metadata = dict(
                    optimized_batches=[16], fallback="original512",
                    qualified_workload="B16/N2048 measured; short-context performance regression observed",
                    fallback_physical_threads=512,
                    fallback_actual_capacity=int(baseline_capacity),
                    fallback_extension=getattr(baseline, "__name__", type(baseline).__name__),
                    dispatch_extension=result.__name__,
                )
            else:
                from consume_source import prepare as consume_prepare

                extension, actual_capacity = consume_prepare(
                    device, threads=256, max_context_len=max_context_len)
                result = extension
            if actual_capacity <= 0:
                raise RuntimeError("Fixed candidate returned an invalid physical resident capacity")
            key = (os.getpid(), str(device), max_context_len, actual_capacity)
            if key not in _RECEIPTS:
                _receipt(phase="prepared", device=str(device), physical_threads=256,
                         logical_threads=512, actual_capacity=int(actual_capacity),
                         policy_capacity=324, max_context_len=max_context_len,
                         extension=getattr(extension, "__name__", type(extension).__name__),
                         source_hashes=_source_hashes(), **metadata)
                _RECEIPTS.add(key)
            # R13's split topology is keyed to its logical capacity, not F02 occupancy.
            return result, 324

        prepare._vq3_fixed_candidate = _CANDIDATE
        module.prepare = prepare
        module._vq3_fixed_candidate = _CANDIDATE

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
                raise ImportError(f"Cannot locate fixed validation target {fullname}")
            spec.loader = _PayloadLoader(spec.loader)
            return spec

    sys.meta_path.insert(0, _PayloadFinder())
    _receipt(phase="installed", task_root=str(_TASK))
