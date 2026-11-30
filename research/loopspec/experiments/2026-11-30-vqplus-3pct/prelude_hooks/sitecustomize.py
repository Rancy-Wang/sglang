# SPDX-License-Identifier: Apache-2.0
"""Explicit F22 service prelude; import no torch/SGLang at process startup.

The independent, existing core hook is loaded unchanged. Compilation occurs
after ordinary backend construction; forward only uses a prepared module.
"""
import hashlib
import os
from pathlib import Path
import sys


_TASK = Path(__file__).resolve().parents[1]
_ROOT = _TASK.parents[3]
_CANDIDATE = os.environ.get("VQ3_PRELUDE_CANDIDATE")
_FROZEN = {
    "srt/models/ouro.py": "70f324ee347537b65b67ac703a46f90d49ef9de3594d397de8800bd4f7e2f4d3",
    "srt/layers/attention/triton_backend.py": "7bfe96abc914de7dc99e4a84e5cc8ccc76cd45adeb3230e78c5127768f11c9ac",
    "srt/layers/radix_attention.py": "7f901f3581d8bc50d9334989edf22a9f6dd07c4b6337f0fafa68d9767a1deaaf",
    "srt/layers/attention/loopvq_backend.py": "8a65e2aeb193d128c6a5012bf4d5b21210be16689b7942edaa4044adec0a9e2e",
    "srt/mem_cache/loopvq_pool.py": "a53ced18821a98d00aaacd621821a051d50565e93f7dd5539f01bbe3b3aa0072",
    "srt/model_executor/forward_context.py": "63900e43eaf683bcc50991e56dac6d194566b9fcef2ed452ff8e5818e503d2d0",
}


def source_identity():
    """CPU-only receipt identity, callable with the prelude environment unset."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("_vq3_f22_identity", _TASK / "prelude_source.py")
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    actual = {name: hashlib.sha256((_ROOT / "python/sglang" / name).read_bytes()).hexdigest()
              for name in _FROZEN}
    if actual != _FROZEN:
        raise RuntimeError("F22 service call chain changed; re-audit before activation")
    return {**source.source_identity(), **actual,
            "prelude_hooks/sitecustomize.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if _CANDIDATE == "qrope_rawhp_b16":
    import functools
    import importlib.abc
    import importlib.machinery
    import importlib.util
    import json

    _MARKER = "VQ3_PRELUDE_HOOK "
    _MAIN = os.environ.get("VQ3_FIXED_CANDIDATE")
    _PREPARED = {}
    _SELECTED = set()
    _BACKEND_CLASS = None
    _TARGETS = {"sglang.srt.models.ouro", "sglang.srt.layers.attention.triton_backend"}
    _HASHES = source_identity()
    if str(_TASK) not in sys.path:
        sys.path.insert(0, str(_TASK))

    def _receipt(**values):
        print(_MARKER + json.dumps(dict(candidate=_CANDIDATE, pid=os.getpid(),
                                       main_candidate=_MAIN, **values), sort_keys=True),
              file=sys.stderr, flush=True)

    # The first sitecustomize on PYTHONPATH wins. Explicitly preserve the core
    # hook rather than depending on Python to discover a second sitecustomize.
    _core_spec = importlib.util.spec_from_file_location(
        "_vq3_f22_existing_core_hook", _TASK / "hooks/sitecustomize.py")
    _core = importlib.util.module_from_spec(_core_spec)
    _core_spec.loader.exec_module(_core)

    def _pool_supported(pool, torch):
        return (getattr(pool, "loopvq_enabled", False)
                and not getattr(pool, "specvq_enabled", False)
                and getattr(pool, "residual_bits", 0) == 4
                and getattr(pool, "head_num", None) == 8
                and getattr(pool, "head_dim", None) == 128
                and pool.hp_k.is_cuda and pool.hp_k.dtype == torch.bfloat16)

    def _prepare_device(device, torch):
        from prelude_source import prepare

        key = str(device)
        if key in _PREPARED:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("F22 backend preparation must precede CUDA Graph capture")
        extension, info = prepare(device)
        # Warm every index dispatch on private buffers, never model HP storage.
        with torch.cuda.device(device):
            q = torch.zeros((1, 8, 128), dtype=torch.bfloat16, device=device)
            k, v = torch.zeros_like(q), torch.zeros_like(q)
            hk, hv = torch.empty_like(q), torch.empty_like(q)
            rope = torch.zeros((1, 128), dtype=torch.float32, device=device)
            rope[:, :64].fill_(1)
            for pd in (torch.int32, torch.int64):
                for ld in (torch.int32, torch.int64):
                    positions = torch.zeros((1,), dtype=pd, device=device)
                    locations = torch.ones((1,), dtype=ld, device=device)
                    extension.run(q, k, v, hk, hv, rope, positions, locations, 1)
            torch.cuda.synchronize(device)
        _PREPARED[key] = extension
        _receipt(phase="prepared", device=key, device_index=device.index,
                 optimized_batches=[16], source_hashes=_HASHES,
                 warmup_index_dtype_pairs=4, prepared_before_capture=True,
                 fallback="original OuroAttention.forward or original preparation on existing QKV",
                 cuda_flags=info["cuda_flags"], extra_cuda_flags=info["extra_cuda_flags"],
                 cuda_home=info["cuda_home"], nvcc=info["nvcc"], module_path=info["module_path"])

    def _patch_backend(module):
        global _BACKEND_CLASS
        cls = module.TritonAttnBackend
        _BACKEND_CLASS = cls
        original = cls.__init__
        if getattr(original, "_vq3_prelude", None) == _CANDIDATE:
            return

        @functools.wraps(original)
        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            torch = module.torch
            pool = self.token_to_kv_pool
            runner = args[0] if args else kwargs.get("model_runner")
            spec = getattr(runner, "spec_algorithm", None)
            if (self.ouro_decode_profile != "optimized" or not _pool_supported(pool, torch)
                    or (spec is not None and not spec.is_none())
                    or torch.cuda.get_device_capability(pool.hp_k.device) != (8, 0)):
                return
            device = pool.hp_k.device
            _prepare_device(device, torch)
            self._vq3_prelude_device = str(device)

        init._vq3_prelude = _CANDIDATE
        cls.__init__ = init

    def _metadata_supported(q, k, v, hp_k, hp_v, rope, positions, locations, offset, torch):
        """Only host metadata; do not read positions/locations or synchronize."""
        device = q.device
        for x in (q, k, v):
            if (tuple(x.shape) != (16, 1024) or x.dtype != torch.bfloat16
                    or x.device != device or x.stride(1) != 1 or x.stride(0) < 1024
                    or x.stride(0) % 8 or x.data_ptr() % 16):
                return False
        if not q.is_cuda:
            return False
        for x in (hp_k, hp_v):
            if (x.ndim != 3 or tuple(x.shape[1:]) != (8, 128) or x.shape[0] <= 0
                    or x.dtype != torch.bfloat16 or x.device != device
                    or tuple(x.stride()) != (1024, 128, 1) or x.data_ptr() % 16):
                return False
        if (hp_k.shape != hp_v.shape or not isinstance(offset, int) or offset < 0
                or offset > (1 << 63) - 1 - hp_k.shape[0]):
            return False
        if (rope.ndim != 2 or rope.shape[0] <= 0 or rope.shape[1] != 128
                or tuple(rope.stride()) != (128, 1) or rope.dtype != torch.float32
                or rope.device != device):
            return False
        for x in (positions, locations):
            if (x is None or tuple(x.shape) != (16,) or tuple(x.stride()) != (1,)
                    or x.dtype not in (torch.int32, torch.int64) or x.device != device):
                return False

        def span(x, rows, stride):
            return (x.data_ptr(), x.data_ptr() + ((rows - 1) * stride + 1024) * 2)

        def overlap(a, b):
            return a[0] < b[1] and b[0] < a[1]

        qs, ks, vs = (span(x, 16, x.stride(0)) for x in (q, k, v))
        hks, hvs = (span(x, x.shape[0], 1024) for x in (hp_k, hp_v))
        packed = (q.stride(0) == k.stride(0) == v.stride(0) and q.stride(0) >= 3072
                  and ks[0] == qs[0] + 2048 and vs[0] == ks[0] + 2048)
        return ((packed or (not overlap(qs, ks) and not overlap(qs, vs)))
                and not overlap(hks, hvs)
                and all(not overlap(x, hks) and not overlap(x, hvs) for x in (qs, ks, vs)))

    def _patch_ouro(module):
        cls = module.OuroAttention
        original = cls.forward
        if getattr(original, "_vq3_prelude", None) == _CANDIDATE:
            return

        @functools.wraps(original)
        def forward(self, positions, hidden_states, forward_batch, depth):
            torch = module.torch
            pool = module.get_token_to_kv_pool()
            rotary = self.rotary_emb.rotary
            spec = getattr(forward_batch, "spec_algorithm", None)
            if (not forward_batch.forward_mode.is_decode_or_idle()
                    or getattr(forward_batch, "spec_info", None) is not None
                    or (spec is not None and not spec.is_none())
                    or not self.rotary_emb.optimized or not _pool_supported(pool, torch)
                    or hidden_states.ndim != 2 or hidden_states.shape[0] != 16
                    or self.num_heads != 8 or self.num_kv_heads != 8 or self.head_dim != 128
                    or self.q_size != 1024 or self.kv_size != 1024
                    or not getattr(rotary, "is_neox_style", False)
                    or getattr(rotary, "rotary_dim", None) != 128
                    or getattr(rotary, "head_size", None) != 128):
                return original(self, positions, hidden_states, forward_batch, depth)
            from sglang.srt.model_executor.forward_context import get_attn_backend

            backend = get_attn_backend()
            if (_BACKEND_CLASS is None or not isinstance(backend, _BACKEND_CLASS)
                    or backend.ouro_decode_profile != "optimized"
                    or torch.cuda.get_device_capability(pool.hp_k.device) != (8, 0)):
                return original(self, positions, hidden_states, forward_batch, depth)
            key = str(pool.hp_k.device)
            if key not in _PREPARED or getattr(backend, "_vq3_prelude_device", None) != key:
                raise RuntimeError("F22 eligible backend has no module prepared before capture")
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            attention = self.attn[depth]
            rope = rotary.cos_sin_cache
            hk, hv = pool.get_hp_key_buffer(attention.layer_id), pool.get_hp_value_buffer(attention.layer_id)
            loc = forward_batch.out_cache_loc
            if not _metadata_supported(q, k, v, hk, hv, rope, positions, loc, pool.hp_global_offset, torch):
                # Preserve the original selected decode sequence, using this
                # projection exactly once. Kernel failures are never swallowed.
                q, _ = self.rotary_emb.decode(positions, q, k, preserve_key=True)
                output = attention(q, k, v, forward_batch, cos_sin_cache=rope)
                return self.o_proj(output)[0]
            _PREPARED[key].run(q.view(16, 8, 128), k.view(16, 8, 128), v.view(16, 8, 128),
                               hk, hv, rope, positions, loc, pool.hp_global_offset)
            capturing = bool(torch.cuda.is_current_stream_capturing())
            receipt_key = (key, capturing)
            if receipt_key not in _SELECTED:
                _receipt(phase="selected", device=key, batch=16, capture=capturing,
                         save_kv_cache=False, layer_id=int(attention.layer_id),
                         evidence="host branch selected; capture receipt is not per-replay tracing")
                _SELECTED.add(receipt_key)
            output = attention(q, k, v, forward_batch, save_kv_cache=False, cos_sin_cache=rope)
            return self.o_proj(output)[0]

        forward._vq3_prelude = _CANDIDATE
        cls.forward = forward

    class _Loader(importlib.abc.Loader):
        def __init__(self, original):
            self.original = original

        def create_module(self, spec):
            method = getattr(self.original, "create_module", None)
            return method(spec) if method else None

        def exec_module(self, module):
            self.original.exec_module(module)
            if module.__name__ == "sglang.srt.models.ouro":
                _patch_ouro(module)
            else:
                _patch_backend(module)

    class _Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in _TARGETS:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.loader is None:
                raise ImportError("Cannot locate F22 service target " + fullname)
            spec.loader = _Loader(spec.loader)
            return spec

    if any(name in sys.modules for name in _TARGETS):
        raise RuntimeError("F22 must install before importing Ouro/Triton backend")
    sys.meta_path.insert(0, _Finder())
    _receipt(phase="installed", task_root=str(_TASK), optimized_batches=[16], source_hashes=_HASHES)
