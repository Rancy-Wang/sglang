# SPDX-License-Identifier: Apache-2.0
"""F25: explicit exact FP32 copies of static BF16 parent centroids.

This does not materialize historical KV or change the pool/encoder. Register
immutable books before capture; the adapter only substitutes registered KC/VC.
"""

import hashlib
import time

import torch

from sglang.kernels.ops.loopvq.residual_attention_payload_cuda import _replace_once

from bfround_source import verify_rounding
from scale_source import source_for as scale_source_for


VARIANTS = ("qk", "pv", "both")
_GUARD = r'''
#if !VQPLUS_GLOBAL || VQPLUS_ASYNC || VQPLUS_THREADS != 256
#error "F25 requires GLOBAL=1, ASYNC=0 and THREADS=256"
#endif
'''
_TABLE_K_OLD = r'''    auto* table = reinterpret_cast<__nv_bfloat16*>(raw);
#if VQPLUS_GLOBAL
    table = const_cast<__nv_bfloat16*>(KC + h * TABLE);
#endif'''
_TABLE_V_OLD = r'''#if VQPLUS_GLOBAL
    table = const_cast<__nv_bfloat16*>(VC + h * TABLE);
#endif'''
_QK_CENTERS_OLD = r'''        const uint2 c0 = __ldg(reinterpret_cast<const uint2*>(table + (group * 256 + code0) * 4));
        const uint2 c1 = __ldg(reinterpret_cast<const uint2*>(table + ((group + 16) * 256 + code1) * 4));
        const auto* v0 = reinterpret_cast<const __nv_bfloat16*>(&c0);
        const auto* v1 = reinterpret_cast<const __nv_bfloat16*>(&c1);'''
_QK_CENTERS_NEW = r'''        const float4 c0 = __ldg(reinterpret_cast<const float4*>(table + (group * 256 + code0) * 4));
        const float4 c1 = __ldg(reinterpret_cast<const float4*>(table + ((group + 16) * 256 + code1) * 4));
        const auto* v0 = reinterpret_cast<const float*>(&c0);
        const auto* v1 = reinterpret_cast<const float*>(&c1);'''
_PV_CENTERS_OLD = r'''            const uint2 center = __ldg(reinterpret_cast<const uint2*>(table + ((group16 * 4 + group) * 256 + code) * 4));
            const auto* cv = reinterpret_cast<const __nv_bfloat16*>(&center);'''
_PV_CENTERS_NEW = r'''            const float4 center = __ldg(reinterpret_cast<const float4*>(table + ((group16 * 4 + group) * 256 + code) * 4));
            const auto* cv = reinterpret_cast<const float*>(&center);'''


def kinds_for(variant):
    if variant not in VARIANTS:
        raise ValueError(f"F25 variant must be one of {VARIANTS}")
    return ("k", "v") if variant == "both" else (("k",) if variant == "qk" else ("v",))


def source_for(variant):
    kinds = kinds_for(variant)
    source = scale_source_for("vector")
    for kind, begin in (("k", "__device__ __forceinline__ float pair8_dot("),
                        ("v", "__device__ __forceinline__ void pv16(")):
        if kind not in kinds:
            continue
        start = source.index(begin)
        stop = source.index("    } else {", start)
        helper = source[start:stop]
        helper = _replace_once(helper, "const __nv_bfloat16* table,", "const float* table,")
        if kind == "k":
            helper = _replace_once(helper, _QK_CENTERS_OLD, _QK_CENTERS_NEW)
            for value in ("v0[j]", "v1[j]"):
                helper = _replace_once(helper, f"__bfloat162float({value})", value)
        else:
            helper = _replace_once(helper, _PV_CENTERS_OLD, _PV_CENTERS_NEW)
            for value in ("cv[j]", "cv[j + 1]"):
                helper = _replace_once(helper, f"__bfloat162float({value})", value)
        source = source[:start] + helper + source[stop:]
    aliases = (_GUARD + "\nusing F25KCenter = " + ("float" if "k" in kinds else "__nv_bfloat16")
               + ";\nusing F25VCenter = " + ("float" if "v" in kinds else "__nv_bfloat16") + ";\n")
    source = _replace_once(source, "constexpr int THREADS =", aliases + "\nconstexpr int THREADS =")
    source = _replace_once(source, "    const __nv_bfloat16* KC, const __nv_bfloat16* VC,",
                           "    const F25KCenter* KC, const F25VCenter* VC,")
    source = _replace_once(source, _TABLE_K_OLD, "    const F25KCenter* ktable = KC + h * TABLE;")
    source = _replace_once(source, _TABLE_V_OLD, "    const F25VCenter* vtable = VC + h * TABLE;")
    source = _replace_once(source, "pair8_dot(KI, table, KR, KS, HK,", "pair8_dot(KI, ktable, KR, KS, HK,")
    source = _replace_once(source, "pv16(VI, table, VR, VS, HV,", "pv16(VI, vtable, VR, VS, HV,")
    for call, expected in (("    copy_table(table, KC + h * TABLE);", 1),
                           ("    copy_table(table, VC + h * TABLE);", 2)):
        if source.count(call) != expected:
            raise RuntimeError("Re-audit F25 GLOBAL table-copy anchors")
        source = source.replace(call, "    // F25 GLOBAL=1: the original table copy is a no-op.")
    source = _replace_once(
        source,
        "reinterpret_cast<const __nv_bfloat16*>(kc.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(vc.data_ptr()),",
        "reinterpret_cast<const F25KCenter*>(kc.data_ptr()), reinterpret_cast<const F25VCenter*>(vc.data_ptr()),",
    )
    guards = []
    for kind, name in (("k", "kc"), ("v", "vc")):
        dtype, align = ("at::kFloat", 16) if kind in kinds else ("at::kBFloat16", 8)
        guards.append(f'''    TORCH_CHECK({name}.is_cuda() && {name}.device() == q.device()
        && {name}.scalar_type() == {dtype} && {name}.is_contiguous()
        && {name}.dim() == 4 && {name}.size(0) == q.size(1)
        && {name}.size(1) == 32 && {name}.size(2) == 256 && {name}.size(3) == 4
        && reinterpret_cast<uintptr_t>({name}.data_ptr()) % {align} == 0,
        "F25 {name} dtype/device/shape/alignment mismatch for {variant}");''')
    source = _replace_once(source, "    dim3 grid(q.size(0), q.size(1), SPLITS);",
                           "\n".join(guards) + "\n    dim3 grid(q.size(0), q.size(1), SPLITS);")
    return source.replace("scale_stage1", "centroid_stage1")


_EXTENSIONS = {}
_CAPACITIES = {}
_ROUNDING_RESULTS = {}
_CAST_RESULTS = {}


def prepare(device, variant, max_context_len=32768):
    """Return extension and actual capacity; caller retains policy324."""
    from sglang.kernels.ops.loopvq.residual_context import context_source, context_suffix

    source = context_source(source_for(variant), max_context_len)
    key = (variant, max_context_len > 32768)
    with torch.cuda.device(device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Prepare F25 centroid reader before graph capture")
        if torch.cuda.get_device_capability(device) != (8, 0):
            raise ValueError("F25 centroid reader currently targets SM80")
        if key not in _EXTENSIONS:
            from torch.utils.cpp_extension import load_inline

            _EXTENSIONS[key] = load_inline(
                name=f"vq3_f25_centroid_t256_{variant}" + context_suffix(max_context_len),
                cpp_sources="#include <torch/extension.h>\n#include <vector>\n"
                "void residual_init();\nint64_t residual_capacity();\n"
                "std::vector<torch::Tensor> rounding_check(torch::Tensor);\n"
                "void residual_cuda(" + ",".join(["torch::Tensor"] * 16)
                + ",int64_t,double,int64_t);",
                cuda_sources=source,
                functions=["residual_init", "residual_capacity", "residual_cuda", "rounding_check"],
                extra_cuda_cflags=[
                    "-O3", "-lineinfo", "--fmad=false", "-Xptxas=-v",
                    "-DVQPLUS_THREADS=256", "-DVQPLUS_UNROLL=1",
                    "-DVQPLUS_GLOBAL=1", "-DVQPLUS_ASYNC=0", "-DVQPAGE_LAYOUT=2",
                    "-DVQPAGE_COOP=0", "-DVQPAGE_SCALAR=0",
                    "-gencode=arch=compute_80,code=sm_80",
                ],
            )
        device_key = (key, torch.cuda.current_device())
        extension = _EXTENSIONS[key]
        if device_key not in _CAPACITIES:
            _ROUNDING_RESULTS[device_key] = verify_rounding(
                extension, torch.device("cuda", torch.cuda.current_device())
            )
            extension.residual_init()
            _CAPACITIES[device_key] = extension.residual_capacity()
        return extension, _CAPACITIES[device_key]


def _signature(tensor):
    return (str(tensor.device), tensor.data_ptr(), tensor.storage_offset(),
            tuple(tensor.shape), tuple(tensor.stride()), str(tensor.dtype))


def _version(tensor):
    # Inference tensors deliberately have no version counter. This is an
    # explicit immutable-registration contract, not automatic mutation safety.
    return None if tensor.is_inference() else tensor._version


def _hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def _prove_cast(source, derived):
    if not bool(torch.isfinite(source).all().item()):
        raise ValueError("F25 requires finite static parent centroids")
    expected = source.view(torch.int16).to(torch.int32) << 16
    if not torch.equal(derived.view(torch.int32), expected):
        raise RuntimeError("F25 BF16-to-FP32 copy changed finite bits, zero sign or subnormals")


def _verify_finite_patterns(device):
    index = device.index
    if index not in _CAST_RESULTS:
        bits = torch.arange(65536, dtype=torch.int32, device=device)
        bits = bits[(bits & 0x7F80) != 0x7F80]
        source = bits.to(torch.int16).view(torch.bfloat16)
        _prove_cast(source, source.float())
        _CAST_RESULTS[index] = {"finite_bf16_patterns": bits.numel(),
                                "bit_mismatches": 0, "signed_zero_and_subnormals": True}
    return dict(_CAST_RESULTS[index])


class CentroidCache:
    """Strongly retained immutable static tables, explicitly prepared per pool.

    Call assert_unchanged outside capture before and after measurements. This
    detects mutations of inference tensors that have no version counters.
    """

    def __init__(self, pool, layer_ids, kinds=("k", "v")):
        self.pool = pool
        self.layer_ids = tuple(int(x) for x in layer_ids)
        self.kinds = tuple(kinds)
        if not self.layer_ids or len(set(self.layer_ids)) != len(self.layer_ids):
            raise ValueError("F25 requires distinct explicit pool slot IDs")
        if not self.kinds or len(set(self.kinds)) != len(self.kinds) or set(self.kinds) - {"k", "v"}:
            raise ValueError("F25 selected kinds must be distinct k/v values")
        self._by_kind = {kind: {} for kind in self.kinds}
        self._entries = []
        started = time.monotonic()
        device = pool.hp_k.device
        with torch.cuda.device(device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Register F25 centroids before graph capture")
            if torch.cuda.get_device_capability(device) != (8, 0):
                raise ValueError("F25 centroid cache currently targets SM80")
            self.device = torch.device("cuda", torch.cuda.current_device())
            cast_proof = _verify_finite_patterns(self.device)
            for kind in self.kinds:
                book = getattr(pool, kind + "_book").cb16
                for slot in self.layer_ids:
                    source = book[slot]
                    if (not source.is_cuda or source.device != self.device
                            or source.dtype != torch.bfloat16 or not source.is_contiguous()
                            or source.ndim != 4 or tuple(source.shape[1:]) != (32, 256, 4)
                            or source.shape[0] != pool.head_num or source.data_ptr() % 8):
                        raise ValueError("F25 needs contiguous CUDA BF16 [H,32,256,4] parent tables")
                    signature = _signature(source)
                    if signature in self._by_kind[kind]:
                        entry = self._by_kind[kind][signature]
                        entry["slots"].append(slot)
                        continue
                    derived = source.float()
                    if not derived.is_contiguous() or derived.data_ptr() % 16:
                        raise RuntimeError("F25 FP32 static copy failed alignment/contiguity")
                    _prove_cast(source, derived)
                    entry = dict(kind=kind, slots=[slot], source=source, derived=derived,
                                 signature=signature, derived_signature=_signature(derived),
                                 version=_version(source), derived_version=_version(derived),
                                 source_sha256=_hash(source), derived_sha256=_hash(derived))
                    self._entries.append(entry)
                    self._by_kind[kind][signature] = entry
            self.receipt = {
                "kind": "exact_static_parent_cache_not_historical_KV", "device": str(self.device),
                "pool_slot_ids": list(self.layer_ids), "selected_kinds": list(self.kinds),
                "finite_pattern_proof": cast_proof,
                "original_selected_bytes": sum(e["source"].numel() * 2 for e in self._entries),
                "additional_derived_bytes": sum(e["derived"].numel() * 4 for e in self._entries),
                "preparation_seconds": time.monotonic() - started,
                "inference_guard_limit": "identity+strong-reference immutable contract; no version-based mutation detection; use pre/post assert_unchanged",
                "entries": [{
                    "kind": e["kind"], "slots": list(e["slots"]),
                    "shape": list(e["source"].shape), "source_signature": list(e["signature"]),
                    "derived_signature": list(e["derived_signature"]),
                    "source_sha256": e["source_sha256"], "derived_sha256": e["derived_sha256"],
                    "source_version": e["version"], "derived_version": e["derived_version"],
                    "source_guard": "tracked_version" if e["version"] is not None else "inference_identity_immutable",
                    "derived_guard": "tracked_version" if e["derived_version"] is not None else "inference_identity_immutable",
                } for e in self._entries],
                "explicit_hash_revalidations": 0,
            }

    def _lookup(self, kind, source):
        entry = self._by_kind.get(kind, {}).get(_signature(source))
        if entry is None:
            raise ValueError(f"F25 unregistered {kind} parent table; lazy registration is forbidden")
        if _version(source) != entry["version"]:
            raise RuntimeError("F25 original centroid version changed")
        if (_signature(entry["derived"]) != entry["derived_signature"]
                or _version(entry["derived"]) != entry["derived_version"]):
            raise RuntimeError("F25 derived centroid identity/version changed")
        return entry["derived"]

    def assert_unchanged(self):
        with torch.cuda.device(self.device):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("F25 hash revalidation must be outside graph capture and timing")
            for entry in self._entries:
                # A captured graph retains the old pointers even if the pool
                # later rebinds a slot. Check live bindings as well as retained
                # tensors; strong references alone cannot detect replacement.
                book = getattr(self.pool, entry["kind"] + "_book").cb16
                for slot in entry["slots"]:
                    current = book[slot]
                    if _signature(current) != entry["signature"]:
                        raise RuntimeError("F25 registered pool slot binding changed")
                    self._lookup(entry["kind"], current)
                source, derived = entry["source"], self._lookup(entry["kind"], entry["source"])
                _prove_cast(source, derived)
                if _hash(source) != entry["source_sha256"] or _hash(derived) != entry["derived_sha256"]:
                    raise RuntimeError("F25 immutable centroid content changed")
            self.receipt["explicit_hash_revalidations"] += 1
        return self.receipt

    def wrap(self, extension, variant):
        if set(kinds_for(variant)) - set(self.kinds):
            raise ValueError("F25 variant requires unregistered cache kinds")
        return _CentroidAdapter(extension, self, variant)


class _CentroidAdapter:
    def __init__(self, extension, cache, variant):
        self.extension, self.cache, self.variant = extension, cache, variant
        self.kinds = kinds_for(variant)

    def __getattr__(self, name):
        return getattr(self.extension, name)

    def residual_cuda(self, q, ki, vi, kc, vc, *tail):
        if len(tail) != 14:
            raise TypeError("F25 residual_cuda requires the unchanged16-tensor/3-scalar ABI")
        if "k" in self.kinds:
            kc = self.cache._lookup("k", kc)
        if "v" in self.kinds:
            vc = self.cache._lookup("v", vc)
        return self.extension.residual_cuda(q, ki, vi, kc, vc, *tail)
