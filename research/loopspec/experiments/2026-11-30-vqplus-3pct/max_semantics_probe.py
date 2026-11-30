# SPDX-License-Identifier: Apache-2.0
"""F23 isolated raw-bit max gate; this is not an attention latency benchmark."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch


SEED = 2026113023
_CONSTANTS = {
    "positive_zero": 0x00000000,
    "negative_zero": 0x80000000,
    "positive_min_subnormal": 0x00000001,
    "negative_min_subnormal": 0x80000001,
    "positive_max_subnormal": 0x007FFFFF,
    "negative_max_subnormal": 0x807FFFFF,
    "positive_min_normal": 0x00800000,
    "negative_min_normal": 0x80800000,
    "positive_max_finite": 0x7F7FFFFF,
    "negative_max_finite": 0xFF7FFFFF,
    "positive_infinity": 0x7F800000,
    "negative_infinity": 0xFF800000,
    "positive_qnan": 0x7FC00001,
    "negative_qnan": 0xFFC54321,
    "positive_snan": 0x7F800001,
    "negative_snan": 0xFFA54321,
}


class MaxSemanticsError(RuntimeError):
    def __init__(self, report):
        super().__init__("F23 max semantics mismatch; candidate rejected")
        self.report = report


def integer_max_bits(bits, counts):
    """IEEE numeric max with +0 > -0, NaNs ignored, and -Inf initialization.

    Only integer operations are used: no host FP32 conversion, NaN quieting,
    host fmax implementation, or host subnormal/FTZ policy enters the oracle.
    """
    raw = bits.to(torch.int64) & 0xFFFFFFFF
    positions = torch.arange(raw.shape[1], dtype=torch.int64)[None, :]
    valid = (positions < counts.to(torch.int64)[:, None]) & ((raw & 0x7FFFFFFF) <= 0x7F800000)
    ordered = torch.where((raw & 0x80000000) != 0, raw ^ 0xFFFFFFFF, raw ^ 0x80000000)
    ordered = torch.where(valid, ordered, 0x007FFFFF)  # Ordered key of -Inf.
    maximum = ordered.max(dim=1).values
    decoded = torch.where((maximum & 0x80000000) != 0,
                          maximum ^ 0x80000000, maximum ^ 0xFFFFFFFF)
    return decoded.to(torch.int32)


def corpus_batches(cap, chunk_rows=256):
    """All counts and full-CAP position sweeps, with bounded host/device memory."""
    if cap not in (1024, 1280) or chunk_rows < 1:
        raise ValueError("F23 corpus requires CAP1024/1280 and positive chunk_rows")
    generator = torch.Generator(device="cpu").manual_seed(SEED + cap)
    positions = torch.arange(cap, dtype=torch.int64)[None, :]
    # base / exceptional last live token. Every count sees each case.
    mixed = {
        "mixed_signed_zero": (0x80000000, 0x00000000),
        "nan_then_positive_finite": (0x7F800001, 0x3F800000),
        "nan_then_negative_finite": (0xFFC00001, 0xBF800000),
        "nan_then_negative_zero": (0xFFA12345, 0x80000000),
        "finite_then_nan": (0xBF800000, 0x7FC54321),
        "negative_inf_then_subnormal": (0xFF800000, 0x80000001),
        "negative_subnormal_then_zero": (0x80000001, 0x80000000),
        "zero_then_positive_subnormal": (0x00000000, 0x00000001),
        "negative_inf_then_positive_inf": (0xFF800000, 0x7F800000),
    }
    families = [("constant/" + name, value, None) for name, value in _CONSTANTS.items()]
    families += [("mixed/" + name, base, one) for name, (base, one) in mixed.items()]
    families += [("random/" + str(i), None, None) for i in range(4)]
    for name, base, one in families:
        for begin in range(0, cap + 1, chunk_rows):
            counts = torch.arange(begin, min(begin + chunk_rows, cap + 1), dtype=torch.int32)
            rows = counts.numel()
            if base is None:
                bits = torch.randint(0, 1 << 32, (rows, cap), generator=generator, dtype=torch.int64)
            else:
                bits = torch.full((rows, cap), base, dtype=torch.int64)
                if one is not None:
                    bits[torch.arange(rows), (counts.to(torch.int64) - 1).clamp_min(0)] = one
            # A wrong masked-tail read would usually promote the maximum to +Inf.
            bits = torch.where(positions < counts.to(torch.int64)[:, None], bits, 0x7F800000)
            yield name, begin, bits.to(torch.int32), counts
    sweeps = {
        "positive_zero_among_negative_zero": (0x80000000, 0x00000000),
        "negative_zero_among_nan": (0x7FC12345, 0x80000000),
        "positive_finite_among_nan": (0xFF812345, 0x3F800000),
        "negative_finite_among_nan": (0x7F800001, 0xBF800000),
        "positive_min_subnormal": (0xFF800000, 0x00000001),
        "negative_min_subnormal": (0xFF800000, 0x80000001),
        "positive_max_subnormal": (0xFF800000, 0x007FFFFF),
        "negative_max_subnormal": (0xFF800000, 0x807FFFFF),
    }
    for name, (base, one) in sweeps.items():
        for begin in range(0, cap, chunk_rows):
            offsets = torch.arange(begin, min(begin + chunk_rows, cap))
            bits = torch.full((offsets.numel(), cap), base, dtype=torch.int64)
            bits[torch.arange(offsets.numel()), offsets] = one
            counts = torch.full((offsets.numel(),), cap, dtype=torch.int32)
            yield "offset/" + name, begin, bits.to(torch.int32), counts


def verify_max_semantics(extension, device, cap, chunk_rows=256):
    start = time.monotonic()
    report = {
        "cap": cap, "seed": SEED + cap, "chunk_rows": chunk_rows,
        "count_range_inclusive": [0, cap], "count_zero_is_diagnostic_only": True,
        "input_dtype": "raw_INT32_bits", "comparison": "INT32_bitwise",
        "oracle": "integer_sortable_IEEE_key_ignore_NaN_initialize_negative_infinity",
        "case_count": 0, "input_value_count": 0, "family_case_counts": {},
        "old_new_mismatches": 0, "old_oracle_mismatches": 0, "new_oracle_mismatches": 0,
        "first_failures": [], "status": "running",
    }
    digest = hashlib.sha256()
    for family, case_offset, bits, counts in corpus_batches(cap, chunk_rows):
        digest.update(family.encode() + b"\0")
        digest.update(bits.numpy().tobytes())
        digest.update(counts.numpy().tobytes())
        expected = integer_max_bits(bits, counts)
        old, new = extension.max_semantics_check(bits.to(device), counts.to(device))
        old, new = old.cpu(), new.cpu()  # Synchronize both kernels before judging.
        masks = (old != new, old != expected, new != expected)
        for name, mask in zip(("old_new_mismatches", "old_oracle_mismatches", "new_oracle_mismatches"), masks):
            report[name] += int(mask.count_nonzero().item())
        failures = (masks[0] | masks[1] | masks[2]).nonzero().flatten().tolist()
        for row in failures[:max(0, 16 - len(report["first_failures"]))]:
            report["first_failures"].append({
                "family": family, "case_or_offset": case_offset + row,
                "count": int(counts[row]),
                "old": f"0x{int(old[row]) & 0xFFFFFFFF:08x}",
                "new": f"0x{int(new[row]) & 0xFFFFFFFF:08x}",
                "expected": f"0x{int(expected[row]) & 0xFFFFFFFF:08x}",
            })
        report["case_count"] += counts.numel()
        report["input_value_count"] += bits.numel()
        report["family_case_counts"][family] = report["family_case_counts"].get(family, 0) + counts.numel()
    report["corpus_sha256"] = digest.hexdigest()
    report["elapsed_seconds"] = time.monotonic() - start
    report["status"] = "failed" if report["first_failures"] else "passed"
    print(f"F23 max semantics CAP{cap}: {report['status']}, "
          f"{report['case_count']} cases, old/new={report['old_new_mismatches']}, "
          f"old/oracle={report['old_oracle_mismatches']}, new/oracle={report['new_oracle_mismatches']}", flush=True)
    if report["status"] != "passed":
        raise MaxSemanticsError(report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import max_source
    from sglang.kernels.ops.loopvq.residual_context import context_source

    result = {
        "candidate": "F23", "status": "running", "pid": os.getpid(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "device": str(args.device), "contexts": [],
        "scope": "isolated_max_semantics_not_attention_correctness_or_performance",
        "sources": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    for name in ("max_source.py", "max_semantics_probe.py", "scale_source.py")},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    save()
    try:
        device = torch.device(args.device)
        with torch.cuda.device(device):
            result["device_name"] = torch.cuda.get_device_name(device)
            result["device_capability"] = list(torch.cuda.get_device_capability(device))
            for context in (32768, 40960):
                source = context_source(max_source.source_for(), context)
                entry = {"max_context_len": context, "source_sha256": hashlib.sha256(source.encode()).hexdigest()}
                result["contexts"].append(entry)
                save()
                extension, capacity = max_source.prepare(device, context)
                key = (context > 32768, torch.cuda.current_device())
                entry.update({"extension": extension.__file__, "actual_capacity": capacity,
                              "policy_capacity": 324,
                              "semantics": max_source._SEMANTICS_RESULTS[key],
                              "rounding": max_source._ROUNDING_RESULTS[key]})
                save()
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = repr(exc)
        if getattr(exc, "report", None) is not None:
            result["contexts"][-1]["semantics"] = exc.report
        save()
        raise
    save()


if __name__ == "__main__":
    main()
