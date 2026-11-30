# VQ+ fixed-format optimization and residual/attention codesign

2026-11-30. New user authorization: at most 20 fixed-format implementation/validation rounds, and at most 20 codesign reasoning rounds. Historical optimization used R1–R20 and retained R13; this task does not erase that history. Source baseline: `e53118d1c5bbce57f1f1c3c3a8a74641c1df0774`, branch `loopspec-test`.

## Evidence recovered

- Historical 11.4025% is **full-service decode throughput relative to BF16**, B16/N2048/O128, A800/TP2, 372.003 versus 419.880 token/s. It is not a measured comparison with original codebook-only VQ. The user's stated comparator is original VQ; clarification is pending, and all three arms will be reported separately.
- Current default retains payload R13 for B4–16/H8/108SM and original/grouped fallback elsewhere. Later code extends context to 40960; preserve that support. Adaptive R19/R20 remain explicit opt-in and failed wide greedy validation.
- Storage/recovery contract: shared UINT8 index per 4 channels across 4 loops, BF16 centers, signed INT4[-7,7] residual, per-token/loop/head/group32 FP16 scales, pre-RoPE K. FP32 composition/RoPE, BF16 reconstructed K/V rounding, FP32 attention accumulation. HP prefix8/recent64, page8.
- R19 reduced representative kernel latency ~128 to119 us but changed reduction/split grouping and failed full-model B32/N1024 greedy; it cannot be promoted.
- Source-backed remaining candidates: keep the complete logical reduction topology and change physical mapping; fuse pair reconstruction with immediate RoPE/dot consumption; shallow metadata prefetch. Their speed is unmeasured.
- No universal accuracy/speed guarantee follows from lower bit width. Codesign must include trained/held-out distortion, attention/logit error, service accuracy, table footprint, and measured kernel time.

## First experiment

F01 emulates 512 logical threads on 256 physical threads while preserving split boundaries, softmax logical-thread reductions, 16 logical PV warp accumulators, and final merge order. Keep the current payload source as immutable control and use a task-local candidate. Check bitwise partials/LSE/output as a stronger diagnostic in addition to the unchanged independent oracle. Reject before service timing if correctness fails or no useful kernel improvement appears.

## One-percent continuation

The user explicitly authorized ten more fixed-format rounds F21–F30. This supersedes the previous stop-at20 for this new stage and tightens both separately reported performance criteria to1%. Current F18/source/remote state is being revalidated; see [continuation-1pct-plan.md](continuation-1pct-plan.md). The original comparator clarification is resolved: actual originalVQ without residual. C08 explanation follows the fixed-format stage.
