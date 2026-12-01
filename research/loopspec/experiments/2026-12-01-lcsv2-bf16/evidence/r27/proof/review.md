# R27 relocation audit

Base 467f69449412 to 71f117211030. Full chain verifier executed locally: all three relocation proofs PASS.

Prepare fb9f71b41 redesigns the call boundary: the same partial/lse/splits owned by PagedMQAttention become explicit static-method arguments. Every launch argument, stride, dtype check, output and scratch lifetime is preserved. This de-self signature change is not a pure relocation. The additional record is documentation.

Postpare 71f117211 adds three lazy KernelSpecs without loading GPU implementations, includes their public APIs in the inventory test, and replaces the oracle's stale path with a namespace import. It contains no moved definitions or arithmetic changes.

Authored headers in the proofs contain only docstrings and the original dependencies. The GEMM backend remains the existing SRT invariant implementation; this move does not create a second backend or singleton. No delegate shim is left. All call sites use the new namespace. The proof certifies relocation, not GPU correctness.

Local namespace collection lacks orjson. Remote complete environment: 69 passed, one pre-existing failure from the unrelated root ops/loopvq directory absent from ops.__all__. The three new inventory targets passed. GPU oracle results are recorded separately.
