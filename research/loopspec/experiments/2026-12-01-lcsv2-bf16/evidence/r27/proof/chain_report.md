# Mechanical refactor chain report

- base: `467f694494` (`467f69449412`)
- branch: `HEAD` (`71f117211030`)
- proof folder: `/tmp/lcs-r27-proof`
- chain verdict: **PASS**
- commits: 5 total — 3 mechanical_provable, 2 non_mechanical_provable, 0 classification error(s)
- proofs: 3/3 PASS

| # | commit | kind | verdict | subject |
|---|--------|------|---------|---------|
| 1 | `fb9f71b41` | non_mechanical_provable | HUMAN_REVIEW | lcs-kernels(prepare,non_mechanical_provable): make attention scratch explicit |
| 2 | `f668f4ace` | mechanical_provable | PASS | lcs-kernels(attention-move,mechanical_provable): relocate paged attention kernels |
| 3 | `bcc99cf4d` | mechanical_provable | PASS | lcs-kernels(kv-move,mechanical_provable): relocate recurrent tail commit |
| 4 | `e96b690a6` | mechanical_provable | PASS | lcs-kernels(gemm-move,mechanical_provable): relocate small-row GEMM |
| 5 | `71f117211` | non_mechanical_provable | HUMAN_REVIEW | lcs-kernels(postpare,non_mechanical_provable): register relocated kernel APIs |
