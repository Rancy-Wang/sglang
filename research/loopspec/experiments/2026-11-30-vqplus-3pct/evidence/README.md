# Evidence inventory

The final entry points are `final-summary.json`, the two `f20-service-a13-*-audit.json` files, `f20-matrix-audit.json`, `c10-a13-cache-stress.json`, `c11-a13-audit.json` and `sanitizer-linked13/context.json`. The final report links the individual measurements. JSON results preserve paired microkernel samples, quality rows, provenance and monitoring receipts. Historical failed/contaminated attempts are retained and identified in the report; file existence does not imply acceptance.

Per repository artifact policy, service raw JSONL event streams and ordinary server/client logs remain in the local evidence tree and the A13 task directory, rather than being added as large raw-log collections to Git. The fetch/audit JSON records their sizes, SHA256 digests and independent common-barrier rate recomputation. A13 root is `/homes/ruoxi07/experiments/loopvq/2026-11-30-vqplus-3pct`; service subdirectories are `f20-service-a13-first` and `f20-service-a13-linked13`. Large tensor/codebook/model artifacts are remote only. The tiny final sanitizer summary log is retained explicitly because the report links its acceptance evidence.

`sanitizer-isolation-pair/help.txt` is verbatim tool output, including its original whitespace. Do not normalize raw diagnostic bytes to satisfy source-code whitespace checks.
