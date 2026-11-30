# Active context

- User requests <=3% gap, fixed residual format optimization max20 new rounds; storage/attention codesign max20 reasoning rounds with2 discussing agents.
- Baseline local/remote HEAD e53118d1c on loopspec-test. Historical R1–R20 retained R13; all historical evidence remains in2026-11-27-residualquant-profile. Current code has later40K support.
- Task root research/loopspec/experiments/2026-11-30-vqplus-3pct. Read draft.md and plan.md first.
- Metric discrepancy: historical11.4% is vsBF16 full-service, user names originalVQ. User confirmed original VQ (no residual) as the acceptance comparator; BF16 is auxiliary.
- X5 session22965, socket /tmp/vq3-20261130-x5.sock, shell144119. A10 session61730, socket /tmp/vq3-20261130-a10.sock, shell3508356, ruoxi07@a10.mit.edu. Connections established and retained. A10 all8A10080GB GPUs empty at initial check; memory/space adequate. Recheck before GPU jobs.
- Remote root /homes/ruoxi07/repo/sglang-vqplus-kernel. Source clean and sameSHA. Environment loader sourced; version query pending.
- F01 source4967d1970 is compiling/running on A10GPU2 in frozen remote worktree /homes/ruoxi07/repo/sglang-vq3-f01. Main checkout concurrently advanced with unrelated SpecVQ work; fixed reader/encoder unchanged. F02 adds immediate pair consumption and three-arm harness. Actual manifest book is /homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft. Wrong original-book pairing was rejected by hash assertion before compilation.
- Agents codesign_accuracy and codesign_kernel own separate report files; fixed_audit reviews source. Do not overwrite their files or count discussions as GPU experiments.
