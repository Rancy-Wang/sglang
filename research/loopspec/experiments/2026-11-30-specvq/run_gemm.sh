#!/usr/bin/env bash
set -euo pipefail
repo=/homes/ruoxi07/repo/sglang-specvq
root=/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq
source "$repo/research/loopspec/experiments/2026-11-23-loopvq-reproduction/a10_target_env.sh"
export PYTHONPATH="$repo/python" CUDA_VISIBLE_DEVICES="$1"
[[ -n "${TMUX:-}" ]]
[[ -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" ]]
label=gemm-r9-ouro
trap 'echo $? > "$root/$label.exit"' EXIT
"$LOOPVQ_PYTHON" -u "$repo/research/loopspec/experiments/2026-11-30-specvq/check_gemm.py" --model "$LOOPVQ_MODEL" --output "$root/$label.json" > "$root/$label.log" 2>&1
