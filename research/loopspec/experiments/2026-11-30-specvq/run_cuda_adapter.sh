#!/usr/bin/env bash
set -euo pipefail
repo=/homes/ruoxi07/repo/sglang-vqplus-kernel
root=/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq
source "$repo/research/loopspec/experiments/2026-11-23-loopvq-reproduction/a10_target_env.sh"
export PYTHONPATH="$repo/python" CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0 TORCH_EXTENSIONS_DIR="$root/extensions"
export CUDA_VISIBLE_DEVICES="$1"
label="${2:-adapter-r6}"
trap 'echo $? > "$root/$label.exit"' EXIT
[[ -n "${TMUX:-}" ]]
[[ -z "$(nvidia-smi -i "$1" --query-compute-apps=pid --format=csv,noheader)" ]]
cd "$repo"
git rev-parse HEAD > "$root/$label.sha"
runner=()
if [[ "${3:-}" == memcheck ]]; then
    runner=(/usr/bin/compute-sanitizer --tool memcheck --error-exitcode 86)
fi
"${runner[@]}" "$LOOPVQ_PYTHON" -u research/loopspec/experiments/2026-11-30-specvq/check_cuda_adapter.py --output "$root/$label.json" > "$root/$label.log" 2>&1
