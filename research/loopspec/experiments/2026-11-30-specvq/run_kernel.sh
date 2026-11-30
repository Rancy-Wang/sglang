#!/usr/bin/env bash
set -euo pipefail
repo=/homes/ruoxi07/repo/sglang-vqplus-kernel
root=/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq
source "$repo/research/loopspec/experiments/2026-11-23-loopvq-reproduction/a10_target_env.sh"
export PYTHONPATH="$repo/python" CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13 CUDA_VISIBLE_DEVICES=0
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0 TORCH_EXTENSIONS_DIR="$root/extensions"
mkdir -p "$root"
trap 'echo $? > "$root/kernel-r1.exit"' EXIT
[[ -n "${TMUX:-}" ]]
cd "$repo"
git rev-parse HEAD > "$root/kernel-r1.sha"
"$LOOPVQ_PYTHON" -u research/loopspec/experiments/2026-11-30-specvq/check_kernel.py --output "$root/kernel-r1.json" > "$root/kernel-r1.log" 2>&1
