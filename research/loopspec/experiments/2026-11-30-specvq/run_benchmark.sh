#!/usr/bin/env bash
set -euo pipefail
repo=/homes/ruoxi07/repo/sglang-specvq
root=/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq
source "$repo/research/loopspec/experiments/2026-11-23-loopvq-reproduction/a10_target_env.sh"
export PYTHONPATH="$repo/python" CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0 TORCH_EXTENSIONS_DIR="$root/extensions"
[[ -n "${TMUX:-}" ]]
bs="$1";gpus="$2";port="$3"
trap 'echo $? > "$root/benchmark-bs$bs.exit"' EXIT
cd "$repo"
"$LOOPVQ_PYTHON" -u research/loopspec/experiments/2026-11-30-specvq/benchmark_aime25.py \
    --root "$root" --workload "$root/aime25-inputs.json" --model "$LOOPVQ_MODEL" \
    --book "$LOOPVQ_TASK_ROOT/artifacts/ouro_2p6b_think_loopvq8b_g16_lvgqe2e" \
    --residual-book /homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft \
    --gpus "$gpus" --bs "$bs" --port "$port" > "$root/benchmark-bs$bs.log" 2>&1
