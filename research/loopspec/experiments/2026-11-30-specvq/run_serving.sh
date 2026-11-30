#!/usr/bin/env bash
set -euo pipefail
repo=/homes/ruoxi07/repo/sglang-specvq
root=/homes/ruoxi07/experiments/loopvq/2026-11-30-specvq
source "$repo/research/loopspec/experiments/2026-11-23-loopvq-reproduction/a10_target_env.sh"
export PYTHONPATH="$repo/python" CC=/usr/bin/gcc-13 CXX=/usr/bin/g++-13
export MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=8.0 TORCH_EXTENSIONS_DIR="$root/extensions"
kind="$1"; gpus="$2"; port="$3"; attempt="${4:-r6}"; profile="${5:-fixed8}"
trap 'echo $? > "$root/serve-$kind-$attempt.exit"' EXIT
[[ -n "${TMUX:-}" ]]
cd "$repo"
head_options=()
if [[ "${6:-}" == fp32 ]]; then head_options=(--fp32-head); fi
if [[ "${7:-}" == full ]]; then head_options+=(--full-reduce); fi
if [[ "${8:-}" == invariant ]]; then head_options+=(--invariant-math); fi
book=()
if [[ "$kind" == vq ]]; then
    book=(--book "$LOOPVQ_TASK_ROOT/artifacts/ouro_2p6b_think_loopvq8b_g16_lvgqe2e")
elif [[ "$kind" == vqplus ]]; then
    book=(--book /homes/ruoxi07/experiments/loopvq/2026-11-26-residual/artifacts/residual-ft)
fi
"$LOOPVQ_PYTHON" -u research/loopspec/experiments/2026-11-30-specvq/check_serving.py --root "$root" --model "$LOOPVQ_MODEL" --kind "$kind" --gpus "$gpus" --port "$port" "${book[@]}" "${head_options[@]}" --attempt "$attempt" --graph-profile "$profile" > "$root/serve-$kind-$attempt.log" 2>&1
