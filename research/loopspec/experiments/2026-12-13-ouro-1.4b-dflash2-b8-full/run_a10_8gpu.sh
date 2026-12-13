#!/usr/bin/env bash
# Launch inside dedicated A10 tmux session ouro-1.4b-dflash2-train-a10. Single-node 8-GPU colocated.
set -euo pipefail
D2_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$D2_SCRIPT_DIR/env.sh"
[[ $(hostname -s) == a10 ]]
mode=$1
run_name=$2
shift 2
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
run_dir="$D2_ROOT/checkpoints/$run_name"
mkdir -p "$run_dir"
log="$D2_ROOT/logs/$run_name.log"
exit_file="$D2_ROOT/logs/$run_name.exit"
[[ ! -e "$exit_file" ]]

# Refuse launch if any foreign compute app or >50 MiB GPU allocation exists.
apps=$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)
if [[ -n "$apps" ]]; then
  echo "Refusing launch: active GPU compute apps detected:" >&2
  echo "$apps" >&2
  exit 3
fi
max_mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -n1)
if (( max_mem > 50 )); then
  echo "Refusing launch: max GPU memory used is ${max_mem} MiB (> 50 MiB)" >&2
  exit 3
fi

finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$exit_file"
  nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > "$D2_ROOT/logs/$run_name-final-gpu.txt" || true
  exit "$code"
}
trap finish EXIT

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
args=(--topology colocated --batch-size 2 --accumulation 4 --epochs 1 --output "$run_dir")
if [[ "$mode" == full ]]; then
  args+=(--formal-gates "$D2_ROOT/evidence/a10-8gpu-full-gates.json" --wandb-mode online --wandb-name ouro-1.4b-thinking-dflash2-b8-full-a10)
elif [[ "$mode" == smoke ]]; then
  args+=(--wandb-mode disabled)
else
  echo "Unknown mode: $mode" >&2
  exit 2
fi

"$D2_PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 8 "$D2_SCRIPT_DIR/train_epoch.py" "${args[@]}" "$@" 2>&1 | tee "$log"

if [[ "$mode" == full ]]; then
  "$D2_PYTHON" -u "$D2_SCRIPT_DIR/export_epoch.py" --run "$run_dir" 2>&1 | tee "$D2_ROOT/logs/$run_name-export.log"
  "$D2_PYTHON" -u "$D2_SCRIPT_DIR/preflight.py" serving --gpu 0 --draft-dir /homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2 --output "$D2_ROOT/evidence/$run_name-serving-parity" 2>&1 | tee "$D2_ROOT/logs/$run_name-serving-parity.log"
fi
