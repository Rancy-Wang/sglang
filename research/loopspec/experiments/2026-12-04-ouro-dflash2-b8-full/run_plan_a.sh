#!/usr/bin/env bash
# Launch inside the explicitly named task tmux sessions. No SSH forwarding.
set -euo pipefail
D2_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$D2_SCRIPT_DIR/env.sh"
role=$1
run_name=$2
shift 2
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
run_dir="$D2_ROOT/checkpoints/$run_name"
token_file="$D2_ROOT/control/$run_name.token"
mkdir -p "$run_dir" "$D2_ROOT/control"
[[ -s "$token_file" ]]
log="$D2_ROOT/logs/$run_name-$role.log"
exit_file="$D2_ROOT/logs/$run_name-$role.exit"
[[ ! -e "$exit_file" ]]
monitor_pid=''
finish() {
  code=$?
  trap - EXIT
  if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; fi
  printf '%s\n' "$code" > "$exit_file"
  nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > "$D2_ROOT/logs/$run_name-$role-final-gpu.txt" || true
  exit "$code"
}
trap finish EXIT
"$D2_PYTHON" -u "$D2_SCRIPT_DIR/monitor_plan_a.py" --run "$run_dir" --output "$D2_ROOT/logs/$run_name-$role-monitor.jsonl" &
monitor_pid=$!
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
# NCCL is confined to local A10 ranks. Capture uses independent TP1 processes.
export MASTER_ADDR=127.0.0.1 NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo NCCL_IB_DISABLE=1
if [[ "$role" == capture ]]; then
  [[ $(hostname -s) == a12 ]]
  "$D2_PYTHON" -u "$D2_SCRIPT_DIR/remote_capture.py" --token-file "$token_file" --output "$run_dir/remote-capture" "$@" 2>&1 | tee "$log"
elif [[ "$role" == train || "$role" == full ]]; then
  [[ $(hostname -s) == a10 ]]
  args=()
  if [[ "$role" == full ]]; then args+=(--formal-gates "$D2_ROOT/evidence/plan-a-full-gates.json" --wandb-mode online --wandb-name ouro-2.6b-thinking-dflash2-b8-full-a10-a12); fi
  "$D2_PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 8 "$D2_SCRIPT_DIR/train_epoch.py" \
    --topology remote_capture --batch-size 2 --accumulation 4 --epochs 1 --output "$run_dir" \
    --capture-token-file "$token_file" "${args[@]}" "$@" 2>&1 | tee "$log"
  if [[ "$role" == full ]]; then
    # A12 ACKs each CLOSE only after releasing its Capture. Check coordinator too.
    for ((i=0;i<90;i++)); do
      [[ -f "$D2_ROOT/logs/$run_name-capture.exit" ]] && break
      sleep 2
    done
    [[ $(cat "$D2_ROOT/logs/$run_name-capture.exit") == 0 ]]
    "$D2_PYTHON" -u "$D2_SCRIPT_DIR/export_epoch.py" --run "$run_dir" 2>&1 | tee "$D2_ROOT/logs/$run_name-export.log"
    "$D2_PYTHON" -u "$D2_SCRIPT_DIR/bench_dflash2_2k.py" --repo "$D2_REPO" \
      --model /homes/ruoxi07/models/Ouro-2.6B-Thinking --model-kind ouro \
      --fixture /homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json \
      --output "$D2_ROOT/results/$run_name" --cache-dir "$D2_ROOT/sglang-cache" \
      --gpu 0 --port 31985 --python "$D2_PYTHON" --methods ar dflash2 --batches 1 2 4 8 16 \
      --gen-len 128 --repeats 2 --draft-model /homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2 \
      2>&1 | tee "$D2_ROOT/logs/$run_name-benchmark.log"
  fi
else
  exit 2
fi
