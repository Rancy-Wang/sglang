#!/usr/bin/env bash
# Launch A10(GPU0-3) + A11(GPU4-7) 8-GPU colocated IB-NCCL training inside dedicated tmux sessions.
set -euo pipefail
D2_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$D2_SCRIPT_DIR/env.sh"

mode=$1
run_name=$2
node_role=$3
shift 3
[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
[[ $(hostname -s) == "$node_role" ]]

if [[ "$node_role" == a10 ]]; then
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  node_rank=0
  allowed_mib=50
elif [[ "$node_role" == a11 ]]; then
  export CUDA_VISIBLE_DEVICES=4,5,6,7
  node_rank=1
  allowed_mib=3500
else
  echo "Unknown node_role: $node_role (expected a10 or a11)" >&2
  exit 2
fi

# Strictly verify ONLY our assigned GPUs and allow only ruoxi07's standing retriever on A11 GPUs 4-7.
"$D2_PYTHON" - "$CUDA_VISIBLE_DEVICES" "$allowed_mib" <<'PY'
import subprocess, sys
gpus, max_mib = sys.argv[1], int(sys.argv[2])
mem_out = subprocess.check_output(
    ["nvidia-smi", "-i", gpus, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
    text=True,
)
for line in mem_out.strip().splitlines():
    idx, mib = [x.strip() for x in line.split(",")]
    if int(mib) > max_mib:
        raise SystemExit(f"Refusing launch: assigned GPU {idx} already uses {mib} MiB (> {max_mib} MiB)")
app_out = subprocess.check_output(
    ["nvidia-smi", "-i", gpus, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
    text=True,
).strip()
for line in app_out.splitlines():
    if not line.strip():
        continue
    pid = line.split(",")[0].strip()
    ps = subprocess.check_output(["ps", "-o", "user=,args=", "-p", pid], text=True).strip()
    if not (ps.startswith("ruoxi07 ") and "pipeline/retriever.py" in ps):
        raise SystemExit(f"Refusing launch: foreign compute app on assigned GPUs {gpus}: pid={pid} ({ps})")
PY

run_dir="$D2_ROOT/checkpoints/$run_name"
mkdir -p "$run_dir"
log="$D2_ROOT/logs/$run_name-$node_role.log"
exit_file="$D2_ROOT/logs/$run_name-$node_role.exit"
[[ ! -e "$exit_file" ]]

finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$exit_file"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > "$D2_ROOT/logs/$run_name-$node_role-final-gpu.txt" || true
  exit "$code"
}
trap finish EXIT

args=(--topology colocated --batch-size 2 --accumulation 4 --epochs 1 --output "$run_dir")
if [[ "$mode" == full ]]; then
  args+=(--formal-gates "$D2_ROOT/evidence/a10-a11-8gpu-full-gates.json" --wandb-mode online --wandb-name ouro-1.4b-thinking-dflash2-b8-full-a10-a11)
elif [[ "$mode" == smoke ]]; then
  args+=(--wandb-mode disabled)
else
  echo "Unknown mode: $mode" >&2
  exit 2
fi

export MASTER_ADDR=10.0.1.170
rdzv_port=${D2_RDZV_PORT:-29671}
"$D2_PYTHON" -u -m torch.distributed.run \
  --nnodes=2 --nproc_per_node=4 --node_rank="$node_rank" \
  --rdzv_backend=c10d --rdzv_endpoint="10.0.1.170:$rdzv_port" --rdzv_id="$run_name" \
  "$D2_SCRIPT_DIR/train_epoch.py" "${args[@]}" "$@" 2>&1 | tee "$log"

if [[ "$mode" == full && "$node_rank" == 0 ]]; then
  "$D2_PYTHON" -u "$D2_SCRIPT_DIR/export_epoch.py" --run "$run_dir" 2>&1 | tee "$D2_ROOT/logs/$run_name-export.log"
  CUDA_VISIBLE_DEVICES=0 "$D2_PYTHON" -u "$D2_SCRIPT_DIR/preflight.py" serving --gpu 0 --draft-dir /homes/ruoxi07/models/Ouro-1.4B-Thinking-DFlash2 --output "$D2_ROOT/evidence/$run_name-serving-parity" 2>&1 | tee "$D2_ROOT/logs/$run_name-serving-parity.log"
fi
