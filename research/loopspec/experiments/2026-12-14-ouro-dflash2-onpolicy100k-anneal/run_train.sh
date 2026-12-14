#!/usr/bin/env bash
# Launch 8-GPU (or 2x4-GPU IB-NCCL) Stage-2 cosine annealing continuation cleanly inside tmux.
set -euo pipefail
D2_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$D2_SCRIPT_DIR/env.sh"

model_key=$1      # ouro-2.6b | ouro-1.4b
mode=$2           # full | smoke
run_name=$3
gpus=$4           # comma-separated GPUs on this node, e.g. 0,1,2,3
nnodes=$5         # 1 or 2
node_rank=$6      # 0 or 1
master_addr=$7    # IB IP of node 0
rdzv_port=$8
shift 8

[[ "$run_name" =~ ^[a-zA-Z0-9_-]+$ ]]
host=$(hostname -s)
export CUDA_VISIBLE_DEVICES="$gpus"

nproc=$("$D2_PYTHON" - "$gpus" "$host" <<'PY'
import subprocess, sys
gpus, host = sys.argv[1].split(","), sys.argv[2]
for g in gpus:
    max_mib = 3500 if (host == "a11" and g in {"4", "5", "6", "7"}) else 50
    mem = subprocess.check_output(
        ["nvidia-smi", "-i", g, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    idx, mib = [x.strip() for x in mem.split(",")]
    if int(mib) > max_mib:
        raise SystemExit(f"Refusing train launch on {host} GPU {idx}: {mib} MiB > {max_mib}")
    apps = subprocess.check_output(
        ["nvidia-smi", "-i", g, "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
        text=True,
    ).strip()
    for line in apps.splitlines():
        if not line.strip():
            continue
        pid = line.split(",")[0].strip()
        ps = subprocess.check_output(["ps", "-o", "user=,args=", "-p", pid], text=True).strip()
        if not (host == "a11" and ps.startswith("ruoxi07 ") and "pipeline/retriever.py" in ps):
            raise SystemExit(f"Refusing train launch: foreign app on {host} GPU {g}: pid={pid} ({ps})")
print(len(gpus))
PY
)

run_dir="$D2_ROOT/checkpoints/$run_name"
data_dir="$D2_ROOT/datasets/$model_key-onpolicy100k"
mkdir -p "$run_dir"
log="$D2_ROOT/logs/$run_name-$host.log"
exit_file="$D2_ROOT/logs/$run_name-$host.exit"
[[ ! -e "$exit_file" ]]

finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$exit_file"
  nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > "$D2_ROOT/logs/$run_name-$host-final-gpu.txt" || true
  exit "$code"
}
trap finish EXIT

total_world=$((nnodes * nproc))
accum=$((64 / (total_world * 2)))
if [[ $((total_world * 2 * accum)) -ne 64 ]]; then
  echo "Invalid world=$total_world for GBS=64, micro_bs=2" >&2
  exit 2
fi

args=(
  --model-key "$model_key"
  --data "$data_dir"
  --output "$run_dir"
  --batch-size 2
  --accumulation "$accum"
  --epochs 3
  --lr 0.0003
  --scheduler cosine
  --warmup-ratio 0.05
  --min-lr-ratio 0.0
)
if [[ "$mode" == full ]]; then
  args+=(
    --formal-gates "$D2_ROOT/evidence/$model_key-onpolicy100k-gates.json"
    --wandb-mode online
    --wandb-name "$model_key-dflash2-onpolicy100k-cosine-e3"
  )
elif [[ "$mode" == smoke ]]; then
  args+=(--wandb-mode disabled)
else
  echo "Unknown mode: $mode" >&2
  exit 2
fi

export MASTER_ADDR="$master_addr"
"$D2_PYTHON" -u -m torch.distributed.run \
  --nnodes="$nnodes" --nproc_per_node="$nproc" --node_rank="$node_rank" \
  --rdzv_backend=static --master_addr="$master_addr" --master_port="$rdzv_port" \
  "$D2_SCRIPT_DIR/train_anneal.py" "${args[@]}" "$@" 2>&1 | tee "$log"

if [[ "$mode" == full && "$node_rank" == 0 ]]; then
  "$D2_PYTHON" -u "$D2_SCRIPT_DIR/export_onpolicy.py" --model-key "$model_key" --run "$run_dir" 2>&1 | tee "$D2_ROOT/logs/$run_name-export.log"
fi
