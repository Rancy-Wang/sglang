#!/usr/bin/env bash
# Launch GPU-isolated sharded on-policy <think> generation cleanly on assigned GPUs.
set -euo pipefail
D2_SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$D2_SCRIPT_DIR/env.sh"

model_key=$1
split=$2          # smoke | train | val
run_tag=$3
gpus=$4           # comma-separated, e.g. 0,1,2,3
node_offset=$5
total_shards=$6
shift 6

[[ "$run_tag" =~ ^[a-zA-Z0-9_-]+$ ]]
host=$(hostname -s)

# Strict GPU ownership check before launch.
"$D2_PYTHON" - "$gpus" "$host" <<'PY'
import subprocess, sys
gpus, host = sys.argv[1], sys.argv[2]
for g in gpus.split(","):
    max_mib = 3500 if (host == "a11" and g in {"4", "5", "6", "7"}) else 50
    mem = subprocess.check_output(
        ["nvidia-smi", "-i", g, "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    idx, mib = [x.strip() for x in mem.split(",")]
    if int(mib) > max_mib:
        raise SystemExit(f"Refusing gen launch on {host} GPU {idx}: {mib} MiB > {max_mib}")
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
            raise SystemExit(f"Refusing gen launch: foreign app on {host} GPU {g}: pid={pid} ({ps})")
PY

mem_frac="0.82"
if [[ "$host" == a11 ]]; then
  mem_frac="0.78"
fi

if [[ "$split" == smoke ]]; then
  input_path="$D2_ROOT/prompts/train_105k.jsonl"
  out_dir="$D2_ROOT/gen/$model_key/$run_tag/train_smoke"
  extra=(--limit 100)
elif [[ "$split" == train ]]; then
  input_path="$D2_ROOT/prompts/train_105k.jsonl"
  out_dir="$D2_ROOT/gen/$model_key/$run_tag/train"
  extra=(--resume)
elif [[ "$split" == val ]]; then
  input_path="$D2_ROOT/prompts/val_1200.jsonl"
  out_dir="$D2_ROOT/gen/$model_key/$run_tag/val"
  extra=(--resume)
else
  echo "Unknown split: $split" >&2
  exit 2
fi

log="$D2_ROOT/logs/gen-$model_key-$run_tag-$split-$host.log"
exit_file="$D2_ROOT/logs/gen-$model_key-$run_tag-$split-$host.exit"
rm -f "$exit_file"

finish() {
  code=$?
  trap - EXIT
  printf '%s\n' "$code" > "$exit_file"
  exit "$code"
}
trap finish EXIT

"$D2_PYTHON" -u "$D2_SCRIPT_DIR/generate_onpolicy.py" \
  --model-key "$model_key" \
  --input "$input_path" \
  --output-dir "$out_dir" \
  --gpus "$gpus" \
  --node-shard-offset "$node_offset" \
  --total-shards "$total_shards" \
  --mem-fraction-static "$mem_frac" \
  "${extra[@]}" "$@" 2>&1 | tee "$log"
