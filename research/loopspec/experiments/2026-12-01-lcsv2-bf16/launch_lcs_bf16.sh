#!/usr/bin/env bash
# Same BF16/invariant math profile as the paired task-one measurements.
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?Set an unused physical GPU pair after host preflight}"
: "${MODEL_PATH:?Set the Ouro-2.6B-Thinking checkpoint path}"
LCS_REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)
LCS_OCCUPANCY=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,process_name --format=csv,noheader)
if [[ -n "$LCS_OCCUPANCY" ]]; then
    printf 'Selected GPUs are occupied; refusing to start:\n%s\n' "$LCS_OCCUPANCY" >&2
    exit 1
fi
export SPECVQ_GEMM_FULL_PRECISION=1 SPECVQ_INVARIANT_MATH=1 OMP_NUM_THREADS=4
export PYTHONPATH="$LCS_REPO_ROOT/research/loopspec/experiments/2026-11-30-specvq/hooks:$LCS_REPO_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m sglang.launch_server \
    --model-path "$MODEL_PATH" --trust-remote-code --host 127.0.0.1 --port "${PORT:-31550}" \
    --tp-size 2 --dtype bfloat16 --context-length 8192 --max-running-requests 32 \
    --mem-fraction-static .85 --disable-radix-cache --chunked-prefill-size 512 \
    --random-seed 0 --stream-interval 1 --return-output-ids --attention-backend triton \
    --sampling-backend pytorch --page-size 1 --incremental-streaming-output \
    --disable-overlap-schedule --cuda-graph-backend-decode full \
    --cuda-graph-bs-decode 1 2 4 8 16 32 --cuda-graph-backend-prefill disabled \
    --decode-log-interval 10 --ouro-decode-profile optimized --triton-attention-num-kv-splits 8 \
    --enable-fp32-lm-head --speculative-algorithm LCS_V2 --lcs-decoupled-layers 4 "$@"
