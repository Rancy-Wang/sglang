#!/usr/bin/env bash
# Source this file from the isolated SGLang checkout on the selected host.
umask 077
export D2_ROOT="$HOME/experiments/loopspec/2026-12-26-varloop-dflash2"
export D2_REPO="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
export D2_SPEC=/homes/ruoxi07/repo/SpecForge-varloop-test
if [[ $D2_REPO != /homes/ruoxi07/repo/sglang-20261226-varloop-d2 || $PWD != "$D2_REPO" ]]; then
  echo "Source from the independent VarLoop checkout only" >&2
  return 1
fi
export D2_VENV=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv
export D2_PYTHON="$D2_VENV/bin/python"
export PATH="$D2_VENV/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:$PATH"
HOST_TAG=$(hostname -s)
export TMPDIR="$D2_ROOT/tmp/$HOST_TAG"
export TEMP="$TMPDIR"
export TMP="$TMPDIR"
export TORCHINDUCTOR_CACHE_DIR="$D2_ROOT/inductor/$HOST_TAG"
export TRITON_CACHE_DIR="$D2_ROOT/triton/$HOST_TAG"
export HF_HOME="$D2_ROOT/hf"
export HF_DATASETS_CACHE="$D2_ROOT/datasets/hf-cache"
export XDG_CACHE_HOME="$D2_ROOT/xdg"
export CUDA_CACHE_PATH="$D2_ROOT/cuda-cache/$HOST_TAG"
export SGLANG_CACHE_DIR="$D2_ROOT/sglang-cache/$HOST_TAG"
export PIP_CACHE_DIR="$D2_ROOT/pip"
export PYTHONPYCACHEPREFIX="$D2_ROOT/pycache/$HOST_TAG"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$D2_SPEC:$D2_REPO/python"
export NCCL_DEBUG=WARN
export NCCL_DEBUG_FILE="$D2_ROOT/logs/nccl-%h-%p.log"
unset PYTORCH_NO_CUDA_MEMORY_CACHING
mkdir -p \
  "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$HF_HOME" \
  "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$SGLANG_CACHE_DIR" \
  "$PIP_CACHE_DIR" "$PYTHONPYCACHEPREFIX" "$D2_ROOT/logs" "$D2_ROOT/prompts" "$D2_ROOT/datasets" \
  "$D2_ROOT/seed-checkpoints" "$D2_ROOT/checkpoints" "$D2_ROOT/evidence" \
  "$D2_ROOT/results" "$D2_ROOT/locks"
export NETRC=/homes/ruoxi07/.netrc
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_DIR="$D2_ROOT/wandb/$HOST_TAG/runs"
export WANDB_CACHE_DIR="$D2_ROOT/wandb/$HOST_TAG/cache"
export WANDB_DATA_DIR="$D2_ROOT/wandb/$HOST_TAG/data"
export WANDB_ARTIFACT_DIR="$D2_ROOT/wandb/$HOST_TAG/artifacts"
export WANDB_CONFIG_DIR="$D2_ROOT/wandb/$HOST_TAG/config"
export WANDB_SILENT=true WANDB_DISABLE_CODE=true
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR" "$WANDB_CONFIG_DIR"
export REPO="$D2_REPO" ROOT="$D2_ROOT" PAPER="$D2_ROOT"
export D2_MODELS="$HOME/models"
export D2_TASK="$REPO/research/loopspec/experiments/2026-12-26-varloop-dflash2"
export SGLANG_DISABLE_LEAN_ATTENTION=1 SGLANG_RECURRENT_AR_CDB=0
export HF_HUB_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
unset PYTHONOPTIMIZE
umask 077
