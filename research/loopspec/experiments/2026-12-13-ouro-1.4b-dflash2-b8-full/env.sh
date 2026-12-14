#!/usr/bin/env bash
# Source from a login shell on A10. Keeps all caches/logs/checkpoints off the root filesystem.
export D2_ROOT=/homes/ruoxi07/experiments/loopspec/2026-12-13-ouro-1.4b-dflash2-b8-full
export D2_REPO=/homes/ruoxi07/repo/sglang-ouro14b-dflash2
export D2_SPEC=/homes/ruoxi07/repo/SpecForge-dflash2
export D2_VENV=/homes/ruoxi07/experiments/loopspec/2026-12-04-ouro-dflash2-b8-full/venv
export D2_PYTHON="$D2_VENV/bin/python"
export PATH="$D2_VENV/bin:/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/venv/bin:$PATH"
export TMPDIR="$D2_ROOT/tmp/$(hostname -s)"
export TORCHINDUCTOR_CACHE_DIR="$D2_ROOT/inductor/$(hostname -s)"
export TRITON_CACHE_DIR="$D2_ROOT/triton/$(hostname -s)"
export HF_HOME="$D2_ROOT/hf"
export HF_DATASETS_CACHE="$D2_ROOT/datasets"
export XDG_CACHE_HOME="$D2_ROOT/xdg"
export CUDA_CACHE_PATH="$D2_ROOT/cuda-cache/$(hostname -s)"
export PIP_CACHE_DIR="$D2_ROOT/pip"
export PYTHONPYCACHEPREFIX="$D2_ROOT/pycache"
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export CUDA_HOME=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/cuda13/nvidia/cu13
export LD_LIBRARY_PATH=/homes/ruoxi07/experiments/loopspec/tp2-20261106/environment/compat:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$D2_SPEC:$D2_REPO/python"
export MASTER_ADDR=${MASTER_ADDR:-10.0.1.170}
export NCCL_SOCKET_IFNAME=ibp169s0f1 GLOO_SOCKET_IFNAME=ibp169s0f1 NCCL_IB_HCA=mlx5_1 NCCL_IB_DISABLE=0
export NCCL_DEBUG=INFO
export NCCL_DEBUG_FILE="$D2_ROOT/logs/nccl-%h-%p.log"
unset PYTORCH_NO_CUDA_MEMORY_CACHING
mkdir -p "$TMPDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH" "$PIP_CACHE_DIR" "$D2_ROOT/logs" "$D2_ROOT/checkpoints" "$D2_ROOT/evidence"
# Read existing credentials without copying or echoing them. All SDK writes stay here.
export NETRC=/homes/ruoxi07/.netrc
export WANDB_BASE_URL=https://api.wandb.ai
export WANDB_DIR="$D2_ROOT/wandb/runs"
export WANDB_CACHE_DIR="$D2_ROOT/wandb/cache"
export WANDB_DATA_DIR="$D2_ROOT/wandb/data"
export WANDB_ARTIFACT_DIR="$D2_ROOT/wandb/artifacts"
export WANDB_CONFIG_DIR="$D2_ROOT/wandb/config"
export WANDB_SILENT=true WANDB_DISABLE_CODE=true
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_DATA_DIR" "$WANDB_ARTIFACT_DIR" "$WANDB_CONFIG_DIR"
