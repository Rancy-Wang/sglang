# Source only in a dedicated Ouro relay session. No CUDA discovery here.
set -euo pipefail
umask 077
S=/homes/ruoxi07/repo/sglang-20261230-ouro-lcsh
F=/homes/ruoxi07/repo/SpecForge-ouro-lcsh-test
X=/homes/ruoxi07/experiments/loopspec
R=$X/2026-12-30-ouro-2.6b-lcsh-dflash2
D=$S/research/loopspec/experiments/2026-12-30-ouro-2.6b-lcsh-dflash2
V=$X/2026-12-04-ouro-dflash2-b8-full/venv
host=$(hostname -s)
[[ "$host" == a10 || "$host" == a11 ]]
[[ -n "${TMUX:-}" && "$PWD" == "$S" && "$(git rev-parse HEAD)" == "$OL30_PIN" ]]
[[ "$(git branch --show-current)" == loopspec-test && -z "$(git status --porcelain)" ]]
[[ "$(git -C "$F" rev-parse HEAD)" == d2757f855acfea2d77fb3ddbd550ac882a34eb71 ]]
[[ "$(git -C "$F" branch --show-current)" == test && -z "$(git -C "$F" status --porcelain)" ]]
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$F:$S/python" PATH="$V/bin:$X/tp2-20261106/environment/venv/bin:$PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_HOME="$X/tp2-20261106/environment/cuda13/nvidia/cu13"
export LD_LIBRARY_PATH="$X/tp2-20261106/environment/compat:$CUDA_HOME/lib:${LD_LIBRARY_PATH:-}"
export NETRC=/homes/ruoxi07/.netrc WANDB_BASE_URL=https://api.wandb.ai
export WANDB_DIR="$R/wandb/$host" WANDB_CACHE_DIR="$R/wandb-cache/$host" WANDB_CONFIG_DIR="$R/wandb-config/$host" WANDB_DATA_DIR="$R/wandb-data/$host"
export HF_HOME="$R/hf/$host" HF_HUB_OFFLINE=1 TMPDIR="$(mktemp -d /tmp/ol30-ruoxi07.XXXXXXXX)"
export TORCHINDUCTOR_CACHE_DIR="$R/inductor/$host" TRITON_CACHE_DIR="$R/triton/$host" CUDA_CACHE_PATH="$R/cudacache/$host" SGLANG_CACHE_DIR="$R/sglang-cache/$host" XDG_CACHE_HOME="$R/cache/$host"
export D2_REPO="$S" D2_SPEC="$F" D2_ROOT="$R" D2_VENV="$V"
unset PYTHONOPTIMIZE OL30_OBSERVE OL30_SAVE_TENSORS
mkdir -p "$WANDB_DIR" "$WANDB_CACHE_DIR" "$WANDB_CONFIG_DIR" "$WANDB_DATA_DIR" "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$SGLANG_CACHE_DIR" "$XDG_CACHE_HOME"
