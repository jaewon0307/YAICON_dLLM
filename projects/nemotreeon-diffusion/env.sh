#!/usr/bin/env bash
# Source from the project directory. Keep all mutable state beside the package.
export NEMOTREEON_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export XDG_CACHE_HOME="$NEMOTREEON_ROOT/.cache"
export XDG_CONFIG_HOME="$NEMOTREEON_ROOT/.config"
export XDG_DATA_HOME="$NEMOTREEON_ROOT/.data"
export XDG_STATE_HOME="$NEMOTREEON_ROOT/.state"
export TMPDIR="$NEMOTREEON_ROOT/.tmp" TMP="$NEMOTREEON_ROOT/.tmp" TEMP="$NEMOTREEON_ROOT/.tmp"
export HF_HOME="$NEMOTREEON_ROOT/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets" HF_MODULES_CACHE="$HF_HOME/modules"
export HF_TOKEN_PATH="$HF_HOME/token" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
export TORCH_HOME="$NEMOTREEON_ROOT/.cache/torch" TORCHINDUCTOR_CACHE_DIR="$NEMOTREEON_ROOT/.cache/torchinductor"
export TORCH_EXTENSIONS_DIR="$NEMOTREEON_ROOT/.cache/torch_extensions"
export TRITON_CACHE_DIR="$NEMOTREEON_ROOT/.cache/triton" CUDA_CACHE_PATH="$NEMOTREEON_ROOT/.cache/cuda"
export MPLCONFIGDIR="$NEMOTREEON_ROOT/.config/matplotlib"
export PIP_CONFIG_FILE=/dev/null PIP_CACHE_DIR="$NEMOTREEON_ROOT/.cache/pip" PYTHONNOUSERSITE=1
export PYTHONPYCACHEPREFIX="$NEMOTREEON_ROOT/.cache/pycache"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export GIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_SYSTEM=/dev/null
export PATH="$NEMOTREEON_ROOT/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
mkdir -p "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$TMPDIR"
