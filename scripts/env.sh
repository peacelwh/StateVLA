#!/usr/bin/env bash
# Environment shared by the training and evaluation scripts. Activate your Python environment first and export
# BRIDGEVLA_ROOT (a checkout of https://github.com/BridgeVLA/BridgeVLA with its simulation set-up) for evaluation.
export STATEVLA_ROOT=${STATEVLA_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
export PYTHONPATH=$STATEVLA_ROOT:${PYTHONPATH:-}
if [ -n "${BRIDGEVLA_ROOT:-}" ]; then
  export COPPELIASIM_ROOT=${COPPELIASIM_ROOT:-$BRIDGEVLA_ROOT/finetune/CoppeliaSim_Edu_V4_1_0_Ubuntu20_04}
  export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}:$COPPELIASIM_ROOT
  export QT_QPA_PLATFORM_PLUGIN_PATH=$COPPELIASIM_ROOT
  export PYTHONPATH=$PYTHONPATH:$BRIDGEVLA_ROOT/finetune
fi
export BRIDGEVLA_DISABLE_TENSORBOARD=1 USE_TF=0 TRANSFORMERS_NO_TF=1 TF_CPP_MIN_LOG_LEVEL=3
export TOKENIZERS_PARALLELISM=false
export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/tmp/runtime-$(id -un)}; mkdir -p "$XDG_RUNTIME_DIR"
