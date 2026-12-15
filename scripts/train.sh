#!/usr/bin/env bash
# Distributed training; resumes from <output_dir>/last.pt when it exists.
# usage: train.sh <rlbench|colosseum> <data_root> <output_dir> "<gpu ids, comma separated>" [section.key=value ...]
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
BENCH=$1; DATA=$2; OUT=$3; GPUS=$4; shift 4
case $BENCH in
  rlbench) TASKS=rlbench18 ;;
  colosseum) TASKS=colosseum ;;
  *) echo "unknown benchmark $BENCH" >&2; exit 1 ;;
esac
mkdir -p "$OUT"
cd "$STATEVLA_ROOT"
NPROC=$(echo "$GPUS" | tr ',' '\n' | wc -l)
export CUDA_VISIBLE_DEVICES=$GPUS
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ARGS=(--config "configs/$BENCH.yaml" --data-root "$DATA" --output-dir "$OUT" --tasks "$TASKS" --stop-file "$OUT/STOP")
if [ "$NPROC" -gt 1 ]; then
  exec torchrun --nproc_per_node="$NPROC" --master_port="${MASTER_PORT:-29611}" -m sim.train "${ARGS[@]}" "$@"
else
  exec python -m sim.train "${ARGS[@]}" "$@"
fi
