#!/usr/bin/env bash
# Parallel RLBench evaluation: one simulator process per task.
# usage: eval_rlbench.sh <checkpoint> <out_dir> "<gpu ids | cpu>" [episodes] [tasks...]
# env:   RLBENCH_EVAL_DATA  folder with the test episodes of the 18 tasks
#        EVAL_OPTS          section.key=value overrides, e.g. "model.paligemma_path=<dir> model.pretrain_path=<dir>"
#        PRECISION          fp32 (default) | bf16
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
: "${BRIDGEVLA_ROOT:?set BRIDGEVLA_ROOT}" "${RLBENCH_EVAL_DATA:?set RLBENCH_EVAL_DATA}"
export OMP_NUM_THREADS=${EVAL_THREADS:-4} MKL_NUM_THREADS=${EVAL_THREADS:-4}
CKPT=$1; OUT=$2; GPUS=($3); EPISODES=${4:-25}; shift 4 || shift $#
TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then
  read -r -a TASKS <<< "$(python -c 'from sim.tasks import RLBENCH_TASKS; print(*RLBENCH_TASKS)')"
  [ "${#TASKS[@]}" -gt 0 ] || exit 1
fi
mkdir -p "$OUT/logs"
cd "$STATEVLA_ROOT"
i=0
for task in "${TASKS[@]}"; do
  if [ -f "$OUT/$task.json" ]; then echo "skip $task (done)"; continue; fi
  gpu=${GPUS[$((i % ${#GPUS[@]}))]}
  xvfb-run -a --server-args='-screen 0 1024x768x24 -ac' \
    python -m sim.eval_rlbench --checkpoint "$CKPT" --tasks "$task" --eval-datafolder "$RLBENCH_EVAL_DATA" \
    --out-dir "$OUT" --episodes "$EPISODES" --device "$gpu" --precision "${PRECISION:-fp32}" ${EVAL_OPTS:-} \
    > "$OUT/logs/$task.log" 2>&1 &
  i=$((i + 1))
  sleep ${EVAL_STAGGER:-2}  # Stagger checkpoint loading across processes.
done
wait
failed=0
for task in "${TASKS[@]}"; do
  [ -f "$OUT/$task.json" ] && continue
  echo "no result for $task: see $OUT/logs/$task.log"; failed=$((failed + 1))
done
if [ "$failed" -gt 0 ]; then echo "$failed evaluation(s) did not finish; run the same command again to repeat them"; exit 1; fi
python -m tools.summarize_eval "$OUT" --tasks "$(IFS=,; echo "${TASKS[*]}")" \
    --episodes "$EPISODES" --checkpoint "$CKPT" --precision "${PRECISION:-fp32}" | tee "$OUT/summary.txt"
