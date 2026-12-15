#!/usr/bin/env bash
# Parallel COLOSSEUM evaluation: every <task>_<variation> is one simulator process, at most JOBS at a time.
# usage: eval_colosseum.sh <checkpoint> <out_dir> "<gpu ids | cpu>" [episodes] [jobs] [variations "1 .. 14"] [tasks...]
# env:   COLOSSEUM_EVAL_DATA  folder with <task>/<task>_<variation> test episodes
#        EVAL_OPTS            section.key=value overrides, e.g. "model.paligemma_path=<dir> model.pretrain_path=<dir>"
#        PRECISION            fp32 (default) | bf16
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
: "${BRIDGEVLA_ROOT:?set BRIDGEVLA_ROOT}" "${COLOSSEUM_EVAL_DATA:?set COLOSSEUM_EVAL_DATA}"
export OMP_NUM_THREADS=${EVAL_THREADS:-4} MKL_NUM_THREADS=${EVAL_THREADS:-4}
export PYTHONPATH=$BRIDGEVLA_ROOT/finetune/Colosseum/robot-colosseum:$PYTHONPATH
CKPT=$1; OUT=$2; GPUS=($3); EPISODES=${4:-25}; JOBS=${5:-16}; VARS=${6:-"1 2 3 4 5 6 7 8 9 10 11 12 13 14"}
shift 6 2> /dev/null || shift $#
TASKS=("$@")
if [ ${#TASKS[@]} -eq 0 ]; then
  read -r -a TASKS <<< "$(python -c 'from sim.tasks import COLOSSEUM_TASKS; print(*COLOSSEUM_TASKS)')"
  [ "${#TASKS[@]}" -gt 0 ] || exit 1
fi
DATA=$COLOSSEUM_EVAL_DATA
mkdir -p "$OUT/logs"
cd "$STATEVLA_ROOT"
declare -a SLOT  # pid of a started process -> index of its device in GPUS
for var in $VARS; do
  for task in "${TASKS[@]}"; do
    name=${task}_${var}
    if [ -f "$OUT/$name.json" ] && ! grep -q '"skipped": true' "$OUT/$name.json"; then continue; fi
    # Undefined perturbations have no data. The summarizer checks every required pair.
    [ -d "$DATA/$task/$name" ] || continue
    while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 5; done
    # the device with the fewest running processes
    load=(); for k in "${!GPUS[@]}"; do load[$k]=0; done
    for pid in $(jobs -rp); do k=${SLOT[$pid]:-}; [ -n "$k" ] && load[$k]=$((load[$k] + 1)); done
    best=0; for k in "${!GPUS[@]}"; do [ "${load[$k]}" -lt "${load[$best]}" ] && best=$k; done
    gpu=${GPUS[$best]}
    xvfb-run -a --server-args='-screen 0 1024x768x24 -ac' \
      python -m sim.eval_colosseum --checkpoint "$CKPT" --tasks "$name" --eval-dataroot "$DATA" \
      --out-dir "$OUT" --episodes "$EPISODES" --device "$gpu" --precision "${PRECISION:-fp32}" ${EVAL_OPTS:-} \
      > "$OUT/logs/$name.log" 2>&1 &
    SLOT[$!]=$best
    sleep ${EVAL_STAGGER:-2}  # Stagger checkpoint loading across processes.
  done
done
wait
failed=0
for var in $VARS; do
  for task in "${TASKS[@]}"; do
    [ -d "$DATA/$task/${task}_${var}" ] || continue
    [ -f "$OUT/${task}_${var}.json" ] && continue
    echo "no result for ${task}_${var}: see $OUT/logs/${task}_${var}.log"; failed=$((failed + 1))
  done
done
if [ "$failed" -gt 0 ]; then echo "$failed evaluation(s) did not finish; run the same command again to repeat them"; exit 1; fi
python -m tools.summarize_colosseum "$OUT" --tasks "$(IFS=,; echo "${TASKS[*]}")" \
    --episodes "$EPISODES" --checkpoint "$CKPT" --precision "${PRECISION:-fp32}" --variations $VARS | tee "$OUT/summary.txt"
