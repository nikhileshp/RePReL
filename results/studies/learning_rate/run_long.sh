#!/bin/bash
# The runs up to 1M steps in the order of PLAN.md, fourth addendum. A stopped queue is started again
# with the same command: finished jobs are skipped, the others go on from their last checkpoint.
# The number of jobs is read from $JOBS_FILE before every part.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1
JOBS_FILE=${JOBS_FILE:-temp/long_jobs}
HERE=results/studies/learning_rate
# Office and Taxi were taken out on Dec 30, 22:55 UTC (PLAN.md)
DOMAINS="minigrid craftworld goldminer dungeon boxworld"
declare -A RATE=([low]=0.01 [scratch]=0.1/250 [warm]=0.5/50)

part() {
  echo "START $(date +%F_%T) $*"
  nice -n 10 .venv/bin/python "$@" "$(cat "$JOBS_FILE")" && echo "DONE $(date +%F_%T) $*" \
    || echo "FAIL $(date +%F_%T) $*"
}

for start in low scratch ground warm; do
  for d in $DOMAINS; do
    if [ $start = ground ]; then part $HERE/ground.py long "$d" 1
    else part $HERE/new_maps.py long "$d" ${RATE[$start]} llm $start; fi
  done
done
for method in d2l d2l-slack; do
  for start in low scratch warm; do
    for d in $DOMAINS; do
      f=results/studies/validation/d2l_slack2/through/picks_$d.json
      [ $method = d2l-slack ] && [ ! -f "$f" ] && { echo "NO PICKS YET $d"; continue; }
      part $HERE/new_maps.py long "$d" ${RATE[$start]} $method $start
    done
  done
done
echo ALLDONE
