#!/bin/bash
# The fifth addendum of PLAN.md, next to run_long.sh. Can be stopped and started again.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1
JOBS_FILE=${JOBS_FILE:-temp/more_jobs}
HERE=results/studies/learning_rate

part() {
  echo "START $(date +%F_%T) $*"
  nice -n 10 .venv/bin/python "$@" && echo "DONE $(date +%F_%T) $*" || echo "FAIL $(date +%F_%T) $*"
}
jobs() { cat "$JOBS_FILE"; }

part $HERE/new_maps.py more craftworld 0.01 llm low "$(jobs)" 5
for method in llm d2l; do
  for d in craftworld minigrid goldminer; do part $HERE/new_maps.py rates $d $method "$(jobs)"; done
done
part $HERE/new_maps.py more craftworld 0.1/250 llm scratch "$(jobs)" 5
part $HERE/ground.py more craftworld 1 "$(jobs)" 5
for d in minigrid goldminer; do
  part $HERE/new_maps.py more $d 0.01 llm low "$(jobs)" 3
  part $HERE/new_maps.py more $d 0.1/250 llm scratch "$(jobs)" 3
  part $HERE/ground.py more $d 1 "$(jobs)" 3
done
echo ALLDONE
