#!/bin/bash
# All runs of PLAN.md, fourth and fifth addendum, in one queue (instead of run_long.sh and
# run_more.sh next to each other). Finished jobs are skipped, stopped ones go on from their last
# checkpoint. The number of jobs is read from $JOBS_FILE before every part.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1
JOBS_FILE=${JOBS_FILE:-temp/long_jobs}
HERE=results/studies/learning_rate
DOMAINS="minigrid craftworld goldminer dungeon boxworld"
LOW=0.01 SCRATCH=0.1/250 WARM=0.5/50

part() {
  echo "START $(date +%F_%T) $*"
  nice -n 10 .venv/bin/python "$@" && echo "DONE $(date +%F_%T) $*" || echo "FAIL $(date +%F_%T) $*"
}
jobs() { cat "$JOBS_FILE"; }
long() { part $HERE/new_maps.py long "$1" "$2" "$3" "$4" "$(jobs)"; }

for d in $DOMAINS; do long $d $LOW llm low; done
part $HERE/new_maps.py more craftworld $LOW llm low "$(jobs)" 5
for m in llm d2l; do
  for d in craftworld minigrid goldminer; do part $HERE/new_maps.py rates $d $m "$(jobs)"; done
done
for d in $DOMAINS; do long $d $SCRATCH llm scratch; done
for d in $DOMAINS; do part $HERE/ground.py long $d 1 "$(jobs)"; done
part $HERE/new_maps.py more craftworld $SCRATCH llm scratch "$(jobs)" 5
part $HERE/ground.py more craftworld 1 "$(jobs)" 5
for d in $DOMAINS; do long $d $WARM llm warm; done
for d in $DOMAINS; do
  long $d $LOW d2l low; long $d $SCRATCH d2l scratch; long $d $WARM d2l warm
done
for d in minigrid goldminer; do
  part $HERE/new_maps.py more $d $LOW llm low "$(jobs)" 3
  part $HERE/new_maps.py more $d $SCRATCH llm scratch "$(jobs)" 3
  part $HERE/ground.py more $d 1 "$(jobs)" 3
done
echo ALLDONE
