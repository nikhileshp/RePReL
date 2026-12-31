#!/bin/bash
# PLAN.md, seventh addendum. Can be stopped and started again; the number of jobs is read from
# $JOBS_FILE before every part. PY: the python with the packages of this study.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1
JOBS_FILE=${JOBS_FILE:-temp/fresh_jobs} PY=${PY:-.venv/bin/python}
HERE=results/studies/learning_rate
DOMAINS="minigrid craftworld goldminer dungeon boxworld"

part() {
  echo "START $(date +%F_%T) $*"
  nice -n 10 "$PY" "$@" && echo "DONE $(date +%F_%T) $*" || echo "FAIL $(date +%F_%T) $*"
}
jobs() { cat "$JOBS_FILE"; }
learn() { for d in $DOMAINS; do part $HERE/fresh_long.py run "$d" "$1" "$2" "$(jobs)"; done; }

learn llm low
learn llm scratch
learn ground scratch
for m in llm d2l; do
  for d in craftworld minigrid goldminer; do part $HERE/new_maps.py rates $d $m "$(jobs)"; done
done
learn llm warm
for s in low scratch warm; do learn d2l $s; done
for d in craftworld minigrid goldminer; do
  for x in "llm low" "llm scratch" "ground scratch"; do
    part $HERE/fresh_long.py run $d $x "$(jobs)" 5M
  done
done
echo ALLDONE
