#!/bin/bash
# PLAN.md, seventh addendum. Can be stopped and started again; the number of jobs is read from
# $JOBS_FILE before every part. PY: the python with the packages of this study. The new Office and
# D2L with slack run in this checkout; the parts that began before they were added go on in $FIRST.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1 D2L_TAG=_k7
JOBS_FILE=$(realpath "${JOBS_FILE:-temp/fresh_jobs}") PY=$(realpath -s "${PY:-.venv/bin/python}")
HERE=results/studies/learning_rate HOME_=$PWD FIRST=${FIRST:-$PWD}
DOMAINS="minigrid craftworld goldminer dungeon boxworld"

part() {
  echo "START $(date +%F_%T) $*"
  nice -n 10 "$PY" "$@" && echo "DONE $(date +%F_%T) $*" || echo "FAIL $(date +%F_%T) $*"
}
jobs() { cat "$JOBS_FILE"; }
learn() {  # method, start, with Office (yes or no)
  cd "$FIRST" || exit 1
  [ "$1" = d2l-slack ] && cd "$HOME_"
  for d in $DOMAINS; do part $HERE/fresh_long.py run "$d" "$1" "$2" "$(jobs)"; done
  cd "$HOME_" || exit 1
  [ "$3" = yes ] && part $HERE/fresh_long.py run office "$1" "$2" "$(jobs)"
}

learn llm low yes
learn llm scratch yes
learn ground scratch yes
cd "$FIRST" || exit 1
for m in llm d2l; do
  for d in craftworld minigrid goldminer; do part $HERE/new_maps.py rates $d $m "$(jobs)"; done
done
learn llm warm yes
for s in low scratch warm; do learn d2l $s no; done
for s in low scratch warm; do learn d2l-slack $s no; done
cd "$FIRST" || exit 1
for d in craftworld minigrid goldminer; do
  for x in "llm low" "llm scratch" "ground scratch"; do
    part $HERE/fresh_long.py run $d $x "$(jobs)" 5M
  done
done
echo ALLDONE
