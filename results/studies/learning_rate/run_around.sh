#!/bin/bash
# PLAN.md, eleventh addendum: the queue after the normalized "through" curves. "around" first, then
# what was left of run_fresh.sh. Can be stopped and started again; the number of jobs is read from
# $JOBS_FILE before every part. $1: a process to wait for (the last part of the old queue).
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1 D2L_TAG=_k7
JOBS_FILE=$(realpath "$JOBS_FILE") PY=$(realpath -s "$PY") HOME_=$PWD FIRST=${FIRST:-$PWD}
HERE=results/studies/learning_rate DOMAINS="minigrid craftworld dungeon boxworld goldminer"

part() {
  echo "START $(date +%F_%T) $*"
  case "$*" in *around*) out=$CLOSED ;; *) out=/dev/stdout ;; esac
  nice -n 10 "$PY" "$@" "$(cat "$JOBS_FILE")" $STEPS >> "$out" 2>&1 &&
    echo "DONE $(date +%F_%T) $*" || echo "FAIL $(date +%F_%T) $*"
}
each() { for d in $DOMAINS; do part $HERE/fresh_long.py run "$d" "$1" "$2"; done; }

CLOSED=$HOME_/temp/around_closed.log  # scores of "around": closed until Nick confirms the distance
[ -n "$1" ] && tail --pid="$1" -f /dev/null
STEPS=
each llm-around low
each llm-around scratch
part $HERE/fresh_long.py run office llm scratch
each ground scratch
part $HERE/fresh_long.py run office ground scratch
cd "$FIRST" || exit 1  # "through" from here on
for m in llm d2l; do
  for d in craftworld minigrid goldminer; do part $HERE/new_maps.py rates $d $m; done
done
each llm warm
cd "$HOME_" || exit 1
part $HERE/fresh_long.py run office llm warm
cd "$FIRST" || exit 1
for s in low scratch warm; do each d2l $s; done
cd "$HOME_" || exit 1
for s in low scratch warm; do each d2l-slack $s; done
cd "$FIRST" || exit 1
STEPS=5M
for d in craftworld minigrid goldminer; do
  part $HERE/fresh_long.py run $d llm low
  part $HERE/fresh_long.py run $d ground scratch
done
echo ALLDONE
