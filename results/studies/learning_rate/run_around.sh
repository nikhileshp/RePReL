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
  nice -n 10 "$PY" "$@" "$(cat "$JOBS_FILE")" $STEPS &&
    echo "DONE $(date +%F_%T) $*" || echo "FAIL $(date +%F_%T) $*"
}
each() { for d in $DOMAINS; do part $HERE/fresh_long.py run "$d" "$1" "$2"; done; }

[ -n "$1" ] && tail --pid="$1" -f /dev/null
STEPS=
OFFICE="part $HERE/fresh_long.py run office"
AROUND=$HERE/loop_free/picks_office_around_plans.json
office() {  # Office with "around", as soon as its picks are committed; finished curves are skipped
  [ -f "$AROUND" ] && for s in "$@"; do $OFFICE llm-around "$s"; done
}
in_first() { cd "$FIRST" || exit 1; "$@"; cd "$HOME_" || exit 1; }  # the older "through" results
each llm-around low
office low
each llm-around scratch
office low scratch
$OFFICE llm scratch
each ground scratch
$OFFICE ground scratch
in_first each llm scratch
office low scratch
for s in low scratch; do
  each d2l-around $s
  $OFFICE d2l-around $s
  in_first each d2l $s
  $OFFICE d2l $s
done
for m in llm d2l; do
  for d in craftworld minigrid goldminer; do in_first part $HERE/new_maps.py rates $d $m; done
done
each llm-around warm
office low scratch warm
in_first each llm warm
$OFFICE llm warm
each d2l-around warm
$OFFICE d2l-around warm
in_first each d2l warm
$OFFICE d2l warm
for s in low scratch warm; do
  for m in d2l-slack-around d2l-slack; do each $m $s; $OFFICE $m $s; done
done
STEPS=5M
for d in craftworld minigrid goldminer; do
  for s in low scratch; do
    part $HERE/fresh_long.py run $d llm-around $s
    in_first part $HERE/fresh_long.py run $d llm $s
  done
  part $HERE/fresh_long.py run $d ground scratch
done
echo ALLDONE
