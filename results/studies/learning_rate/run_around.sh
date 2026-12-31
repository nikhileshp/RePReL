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
MAIN=results/studies/both_distances/main_method  # "both" or "around": decision rule 2, committed
main() { cat "$MAIN" 2>/dev/null || echo around; }

each llm-around low
office low
each llm-around scratch
office low scratch
for d in minigrid goldminer boxworld office; do  # ../learning_check, an extra row
  part $HERE/fresh_long.py run $d llm-checked low
done
$OFFICE llm scratch
each ground scratch
$OFFICE ground scratch
if [ "$(main)" = both ]; then
  for s in low scratch; do each llm-both $s; $OFFICE llm-both $s; done
fi
for s in low scratch; do
  for m in d2l-around d2l-slack-around; do each $m $s; $OFFICE $m $s; done
done
in_first each llm scratch
for s in low scratch; do
  in_first each d2l $s
  $OFFICE d2l $s
  each d2l-slack $s
  $OFFICE d2l-slack $s
done
# last: the starts that are not normalized, the rates, and 5M steps for the main method only
each llm-around warm
office warm
for m in d2l-around d2l-slack-around d2l-slack; do each $m warm; $OFFICE $m warm; done
in_first each llm warm
$OFFICE llm warm
in_first each d2l warm
$OFFICE d2l warm
for m in llm d2l; do
  for d in craftworld minigrid goldminer; do in_first part $HERE/new_maps.py rates $d $m; done
done
STEPS=5M
for d in craftworld minigrid goldminer; do
  for s in low scratch; do part $HERE/fresh_long.py run $d "llm-$(main)" $s; done
  part $HERE/fresh_long.py run $d ground scratch
done
echo ALLDONE
