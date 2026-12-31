#!/bin/bash
# PLAN.md, ninth addendum: extra_row.sh choice | final, with $MINE jobs at a time. Stops at the first
# failure; models that exist are not built again.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1 PY=${PY:-.venv/bin/python}
MINE=${MINE:-2}

one() {
  echo "START $(date +%F_%T) $*"
  nice -n 12 "$PY" results/studies/learning_rate/choice_maps.py "$@" &&
    echo "DONE $(date +%F_%T) $*" || { echo "FAIL $(date +%F_%T) $*"; exit 255; }
}
export -f one
all() { xargs -P "$MINE" -I X bash -c 'one X'; }
domains() { printf "score %s $1 $2\n" minigrid dungeon craftworld goldminer boxworld; }

if [ "$1" = choice ]; then
  seq 0 15 | sed "s/^/build /" | all || exit 1
  echo "picks boxworld around" | all || exit 1
fi
domains through "$1" | all || exit 1  # makes the saved starts, which "around" reads
domains around "$1" | all || exit 1
if [ "$1" = choice ]; then echo choose | all || exit 1; fi
echo "ALLDONE $1"
