#!/bin/bash
# PLAN.md, ninth and tenth addendum: extra_row.sh choice | final, with $MINE jobs at a time. Stops at the first
# failure; models that exist are not built again.
export GRID_SAMPLED=1 PYTHONHASHSEED=0 PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export BOXWORLD_NEW=1 PY=${PY:-.venv/bin/python}
MINE=${MINE:-2}

one() {  # script, arguments
  f=$1; shift
  echo "START $(date +%F_%T) $*"
  nice -n 12 "$PY" -W ignore results/studies/learning_rate/$f.py "$@" &&
    echo "DONE $(date +%F_%T) $*" || { echo "FAIL $(date +%F_%T) $*"; exit 255; }
}
export -f one
all() { xargs -P "$MINE" -I X bash -c 'one X'; }
scores() { printf "loop_free_score $1 %s $2\n" craftworld dungeon minigrid goldminer boxworld; }

if [ "$1" = choice ]; then seq 0 15 | sed "s/^/choice_maps build /" | all || exit 1; fi
scores "$1" through | all || exit 1  # makes the saved starts, which "around" reads
scores "$1" around | all || exit 1
if [ "$1" = choice ]; then echo loop_free_score choose | all || exit 1; fi
echo "ALLDONE $1"
