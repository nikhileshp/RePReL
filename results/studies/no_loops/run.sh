#!/bin/bash
# After no_feedback/run.sh (fresh maps, its validation and test). $1: processes.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
P=${1:-4}
python -m reprel.rddl.same_no_loops run 2
for d in goldminer minigrid craftworld dungeon office taxi boxworld; do
  for s in feedback none loops; do
    python -m reprel.rddl.same_no_loops judge $d $P $s
    python -m reprel.rddl.same_measures $d $s $P
  done
  python -m reprel.rddl.same_no_feedback validate $d $P loops
  python -m reprel.rddl.same_no_feedback test $d $P loops
done
python -m reprel.rddl.same_no_loops table > results/studies/no_loops/TABLE.md
python -m reprel.rddl.same_measures table > results/studies/no_loops/MEASURES.md
python -m reprel.rddl.same_no_loops sizes > results/studies/no_loops/SIZES.md
