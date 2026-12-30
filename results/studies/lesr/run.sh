#!/bin/bash
# Adapted LESR: at most 160 Haiku calls, then validation and test. Can be started again. $1: processes.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
P=${1:-4}
python -m reprel.rddl.same_lesr run 2
for d in goldminer minigrid craftworld dungeon office taxi boxworld; do
  python -m reprel.rddl.same_no_feedback validate $d $P lesr
  python -m reprel.rddl.same_no_feedback test $d $P lesr
done
python -m reprel.rddl.same_lesr table > results/studies/lesr/TABLE.md
