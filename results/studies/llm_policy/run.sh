#!/bin/bash
# At most 240 Haiku calls, then validation and test. Can be started again. $1: processes.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
P=${1:-4}
python -m reprel.rddl.same_policy run 2
for d in goldminer minigrid craftworld dungeon office taxi boxworld; do
  python -m reprel.rddl.same_policy validate $d $P
  python -m reprel.rddl.same_policy test $d $P
done
python -m reprel.rddl.same_policy table > results/studies/llm_policy/TABLE.md
