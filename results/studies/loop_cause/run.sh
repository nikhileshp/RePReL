#!/bin/bash
# At most 20 Haiku calls (Nick, Dec 31, 03:25 UTC), then validation and test. $1: processes.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
P=${1:-4}
python -m reprel.rddl.same_cause run 2
python -m reprel.rddl.same_no_feedback validate dungeon $P cause
python -m reprel.rddl.same_no_feedback test dungeon $P cause
