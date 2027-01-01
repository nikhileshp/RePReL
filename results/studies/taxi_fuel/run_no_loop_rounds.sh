#!/bin/bash
# Rounds 4 to 6 for drop with loops and failures as the feedback, at most 15 Haiku calls (Nick,
# January 1, 11:24 UTC). $1: processes. Can be started again: saved answers and calls.txt are kept.
set -e
cd "$(dirname "$0")/../../.."
export LOOP_CAUSE=1 GRID_SAMPLED=1 PYTHONHASHSEED=0 WITH=taxifuel OMP_NUM_THREADS=1 PYTHONPATH=.
[ -f results/taxifuel/learned_q/data/taxifuel_drop_s0.pkl ] || python -m reprel.rddl.grid_sampled taxifuel drop
python results/studies/taxi_fuel/no_loop_rounds.py ask "${1:-2}"
