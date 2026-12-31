#!/bin/bash
# Ours on Taxi with fuel with the corrected sentence "The subtask fails as soon as the fuel is not
# enough to drive to the station." (before: "The task is lost ..."): at most 30 Haiku calls
# (Nick, Dec 31, 03:17 UTC). $1: processes. Can be started again: saved answers are kept.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
for op in pickup drop; do  # seconds; must keep 4752 and 3388 states
  [ -f "results/taxifuel/learned_q/data/taxifuel_${op}_s0.pkl" ] || python -m reprel.rddl.grid_sampled taxifuel $op
done
python -m reprel.rddl.same_prompt run results/studies/taxi_fuel/fixed_prompt \
  --ops taxifuel/pickup taxifuel/drop --versions through --most 30 --jobs "${1:-2}"
