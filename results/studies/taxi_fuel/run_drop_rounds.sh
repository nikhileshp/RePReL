#!/bin/bash
# Rounds 4 to 6 of Ours for drop in Taxi with fuel: at most 15 Haiku calls (Nick, Dec 31, 00:51 UTC).
# Same prompt and feedback as rounds 1 to 3, which are copied and stay as they are. $1: processes.
# Can be started again: saved answers are kept.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1
from=results/studies/same_facts/proposals_v2/taxifuel/drop/through
to=results/studies/taxi_fuel/rounds4to6/taxifuel/drop/through
[ -f results/taxifuel/learned_q/data/taxifuel_drop_s0.pkl ] || python -m reprel.rddl.grid_sampled taxifuel drop
for n in 0 1 2 3 4; do for r in 1 2 3; do
  mkdir -p "$to/run$n/r$r"
  for f in prompt answer scores; do
    x=$(ls "$from/run$n/r$r/$f"_taxifuel_drop.*); [ -f "$to/run$n/r$r/${x##*/}" ] || cp "$x" "$to/run$n/r$r/"
  done
done; done
[ -n "$DRY" ] && exit 0
python -c 'import sys; from reprel.rddl import same_prompt as sp; sp.ROUNDS = 6; sys.exit(sp.main(sys.argv[1:]))' \
  run results/studies/taxi_fuel/rounds4to6 --ops taxifuel/drop --versions through --most 15 --jobs "${1:-2}"
