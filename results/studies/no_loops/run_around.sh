#!/bin/bash
# "No loops" as feedback with "around" (PLAN_AROUND.md). Can be started again: saved answers and scores are kept.
#   bash results/studies/no_loops/run_around.sh calls [jobs]   # at most 140 Haiku calls
#   bash results/studies/no_loops/run_around.sh score [jobs]   # picks and final maps; no calls
set -eo pipefail
cd "$(dirname "$0")/../../.."
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 SAME_VERSION=around OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" = calls ]; then
  SKIP=taxi python -m reprel.rddl.same_no_loops run "${2:-2}"
else
  for d in dungeon craftworld goldminer minigrid office boxworld; do
    python -m reprel.rddl.same_main prepare $d "${2:-4}"
    python -m reprel.rddl.same_main test $d "${2:-4}"
  done
  for d in dungeon craftworld goldminer minigrid office boxworld taxi; do  # saved validation and test scores are used again
    SAME_VERSION=through python -m reprel.rddl.same_main prepare $d "${2:-4}"
    SAME_VERSION=through python -m reprel.rddl.same_main test $d "${2:-4}"
  done
  python -m reprel.rddl.same_main table > results/studies/no_loops/TABLE_AROUND.md
  python -m reprel.rddl.same_main usable >> results/studies/no_loops/TABLE_AROUND.md
  cat results/studies/no_loops/TABLE_AROUND.md
fi
