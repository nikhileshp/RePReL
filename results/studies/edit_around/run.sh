#!/bin/bash
# Edit the best candidate with "around" (PLAN.md). Can be started again: saved answers and scores are kept.
#   bash results/studies/edit_around/run.sh calls [jobs]   # at most 40 Haiku calls
#   bash results/studies/edit_around/run.sh score [jobs]   # no calls
set -eo pipefail
cd "$(dirname "$0")/../../.."
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 SAME_VERSION=around OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [ "$1" = calls ]; then
  python -m reprel.rddl.same_edit_around run "${2:-2}"
else
  for d in dungeon goldminer minigrid; do python -m reprel.rddl.same_edit_around score $d "${2:-4}"; done
  python -m reprel.rddl.same_edit_around table | tee results/studies/edit_around/TABLE.md
fi
