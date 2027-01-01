#!/bin/bash
# PLAN.md: at most 45 Haiku calls. Can be started again: saved answers and scores are kept.
#   bash results/studies/shown/run.sh calls          # the LLM calls
#   bash results/studies/shown/run.sh score [jobs]   # validation, picks, final maps; no calls
set -eo pipefail
cd "$(dirname "$0")/../../.."
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 SAME_VERSION=around
if [ "$1" = calls ]; then
  python -m reprel.rddl.same_shown calls 2
else
  python -m reprel.rddl.same_shown score "${2:-4}"
  python -m reprel.rddl.same_shown table | tee results/studies/shown/TABLE.md
fi
