#!/bin/bash
# The repeats with "around" (PLAN.md): at most 520 Haiku calls. Can be started again: saved answers and scores are kept.
#   bash results/studies/main/run.sh calls            # the LLM calls
#   bash results/studies/main/run.sh score [jobs]     # picks and final maps, both distances; no calls
set -eo pipefail
cd "$(dirname "$0")/../../.."
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=${2:-4}
if [ "$1" = calls ]; then
  export SAME_VERSION=around SKIP=taxi
  python -m reprel.rddl.same_prompt run results/studies/same_facts/proposals_v2 \
    --ops office/pickup office/deliver --versions around --most 30 --jobs 2
  python -m reprel.rddl.same_no_feedback run 2   # 140
  python -m reprel.rddl.same_policy run 2        # 210
  python -m reprel.rddl.same_lesr run 2          # 140
else
  for d in dungeon craftworld goldminer minigrid office boxworld; do
    SAME_VERSION=around python -m reprel.rddl.same_main prepare $d "$P"
    SAME_VERSION=around python -m reprel.rddl.same_main test $d "$P"
  done
  for d in dungeon craftworld goldminer minigrid office boxworld taxi; do
    SAME_VERSION=through python -m reprel.rddl.same_main prepare $d "$P"
    SAME_VERSION=through python -m reprel.rddl.same_main test $d "$P"
  done
  python -m reprel.rddl.same_main table | tee results/studies/main/TABLE.md
fi
