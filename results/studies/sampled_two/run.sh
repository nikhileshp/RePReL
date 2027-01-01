#!/bin/bash
# Ours in Taxi and Box World from sampled transitions (PLAN.md). Can be started again: saved answers and scores are kept.
#   bash results/studies/sampled_two/run.sh data          # the samples, no calls (the same counts as in the repository)
#   bash results/studies/sampled_two/run.sh calls [jobs]  # at most 60 Haiku calls
#   bash results/studies/sampled_two/run.sh score [jobs]  # picks and final maps, no calls
set -eo pipefail
cd "$(dirname "$0")/../../.."
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=${2:-4}
case "$1" in
data)
  for d in taxi boxworld; do python -m reprel.rddl.same_sampled collect $d; done
  git diff --exit-code -- results/taxi/models/four_walls_2p_sampled results/boxworld/models/train_sampled ;;
calls)
  SAME_SAMPLED=1 python -m reprel.rddl.same_sampled run "$P" ;;
score)
  export SAME_SAMPLED=1
  for x in "boxworld around" "taxi through"; do
    set -- $x
    SAME_VERSION=$2 python -m reprel.rddl.same_main prepare "$1" "$P"
    SAME_VERSION=$2 python -m reprel.rddl.same_main test "$1" "$P"
  done
  python -m reprel.rddl.same_main table | tee results/studies/sampled_two/TABLE.md ;;
esac
