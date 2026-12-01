#!/usr/bin/env bash
# Learning runs under the two subtask options (plan step C3).
#
# Baseline for comparison: results/taxi/ (reprel_dfoci, environment reward, no failure
# termination, terminal reward 10). Everything else is as in results/taxi/README.md: eight
# layout, alpha 0.1, gamma 0.99, epsilon 0.75 -> 0.01 over 2000 episodes, evaluation every
# 20k steps with 20 episodes, 5 seeds, 1.5M steps.
#
# Experiments (name: subtask reward, fail on precondition break, terminal reward):
#   taxi_p2_fail       env        yes  11   (failure pays -11)
#   taxi_p2_intrinsic  intrinsic  no   10
#   taxi_p2_both       intrinsic  yes  11
#   taxi_p3_both       intrinsic  yes  11   (three passengers)
#   taxi_p3_fail       env        yes  11   (three passengers; added: the setting chosen in
#                                            the plan walkthrough, at the size of taxi_p3)
#
# Each run writes outputs/<name>/reprel_dfoci/seed_<k>/ with metrics.csv, agents.pkl,
# config.yaml, meta.json and logs/run-*.log (which functions ran, in order).
#
# Usage: bash scripts/run_taxi_semantics.sh [workers-per-experiment]
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-5}"
CONFIG=reprel/configs/taxi_reprel_dfoci.yaml
COMMON="agent.alpha=0.1 training.total_steps=1500000"

run() {  # run NAME PASSENGERS REWARD FAIL TERMINAL
  uv run python -m reprel.scripts.run --config "$CONFIG" --workers "$WORKERS" --overwrite \
    --set name="$1" domain.num_passengers="$2" executor.subtask_reward="$3" \
          executor.fail_on_precondition_break="$4" agent.terminal_reward="$5" $COMMON \
    > "outputs/$1.log" 2>&1
}

mkdir -p outputs
# Two experiments at a time (2 x WORKERS processes).
run taxi_p2_fail      2 env       true  11.0 &
run taxi_p2_intrinsic 2 intrinsic false 10.0 &
wait
run taxi_p2_both      2 intrinsic true  11.0 &
run taxi_p3_both      3 intrinsic true  11.0 &
wait
run taxi_p3_fail      3 env       true  11.0
echo "all runs finished"
