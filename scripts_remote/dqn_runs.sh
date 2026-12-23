#!/bin/bash
# DQN (numpy MLP 2x64, Adam 5e-4, replay 50k, batch 64, target sync 1k, double DQN, Huber),
# same HTN planner, rewards and epsilon schedule as the tabular runs. 5 seeds per cell.
#   Box World (2 boxes, 500k): TRIM fixed-size vs D-FOCI vs no abstraction.
#   CraftWorld (3 setups, 1M): D-FOCI vs no abstraction (TRIM states pushed separately).
# Usage (repo root, after `uv sync`): bash scripts_remote/dqn_runs.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # essential: else 10x slower
mkdir -p logs results/archive/largo/dqn
echo '{}' > /tmp/empty_kept.json
L="uv run python -m reprel.scripts.largo_learn --learner dqn --kept /tmp/empty_kept.json"
for seed in 0 1 2 3 4; do
  $L --domain boxworld --features results/archive/largo/dqn_features/boxworld.json --conditions largo_fixed \
     --steps 500000 --seeds $seed --out results/archive/largo/dqn/boxworld_trim_s$seed > logs/dqn_bw_trim_s$seed.log 2>&1 &
  for cond in reprel_dfoci reprel_none; do
    $L --domain boxworld --conditions $cond --steps 500000 --seeds $seed \
       --out results/archive/largo/dqn/boxworld_${cond}_s$seed > logs/dqn_bw_${cond}_s$seed.log 2>&1 &
  done
  for variant in "" one_each make_bread; do
    name=craftworld_${variant:-full}
    for cond in reprel_dfoci reprel_none; do
      $L --domain craftworld ${variant:+--variant $variant} --conditions $cond --steps 1000000 --seeds $seed \
         --out results/archive/largo/dqn/${name}_${cond}_s$seed > logs/dqn_${name}_${cond}_s$seed.log 2>&1 &
    done
  done
done
wait
echo done
