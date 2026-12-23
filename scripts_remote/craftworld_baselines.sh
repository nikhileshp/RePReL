#!/bin/bash
# CraftWorld baselines (D-FOCI and no abstraction), 3 setups x 5 seeds, 1M steps.
# They do not depend on refinement, so they can run while TRIM refinement finishes.
# Usage: bash scripts_remote/craftworld_baselines.sh   (from the repo root, after `uv sync`)
set -e
mkdir -p results/archive/largo/learn logs
echo '{}' > /tmp/empty_kept.json
STEPS=${STEPS:-1000000}
for variant in "" one_each make_bread; do
  name=craftworld_${variant:-full}
  for cond in reprel_dfoci reprel_none; do
    for seed in 0 1 2 3 4; do
      uv run python -m reprel.scripts.largo_learn --domain craftworld ${variant:+--variant $variant} \
        --kept /tmp/empty_kept.json --conditions $cond --steps $STEPS --seeds $seed \
        --out results/archive/largo/learn/${name}_${cond}_s${seed} > logs/${name}_${cond}_s${seed}.log 2>&1 &
    done
  done
done
wait
echo done
