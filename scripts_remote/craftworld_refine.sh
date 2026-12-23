#!/bin/bash
# TRIM refinement (deterministic, definition-first cover) for the 3 CraftWorld setups,
# one job per setup and seed (15 jobs), 10k rows per operator.
# Usage (repo root): bash scripts_remote/craftworld_refine.sh ; then push results/archive/largo/runs2/craftworld_*
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
for variant in "" one_each make_bread; do
  name=craftworld_${variant:-full}
  for seed in 0 1 2 3 4; do
    uv run python -m reprel.scripts.largo_run --domain craftworld ${variant:+--variant $variant} \
      --seeds $seed --rows 10000 --cap --out results/archive/largo/runs2/${name}/s$seed \
      > logs/refine_${name}_s$seed.log 2>&1 &
  done
done
wait
echo done
