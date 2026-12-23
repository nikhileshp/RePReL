#!/bin/bash
# TRIM refinement on Box World (definition-first cover), one job per seed, 15k rows.
# Usage (repo root): bash scripts_remote/boxworld_refine.sh ; then push results/archive/largo/runs2/boxworld_s*
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
for seed in 0 1 2 3 4; do
  uv run python -m reprel.scripts.largo_run --domain boxworld --seeds $seed --rows 15000 \
    --out results/archive/largo/runs2/boxworld_s$seed > logs/refine_boxworld_s$seed.log 2>&1 &
done
wait
echo done > logs/boxworld_refine_driver.log
