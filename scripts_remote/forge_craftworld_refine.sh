#!/bin/bash
# FORGE stage 1 on CraftWorld (build house): refine pick(P) and go_to(P) from PDDL on 50k
# in-scope rows per operator, plain lifted atoms (no joins, no other-object columns), plus
# grounded refinement on 50k rows per ground operator (Grounded column of the safety table).
# Usage (repo root): bash scripts_remote/forge_craftworld_refine.sh ; then push results/archive/forge_dec14/craftworld
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs
for seed in 0 1 2 3 4; do
  uv run python -m reprel.scripts.largo_run --domain craftworld --seeds $seed --rows 50000 \
    --cap --plain --starts pddl --out results/archive/forge_dec14/craftworld/refine50k/s$seed \
    > logs/forge_cw_refine_s$seed.log 2>&1 &
done
uv run python -m reprel.scripts.largo_ground --domain craftworld --rows 50000 --seeds 0 \
  --starts pddl --out results/archive/forge_dec14/craftworld/ground50k/s0 > logs/forge_cw_ground_s0.log 2>&1 &
wait
echo done > logs/forge_cw_refine_driver.log
