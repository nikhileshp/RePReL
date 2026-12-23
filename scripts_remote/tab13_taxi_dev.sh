#!/usr/bin/env bash
# Taxi pickup candidates that pass the deviation threshold (Dec 14): 228 (nav, run 2 r4) and 223
# (quad_blk, run 3 r4), vs FORGE 231. Tabular 500k, 3 passengers, eval on 4; 5 seeds.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
for n in 228 223; do for s in 0 1 2 3 4; do echo "taxi_forge${n}_tab_s$s --domain taxi --passengers 3 --eval-passengers 4 --steps 500000 --seeds $s --kept $E --features results/archive/forge_dec14/proposer/batch/taxi_pickup/spec_$n.json --conditions largo_fixed"; done; done |
  xargs -P ${JOBS:-2} -L1 sh -c 'uv run python reprel/forge/proposer/run_grouped.py learn -- "$@" --out '$O'/$0 > logs/tab13_$0.log 2>&1'
echo done > logs/tab13_driver.done
