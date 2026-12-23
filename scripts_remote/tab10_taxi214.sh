#!/usr/bin/env bash
# Taxi pickup, batch proposer run 3 round 2 candidate 0 (214 abstract states, eps 2.17) vs FORGE r5 (231, eps 0).
# Tabular 500k, 3 passengers, eval on 4; 5 seeds. Usage (repo root): JOBS=2 bash scripts_remote/tab10_taxi214.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
F=results/archive/forge_dec14/proposer/batch/taxi_pickup/spec_214.json
for s in 0 1 2 3 4; do echo "taxi_forge214_tab_s$s --domain taxi --passengers 3 --eval-passengers 4 --steps 500000 --seeds $s --kept $E --features $F --conditions largo_fixed"; done |
  xargs -P ${JOBS:-2} -L1 sh -c 'uv run python reprel/forge/proposer/run_grouped.py learn -- "$@" --out '$O'/$0 > logs/tab10_$0.log 2>&1'
echo done > logs/tab10_driver.done
