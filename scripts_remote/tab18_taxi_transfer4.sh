#!/usr/bin/env bash
# Taxi transfer 3 -> 4 passengers (Nick, Dec 14 18:17Z): warm = 500k on 3 then 500k on 4,
# scratch = 500k on 4. FORGE (pickup at(P), at(taxi), decoy_here; taxi_haiku_r4/r5_spec.json) and
# Expert-written. Tabular, 5 seeds. Usage (repo root): JOBS=4 bash scripts_remote/tab18_taxi_transfer4.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
F=results/archive/forge_dec14/proposer/taxi_haiku_r4/r5_spec.json
for s in ${SEEDS:-0 1 2 3 4}; do
  echo "G tx4_warm_forge_s$s --domain taxi --passengers 3 --steps 500000 --target 4 --target-steps 500000 --seeds $s --kept $E --features $F --conditions largo_fixed"
  echo "G tx4_scratch_forge_s$s --domain taxi --passengers 4 --steps 500000 --seeds $s --kept $E --features $F --conditions largo_fixed"
  echo "L tx4_warm_dfoci_s$s --domain taxi --passengers 3 --steps 500000 --target 4 --target-steps 500000 --seeds $s --kept $E --conditions reprel_dfoci"
  echo "L tx4_scratch_dfoci_s$s --domain taxi --passengers 4 --steps 500000 --seeds $s --kept $E --conditions reprel_dfoci"
done | xargs -P ${JOBS:-4} -L1 bash -c 'k=$0; n=$1; shift; if [ $k = G ]; then uv run python reprel/forge/proposer/run_grouped.py learn -- "$@" --out '$O'/$n > logs/tab18_$n.log 2>&1; else uv run python -m reprel.scripts.largo_learn "$@" --out '$O'/$n > logs/tab18_$n.log 2>&1; fi'
echo done > logs/tab18_driver.done
