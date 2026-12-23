#!/usr/bin/env bash
# Expert-written (D-FOCI) in the same transfer config as tab15 (Nick, Dec 14 15:33Z), seeds 0 1.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
for s in ${SEEDS:-0 1}; do
  echo "tr3_warm_dfoci_s$s --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds $s --kept $E --conditions reprel_dfoci"
  echo "tr3_scratch_dfoci_s$s --domain boxworld --boxes 3 --steps 3000000 --seeds $s --kept $E --conditions reprel_dfoci"
done | xargs -P ${JOBS:-2} -L1 sh -c 'uv run python -m reprel.scripts.largo_learn "$@" --out '$O'/$0 > logs/tab16_$0.log 2>&1'
echo done > logs/tab16_driver.done
