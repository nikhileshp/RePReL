#!/usr/bin/env bash
# Taxi transfer 3 -> 4 passengers, baselines (Nick, Dec 14 18:30Z): No abstraction, Refine only,
# Grounded. Same config as tab18. Grounded features name the 3 training passengers, so it has
# no from-scratch run on 4 (warm only, as in transfer_boxworld.sh). Tabular, 5 seeds.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
K=results/archive/largo/runs/taxi/kept.json; G=results/archive/largo/baselines/ground_taxi/features_pddl.json
W="--domain taxi --passengers 3 --steps 500000 --target 4 --target-steps 500000"
S="--domain taxi --passengers 4 --steps 500000"
for s in ${SEEDS:-0 1 2 3 4}; do
  echo "tx4_warm_none_s$s $W --seeds $s --kept $E --conditions reprel_none"
  echo "tx4_scratch_none_s$s $S --seeds $s --kept $E --conditions reprel_none"
  echo "tx4_warm_keep_s$s $W --seeds $s --kept $K --conditions largo"
  echo "tx4_scratch_keep_s$s $S --seeds $s --kept $K --conditions largo"
  echo "tx4_warm_ground_s$s $W --seeds $s --kept $E --features $G --conditions grounded"
done | xargs -P ${JOBS:-4} -L1 sh -c 'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab19_$0.log 2>&1'
echo done > logs/tab19_driver.done
