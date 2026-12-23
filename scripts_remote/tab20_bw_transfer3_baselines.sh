#!/usr/bin/env bash
# Box World transfer 2 -> 3 boxes, baselines (Nick, Dec 14 18:30Z): No abstraction, Refine only,
# Grounded; same config as tab15 (3M on 2 then 3M on 3, vs 3M on 3). Grounded: warm only
# (features name the 2-box objects). Tabular, 5 seeds.
# Usage (repo root): JOBS=25 bash scripts_remote/tab20_bw_transfer3_baselines.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
G=results/archive/largo/baselines/ground_boxworld/features_pddl.json
W="--domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000"
S="--domain boxworld --boxes 3 --steps 3000000"
for s in ${SEEDS:-0 1 2 3 4}; do
  K=results/archive/largo/runs2/boxworld_s$s/kept.json
  echo "tr3_warm_none_s$s $W --seeds $s --kept $E --conditions reprel_none"
  echo "tr3_scratch_none_s$s $S --seeds $s --kept $E --conditions reprel_none"
  echo "tr3_warm_keep_s$s $W --seeds $s --kept $K --pick pddl --conditions largo"
  echo "tr3_scratch_keep_s$s $S --seeds $s --kept $K --pick pddl --conditions largo"
  echo "tr3_warm_ground_s$s $W --seeds $s --kept $E --features $G --conditions grounded"
done | xargs -P ${JOBS:-25} -L1 sh -c 'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab20_$0.log 2>&1'
echo done > logs/tab20_driver.done
