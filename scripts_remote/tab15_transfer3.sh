#!/usr/bin/env bash
# Box World transfer to 3 boxes, FORGE variants (Nick, Dec 14 15:33Z; config as earlier transfer:
# 3M on 2 boxes then 3M on 3 boxes ("warm") vs 3M on 3 boxes from scratch). Tabular, seeds 0 1.
#   strict = pick_key 1124 + unlock 1084 (new Test), bfB = 1867 + 635 (earlier Test),
#   dev = 1615 (card_free) + 635.
# Usage (repo root): JOBS=4 bash scripts_remote/tab15_transfer3.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
T=results/archive/forge_dec14/proposer/batch/tradeoff
declare -A F=([strict]=$T/pk1124_ul1084.json [bfB]=results/archive/forge_dec14/proposer/boxworld_bfB/final_spec.json [dev]=$T/pk1615.json)
for s in ${SEEDS:-0 1}; do for v in strict bfB dev; do
  echo "tr3_warm_${v}_s$s --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds $s --kept $E --features ${F[$v]} --conditions largo_fixed"
  echo "tr3_scratch_${v}_s$s --domain boxworld --boxes 3 --steps 3000000 --seeds $s --kept $E --features ${F[$v]} --conditions largo_fixed"
done; done | xargs -P ${JOBS:-4} -L1 sh -c 'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab15_$0.log 2>&1'
echo done > logs/tab15_driver.done
