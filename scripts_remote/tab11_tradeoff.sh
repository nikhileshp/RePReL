#!/usr/bin/env bash
# Box World size vs epsilon trade-off (Dec 14): Q-learning (tabular) on every zero-loss batch-proposer
# candidate, varying one operator with the other held at the current selection
# (pick_key = Refine+Drop 1867; unlock = lock offset + key_in_box 635). 1M steps, 2 seeds (Nick).
# Specs: results/archive/forge_dec14/proposer/batch/tradeoff/*.json. Usage (repo root): JOBS=4 bash scripts_remote/tab11_tradeoff.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
T=results/archive/forge_dec14/proposer/batch/tradeoff
for n in pk513 pk805 pk1444 pk1464 pk1615 ul314 ul440 ul1084; do for s in 0 1; do
  echo "trade_${n}_s$s --domain boxworld --steps ${STEPS:-1000000} --seeds $s --kept $E --features $T/$n.json --conditions largo_fixed"; done; done |
  xargs -P ${JOBS:-4} -L1 sh -c 'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab11_$0.log 2>&1'
echo done > logs/tab11_driver.done
