#!/usr/bin/env bash
# FORGE Box World, selection by deviation threshold (Nick Dec 14): pick_key 1124 (key_offset + sensors), unlock Refine+Drop 1084 (stricter Test, 14:20Z).
# Spec: batch/tradeoff/pk1124_ul1084.json. 5 seeds, 3M.
# Usage (repo root): JOBS=5 bash scripts_remote/tab14_forge_dev.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
F=results/archive/forge_dec14/proposer/batch/tradeoff/pk1124_ul1084.json
a="--domain boxworld --steps ${STEPS:-3000000}"
for s in 0 1 2 3 4; do echo "tab3m_forgestrict_s$s $a --seeds $s --kept $E --features $F --conditions largo_fixed"; done |
  xargs -P ${JOBS:-5} -L1 sh -c 'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab14_$0.log 2>&1'
echo done > logs/tab14_driver.done
