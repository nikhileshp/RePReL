#!/usr/bin/env bash
# FORGE Box World, bound-first refinement + Option B proposer (Dec 14): unlock = Haiku r2
# (offset + key_in_box), pick_key = Refine+Drop (no candidate passed smaller). 5 seeds, 3M.
# Usage (repo root): JOBS=5 bash scripts_remote/tab9_forge_bfB.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
F=results/archive/forge_dec14/proposer/boxworld_bfB/final_spec.json
a="--domain boxworld --steps ${STEPS:-3000000}"
for s in 0 1 2 3 4; do echo "tab3m_forgebfB_s$s $a --seeds $s --kept $E --features $F --conditions largo_fixed"; done |
  xargs -P ${JOBS:-5} -L1 sh -c 'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab9_$0.log 2>&1'
echo done > logs/tab9_driver.done
