#!/bin/bash
# Box World tabular Q-learning, every line at one budget (3M steps, 2 boxes), 5 seeds, for the
# FORGE paper (Q3). Fills the seeds missing in results/archive/forge_dec14/runs (FORGE haiku_tab s0-1,
# fulltrim s0-3, trimfixed s0-1 exist). Output: results/archive/forge_dec14/runs/tab3m_<line>_s<seed>.
# Usage (repo root): JOBS=3 bash scripts_remote/tab7_runs.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=${TMPDIR:-/tmp}/empty_kept.json; echo '{}' > $E
F=results/archive/forge_dec14/proposer/boxworld_haiku/final_spec.json
G=results/archive/largo/baselines/ground_boxworld/features_pddl.json
T=results/archive/largo/dqn_features/boxworld.json
a="--domain boxworld --steps ${STEPS:-3000000}"
list() {
  for s in 2 3 4; do echo "tab3m_forge_s$s $a --seeds $s --kept $E --features $F --conditions largo_fixed"; done
  for s in 2 3 4; do echo "tab3m_trimfixed_s$s $a --seeds $s --kept $E --features $T --conditions largo_fixed"; done
  for s in 0 1 2 3 4; do
    echo "tab3m_dfoci_s$s $a --seeds $s --kept $E --conditions reprel_dfoci"
    echo "tab3m_ground_s$s $a --seeds $s --kept $E --features $G --conditions grounded"
    echo "tab3m_none_s$s $a --seeds $s --kept $E --conditions reprel_none"
  done
  echo "tab3m_keep_s4 $a --seeds 4 --kept results/archive/largo/runs2/boxworld_s4/kept.json --pick pddl --conditions largo"
}
list | xargs -P ${JOBS:-3} -L1 sh -c \
  'uv run python reprel/forge/proposer/propose.py learn -- "$@" --out '$O'/$0 > logs/tab7_$0.log 2>&1'
echo done > logs/tab7_driver.done
