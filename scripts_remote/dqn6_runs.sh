#!/bin/bash
# Fifth set: CraftWorld (build house, 8x8, 13-19 objects) with DQN.
# Encoder (--dqn-relative, new): dictionary input (one fixed slot per token, --dqn-vocab), the
# agent's cell as two continuous inputs, every other located atom as a fixed slot with a
# presence bit and two continuous inputs (x - x_agent, y - y_agent) / 10. Offset/nearest
# columns of the fixed-size state are already relative and get the same two inputs.
# Same encoder for every abstraction; static atoms dropped (--dqn-drop-static).
# Abstractions: TRIM fixed-size (nearest state, results/archive/largo/substitute/craftworld/
# nearest_state.json), TRIM model-irrelevant set (runs2/craftworld_full s0 kept, pddl start),
# D-FOCI, none. 20 jobs = 4 x 5 seeds, 1M steps each. Output results/archive/largo/dqn6.
# Part B (REFINE=1): TRIM refined from the D-FOCI graph on 50k rows, 5 seeds -> runs3.
# Usage (repo root): JOBS=20 nohup bash scripts_remote/dqn6_runs.sh > logs/dqn_driver5.log 2>&1 &
export TMPDIR=${TMPDIR_RUNS:-$HOME/tmp}; mkdir -p $TMPDIR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O=${OUT:-results/archive/largo/dqn6}; E=$TMPDIR/empty_kept.json; STEPS=${STEPS:-1000000}
F=results/archive/largo/substitute/craftworld/nearest_state.json
K=results/archive/largo/runs2/craftworld_full/s0/kept.json
mkdir -p logs $O; echo '{}' > $E
list() {
  for s in ${SEEDS:-0 1 2 3 4}; do
    a="--domain craftworld --steps $STEPS --seeds $s"
    echo "cw_nearest_$s $a --kept $E --features $F --conditions largo_fixed"
    echo "cw_trim_$s $a --kept $K --pick pddl --conditions largo"
    echo "cw_dfoci_$s $a --kept $E --conditions reprel_dfoci"
    echo "cw_none_$s $a --kept $E --conditions reprel_none"
  done
}
list | xargs -P ${JOBS:-20} -L1 sh -c \
  'uv run python -m reprel.scripts.largo_learn --learner dqn --dqn-relative --dqn-vocab --dqn-drop-static --dqn-dim ${DIM:-2048} "$@" --out '$O'/$0 > logs/dqn6_$0.log 2>&1'
if [ "${REFINE:-1}" = 1 ]; then
  for s in 0 1 2 3 4; do
    echo "uv run python -m reprel.scripts.largo_run --domain craftworld --starts dfoci,pddl --rows 50000 --cap --seeds $s --out results/archive/largo/runs3/craftworld_full/s$s > logs/runs3_cw_$s.log 2>&1"
  done | xargs -P 5 -I{} sh -c '{}'
fi
echo done > logs/dqn6_driver.log
