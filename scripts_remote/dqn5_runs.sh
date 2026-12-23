#!/bin/bash
# Fourth set: Taxi only, as dqn4_runs.sh (one input per token, continuous
# locations) plus --dqn-drop-static: atoms of static predicates (Taxi's 150 wall atoms) are left
# out of the DQN input for EVERY abstraction. With them, D-FOCI and the full state stay at 0
# success even without hash collisions; without them D-FOCI reaches 1.00 by 80k (seed 0 check).
# Box World has no static predicates, so its runs3 results are unchanged.
# 25 jobs: 5 abstractions x 5 seeds, train 500k on 3 passengers, zero-shot on 4. Output dqn5.
# Usage (repo root): JOBS=25 nohup bash scripts_remote/dqn5_runs.sh > logs/dqn_driver4.log 2>&1 &
export TMPDIR=${TMPDIR_RUNS:-$HOME/tmp}; mkdir -p $TMPDIR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O=${OUT:-results/archive/largo/dqn5}; B=results/archive/largo/baselines; E=$TMPDIR/empty_kept.json
FT=results/archive/largo/substitute/taxi/state.json; STEPS=${STEPS:-500000}
mkdir -p logs $O; echo '{}' > $E
list() {
  for s in ${SEEDS:-0 1 2 3 4}; do
    a="--domain taxi --passengers 3 --steps $STEPS --eval-passengers 4 --seeds $s"
    echo "taxi_trim_$s $a --kept $E --features $FT --conditions largo_fixed"
    echo "taxi_dfoci_$s $a --kept $E --conditions reprel_dfoci"
    echo "taxi_none_$s $a --kept $E --conditions reprel_none"
    echo "taxi_plain_$s $a --kept $B/plain_taxi/kept.json --pick pddl --conditions largo"
    echo "taxi_ground_$s $a --kept $E --features $B/ground_taxi/features_pddl.json --conditions grounded"
  done
}
list | xargs -P ${JOBS:-25} -L1 sh -c \
  'uv run python -m reprel.scripts.largo_learn --learner dqn --dqn-coords --dqn-vocab --dqn-drop-static --dqn-dim ${DIM:-2048} "$@" --out '$O'/$0 > logs/dqn5_$0.log 2>&1'
echo done > logs/dqn5_driver.log
