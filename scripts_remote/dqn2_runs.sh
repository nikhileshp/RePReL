#!/bin/bash
# DQN learner for every abstraction, with zero-shot transfer to one more object.
#   Box World 2 boxes (500k) -> 3 boxes;  Taxi 3 passengers (500k) -> 4 passengers.
#   Abstractions: TRIM fixed-size, D-FOCI, plain lifted TRIM, grounded TRIM, none. 5 seeds.
# SEEDS (default "0 1 2 3 4"). Jobs run seed by seed, so stopping early still leaves whole seeds.
# DQN_EXTRA=--dqn-coords adds continuous row/column inputs (same for every abstraction).
# Needs results/archive/largo/baselines (already in the repo). JOBS = parallel jobs (default 16).
# Usage (repo root, after `uv sync`): bash scripts_remote/dqn2_runs.sh ; then push results/archive/largo/dqn2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1  # essential: else 10x slower (VECLIB: macOS)
STEPS=${STEPS:-500000}; O=${OUT:-results/archive/largo/dqn2}; B=results/archive/largo/baselines
mkdir -p logs $O; echo '{}' > /tmp/empty_kept.json
jobs_list() {
  for s in ${SEEDS:-0 1 2 3 4}; do
    for d in boxworld taxi; do
      if [ $d = taxi ]; then a="--domain taxi --passengers 3 --eval-passengers 4"; f=results/archive/largo/substitute/taxi/state.json
      else a="--domain boxworld --eval-passengers 3"; f=results/archive/largo/dqn_features/boxworld.json; fi
      echo "$d trim_$s $a --kept /tmp/empty_kept.json --features $f --conditions largo_fixed --seeds $s"
      echo "$d dfoci_$s $a --kept /tmp/empty_kept.json --conditions reprel_dfoci --seeds $s"
      echo "$d none_$s $a --kept /tmp/empty_kept.json --conditions reprel_none --seeds $s"
      echo "$d plain_$s $a --kept $B/plain_$d/kept.json --pick pddl --conditions largo --seeds $s"
      echo "$d ground_$s $a --kept /tmp/empty_kept.json --features $B/ground_$d/features_pddl.json --conditions grounded --seeds $s"
    done
  done
}
jobs_list | xargs -P ${JOBS:-16} -L1 sh -c \
  'n=$1; shift; uv run python -m reprel.scripts.largo_learn --learner dqn '"$DQN_EXTRA"' --steps '$STEPS' "$@" --out '$O'/$0_$n > logs/dqn2_$0_$n.log 2>&1'
echo done > logs/dqn2_driver.log
