#!/bin/bash
# Third set: as dqn3_runs.sh, but one input per token (--dqn-vocab: no hash
# collisions) and continuous row/column inputs (--dqn-coords), same for every abstraction.
# 5 abstractions (TRIM fixed-size, D-FOCI, plain lifted, grounded, none).
#   Part A: Box World 2 boxes and Taxi 3 passengers, 500k, zero-shot eval on 3 boxes / 4 passengers.
#   Part B: Box World transfer: 500k on 2 boxes then 300k on 3 ("warm") vs 300k on 3 ("scratch").
# Jobs run seed by seed. Defaults: SEEDS="0 1 2 3 4", JOBS=24, DIM=2048. --dqn-vocab gives every token its own input
# (at 512 hashed bins the 150 static wall tokens of D-FOCI/none in Taxi erased 2-3 of 6 informative ones).
# Output results/archive/largo/dqn4.
# Usage (repo root, Linux server): nohup bash scripts_remote/dqn4_runs.sh > logs/dqn_driver3.log 2>&1 &
export TMPDIR=${TMPDIR_RUNS:-$HOME/tmp}; mkdir -p $TMPDIR  # / and /tmp are nearly full
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O=${OUT:-results/archive/largo/dqn4}; B=results/archive/largo/baselines; E=$TMPDIR/empty_kept.json
FB=results/archive/largo/dqn_features/boxworld.json; FT=results/archive/largo/substitute/taxi/state.json
STEPS=${STEPS:-500000}; TSTEPS=${TSTEPS:-300000}
mkdir -p logs $O; echo '{}' > $E
abstractions() {  # $1 = domain, rest = common args
  d=$1; shift; f=$FB; [ $d = taxi ] && f=$FT
  echo "trim $* --kept $E --features $f --conditions largo_fixed"
  echo "dfoci $* --kept $E --conditions reprel_dfoci"
  echo "none $* --kept $E --conditions reprel_none"
  echo "plain $* --kept $B/plain_$d/kept.json --pick pddl --conditions largo"
  echo "ground $* --kept $E --features $B/ground_$d/features_pddl.json --conditions grounded"
}
list() {
  for s in ${SEEDS:-0 1 2 3 4}; do
    abstractions boxworld --domain boxworld --steps $STEPS --eval-passengers 3 --seeds $s | sed "s/^\([a-z]*\)/A_boxworld_\1_$s/"
    abstractions taxi --domain taxi --passengers 3 --steps $STEPS --eval-passengers 4 --seeds $s | sed "s/^\([a-z]*\)/A_taxi_\1_$s/"
    abstractions boxworld --domain boxworld --boxes 2 --steps $STEPS --target 3 --target-steps $TSTEPS --seeds $s | sed "s/^\([a-z]*\)/B_warm_\1_$s/"
    abstractions boxworld --domain boxworld --boxes 3 --steps $TSTEPS --seeds $s | grep -v "^ground" | sed "s/^\([a-z]*\)/B_scratch_\1_$s/"
  done
}
list | xargs -P ${JOBS:-24} -L1 sh -c \
  'uv run python -m reprel.scripts.largo_learn --learner dqn --dqn-coords --dqn-vocab --dqn-dim ${DIM:-2048} "$@" --out '$O'/$0 > logs/dqn4_$0.log 2>&1'
echo done > logs/dqn4_driver.log
