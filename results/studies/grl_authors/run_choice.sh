#!/bin/bash
# CHOICE.md: trains on the training maps and scores the networks on the validation maps, without
# learning there. Step 1: SETUPS="g10 g09" SIZES=5. Step 2: SIZES="4 6 7" with the setup that
# choice.py names for the domain and learner. JOBS at a time, one thread each.
export PYTHONHASHSEED=0 GRID_SAMPLED=1 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
out=results/studies/grl_authors/choice/through; logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
for s in ${SEEDS:-0 1 2}; do for k in ${SIZES:-5}; do
  for d in ${DOMAINS:-craftworld boxworld goldminer minigrid dungeon taxi office}; do
    for m in ${MODES:-whole operators}; do
      for g in ${SETUPS:-$("$PY" results/studies/grl_authors/choice.py $d $m)}; do
        n=${d}_${m}_s$s$([ $k = 5 ] || echo _k$k)_$g
        [ -f $out/$n.json ] || echo "$d $m $s $k $g $n"
      done; done; done; done; done |
  xargs -P "${JOBS:-3}" -L1 bash -c 'GRL_SIZE=$3 GRL_SETUP=$4 "$PY" -m reprel.rddl.grl_authors \
    validate $0 through $1 $2 > "'"$logs"'/choice_$5.log" 2>&1 || echo "FAILED $5"'
