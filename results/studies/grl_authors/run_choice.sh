#!/bin/bash
# CHOICE.md, for zero-shot: trains on the training maps and scores the networks on the validation
# maps, without learning there. Step 1: SETUPS="g10 g09" SIZES=5 (and SETUPS=goal MODES=operators).
# Step 2: SIZES="4 6 7", with the setting that choice.py names for the domain and learner.
# For few-shot (PICK=few), after that: LEARN=1 SIZES=5 with the same SETUPS learns on the validation
# maps for 50,000 steps from the networks above; then SIZES="4 6 7" trains the networks that are
# missing for the setting this chooses, and LEARN=1 SIZES="4 6 7" learns from them.
# VERSION=around: distances around obstacles; Office and Taxi have only one version (through).
# DOMAINS, MODES, SEEDS limit the runs. JOBS at a time, one thread each. DRY=1 lists the jobs.
export PYTHONHASHSEED=0 GRID_SAMPLED=1 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD PICK LEARN VERSION=${VERSION:-through} GRL_FEW_STEPS=50000
D=results/studies/grl_authors; export logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
declare -A sets=([goldminer]=6x6_few [craftworld]=8x8 [minigrid]=10x10_few [dungeon]=large_room
  [office]=12x9 [taxi]=five_2p [boxworld]=eight_few)
for s in ${SEEDS:-0 1 2}; do for k in ${SIZES:-5}; do
  for d in ${DOMAINS:-craftworld boxworld goldminer minigrid dungeon taxi office}; do
    for m in ${MODES:-whole operators}; do
      for g in ${SETUPS:-$("$PY" $D/choice.py $d $m)}; do
        v=$VERSION; case $d in office|taxi) v=through ;; esac
        n=${d}_${m}_s$s$([ $k = 5 ] || echo _k$k)_$g; t=${sets[$d]}
        if [ -n "$LEARN" ]; then grep -qs "\"steps\": \[[0-9, ]*\b50000\b" $D/few/$v/${n}_$t.json
        else [ -f $D/choice/$v/$n.json ]; fi || echo "$d $m $s $k $g $n $t $v"
      done; done; done; done; done |
  if [ -n "$DRY" ]; then cat; else xargs -r -P "${JOBS:-3}" -L1 bash -c '
  t=$6; [ $0 = taxi ] || t=${6//_/ }; export GRL_SIZE=$3 GRL_SETUP=$4
  if [ -n "$LEARN" ]; then a=(few $0 $7 $1 $2 "$t"); else a=(validate $0 $7 $1 $2); fi
  "$PY" -m reprel.rddl.grl_authors "${a[@]}" > "$logs/$7_choice${LEARN:+_learn}_$5.log" 2>&1 ||
    echo "FAILED $5"'; fi
