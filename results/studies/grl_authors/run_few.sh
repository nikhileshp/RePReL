#!/bin/bash
# GRL learning on the new test maps for 1M steps, from the saved networks of the main runs
# (GRL_FRESH=1: from new networks; GRL_SHIFT=1: predictions lowered by their largest value on training
# states; GRL_ALPHA=0.1: learning rate): 17 test sets x 2 learners x 5 seeds, seed by seed; finished
# runs are skipped. PY, JOBS, LOGS as in run_all.sh.
# GRL_FEW_STEPS=5000000 continues the runs whose end is in states/, and starts the others anew.
export GRL_FEW_STEPS=${GRL_FEW_STEPS:-1000000} GRL_FRESH GRL_SHIFT GRL_ALPHA; export PYTHONHASHSEED=0 GRID_SAMPLED=1 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
out=results/studies/grl_authors/few/through; export logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
# SETS: other test sets, one "domain set_with_underscores" per line
sets=${SETS:-"craftworld 10x10_new
craftworld 12x12_new
craftworld 14x14_new
goldminer 8x8_new
goldminer 10x10_new
goldminer 12x12_new
minigrid 12x12_new
minigrid 16x16_new
minigrid 20x20_new
dungeon large_room_new
dungeon 3_enemies_new
office 15x12_new
office 18x15_new
office 21x18_new
boxworld three_new
boxworld four_new
boxworld ten_new
taxi six_walls_2p"}
# the starts are saved first, because two runs must not write one file at the same time
echo "$sets" | grep -v "boxworld\|taxi" | xargs -P "${JOBS:-4}" -L1 bash -c '"$PY" -c "
import sys
from reprel.rddl import grid_task as gt
gt.saved_starts(sys.argv[1], sys.argv[2].replace(\"_\", \" \"))" $0 $1'
for s in ${SEEDS:-0 1 2 3 4}; do for m in ${MODES:-whole operators}; do echo "$sets" | while read d t; do
  grep -qs "\"steps\": \[[0-9, ]*\b$GRL_FEW_STEPS\b" $out/${d}_${m}_s${s}${GRL_ALPHA:+_a$GRL_ALPHA}_${GRL_SETUP:-g10}${GRL_FRESH:+_fresh}${GRL_SHIFT:+_shift}_$t.json || echo "$d $m $s $t"
done; done; done |
  xargs -P "${JOBS:-4}" -L1 bash -c 'n=${3//_/ }; [ $0 = taxi ] && n=$3
    "$PY" -m reprel.rddl.grl_authors few $0 through $1 $2 "$n" \
    > "$logs/few_$0_$1_s$2_$3${GRL_ALPHA:+_a$GRL_ALPHA}${GRL_FRESH:+_fresh}${GRL_SHIFT:+_shift}.log" 2>&1 || echo "FAILED $0 $1 $2 $3"'
