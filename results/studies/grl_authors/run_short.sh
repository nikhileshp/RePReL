#!/bin/bash
# Short tasks (GRL_SHORT = steps from the end) in the five grid domains, both learners, 5 seeds;
# finished runs are skipped. PY, JOBS, LOGS as in run_all.sh.
export PYTHONHASHSEED=0 GRID_SAMPLED=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
out=results/studies/grl_authors/runs/through; logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
for s in ${SEEDS:-0 1 2 3 4}; do for n in ${LENGTHS:-2 4 8 16}; do
  for d in ${DOMAINS:-craftworld goldminer minigrid dungeon office}; do for m in whole operators; do
    [ -f $out/${d}_${m}_s${s}_goal_short$n.json ] || echo "$d $m $s $n"
  done; done; done; done |
  xargs -P "${JOBS:-4}" -L1 bash -c 'GRL_SHORT=$3 "$PY" -m reprel.rddl.grl_authors run $0 through $1 $2 \
    > "'"$logs"'/short$3_$0_$1_s$2.log" 2>&1 || echo "FAILED $0 $1 $2 $3"'
