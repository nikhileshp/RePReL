#!/bin/bash
# Every missing run: 7 domains x 2 modes x 5 seeds per version. JOBS at a time, one thread each.
# Domains with one version (Office, Taxi) are run only as "through".
# GRL_SIZE=7: features up to that size (5 is theirs).  LONG=10: 10 times as many training episodes.  GRL_FRESH=1: no training before the test sets.
export LONG GRL_FRESH GRL_SIZE; export PYTHONHASHSEED=0 GRID_SAMPLED=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
out=results/studies/grl_authors/runs; logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
for v in ${VERSIONS:-through}; do for s in ${SEEDS:-0 1 2 3 4}; do
  for d in ${DOMAINS:-goldminer craftworld taxi boxworld dungeon office minigrid}; do
    [ "$v" = around ] && { [ $d = office ] || [ $d = taxi ]; } && continue
    for m in operators whole; do
      [ -f $out/$v/${d}_${m}_s${s}${GRL_SIZE:+_k$GRL_SIZE}_${GRL_SETUP:-g10}${LONG:+_x$LONG}${GRL_FRESH:+_fresh}.json ] || echo "$d $v $m $s"
    done; done; done; done |
  xargs -P "${JOBS:-4}" -L1 bash -c 'GRL_LONG=${LONG:-1} "$PY" -m reprel.rddl.grl_authors run $0 $1 $2 $3 \
    > "'"$logs"'/$1_$0_$2_s$3${GRL_SIZE:+_k$GRL_SIZE}${LONG:+_x$LONG}${GRL_FRESH:+_fresh}.log" 2>&1 || echo "FAILED $0 $1 $2 $3"'
