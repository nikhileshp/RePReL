#!/bin/bash
# The saved networks (5 seeds) and random actions on every map of the "fresh" test sets of
# same_no_feedback.TESTS, without learning there. Box World and Taxi need the models of those maps.
# DOMAINS, MODES, PY, JOBS, LOGS as in run_all.sh; finished sets are skipped.
export PYTHONHASHSEED=0 GRID_SAMPLED=1 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD
out=results/studies/grl_authors/zero/through; export logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
sets=$(DOMAINS="${DOMAINS:-craftworld goldminer minigrid dungeon office}" "$PY" -c "
import os
from reprel.rddl.same_no_feedback import TESTS
for d in os.environ['DOMAINS'].split():
    for t in TESTS[d]:
        print(d, t if d == 'taxi' else t.replace(' ', '_'))")
echo "$sets" | grep -v "boxworld\|taxi" | xargs -r -P "${JOBS:-4}" -L1 bash -c '"$PY" -c "
import sys
from reprel.rddl import grid_task as gt
gt.saved_starts(sys.argv[1], sys.argv[2].replace(\"_\", \" \"))" $0 $1'
for m in ${MODES:-operators whole}; do echo "$sets" | while read d t; do
  [ -f $out/${d}_${m}_${GRL_SETUP:-g10}_$t.json ] || echo "$d $m $t"; done; done |
  xargs -P "${JOBS:-4}" -L1 bash -c 'n=${2//_/ }; [ $0 = taxi ] && n=$2
    "$PY" -m reprel.rddl.grl_authors zero $0 through $1 "$n" > "$logs/zero_$0_$1_$2.log" 2>&1 \
    || echo "FAILED $0 $1 $2"'
