#!/bin/bash
# After CHOICE.md: "run_final.sh nets" trains seeds 3 and 4 with the setting and size chosen
# for zero-shot (NETS=few: seed 3, with those for few-shot);
# "zero" scores the 5 networks on the final test maps without learning there (main result);
# "few" learns there for GRL_FEW_STEPS steps, see jobs.py. VERSION=around as in run_choice.sh. ONLY="craftworld|minigrid" limits the
# domains. PY, JOBS, LOGS as in run_all.sh. Finished jobs are skipped.
export PYTHONHASHSEED=0 GRID_SAMPLED=1 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore PYTHONPATH=$PWD VERSION=${VERSION:-through} GRL_FEW_STEPS=${GRL_FEW_STEPS:-1000000}
D=results/studies/grl_authors; export logs=${LOGS:-/tmp/grl_authors_logs}; mkdir -p "$logs"
what=$1; list=$("$PY" $D/jobs.py ${what/nets/${NETS:-zero}} | grep -E "^(${ONLY:-.*}) ")
if [ "$what" = nets ]; then
  list=$(echo "$list" | awk '{print $1, $2, $4, $5}' | sort -u |
    while read d m k g; do for s in 3 $([ "$NETS" = few ] || echo 4); do echo "$d $m $s $k $g -"; done; done)
else  # the starts are saved first, because two runs must not write one file at the same time
  echo "$list" | awk '$1 !~ /^(taxi|boxworld)$/ {print $1, $6}' | sort -u |
    xargs -r -P "${JOBS:-3}" -L1 "$PY" -c "
import sys
from reprel.rddl import grid_task as gt
gt.saved_starts(sys.argv[1], sys.argv[2].replace('_', ' '))"
fi
echo "$list" | while read d m s k g t; do
  v=$VERSION; case $d in office|taxi) v=through ;; esac
  tag=$([ $k = 5 ] || echo _k$k)_$g
  case $what in
    nets) [ -f $D/choice/$v/${d}_${m}_s$s$tag.json ] ;;
    zero) [ -f $D/zero/$v/${d}_$m${tag}_$t.json ] ;;
    few) grep -qs "\"steps\": \[[0-9, ]*\b$GRL_FEW_STEPS\b" $D/few/$v/${d}_${m}_s$s${tag}_$t.json ;;
  esac || echo "$d $m $s $k $g $t $v"
done | if [ -n "$DRY" ]; then cat; else xargs -r -P "${JOBS:-3}" -L1 bash -c '
  t=$6; [ $1 = taxi ] || t=${6//_/ }
  case $0 in
    nets) a=(validate $1 $7 $2 $3) ;;
    zero) a=(zero $1 $7 $2 "$t") ;;
    few) a=(few $1 $7 $2 $3 "$t") ;;
  esac
  GRL_SIZE=$4 GRL_SETUP=$5 "$PY" -m reprel.rddl.grl_authors "${a[@]}" \
    > "$logs/$7_$0_$1_$2_s$3_k$4_$5_$6.log" 2>&1 || echo "FAILED $*"' "$what"; fi
