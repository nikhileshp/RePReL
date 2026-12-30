#!/usr/bin/env bash
# D2L greedy, with and without slack, on the data of Fixed: 2 domains x 4 budgets x 5 runs. No LLM
# call. Can be started again: finished work is kept.
#   bash results/studies/sample_efficiency/run_d2l.sh [processes] [python]
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=${1:-2}; export PY=${2:-python}
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
H=results/studies/sample_efficiency/d2l; export H LOG=${LOG:-/tmp/sample_d2l}; mkdir -p "$LOG" "$H"
one() { b=$(( $3 / 1000 ))k; [ -f "$H/select/$b/$1_$2_run$4.json" ] && exit 0
  $PY -m reprel.rddl.sample_d2l select "$@" > "$LOG/$1_$2_$3_$4.log" 2>&1
  grep "^DONE" "$LOG/$1_$2_$3_$4.log" || echo "FAILED $*"; }
export -f one
for b in 100000 300000 1000000 3000000; do for r in 0 1 2 3 4; do
  for o in "goldminer reach" "craftworld go_to" "goldminer get" "craftworld pick" "goldminer mine"; do
    echo "$o $b $r"; done; done; done | xargs -P "$P" -L 1 bash -c 'one "$@"' _
for d in goldminer craftworld; do
  $PY -m reprel.rddl.sample_d2l pick $d "$P" && $PY -m reprel.rddl.sample_d2l test $d "$P"
done
