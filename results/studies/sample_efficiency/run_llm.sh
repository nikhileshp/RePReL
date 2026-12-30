#!/usr/bin/env bash
# The LLM step of the study: 375 Haiku calls, 4 workers with one thread each. Can be started again:
# finished rounds and data are kept.
#   bash results/studies/sample_efficiency/run_llm.sh [python]
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${1:-python}; export PY
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
HERE=results/studies/sample_efficiency; LOG=$HERE/run_llm; mkdir -p "$LOG"

# 1. The data are not in git: collect them again with the same seeds. It stops if a count differs.
last() { case $1 in goldminer) echo mine;; craftworld) echo go_to;; minigrid) echo reach;; esac; }
for b in 100000 300000 1000000 3000000; do for r in 0 1 2 3 4; do
  for d in goldminer craftworld minigrid; do
    [ $d = minigrid ] && [ $b != 1000000 ] && continue
    [ -e $HERE/logs/$d/$((b / 1000))k/run$r/$(last $d).pkl ] || echo "$d $b $r"
  done; done; done > "$LOG/collect.txt"
xargs -r -a "$LOG/collect.txt" -P 3 -L 1 sh -c \
  '$PY -m reprel.rddl.sample_efficiency again $0 $1 $2' > "$LOG/collect.log" 2>&1

# 2. The LLM, 3 rounds for every operator and run.
ask() { $PY -m reprel.rddl.sample_llm run "$@" --jobs 4 2>&1 | tee -a "$LOG/llm.log"; }
MG="minigrid/pickup minigrid/unlock minigrid/reach"
ask 1000000 --ops goldminer/get goldminer/reach goldminer/mine craftworld/pick craftworld/go_to $MG
ask 1000000 --plain --ops craftworld/pick craftworld/go_to
ask 100000; ask 300000; ask 3000000

# 3. Pick the candidates on the validation maps.
for b in 1000000 100000 300000 3000000; do for r in 0 1 2 3 4; do
  for d in goldminer craftworld minigrid; do
    [ $d = minigrid ] && [ $b != 1000000 ] && continue
    echo "$d $b $r"
  done
  [ $b = 1000000 ] && echo "craftworld $b $r plain"
done; done > "$LOG/validate.txt" || true
xargs -a "$LOG/validate.txt" -P 4 -L 1 $PY -m reprel.rddl.sample_validate > "$LOG/validate.log" 2>&1
echo finished | tee -a "$LOG/llm.log"
