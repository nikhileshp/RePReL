#!/usr/bin/env bash
# The LLM without feedback: at most 160 Haiku calls, then the validation maps and the fresh maps for
# both sides. Can be started again: saved answers and scores are kept.
#   bash results/studies/no_feedback/run.sh [processes] [python]
set -euo pipefail
cd "$(dirname "$0")/../../.."
P=${1:-4}; PY=${2:-python}
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=results/studies/no_feedback/log; mkdir -p "$LOG"
$PY -m reprel.rddl.same_no_feedback run "$P" 2>&1 | tee -a "$LOG/run.log"
if [ "$(find results/studies/no_feedback/proposals -path '*r3/scores_*' | wc -l)" != 80 ]; then
  echo "not every run is complete" | tee -a "$LOG/run.log"; exit 1
fi
for s in "three fresh" "four fresh" "ten fresh"; do
  [ -f "results/boxworld/models/$s/model.pkl" ] || $PY -m reprel.rddl.bw_exact --set "$s" > "$LOG/build_${s// /_}.log" 2>&1
done
for k in 0 1 2 3; do
  [ -f "results/taxi/models/gen_six_n$k/model.pkl" ] || { $PY -m reprel.rddl.taxi_new_maps build "$P" > "$LOG/build_taxi.log" 2>&1; break; }
done
for d in goldminer craftworld minigrid dungeon office taxi boxworld; do
  $PY -m reprel.rddl.same_no_feedback validate $d "$P" > "$LOG/$d.log" 2>&1
  $PY -m reprel.rddl.same_no_feedback test $d "$P" >> "$LOG/$d.log" 2>&1
done
$PY -m reprel.rddl.same_no_feedback table | tee results/studies/no_feedback/TABLE.md
