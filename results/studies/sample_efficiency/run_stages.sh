#!/usr/bin/env bash
# The three-stage version (Staged): at most 300 Haiku calls, repeats included; 4 workers with one
# thread each. Can be started again: saved answers are used. The LLM may only be reached through a
# guard that stops at 300 calls.
#   bash results/studies/sample_efficiency/run_stages.sh [python]
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY=${1:-python}
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG=results/studies/sample_efficiency/run_llm; mkdir -p "$LOG"
for b in 100000 300000 1000000 3000000; do
  $PY -m reprel.rddl.sample_stages run $b --jobs 4 2>&1 | tee -a "$LOG/stages.log"
done
echo finished | tee -a "$LOG/stages.log"
