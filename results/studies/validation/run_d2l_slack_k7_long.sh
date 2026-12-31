#!/usr/bin/env bash
# D2L with slack, size 7, a last extension: Gold Miner mine 10 hours with 8 threads, the new Office 2 hours per
# operator with 4 threads. Starts from the best sets of d2l_slack2 and d2l_slack2_k7. Gold Miner get and reach are the copies of
# d2l_slack2_k7. No LLM call. Then the validation maps. Fixed beforehand: what is still unfinished is marked, with no further extension.
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=${1:-python}
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 D2L_TAG=_k7_long
L=results/studies/validation/run_d2l_slack_k7_long; mkdir -p "$L"
one() { $PY -m reprel.rddl.same_d2l_slack redo "$1" "$2" 7 "$3" "$4" > "$L/redo_$1_$2.log" 2>&1 || echo "$1 $2 failed" >> "$L/failed.txt"; }
val() { $PY -m reprel.rddl.same_d2l_slack validate "$1" 4 > "$L/validate_$1.log" 2>&1 || echo "validate $1 failed" >> "$L/failed.txt"; }
(one goldminer mine 36000 8; val goldminer) &
one office pickup 7200 4; one office deliver 7200 4; val office
wait; echo finished > "$L/finished.txt"
