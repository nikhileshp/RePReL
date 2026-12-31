#!/usr/bin/env bash
# The three D2L versions in the new Office, after `same_run d2l office OP through 600` for both
# operators: selection, picks on the validation maps, fresh maps. Solver: 10 minutes at size 8,
# 200 s below, one thread, as in the first runs of the other domains.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export GRID_SAMPLED=1 PYTHONHASHSEED=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
L=${LOG:-/tmp/office_d2l}; mkdir -p "$L"
one() { python -m reprel.rddl.same_validate_d2l select office $1
  python -m reprel.rddl.d2l_greedy_slack select office $1 1
  python -m reprel.rddl.same_d2l_slack select office $1 600 1; }
one pickup > "$L/pickup.log" 2>&1 & a=$!
one deliver > "$L/deliver.log" 2>&1 & b=$!
wait $a; wait $b
G=reprel.rddl.d2l_greedy_slack
python -m $G validate office 2 > "$L/validate.log" 2>&1
python -m $G validate-d2l office 2 >> "$L/validate.log" 2>&1
python -m reprel.rddl.same_d2l_slack validate office 2 >> "$L/validate.log" 2>&1
for m in slack d2l solver; do python -m $G fresh office 2 $m; done > "$L/fresh.log" 2>&1
echo finished
