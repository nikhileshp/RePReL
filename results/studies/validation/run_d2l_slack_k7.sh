#!/usr/bin/env bash
# D2L with slack again: features up to size 7 (not 8), and 2 hours with 4 solver threads (not 200 s
# with 1) where the solver did not finish size 7. No LLM call. Can be started again.
#   bash results/studies/validation/run_d2l_slack_k7.sh [solvers at once] [python]
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=${1:-3}; export PY=${2:-python}
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export D2L_TAG=_k7 HERE=results/studies/validation; export LOG=$HERE/run_d2l_slack_k7; mkdir -p "$LOG"
one() { $PY -m reprel.rddl.same_d2l_slack redo "$1" "$2" 7 7200 4 > "$LOG/redo_$1_$2.log" 2>&1 \
  || echo "$* failed" >> "$LOG/failed.txt"; }
export -f one
# 1. The six unfinished operators first; office deliver should be quick; the others are only copied.
xargs -P "$P" -L 1 bash -c 'one "$@"' _ <<'L'
goldminer mine
dungeon attack_enemy
minigrid reach
goldminer get
dungeon get_key_in_door
craftworld pick
office deliver
office pickup
goldminer reach
craftworld go_to
minigrid unlock
minigrid pickup
boxworld unlock
boxworld pick_key
taxi drop
taxi pickup
L
# 2. Validation maps, picks and new test maps, with the same rules as before.
for d in goldminer craftworld minigrid dungeon office boxworld taxi; do
  { $PY -m reprel.rddl.same_d2l_slack validate $d 4 && $PY -m reprel.rddl.same_d2l_slack test $d 4; } \
    > "$LOG/test_$d.log" 2>&1 || echo "$d failed" >> "$LOG/failed.txt"
done
echo finished > "$LOG/finished.txt"
