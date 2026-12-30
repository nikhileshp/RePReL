#!/usr/bin/env bash
# D2L with its slack (delta = 2) in seven domains, then the goal-reaching test of every saved LLM
# candidate. One thread per process; no LLM call. Can be started again: finished work is kept.
#   bash results/studies/validation/run_d2l_slack.sh [processes] [python]
set -uo pipefail
cd "$(dirname "$0")/../../.."
P=${1:-2}; export PY=${2:-python}
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HERE=results/studies/validation; export LOG=$HERE/run_d2l_slack; mkdir -p "$LOG"
cat > "$LOG/ops.txt" <<'L'
goldminer reach
craftworld go_to
minigrid unlock
minigrid pickup
boxworld unlock
craftworld pick
goldminer get
office deliver
office pickup
dungeon get_key_in_door
dungeon attack_enemy
taxi drop
minigrid reach
boxworld pick_key
taxi pickup
goldminer mine
L
# 1. Select: 10 minutes for features of size 8 (the limit of the earlier runs), 200 s for sizes 4 to 7.
one() { f=$HERE/d2l_slack2/through/$1_$2.json
  grep -q '"k8"' "$f" 2>/dev/null || $PY -m reprel.rddl.same_d2l_slack select "$1" "$2" 600 1 > "$LOG/select_$1_$2.log" 2>&1; }
goal() { s=proposals_v2; [ "$1" = dungeon ] && s=proposals_v3
  SAME_PROPOSALS=$s $PY -m reprel.rddl.goal_reaching run "$1" "$2" 1 30 > "$LOG/goal_$1_$2.log" 2>&1; }
export -f one goal
xargs -a "$LOG/ops.txt" -P "$P" -L 1 bash -c 'one "$@"' _
# 2. Validation maps, picks, new test maps. A domain with a failed selection stops here with an error.
for d in goldminer craftworld minigrid dungeon office boxworld taxi; do
  { $PY -m reprel.rddl.same_d2l_slack validate $d "$P" && $PY -m reprel.rddl.same_d2l_slack test $d "$P"; } \
    > "$LOG/test_$d.log" 2>&1 || echo "$d failed" >> "$LOG/failed.txt"
done
# 3. The goal-reaching test.
xargs -a "$LOG/ops.txt" -P "$P" -L 1 bash -c 'goal "$@"' _
SAME_PROPOSALS=proposals_v2 $PY -m reprel.rddl.goal_reaching table > $HERE/goal_reaching/TABLE.md
echo finished > "$LOG/finished.txt"
