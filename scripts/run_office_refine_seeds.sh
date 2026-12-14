#!/usr/bin/env bash
# The automatic refinement loop on Office World over verifier seeds (plan step B2c): tasks
# deliver_both (pickup and deliver) and visit_abcd (pickup only: the plan of that task never
# contains deliver), three starts (nothing, the hand-written DBN file, every node), both
# subtask rewards (env; intrinsic with step cost -1), verifier seeds 0 to 4, policy never.
# 90 runs. Each writes refine.json, feedback.txt, <operator>.kept.yaml and logs/refine-*.log
# into outputs/office_refine_seeds/<run name>/, and its summary line into <run name>.txt.
# Summarise with
#   uv run python scripts/summarise_office_refine_seeds.py
#
# Usage: bash scripts/run_office_refine_seeds.sh [parallel jobs]
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="${1:-6}"
export CFG=reprel/configs/office_verify.yaml
export OUT=outputs/office_refine_seeds
mkdir -p "$OUT"

one() {  # one TASK OPERATOR REWARD START_NAME SEED
  local task="$1" op="$2" reward="$3" start="$4" seed="$5" arg="$4"
  local name="${task}_${op}_${reward}_${start}_s${seed}"
  # The DBN start is a file per operator; the other two starts are keywords of the script.
  if [ "$start" = dbn ]; then arg="Generate/dbn/office/${op}.json"; fi
  uv run python -m reprel.scripts.refine --config "$CFG" --operator "$op" --start "$arg" \
    --policy never --out "$OUT/$name" \
    --set domain.task="$task" executor.subtask_reward="$reward" executor.step_cost=-1.0 \
          verification.seed="$seed" > "$OUT/$name.txt" 2>&1 \
    || echo "$name exit $?" >> "$OUT/nonzero_exits.txt"
}
export -f one
# Every combination, JOBS at a time.
for combo in "deliver_both pickup" "deliver_both deliver" "visit_abcd pickup"; do
  for reward in env intrinsic; do for start in empty dbn all; do for seed in 0 1 2 3 4; do
    echo "$combo $reward $start $seed"
  done; done; done
done | xargs -P "$JOBS" -L 1 bash -c 'one $0 $1 $2 $3 $4'
echo "all runs finished"
