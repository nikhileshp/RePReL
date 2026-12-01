#!/usr/bin/env bash
# The automatic refinement loop over verifier seeds: pickup and drop, three starts (nothing,
# the DBN file, every node), 2 and 3 passengers, verifier seeds 0 to 4, policy never.
# 60 runs. Each writes refine.json, feedback.txt, <operator>.kept.yaml and
# logs/refine-*.log into outputs/taxi_refine_seeds/<run name>/, and its summary line into
# outputs/taxi_refine_seeds/<run name>.txt. Summarise with
#   uv run python scripts/summarise_taxi_refine_seeds.py
#
# Usage: bash scripts/run_taxi_refine_seeds.sh [parallel jobs]
set -euo pipefail
cd "$(dirname "$0")/.."
JOBS="${1:-6}"
CFG=reprel/configs/taxi_verify.yaml
OUT=outputs/taxi_refine_seeds
mkdir -p "$OUT"

one() {  # one PASSENGERS OPERATOR START_NAME SEED
  local n="$1" op="$2" start="$3" seed="$4" name="p$1_$2_$3_s$4" arg="$3"
  # The DBN start is a file per operator; the other two starts are keywords of the script.
  if [ "$start" = dbn ]; then arg="Generate/dbn/taxi/${op}.json"; fi
  uv run python -m reprel.scripts.refine --config "$CFG" --operator "$op" --start "$arg" \
    --policy never --out "$OUT/$name" \
    --set domain.num_passengers="$n" verification.seed="$seed" > "$OUT/$name.txt" 2>&1 \
    || echo "$name exit $?" >> "$OUT/nonzero_exits.txt"
}
export -f one
export CFG OUT
# Every combination, JOBS at a time.
for n in 2 3; do for op in pickup drop; do for start in empty dbn all; do for seed in 0 1 2 3 4; do
  echo "$n $op $start $seed"
done; done; done; done | xargs -P "$JOBS" -L 1 bash -c 'one $0 $1 $2 $3'
echo "all runs finished"
