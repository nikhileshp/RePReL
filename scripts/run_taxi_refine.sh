#!/usr/bin/env bash
# Baseline refinement on Taxi from three starts, and the variants discussed in the plan
# (plan step B1d). Every run writes refine.json, feedback.txt, <operator>.kept.yaml and
# logs/refine-*.log into results/taxi_refine/<run name>/.
#
# Usage: bash scripts/run_taxi_refine.sh
set -euo pipefail
cd "$(dirname "$0")/.."
CFG=reprel/configs/taxi_verify.yaml
OUT=results/taxi_refine

refine() {  # refine RUN_NAME OPERATOR START POLICY [extra --set items...]
  local name="$1" op="$2" start="$3" policy="$4"; shift 4
  uv run python -m reprel.scripts.refine --config "$CFG" --operator "$op" --start "$start" \
    --policy "$policy" --out "$OUT/$name" --set "$@" > "$OUT/$name.txt" 2>&1 \
    || echo "$name FAILED" >> "$OUT/failures.txt"
}

mkdir -p "$OUT"
# Two passengers, policy never: the three starts for both operators.
for op in pickup drop; do
  refine "p2_${op}_empty_never" "$op" empty never name=taxi_verify
  refine "p2_${op}_all_never"   "$op" all   never name=taxi_verify
  refine "p2_${op}_dbn_never"   "$op" "Generate/dbn/taxi/${op}.json" never name=taxi_verify
done
# Fixing exceptions as well: other passengers by name, and with names erased.
refine p2_pickup_empty_always        pickup empty always name=taxi_verify
refine p2_pickup_empty_always_erased pickup empty always abstraction.other_names=erased
# Three and four passengers.
refine p3_pickup_empty_never         pickup empty never  domain.num_passengers=3
refine p3_pickup_empty_always_erased pickup empty always domain.num_passengers=3 abstraction.other_names=erased
refine p4_pickup_empty_always_erased pickup empty always domain.num_passengers=4 abstraction.other_names=erased
# Shared depots (the tie is possible in principle; the planner's order prevents it).
refine p3_shared_pickup_empty_always_erased pickup empty always domain.num_passengers=3 \
  domain.distinct_pickups=false abstraction.other_names=erased
echo "all refinement runs finished"
