#!/bin/bash
# Re-test every saved batch candidate under the current Test (Dec 14 14:45Z: local observations
# exempt, optimal action audited at O and O+1).
cd "$(dirname "$0")/../../.."
B=results/archive/forge_dec14/proposer/batch
for t in bw_pick_key bw_unlock taxi_pickup; do
  for r in 1 2 3; do
    uv run python reprel/forge/proposer/batch.py retest --task $t --dir $B/$t/run$r --jobs 1 \
      > logs/retest_${t}_run$r.log 2>&1 &
  done
  wait
done
touch $B/retest.done
