#!/bin/bash
# Re-test every saved Box World batch candidate under the stricter Test (Dec 14 14:20Z).
cd "$(dirname "$0")/../../.."
B=results/forge/proposer/batch
for t in pick_key unlock; do
  for r in 1 2 3; do
    uv run python reprel/forge/proposer/batch.py retest --task bw_$t --dir $B/bw_$t/run$r --jobs 2 \
      > logs/retest_bw_${t}_run$r.log 2>&1 &
  done
  wait
done
touch $B/retest.done
