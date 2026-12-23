#!/usr/bin/env bash
# usage: evalround.sh ROUND  (evaluates all 9 runs, 3 at a time, 2 candidates parallel each)
cd /home/user/reprel; B=results/archive/forge_dec14/proposer/batch; r=$1
for t in bw_pick_key bw_unlock taxi_pickup; do for s in 1 2 3; do echo "$t $s"; done; done |
 xargs -P 3 -L1 sh -c 'uv run python reprel/forge/proposer/batch.py eval --task $0 --dir '$B'/$0/run$1 --round '$r' --jobs 2 > '$B'/$0/run$1/r'$r'/eval.log 2>&1'
echo done > $B/round$r.done
