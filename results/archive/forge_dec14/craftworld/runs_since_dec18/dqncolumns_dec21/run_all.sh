#!/bin/bash
# forge and refinedrop, seeds 0-4, as ~/cw_alltypes_rl/run_all.sh (same specs, copied here) plus --dqn-columns.
# Launch from ~/cw_rel_wt (origin/forge-tuple-relative-encoder 9648d90e + the uncommitted all-types nodes.py fix).
# At most MAXJOBS runs at once, and a new run starts only while >= MINFREE GB RAM is available.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DQN_CACHE=20000
R=$HOME/cw_rel_rl; O=$R/dqn_q3; E=$O/empty_kept.json; echo '{}' > $E
MAXJOBS=${JOBS:-8}; MINFREE=${MINFREE:-20}
W=reprel/scripts/with_progress.py
job() {  # name seed
  local n=$1 s=$2 d=$O/$1_$2 F=$R/forge_spec.json
  [ $n = refinedrop ] && F=$R/refine_drop_spec.json
  [ -f $d/curves.json ] && return
  mkdir -p $d; export CKPT_FILE=$R/ckpt/$1_$2.pkl
  [ -f $CKPT_FILE ] || rm -f $d/progress.jsonl
  DQN_POSITIONAL=1 EGO=1 EPS_END=0.3 PROGRESS_FILE=$d/progress.jsonl systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 nice -n 10 uv run python $W results/forge/craftworld/grid_run_spec.py \
    --domain craftworld --steps 2000000 --learner dqn --dqn-dim 2378 --seeds $s --kept $E --features $F \
    --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static --dqn-columns --out $d > $R/logs/cw_rel_$1_$2.log 2>&1
  local rc=$?
  [ -f $d/curves.json ] && rm -f $CKPT_FILE
  echo "$(date +%H:%M) end $n $s rc=$rc"
}
running() { pgrep -fc "bin/python3 [^ ]*with_progress.py .*--out $O/" ; }
avail() { free -g | awk '/^Mem:/{print $7}'; }
for s in 0 1 2 3 4; do for n in forge refinedrop; do
  while [ "$(running)" -ge $MAXJOBS ] || [ "$(avail)" -lt $MINFREE ]; do sleep 30; done
  echo "$(date +%H:%M) start $n $s (avail $(avail) GB)"
  job $n $s &
  sleep 60   # let it allocate before the next memory check
done; done
wait; echo done
