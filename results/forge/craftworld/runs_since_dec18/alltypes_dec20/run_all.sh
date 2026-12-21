#!/bin/bash
# all-types copy of ~/cw_eps03/run_all.sh: specs from refine50k_alltypes and run3 selections; each run in a 20G nice-10 scope; launch from ~/cw_loop/repo
# All CraftWorld DQN conditions for Q3, JOBS at a time (default 3), ordered by seed so every
# condition gets seed 0 first. Each run appends eval points to <out>/progress.jsonl.
#   forge, refinedrop       : fixed-size tuples, repo encoder (--dqn-relative --dqn-vocab), as ego_2m "fixed"
#   none, expert, refine50k : sets of atoms, fixed-size agent-centred grid without hashing (ego_fixed_run.py)
# Usage (repo root): nohup setsid bash scripts_remote/forge_craftworld_all_dqn.sh > $HOME/cw_alltypes_rl/logs/cw_all_dqn.log 2>&1 &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export DQN_CACHE=20000  # cap the encoded-input cache: 200k cached inputs reached 7.7 GB in one run
O=$HOME/cw_alltypes_rl/dqn_q3; mkdir -p $O $HOME/cw_alltypes_rl/logs; E=$O/empty_kept.json; echo '{}' > $E
K=results/forge/craftworld/refine50k_alltypes/s0/kept.json
RD=results/forge/craftworld/refine50k_alltypes/s0/refine_drop_spec.json
FS=$HOME/cw_alltypes_rl/forge_spec.json
ST=${STEPS:-2000000}
CK=${CKPT_DIR:-$HOME/cw_alltypes_rl/ckpt}  # 2.4 GB per run, outside the repo
W=reprel/scripts/with_progress.py
job() {  # name seed
  local n=$1 s=$2 d=$O/$1_$2
  [ -f $d/curves.json ] && return
  mkdir -p $d $CK
  # resume from the last checkpoint if there is one (container restarts kill all runs)
  [ -f $CK/$1_$2.pkl ] || rm -f $d/progress.jsonl
  export CKPT_FILE=$CK/$1_$2.pkl
  case $n in
    forge|refinedrop)
      F=$FS; [ $n = refinedrop ] && F=$RD
      DQN_POSITIONAL=1 EGO=1 EPS_END=0.3 PROGRESS_FILE=$d/progress.jsonl systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 nice -n 10 uv run python $W results/forge/craftworld/grid_run_spec.py \
        --domain craftworld --steps $ST --learner dqn --dqn-dim 2378 --seeds $s --kept $E --features $F \
        --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static --out $d ;;
    none|expert|refine50k)
      C=reprel_none; X="--kept $E"
      [ $n = expert ] && C=reprel_dfoci
      [ $n = refine50k ] && C=largo && X="--kept $K --pick pddl"
      EPS_END=0.3 PROGRESS_FILE=$d/progress.jsonl systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 nice -n 10 uv run python $W reprel/scripts/ego_fixed_run.py \
        --domain craftworld --steps $ST --learner dqn --dqn-dim 3006 --seeds $s $X --conditions $C --out $d ;;
  esac > $HOME/cw_alltypes_rl/logs/cw_q3_$1_$2.log 2>&1
  [ -f $d/curves.json ] && rm -f $CKPT_FILE  # finished: free the 2.4 GB checkpoint
}
export -f job; export O E K RD FS ST W CK
# Launch in order, at most MAXJOBS runs at once (counts runs already going, e.g. after a
# restart); skip finished runs and runs already in progress. 4 GB per run at full replay
# buffer: 3 runs fit in 15 GB, 4 do not (one was OOM-killed on Dec 17).
MAXJOBS=${JOBS:-3}
running() { pgrep -fc "bin/python3 [^ ]*with_progress.py .*--out $O/" ; }
for s in ${SEEDS:-0 1 2 3 4}; do for n in forge expert none refinedrop refine50k; do
  d=$O/${n}_$s
  [ -f $d/curves.json ] && continue
  pgrep -f "with_progress.py .*--out $d( |$)" > /dev/null && continue
  while [ "$(running)" -ge $MAXJOBS ]; do sleep 30; done
  echo "$(date -u +%H:%M) start $n $s"
  job $n $s &
  sleep 20
done; done
wait
echo done > $HOME/cw_alltypes_rl/logs/cw_all_dqn_driver.log
