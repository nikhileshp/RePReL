#!/bin/bash
# All CraftWorld DQN conditions for Q3, 4 at a time (JOBS), ordered by seed so every
# condition gets seed 0 first. Each run appends eval points to <out>/progress.jsonl.
#   forge, refinedrop       : fixed-size tuples, repo encoder (--dqn-relative --dqn-vocab), as ego_2m "fixed"
#   none, expert, refine50k : sets of atoms, fixed-size agent-centred grid without hashing (ego_fixed_run.py)
# Usage (repo root): nohup setsid bash scripts_remote/forge_craftworld_all_dqn.sh > logs/cw_all_dqn.log 2>&1 &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=results/forge/craftworld/dqn_q3; mkdir -p $O logs; E=$O/empty_kept.json; echo '{}' > $E
K=results/forge/craftworld/refine50k/s0/kept.json
RD=results/forge/craftworld/refine50k/s0/refine_drop_spec.json
FS=results/forge/craftworld/forge_spec.json
ST=${STEPS:-2000000}
W=reprel/scripts/with_progress.py
job() {  # name seed
  local n=$1 s=$2 d=$O/$1_$2
  [ -f $d/curves.json ] && return
  mkdir -p $d; rm -f $d/progress.jsonl
  case $n in
    forge|refinedrop)
      F=$FS; [ $n = refinedrop ] && F=$RD
      EGO=1 EPS_END=0.1 PROGRESS_FILE=$d/progress.jsonl uv run python $W results/forge/craftworld/grid_run_spec.py \
        --domain craftworld --steps $ST --learner dqn --dqn-dim 2378 --seeds $s --kept $E --features $F \
        --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static --out $d ;;
    none|expert|refine50k)
      C=reprel_none; X="--kept $E"
      [ $n = expert ] && C=reprel_dfoci
      [ $n = refine50k ] && C=largo && X="--kept $K --pick pddl"
      EPS_END=0.1 PROGRESS_FILE=$d/progress.jsonl uv run python $W reprel/scripts/ego_fixed_run.py \
        --domain craftworld --steps $ST --learner dqn --dqn-dim 3006 --seeds $s $X --conditions $C --out $d ;;
  esac > logs/cw_q3_$1_$2.log 2>&1
}
export -f job; export O E K RD FS ST W
for s in ${SEEDS:-0 1 2 3 4}; do for n in forge expert none refinedrop refine50k; do echo "$n $s"; done; done \
  | xargs -P ${JOBS:-4} -L 1 bash -c 'job $0 $1'
echo done > logs/cw_all_dqn_driver.log
