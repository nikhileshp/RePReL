#!/bin/bash
# 6 diagnostic CraftWorld DQN runs (same settings as ~/cw_alltypes_rl): refinedrop + direction(P,Dir) in pick, seeds 0-4;
# forge seed 2 rerun with per-operator eval logging (checkpoint kept). Launch from ~/cw_loop/repo.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DQN_CACHE=20000
D=$HOME/cw_diag_dirp; E=$D/empty_kept.json; echo '{}' > $E
job() {  # name seed spec
  local n=$1 s=$2 F=$3 d=$D/runs/$1_$2
  mkdir -p $d; export CKPT_FILE=$D/ckpt/$1_$2.pkl
  [ -f $CKPT_FILE ] || rm -f $d/progress.jsonl $d/ops.jsonl
  DQN_POSITIONAL=1 EGO=1 EPS_END=0.3 OPS_FILE=$d/ops.jsonl PROGRESS_FILE=$d/progress.jsonl \
    systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 nice -n 10 \
    uv run python $D/opslog.py reprel/scripts/with_progress.py results/forge/craftworld/grid_run_spec.py \
    --domain craftworld --steps 2000000 --learner dqn --dqn-dim 2378 --seeds $s --kept $E --features $F \
    --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static --out $d > $D/logs/$1_$2.log 2>&1
  [ $n = dirp ] && [ -f $d/curves.json ] && rm -f $CKPT_FILE   # forge s2 keeps its checkpoint
  echo "$(date +%H:%M) end $n $s rc=$?"
}
for s in 0 1 2 3 4; do echo "$(date +%H:%M) start dirp $s"; job dirp $s $D/specs/refinedrop_dirp.json & sleep 10; done
echo "$(date +%H:%M) start forge 2"; job forge 2 $HOME/cw_alltypes_rl/forge_spec.json &
wait; echo done
