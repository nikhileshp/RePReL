#!/bin/bash
# forge seed 2 rerun (restart Dec 20 ~22:10) with opslog.py v2 (pick-on-target pickup/Q logging). Same settings as run_all.sh; checkpoint kept.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DQN_CACHE=20000
D=$HOME/cw_diag_dirp; d=$D/runs/forge_2; mkdir -p $d
export CKPT_FILE=$D/ckpt/forge_2.pkl
DQN_POSITIONAL=1 EGO=1 EPS_END=0.3 OPS_FILE=$d/ops.jsonl PROGRESS_FILE=$d/progress.jsonl \
  systemd-run --user --scope -q -p MemoryMax=20G -p MemorySwapMax=0 nice -n 10 \
  uv run python $D/opslog.py reprel/scripts/with_progress.py results/forge/craftworld/grid_run_spec.py \
  --domain craftworld --steps 2000000 --learner dqn --dqn-dim 2378 --seeds 2 --kept $D/empty_kept.json \
  --features $HOME/cw_alltypes_rl/forge_spec.json --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static \
  --out $d > $D/logs/forge_2.log 2>&1
echo "$(date +%H:%M) end forge 2 (restart) rc=$?"
