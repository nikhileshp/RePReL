#!/bin/bash
# Exact commands used for results/largo/ego_2m (CraftWorld build house, 2M steps, 5 seeds).
# Run from the repo root. Each job was started detached (setsid nohup ... &), one per line;
# this script runs the same commands in parallel and waits.
#
# Wrappers (scratch code, not part of the package):
#   grid_run.py        - batch 1 (dfoci, lifted, none, fixed). EGO=1: keys that are sets of
#                        atoms with at(agent, l_r_c) are drawn on a 15x15 grid centred on the
#                        agent (channel 0 = off the board, then one channel per object kind),
#                        atoms without a location go to 128 hashed one-hot slots. Tuple keys
#                        (largo_fixed) fall back to the repo encoder (reprel.agents.dqn.encode).
#   grid_run_fixed.py  - batch 2 (fixed_ego). Same file plus EGO_FEATURES / EGO_CH: fixed-size
#                        tuple keys are drawn on the same agent-centred grid (each offset column
#                        as one cell in its own channel; neighbor(Dir,Sensed) in the 8 cells
#                        around the centre, one channel per sensed kind; empty cells left 0).
# Env vars: EGO=1 and EPS_END=0.1 for every job (training epsilon 0.75 -> 0.1 over 2000
#   episodes; repo default ends at 0.01; evaluation epsilon unchanged, 0.01).
#   GRID and DEEP were NOT set.
# DQN: repo defaults except --dqn-dim: hidden 64, lr 5e-4, batch 64, replay 50k, warmup 1000,
#   hard target copy every 1000 updates, double DQN, Huber loss.
# --dqn-dim: 2378 (= 15*15*10 + 128) for batch 1, 3728 (= 15*15*16 + 128) for fixed_ego.
#   For "fixed" in batch 1 the repo encoder is used (--dqn-relative --dqn-vocab
#   --dqn-drop-static) with that 2378-wide input.
# Outputs: <name>_<seed>/curves.json (evaluation every ~20k steps: success, return; 20 episodes
#   each) and summary.md (final line). stdout logs (logs/ego2m_*.log) hold only the final line.
set -e
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=results/largo/ego_2m
E=$O/empty_kept.json                                  # {}
F=results/largo/substitute/craftworld/nearest_state.json
K=results/largo/runs2/craftworld_full/s0/kept.json    # TRIM lifted, PDDL start
C="--domain craftworld --steps 2000000 --learner dqn"

for s in 0 1 2 3 4; do
  # batch 1: grid_run.py, --dqn-dim 2378
  EGO=1 EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --seeds $s \
    --kept $E --features $F --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static \
    --out $O/fixed_$s > logs/ego2m_fixed_$s.log 2>&1 &
  EGO=1 EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --seeds $s \
    --kept $K --pick pddl --conditions largo \
    --out $O/lifted_$s > logs/ego2m_lifted_$s.log 2>&1 &
  EGO=1 EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --seeds $s \
    --kept $E --conditions reprel_dfoci \
    --out $O/dfoci_$s > logs/ego2m_dfoci_$s.log 2>&1 &
  EGO=1 EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --seeds $s \
    --kept $E --conditions reprel_none \
    --out $O/none_$s > logs/ego2m_none_$s.log 2>&1 &
  # batch 2: grid_run_fixed.py, fixed-size state on the agent-centred grid, --dqn-dim 3728
  EGO=1 EGO_CH=16 EGO_FEATURES=$F EPS_END=0.1 uv run python $O/grid_run_fixed.py $C --dqn-dim 3728 --seeds $s \
    --kept $E --features $F --conditions largo_fixed \
    --out $O/fixed_ego_$s > logs/ego2m_fixed_ego_$s.log 2>&1 &
  # batch 3: D-FOCI, TRIM lifted, full state with the repo relative encoder (no EGO), same
  # flags and width as "fixed" in batch 1: the relative-encoder column of the 4 x 2 table.
  EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --dqn-relative --dqn-vocab --dqn-drop-static --seeds $s \
    --kept $E --conditions reprel_dfoci \
    --out $O/dfoci_rel_$s > logs/ego2m_dfoci_rel_$s.log 2>&1 &
  EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --dqn-relative --dqn-vocab --dqn-drop-static --seeds $s \
    --kept $K --pick pddl --conditions largo \
    --out $O/lifted_rel_$s > logs/ego2m_lifted_rel_$s.log 2>&1 &
  EPS_END=0.1 uv run python $O/grid_run.py $C --dqn-dim 2378 --dqn-relative --dqn-vocab --dqn-drop-static --seeds $s \
    --kept $E --conditions reprel_none \
    --out $O/none_rel_$s > logs/ego2m_none_rel_$s.log 2>&1 &
done
wait
