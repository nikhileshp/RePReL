#!/bin/bash
# CraftWorld DQN baselines with the fixed-size agent-centred input (no hashed slots):
# reprel/scripts/ego_fixed_run.py. Same DQN settings as ego_2m (2M steps, EPS_END=0.1, repo
# defaults otherwise). Input: 15x15 grid x 12 channels (off-board, ?P, 7 object types,
# baked/built/chopped at the object's cell), free (known-empty neighbour) + 9-way held one-hot + 9 directions x 8 kinds = 3006.
# No abstraction now carries the operator binding (?P channel).
#   none       : No abstraction
#   expert     : Expert-written (D-FOCI statements)
#   refine50k  : Refine only (50k-row plain refinement)
# Usage (repo root): nohup bash scripts_remote/forge_craftworld_egofix.sh > logs/forge_cw_egofix.log 2>&1 &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=results/archive/forge_dec14/craftworld/egofix2m; mkdir -p $O logs; E=$O/empty_kept.json; echo '{}' > $E
K=results/archive/forge_dec14/craftworld/refine50k/s0/kept.json
S=reprel/scripts/ego_fixed_run.py
C="--domain craftworld --steps ${STEPS:-2000000} --learner dqn --dqn-dim 3006"
for s in ${SEEDS:-0 1 2 3 4}; do
  EPS_END=0.1 uv run python $S $C --seeds $s --kept $E --conditions reprel_none \
    --out $O/none_$s > logs/forge_cw_egofix_none_$s.log 2>&1 &
  EPS_END=0.1 uv run python $S $C --seeds $s --kept $E --conditions reprel_dfoci \
    --out $O/expert_$s > logs/forge_cw_egofix_expert_$s.log 2>&1 &
  EPS_END=0.1 uv run python $S $C --seeds $s --kept $K --pick pddl --conditions largo \
    --out $O/refine50k_$s > logs/forge_cw_egofix_refine50k_$s.log 2>&1 &
done
wait
echo done > logs/forge_cw_egofix_driver.log
