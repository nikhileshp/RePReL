#!/bin/bash
# CraftWorld (build house) DQN, 2M steps, 5 seeds, same setup as results/archive/largo/ego_2m
# (agent-centred grid encoder for sets of atoms, EPS_END=0.1, --dqn-dim 2378; tuple keys of
# fixed-size states use the repo encoder --dqn-relative --dqn-vocab --dqn-drop-static).
# New conditions only; Expert-written and none are reused from results/archive/largo/ego_2m:
#   refine50k  : Refine only, 50k-row plain refinement (results/archive/forge_dec14/craftworld/refine50k/s0)
#   refinedrop : Refine+Drop (multi-grounding atoms removed)
#   forge      : FORGE selection (FORGE_SPEC; skipped when FORGE fell back to Refine only)
# Usage (repo root): nohup bash scripts_remote/forge_craftworld_dqn.sh > logs/forge_cw_dqn.log 2>&1 &
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
O=results/archive/forge_dec14/craftworld/dqn2m; mkdir -p $O logs; E=$O/empty_kept.json; echo '{}' > $E
K=results/archive/forge_dec14/craftworld/refine50k/s0/kept.json
RD=results/archive/forge_dec14/craftworld/refine50k/s0/refine_drop_spec.json
FS=${FORGE_SPEC:-}
C="--domain craftworld --steps ${STEPS:-2000000} --learner dqn --dqn-dim 2378"
G=results/archive/forge_dec14/craftworld/grid_run_spec.py
for s in ${SEEDS:-0 1 2 3 4}; do
  EGO=1 EPS_END=0.1 uv run python $G $C --seeds $s --kept $K --pick pddl --conditions largo \
    --out $O/refine50k_$s > logs/forge_cw_refine50k_$s.log 2>&1 &
  EGO=1 EPS_END=0.1 uv run python $G $C --seeds $s --kept $E --features $RD \
    --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static \
    --out $O/refinedrop_$s > logs/forge_cw_refinedrop_$s.log 2>&1 &
  if [ -n "$FS" ]; then
    EGO=1 EPS_END=0.1 uv run python $G $C --seeds $s --kept $E --features $FS \
      --conditions largo_fixed --dqn-relative --dqn-vocab --dqn-drop-static \
      --out $O/forge_$s > logs/forge_cw_forge_$s.log 2>&1 &
  fi
done
wait
echo done > logs/forge_cw_dqn_driver.log
