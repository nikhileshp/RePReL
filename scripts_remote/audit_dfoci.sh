#!/bin/bash
# (1) TRIM refined from the expert's D-FOCI graph (start "dfoci"; records the conflicts that
#     prove each D-FOCI parent set insufficient: kept.json "witnesses"), 5 seeds.
# (2) Exact Q* audit (largo_audit) of every abstraction, every operator, Taxi/Office/Box World.
# Usage (repo root): bash scripts_remote/audit_dfoci.sh ; push results/archive/largo/dfoci_start results/archive/largo/audit
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs; S=results/archive/largo/dfoci_start; A=results/archive/largo/audit; B=results/archive/largo/baselines
uv run python -m reprel.scripts.largo_run --domain taxi --passengers 3 --starts dfoci --rows 15000 --seeds 0,1,2,3,4 --out $S/taxi > logs/dfs_taxi.log 2>&1 &
uv run python -m reprel.scripts.largo_run --domain office --starts dfoci --rows 15000 --seeds 0,1,2,3,4 --out $S/office > logs/dfs_office.log 2>&1 &
uv run python -m reprel.scripts.largo_run --domain boxworld --starts dfoci --rows 15000 --seeds 0,1,2,3,4 --out $S/boxworld > logs/dfs_boxworld.log 2>&1 &
wait
audit() {  # domain operator features kept
  d=$1; op=$2; f=$3; k=$4; shift 4
  extra=()
  [ -f $B/plain_$d/kept.json ] && extra+=(--plain $B/plain_$d/kept.json)
  [ -f $B/ground_$d/features_pddl.json ] && extra+=(--ground $B/ground_$d/features_pddl.json)
  uv run python -m reprel.scripts.largo_audit --domain $d --operator $op "$@" --rows 5000 --roots 2000 \
    --features $f --kept $k --kept-dfoci $S/$d/kept.json "${extra[@]}" --out $A > logs/audit_${d}_$op.log 2>&1 &
}
audit taxi pickup results/archive/largo/substitute/taxi/state.json results/archive/largo/runs/taxi/kept.json --passengers 3
audit taxi drop results/archive/largo/substitute/taxi/state.json results/archive/largo/runs/taxi/kept.json --passengers 3
audit office pickup results/archive/largo/substitute/office_state.json results/archive/largo/runs2/office/kept.json
audit office deliver results/archive/largo/substitute/office_state.json results/archive/largo/runs2/office/kept.json
audit boxworld pick_key results/archive/largo/dqn_features/boxworld.json results/archive/largo/runs/boxworld/kept.json --passengers 2
audit boxworld unlock results/archive/largo/dqn_features/boxworld.json results/archive/largo/runs/boxworld/kept.json --passengers 2
wait
echo done > logs/audit_driver.log
