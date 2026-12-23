#!/bin/bash
# Review baselines (tabular, same protocol as Q1):
#   grounded TRIM  = same refinement on ground atoms, one graph per ground operator
#                    (reprel.scripts.largo_ground), learner condition "grounded";
#   plain TRIM     = lifted TRIM without relational nodes (largo_run --plain: scope atoms
#                    only, no joins / other-object columns), learner condition "largo".
# Refinement: 5 seeds, PDDL and empty starts. Learning: PDDL-start state, 5 seeds,
# zero-shot eval with one more object (Taxi 4 passengers, Box World 3 boxes).
# Usage (repo root): bash scripts_remote/baselines.sh   -> push results/archive/largo/baselines/
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs; O=results/archive/largo/baselines
echo '{}' > /tmp/empty_kept.json
run_domain() {  # domain steps eval extra-args
  d=$1; steps=$2; ev=$3; shift 3
  uv run python -m reprel.scripts.largo_ground --domain $d "$@" --rows 15000 --seeds 0,1,2,3,4 \
    --out $O/ground_$d > logs/base_ground_$d.log 2>&1 &
  uv run python -m reprel.scripts.largo_run --domain $d "$@" --plain --rows 15000 --seeds 0,1,2,3,4 \
    --out $O/plain_$d > logs/base_plain_$d.log 2>&1 &
  wait
  for s in 0 1 2 3 4; do
    uv run python -m reprel.scripts.largo_learn --domain $d "$@" --kept /tmp/empty_kept.json \
      --features $O/ground_$d/features_pddl.json --conditions grounded --steps $steps --seeds $s \
      ${ev:+--eval-passengers $ev} --out $O/learn_ground_$d/s$s > logs/base_lg_${d}_s$s.log 2>&1 &
    uv run python -m reprel.scripts.largo_learn --domain $d "$@" --kept $O/plain_$d/kept.json \
      --pick pddl --conditions largo --steps $steps --seeds $s \
      ${ev:+--eval-passengers $ev} --out $O/learn_plain_$d/s$s > logs/base_lp_${d}_s$s.log 2>&1 &
  done
  wait
}
run_domain taxi 500000 4 --passengers 3 &
run_domain boxworld 500000 3 &
run_domain office 200000 "" &
wait
echo done > logs/baselines_driver.log
