#!/bin/bash
# CDL baseline (official CausalDynamicsLearning InferenceCMI) vs grounded TRIM on ground data,
# held-out conflict rate vs training rows (1k, 3k, 10k) and object count. 3 seeds.
# Needs torch (pulled by `uv run --with torch`). Usage: bash scripts_remote/cdl_runs.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs third_party
[ -d third_party/CDL ] || git clone -q --depth 1 https://github.com/wangzizhao/CausalDynamicsLearning third_party/CDL
O=results/archive/largo/cdl
C="uv run --with torch python -m reprel.scripts.cdl_baseline --cdl third_party/CDL --rows 1000,3000,10000 --heldout 5000 --grad-steps 30000"
for seed in 0 1 2; do
  for n in 2 3 4; do
    $C --domain taxi --passengers $n --seed $seed --out $O/taxi_p${n}_s$seed > logs/cdl_taxi_p${n}_s$seed.log 2>&1 &
  done
  $C --domain office --seed $seed --out $O/office_s$seed > logs/cdl_office_s$seed.log 2>&1 &
  $C --domain boxworld --seed $seed --out $O/boxworld_s$seed > logs/cdl_boxworld_s$seed.log 2>&1 &
done
wait
echo done > logs/cdl_driver.log
