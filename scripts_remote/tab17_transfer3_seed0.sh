#!/usr/bin/env bash
cd /home/user/reprel
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/archive/forge_dec14/runs; E=/tmp/empty_kept.json; echo '{}' > $E
T=results/archive/forge_dec14/proposer/batch/tradeoff
{
echo "P tr3_warm_strict_s0 --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds 0 --kept $E --features $T/pk1124_ul1084.json --conditions largo_fixed"
echo "P tr3_scratch_strict_s0 --domain boxworld --boxes 3 --steps 3000000 --seeds 0 --kept $E --features $T/pk1124_ul1084.json --conditions largo_fixed"
echo "L tr3_warm_dfoci_s0 --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds 0 --kept $E --conditions reprel_dfoci"
echo "P tr3_warm_bfB_s0 --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds 0 --kept $E --features results/archive/forge_dec14/proposer/boxworld_bfB/final_spec.json --conditions largo_fixed"
echo "P tr3_scratch_bfB_s0 --domain boxworld --boxes 3 --steps 3000000 --seeds 0 --kept $E --features results/archive/forge_dec14/proposer/boxworld_bfB/final_spec.json --conditions largo_fixed"
echo "P tr3_warm_dev_s0 --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds 0 --kept $E --features $T/pk1615.json --conditions largo_fixed"
echo "P tr3_scratch_dev_s0 --domain boxworld --boxes 3 --steps 3000000 --seeds 0 --kept $E --features $T/pk1615.json --conditions largo_fixed"
} | xargs -P 4 -L1 bash -c 'k=$0; n=$1; shift; if [ $k = P ]; then uv run python reprel/forge/proposer/propose.py learn -- "$@" --out results/archive/forge_dec14/runs/$n > logs/tab15_$n.log 2>&1; else uv run python -m reprel.scripts.largo_learn "$@" --out results/archive/forge_dec14/runs/$n > logs/tab16_$n.log 2>&1; fi'
echo done > logs/tr3_seed0.done
