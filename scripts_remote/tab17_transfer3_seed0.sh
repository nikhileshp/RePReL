#!/usr/bin/env bash
cd /home/user/reprel
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
O=results/forge/runs; E=/tmp/empty_kept.json; echo '{}' > $E
T=results/forge/proposer/batch/tradeoff
{
for v in strict:$T/pk1124_ul1084.json bfB:results/forge/proposer/boxworld_bfB/final_spec.json dev:$T/pk1615.json; do n=${v%%:*}; f=${v#*:}
  echo "P tr3_scratch_${n}_s0 --domain boxworld --boxes 3 --steps 3000000 --seeds 0 --kept $E --features $f --conditions largo_fixed"
  echo "P tr3_warm_${n}_s0 --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds 0 --kept $E --features $f --conditions largo_fixed"
done
echo "L tr3_warm_dfoci_s0 --domain boxworld --boxes 2 --steps 3000000 --target 3 --target-steps 3000000 --seeds 0 --kept $E --conditions reprel_dfoci"
} | xargs -P 4 -L1 bash -c 'k=$0; n=$1; shift; if [ $k = P ]; then uv run python reprel/forge/proposer/propose.py learn -- "$@" --out results/forge/runs/$n > logs/tab15_$n.log 2>&1; else uv run python -m reprel.scripts.largo_learn "$@" --out results/forge/runs/$n > logs/tab16_$n.log 2>&1; fi'
echo done > logs/tr3_seed0.done
