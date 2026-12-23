#!/bin/bash
# Transfer, not zero-shot: train on 2 boxes (500k), keep training on 3 boxes (300k) ("warm"),
# vs training on 3 boxes from scratch (300k). Tabular Q, 5 seeds, every abstraction.
# Usage (repo root): JOBS=4 bash scripts_remote/transfer_boxworld.sh ; push results/archive/largo/transfer
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
O=${OUT:-results/archive/largo/transfer}; B=results/archive/largo/baselines; F=results/archive/largo/dqn_features/boxworld.json
mkdir -p logs $O; echo '{}' > /tmp/empty_kept.json
E=/tmp/empty_kept.json
list() {
  for s in ${SEEDS:-0 1 2 3 4}; do
    for mode in warm scratch; do
      if [ $mode = warm ]; then m="--boxes 2 --steps 500000 --target 3 --target-steps 300000"
      else m="--boxes 3 --steps 300000"; fi
      echo "${mode}_trim_$s $m --kept $E --features $F --conditions largo_fixed --seeds $s"
      echo "${mode}_dfoci_$s $m --kept $E --conditions reprel_dfoci --seeds $s"
      echo "${mode}_none_$s $m --kept $E --conditions reprel_none --seeds $s"
      echo "${mode}_plain_$s $m --kept $B/plain_boxworld/kept.json --pick pddl --conditions largo --seeds $s"
      [ $mode = warm ] && echo "${mode}_ground_$s $m --kept $E --features $B/ground_boxworld/features_pddl.json --conditions grounded --seeds $s"
    done
  done
}
list | xargs -P ${JOBS:-4} -L1 sh -c \
  'uv run python -m reprel.scripts.largo_learn --domain boxworld "$@" --out '$O'/$0 > logs/tr_$0.log 2>&1'
echo done > logs/transfer_driver.log
