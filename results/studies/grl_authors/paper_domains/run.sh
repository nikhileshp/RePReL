#!/bin/bash
# GRL on the four domains of its paper (Figures 2 and 3): the authors' code and configurations,
# 10 runs, zero-shot over 100 episodes, and random actions (epsilon 1) for comparison.
# GHN=/path/to/GHN PY=python JOBS=10 OUT=/folder/for/results bash run.sh; finished parts are skipped.
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
export MAIN=$(realpath "$(dirname "$0")")/main.py GHN PY OUT
mkdir -p "$OUT/logs"; [ -d "$OUT/data" ] || cp -r "$GHN/experiments" "$OUT/data"
job() {
  d=$1 r=$2; cd "$GHN" || exit 1
  go() {  # base folder, configuration, name of the log
    [ -f "$OUT/logs/$3.done" ] && return
    "$PY" "$MAIN" generalized_learning.py --base-dir "$1" --config-file "$2" \
      > "$OUT/logs/$3.log" 2>&1 && touch "$OUT/logs/$3.done" || { echo "FAILED $3"; return 1; }
    tail -c 3000 "$OUT/logs/$3.log" > "$OUT/logs/$3.tail"; rm "$OUT/logs/$3.log"  # progress bars
  }
  go "$OUT/data" experiments/$d/${d}_l3_run${r}_td_dl_full.yaml ${d}_r${r}_train || return
  for t in 5 6 7 8 9 10; do
    [ $d = academic_advising ] && [ $((t % 2)) = 0 ] && continue  # left out in the paper
    c=experiments/$d/${d}_t${t}_l3_run${r}_td_dl_full.yaml
    go "$OUT/data" $c ${d}_r${r}_t$t
    if [ $r = 0 ]; then
      mkdir -p "$OUT/random/$d"; [ -d "$OUT/random/$d/l0" ] || cp -r "$OUT/data/$d/l0" "$OUT/random/$d/"
      rm -f "$OUT/random/$d/l0/t$t"/*.csv
      sed 's/ epsilon: 0.0/ epsilon: 1.0/; s/min_epsilon: 0.0/min_epsilon: 1.0/' $c > "$OUT/random/${d}_t$t.yaml"
      go "$OUT/random" "$OUT/random/${d}_t$t.yaml" ${d}_random_t$t
    fi
  done
}
export -f job
for r in ${RUNS:-0 1 2 3 4 5 6 7 8 9}; do
  for d in ${DOMAINS:-sysadmin academic_advising game_of_life_2 wildfire_2}; do echo $d $r; done
done | xargs -P "${JOBS:-4}" -L1 bash -c 'job $0 $1'
