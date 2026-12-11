#!/usr/bin/env bash
# Runs results/dynabs/spread_replay/jobs.txt with at most $(cat parallel) jobs at once; the
# monitor lowers `parallel` to 2 if the watchdog fires or free memory falls below 8 GB.
cd /home/nick/Projects/reprel
D=results/dynabs/spread_replay
echo 4 > $D/parallel
while read -r job; do
  while [ "$(jobs -rp | wc -l)" -ge "$(cat $D/parallel)" ]; do sleep 2; done
  ( PYTHONHASHSEED=0 PYTHONPATH=scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      nice -n 10 uv run python scripts/dynabs_spread_replay.py $job >/dev/null 2>&1
    echo "$(date +%H:%M) exit $? :: $job" >> $D/stdout.txt ) &
done < $D/jobs.txt
wait
echo "$(date +%H:%M) all done" >> $D/stdout.txt
