#!/usr/bin/env bash
# Pilot runner: 2 jobs at once; a job starts only while free memory is at least 8 GB.
cd /home/nick/Projects/reprel
P=results/dynabs/online_pilot
while read -r kind k seed script args; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ] || [ "$(free -g | awk 'NR==2{print $7}')" -lt 8 ]; do sleep 5; done
  ( t0=$(date +%s)
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 PYTHONPATH=scripts \
      nice -n 10 uv run python $script $args >/dev/null 2>&1
    echo "$(date +%H:%M) exit $? wall $(( $(date +%s) - t0 ))s :: $kind k=$k seed=$seed" >> $P/stdout.txt ) &
done < $P/jobs.txt
wait
echo "$(date +%H:%M) all done" >> $P/stdout.txt
