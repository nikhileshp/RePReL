#!/usr/bin/env bash
# After the Stage 3 queue ends: rerun Box World generation 0, which failed at 17:12 on a
# per-call timeout (600 s). Same command and stored prompt; only --timeout is 1200 for this
# rerun (it decides whether a call finishes, not what it returns). Not run if generation 1 or
# 2 also failed (no retry loop). The partial transcript folder is renamed, not deleted.
cd /home/nick/Projects/reprel
A=results/dynabs/prompt_audit
J=$A/logs/generate_jobs.txt
V=results/dynabs/exp1/llm/llama3.3-70b-v2
until [ "$(grep -c ' exit ' $J)" -ge 9 ]; do sleep 30; done
# Generation logs written after the failed g0 run (g1, g2): any failure stops here.
newer=$(find $V/logs -name 'dynabs_exp1_generate-*.log' -newer $V/logs/dynabs_exp1_generate-20261210-160806-534610.log)
if grep -l "status=failed" $newer >/dev/null 2>&1; then
  echo "$(date +%H:%M) NOT rerunning boxworld g0: generation 1 or 2 also failed ($(grep -l 'status=failed' $newer | tr '\n' ' '))" >> $J
  exit 1
fi
ts=$(date +%Y%m%d-%H%M%S)
mv -- $V/transcripts/generate_boxworld_g0 $V/transcripts/generate_boxworld_g0_failed_$ts
echo "$(date +%H:%M) note :: boxworld g0 rerun; partial transcripts moved to transcripts/generate_boxworld_g0_failed_$ts; --timeout 1200 for this rerun only (was 600)" >> $J
grep '^GEN' $A/stage3_jobs.txt | grep -- '--domain boxworld --generation 0 ' | sed 's/^GEN //; s/--timeout 600/--timeout 1200/' > $A/rerun_boxworld_g0_jobs.txt
grep -q -- '--timeout 1200' $A/rerun_boxworld_g0_jobs.txt || { echo "$(date +%H:%M) rerun aborted: could not set --timeout 1200" >> $J; exit 1; }
scripts/run_jobs.sh $A/rerun_boxworld_g0_jobs.txt $J 1 $A/logs/generate.log
