#!/usr/bin/env bash
# Prompt work after the k64 main batch (plan/2026-12-10-online-k64-prompts.md), user's order:
#   (a0) dfoci_pos, 20 runs (after the user's go);
#   (a) the 8 approved generations (prompt_audit/generate_after_main.sh: waits for the batch and
#       an idle machine, stops at the first failed generation);
#   (b) the 80 ablation runs (jobs_ablation.txt);
#   (c) v2 generations g3-g9, Taxi, Office, then Box World (one at a time, --timeout 1200);
#   (d) the 160 v2 runs (jobs_v2.txt, --generation-rule index).
# Stops at the first failure in any block (a run: new starts held at once, running ones finish).
# Commits each block's outputs (explicit paths; raw rows are git-ignored). Never pushes.
cd /home/nick/Projects/reprel
R=results/dynabs/online_k64_prompts
Q=$R/queue_log.txt
A=results/dynabs/prompt_audit
V2=results/dynabs/exp1/llm/llama3.3-70b-v2
V1=results/dynabs/exp1/llm/llama3.3-70b
say() { echo "$(date '+%m-%d %H:%M') $*" >> $Q; }
commit() {  # message, paths...
  local msg=$1; shift
  git add -- "$@" && git commit -q -m "$msg" -- "$@" && say "committed $(git log --oneline -1 | cut -c1-80)" \
    || say "commit of '$msg' failed or had nothing to commit"
}
runs() {  # block name, job file, status file
  local name=$1 jobs=$2 status=$3
  echo 4 > $R/parallel
  scripts/run_jobs.sh $jobs $status $R/parallel $R/jobs_output.log &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if grep -qE "^[0-9:]+ exit [1-9][0-9]* wall " $status 2>/dev/null && [ "$(cat $R/parallel)" != 0 ]; then
      echo 0 > $R/parallel; say "block $name: a run failed; no new starts"
    fi
    sleep 30
  done
  wait $pid
  local f; f=$(grep -cE "^[0-9:]+ exit [1-9][0-9]* wall " $status)
  say "block $name: $(grep -cE '^[0-9:]+ exit [0-9]+ wall ' $status) runs ended, $f failed"
  [ "$f" -eq 0 ]
}

say "queue started; (a0) waits for the main batch"
# (a0) dfoci_pos (user, 2026-12-10): 20 Box World spread runs, after the main batch, before the
# generations; starts only once the user has approved the phi definition (the go file exists).
K=results/dynabs/online_k64
until grep -q "all done" $K/stdout.txt; do sleep 60; done
[ -e $K/dfoci_pos.go ] || say "(a0) waiting for the go on dfoci_pos ($K/dfoci_pos.go)"
until [ -e $K/dfoci_pos.go ]; do sleep 60; done
runs dfoci_pos $K/jobs_dfoci_pos.txt $K/stdout_dfoci_pos.txt || { say "STOP in block (a0)"; exit 1; }
commit "results(dynabs): k64 spread, dfoci_pos (positions instead of sensors) in Box World, N 25K and 100K (20 runs)" \
  $K/spread/steps_*/dfoci_pos_spread_boxworld_*.json $K/stdout_dfoci_pos.txt $K/jobs_dfoci_pos.txt
say "(a0) done"
# (a)
results/dynabs/prompt_audit/generate_after_main.sh || { say "STOP in block (a): see $A/logs/generate_after_main_jobs.txt"; exit 1; }
commit "results(dynabs): LLM generations, v2 Box World g0 and g2 (1200 s timeout) with the 7 earlier v2 generations; v1 Office and Box World g0-g2" \
  $V2 $V1/starts/office $V1/starts/boxworld $V1/transcripts $V1/logs $A/logs $A/generate_after_main.sh
say "(a) done"

# (b)
runs ablation $R/jobs_ablation.txt $R/stdout_ablation.txt || { say "STOP in block (b)"; exit 1; }
commit "results(dynabs): k64 prompt ablation, reward-parent Taxi and v1 Office and Box World at N 25K and 100K (80 runs)" \
  $R/v1 $R/reward-parent $R/stdout_ablation.txt $R/jobs_ablation.txt
say "(b) done"

# (c)
COMMON="--base-url http://127.0.0.2:11434/v1 --model llama3.3:70b --temperature 0.7 --max-tokens 2000 --timeout 1200 --context-length 24576 --prompt-dir Generate/prompts/exp1_v2 --out $V2"
for d in taxi office boxworld; do
  for g in 3 4 5 6 7 8 9; do
    cmd="PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $d --generation $g $COMMON"
    say "start :: $d g$g"
    t0=$(date +%s)
    bash -c "$cmd" >> $A/logs/generate.log 2>&1
    rc=$?
    last=$(ls -t $V2/logs/dynabs_exp1_generate-*.log | head -1)
    status=$(grep -oE "status=[a-z]+( \([A-Za-z]+\))?" $last | tail -1)
    say "exit $rc $status wall $(( $(date +%s) - t0 ))s :: v2 $d g$g"
    if [ $rc -ne 0 ] || [ "${status%% *}" != "status=ok" ]; then
      commit "results(dynabs): v2 generations g3-g9 completed before the failure of $d g$g" $V2
      say "STOP in block (c): $d g$g did not end ok"; exit 1
    fi
  done
done
commit "results(dynabs): v2 generations g3-g9 for Taxi, Office and Box World (1200 s timeout)" $V2 $A/logs
say "(c) done"

# (d)
runs v2 $R/jobs_v2.txt $R/stdout_v2.txt || { say "STOP in block (d)"; exit 1; }
commit "results(dynabs): k64 Ours from the v2 LLM start, one generation per seed, every setting and N (160 runs)" \
  $R/v2 $R/stdout_v2.txt $R/jobs_v2.txt
say "(d) done; queue finished"
