#!/usr/bin/env bash
# Approved generations (plan/2026-12-10-online-k64-prompts.md), after the k64 main batch, on an
# idle machine, one at a time, --timeout 1200 per call (the stored sets used 600; the timeout
# decides whether a call finishes, not what it returns). Stops at the first generation that ends
# with status=failed (no retry). Partial folders of the failed v2 Box World g0/g2 are renamed,
# never deleted.
#   1. Box World v2 g0, g2 (Generate/prompts/exp1_v2 -> llm/llama3.3-70b-v2)
#   2. v1 Office g0-g2, Box World g0-g2 (Generate/prompts/exp1 -> llm/llama3.3-70b)
cd /home/nick/Projects/reprel
A=results/dynabs/prompt_audit
J=$A/logs/generate_after_main_jobs.txt
LOG=$A/logs/generate.log
V2=results/dynabs/exp1/llm/llama3.3-70b-v2
V1=results/dynabs/exp1/llm/llama3.3-70b
say() { echo "$(date '+%m-%d %H:%M') $*" >> $J; }

say "waiting for the k64 main batch to end"
until grep -q "all done" results/dynabs/online_k64/stdout.txt 2>/dev/null; do sleep 60; done
say "main batch over; waiting for an idle machine (no training or analysis script running), then 5 min"
while pgrep -f "python3? scripts/dynabs_(exp1|spread_replay|boxworld_aliasing)[a-z_]*\.py" >/dev/null; do sleep 60; done
sleep 300
say "idle; load $(cut -d' ' -f1-3 /proc/loadavg)"
curl -s --max-time 10 http://127.0.0.2:11434/v1/models >/dev/null || { say "STOP: LLM server not reachable"; exit 2; }

ts=$(date +%Y%m%d-%H%M%S)
for g in 0 2; do
  [ -d $V2/transcripts/generate_boxworld_g$g ] && mv -- $V2/transcripts/generate_boxworld_g$g $V2/transcripts/generate_boxworld_g${g}_failed_$ts
  [ -d $V2/starts/boxworld/g$g ] && mv -- $V2/starts/boxworld/g$g $V2/starts/boxworld/g${g}_failed_$ts
done
say "note: v2 Box World g0/g2 partial transcripts and starts renamed with suffix _failed_$ts; --timeout 1200 (was 600)"

COMMON="--base-url http://127.0.0.2:11434/v1 --model llama3.3:70b --temperature 0.7 --max-tokens 2000 --timeout 1200 --context-length 24576"
jobs=(
  "boxworld 0 Generate/prompts/exp1_v2 $V2"
  "boxworld 2 Generate/prompts/exp1_v2 $V2"
  "office 0 Generate/prompts/exp1 $V1"
  "office 1 Generate/prompts/exp1 $V1"
  "office 2 Generate/prompts/exp1 $V1"
  "boxworld 0 Generate/prompts/exp1 $V1"
  "boxworld 1 Generate/prompts/exp1 $V1"
  "boxworld 2 Generate/prompts/exp1 $V1"
)
for j in "${jobs[@]}"; do
  set -- $j
  cmd="PYTHONHASHSEED=0 uv run python scripts/dynabs_exp1_generate.py --domain $1 --generation $2 $COMMON --prompt-dir $3 --out $4"
  say "start :: $cmd"
  t0=$(date +%s)
  bash -c "$cmd" >> $LOG 2>&1
  rc=$?
  last=$(ls -t $4/logs/dynabs_exp1_generate-*.log | head -1)
  status=$(grep -oE "status=[a-z]+( \([A-Za-z]+\))?" $last | tail -1)
  say "exit $rc $status wall $(( $(date +%s) - t0 ))s :: $1 g$2 $3"
  if [ $rc -ne 0 ] || [ "${status%% *}" != "status=ok" ]; then
    say "STOP: $1 g$2 ($3) did not end ok; remaining generations not run"
    exit 1
  fi
done
say "all done: 8 generations ok"
