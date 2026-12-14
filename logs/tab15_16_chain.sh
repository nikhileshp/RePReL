#!/bin/bash
# The requested command (already on FORGE and pulled at launch), run detached.
cd /home/vxb240017/RePReL
export TMPDIR=$HOME/tmp; mkdir -p $TMPDIR
L=logs/tab15_16_chain.log; log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "start: tab15 (JOBS=24) and tab16 (JOBS=8), seeds 0-4"
( SEEDS="0 1 2 3 4" JOBS=24 bash scripts_remote/tab15_transfer3.sh &
  SEEDS="0 1 2 3 4" JOBS=8  bash scripts_remote/tab16_transfer3_dfoci.sh &
  wait )
log "runs done: $(ls results/forge/runs/tr3_*/summary.md 2>/dev/null | wc -l) summaries"
git add results/forge/runs/tr3_* logs/tab15_* logs/tab16_* \
 && git commit -q -m "Box World transfer to 3 boxes: FORGE variants and Expert-written, 5 seeds

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed $(git rev-parse --short HEAD)" || { log "commit failed"; exit 1; }
git stash -q -- logs/chain6.log logs/tab15_16_chain.log 2>/dev/null
git pull -q --no-rebase --no-edit origin FORGE && git push -q origin HEAD:FORGE && R="pushed $(git rev-parse --short HEAD)" || R="push failed"
git stash pop -q 2>/dev/null; log "$R"
