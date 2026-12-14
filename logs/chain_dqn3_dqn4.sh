#!/bin/bash
# Wait for dqn3 (friend_runs2.sh), commit+push it, pull, run friend_runs3.sh (dqn4), commit+push it.
cd /home/vxb240017/RePReL || exit 1
TRAILER="

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
log() { echo "[$(date '+%F %T')] $*"; }

log "waiting for logs/dqn3_driver.log"
until grep -q done logs/dqn3_driver.log 2>/dev/null; do sleep 60; done
log "dqn3 done: $(ls results/largo/dqn3/*/summary.md 2>/dev/null | wc -l) summaries"

git add results/largo/dqn3 && git commit -q -m "Results: DQN with continuous locations$TRAILER" && log "committed dqn3"
git pull --rebase -q origin largo-cmi && log "pulled: $(git log --oneline -1)"
git push -q && log "pushed dqn3" || log "PUSH FAILED (dqn3)"

log "launching friend_runs3.sh with JOBS=60"
JOBS=60 bash scripts_remote/friend_runs3.sh > logs/friend3.log 2>&1
log "friend_runs3 finished: $(cat logs/dqn4_driver.log 2>/dev/null), $(ls results/largo/dqn4/*/summary.md 2>/dev/null | wc -l) summaries"

git add results/largo/dqn4 && git commit -q -m "Results: DQN, one input per token$TRAILER" && log "committed dqn4"
git pull --rebase -q && log "pulled"
git push -q && log "pushed dqn4" || log "PUSH FAILED (dqn4)"
log "all done"
