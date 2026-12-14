#!/bin/bash
# Restarted push job: waits for runs3 seed 4, then commits dqn6 + runs3 and pushes.
cd /home/vxb240017/RePReL
L=logs/chain6.log; log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "restarted after session end; waiting for runs3 s4 kept.json"
until [ -f results/largo/runs3/craftworld_full/s4/kept.json ] && ! pgrep -f "largo_run.*--seeds 4" >/dev/null; do sleep 60; done
echo done > logs/dqn6_driver.log
log "dqn6: $(ls results/largo/dqn6/*/summary.md | wc -l)/20 summaries, runs3: $(ls results/largo/runs3/craftworld_full/s*/kept.json | wc -l)/5 kept"
git add results/largo/dqn6 results/largo/runs3 && git commit -q -m "Results: CraftWorld DQN (relative encoder) and TRIM refined from D-FOCI (runs3)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed $(git rev-parse --short HEAD)" || { log "commit failed"; exit 1; }
git pull -q --rebase origin largo-cmi && git push -q origin HEAD:largo-cmi && log "pushed $(git rev-parse --short HEAD)" || log "push failed"
