#!/bin/bash
# Push job (replaces chain6b: largo-cmi was renamed to FORGE on GitHub). Waits for runs3 seed 4
# and the agent-centred TRIM fixed-size runs, then commits them with their logs and pushes FORGE.
cd /home/vxb240017/RePReL
L=logs/chain6.log; log() { echo "[$(date '+%F %T')] $*" >> $L; }
log "chain6c: largo-cmi renamed to FORGE; waiting for runs3 s4, ego_2m fixed_ego_0-4 and the 15 *_rel runs"
until [ -f results/largo/runs3/craftworld_full/s4/kept.json ] && [ $(ls -d results/largo/ego_2m/*_rel_*/curves.json 2>/dev/null | wc -l) -ge 15 ] && ! pgrep -f "reprel.scripts.largo_run" >/dev/null \
   && [ $(ls -d results/largo/ego_2m/fixed_ego_*/curves.json 2>/dev/null | wc -l) -ge 5 ]; do sleep 60; done
echo done > logs/dqn6_driver.log
log "runs3: $(ls results/largo/runs3/craftworld_full/s*/kept.json | wc -l)/5 kept; fixed_ego: 5/5"
git add results/largo/runs3/craftworld_full/s4 results/largo/ego_2m logs/runs3_cw_4.log logs/ego2m_*.log logs/chain6c.sh logs/chain6.log logs/dqn6_driver.log \
 && git commit -q -m "Results: runs3 seed 4 (TRIM refined from D-FOCI), TRIM fixed-size on the agent-centred grid, relative-encoder column (2M)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && log "committed $(git rev-parse --short HEAD)" || { log "commit failed"; exit 1; }
git pull -q --rebase --autostash origin FORGE && git push -q origin HEAD:FORGE && log "pushed $(git rev-parse --short HEAD) to FORGE" || log "push failed"
