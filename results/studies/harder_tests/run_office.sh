#!/bin/bash
# The new Office for every LLM experiment: at most 150 Haiku calls (Nick, Dec 30, 23:13 UTC). $1: processes.
# Ours first (30): the others start from its round 1. Can be started again: saved answers are kept.
set -e
export GRID_SAMPLED=1 PYTHONHASHSEED=0 BOXWORLD_NEW=1 OMP_NUM_THREADS=1
P=${1:-4}
export SKIP="goldminer craftworld minigrid dungeon taxi boxworld"
[ -f results/office/learned_q/data/new_rules ] || {
  python -m reprel.rddl.grid_sampled office pickup
  python -m reprel.rddl.grid_sampled office deliver
  touch results/office/learned_q/data/new_rules; }
python -m reprel.rddl.same_prompt run results/studies/same_facts/proposals_v2 \
  --ops office/pickup office/deliver --versions through --most 30 --jobs 2
[ -f results/studies/learning_rate/picks/office.json ] || python -m reprel.rddl.same_no_feedback fix office "$P"
python -m reprel.rddl.same_no_feedback run 2   # 20
python -m reprel.rddl.same_no_loops run 2      # 20
python -m reprel.rddl.same_policy run 2        # 30
python -m reprel.rddl.same_lesr run 2          # 20
python -m reprel.rddl.same_no_feedback more 2  # 30
