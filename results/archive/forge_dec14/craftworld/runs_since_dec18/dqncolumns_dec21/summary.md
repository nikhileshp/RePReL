# CraftWorld DQN, forge and refinedrop with --dqn-columns (tuple keys relative to the agent), eps floor 0.3, 2M steps (Mon Dec 21 12:44:21 AM CST 2026)

Code: ~/cw_rel_wt = origin/forge-tuple-relative-encoder 9648d90e + uncommitted all-types nodes.py fix (as in ~/cw_alltypes_rl). Specs: copies of the all-types forge and refinedrop specs.
forge/pick has no at(agent,Location) column, so its encoding is unchanged by the flag (it prints the [dqn-columns] warning); forge/go_to and both refinedrop operators are encoded relative to the agent.

Driver log:
22:55 start forge 0 (avail 50 GB)
22:56 start refinedrop 0 (avail 50 GB)
22:57 start forge 1 (avail 48 GB)
22:58 start refinedrop 1 (avail 47 GB)
22:59 start forge 2 (avail 45 GB)
23:00 start refinedrop 2 (avail 44 GB)
23:01 start forge 3 (avail 41 GB)
23:02 start refinedrop 3 (avail 39 GB)
23:47 end refinedrop 0 rc=0
23:47 start forge 4 (avail 35 GB)
23:51 end refinedrop 1 rc=0
23:51 start refinedrop 4 (avail 36 GB)
23:53 end refinedrop 2 rc=0
23:54 end refinedrop 3 rc=0
00:06 end forge 0 rc=0
00:09 end forge 1 rc=0
00:11 end forge 2 rc=0
00:13 end forge 3 rc=0
00:29 end refinedrop 4 rc=0
00:43 end forge 4 rc=0
done

| condition | s0 last5 / peak@step | s1 last5 / peak@step | s2 last5 / peak@step | s3 last5 / peak@step | s4 last5 / peak@step | mean last5 | mean peak | earlier (no --dqn-columns) mean last5 / peak |
|---|---|---|---|---|---|---|---|---|
| forge | 0.86 / 1.00@1960k (was 0.80 / 1.00) | 0.75 / 1.00@340k (was 0.70 / 0.95) | 0.79 / 1.00@1520k (was 0.01 / 0.05) | 0.80 / 1.00@1840k (was 0.70 / 1.00) | 0.61 / 0.95@720k (was 0.83 / 0.95) | 0.76 | 0.99 | 0.61 / 0.79 |
| refinedrop | 0.66 / 0.85@160k (was 0.01 / 0.10) | 0.57 / 0.85@940k (was 0.01 / 0.10) | 0.54 / 0.85@1420k (was 0.04 / 0.10) | 0.57 / 0.80@220k (was 0.01 / 0.10) | 0.68 / 0.85@1321k (was 0.03 / 0.05) | 0.60 | 0.84 | 0.02 / 0.09 |

Finished runs (curves.json): 10 / 10
Leftover checkpoints: 
[dqn-columns] warnings:
      5 [dqn-columns] largo_fixed/pick: no at(agent,Location) column; its locations stay absolute

Logs with Traceback:
none
Plot (forge and refinedrop: new runs with --dqn-columns; none, expert, refine50k: linked from ~/cw_alltypes_rl, unchanged):
FORGE            seeds 5  up to 2.00M  last-5 mean 0.76
Expert-written   seeds 5  up to 2.00M  last-5 mean 0.35
No abstraction   seeds 5  up to 2.00M  last-5 mean 0.64
Refine+Drop      seeds 5  up to 2.00M  last-5 mean 0.60
Refine only      seeds 5  up to 2.00M  last-5 mean 0.50
plot: /home/nick/cw_rel_rl/q3_craftworld_rel.png
