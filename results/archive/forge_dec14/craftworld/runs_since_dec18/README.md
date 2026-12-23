# CraftWorld build_house DQN runs since Dec 18, 2026

build_house, 8x8 board, 7 base + 8-14 extra objects, 300-step episodes, 2M environment steps, epsilon 0.75 -> 0.3 floor over 2000 episodes (EPS_END=0.3), eval every ~20k steps with 20 episodes at eval epsilon 0.01. last-5 = mean success of the last 5 evals (~1.92M-2M); peak = best single eval. Numbers below are computed by make_readme.py from the progress.jsonl files in this folder.

Each run: progress.jsonl (eval curve), curves.json, summary.md; batch folders also hold the run script, specs and the batch summary.md / plot. Checkpoints and agents are not included (2-4 GB each, outside the repo).

**Not included:** the transfer / generalization batch (make_bread; more objects; 10x10 and 12x12 boards; zero-shot and few-shot) is still running as of Dec 21 and will be added when it finishes. The 3-seed swap / diagnostic runs of Dec 18-19 (~/cw_swap) are also not included.

## Summary

| batch | condition | seeds | mean last-5 | mean peak | per-seed last-5 | steps | eps floor | encoder |
|---|---|---|---|---|---|---|---|---|
| eps03_dec19 | none | 0,1,2,3,4 | **0.64** | 0.88 | 0.76 0.73 0.76 0.29 0.65 | 2,000,009-2,000,268 | 0.3 | ego_fixed 15x15 grid, all atoms (reprel_none), --dqn-dim 3006 |
| eps03_dec19 | expert | 0,1,2,3,4 | **0.35** | 0.56 | 0.07 0.77 0.17 0.01 0.71 | 2,000,000-2,000,199 | 0.3 | ego_fixed 15x15 grid, expert abstraction (reprel_dfoci), --dqn-dim 3006 |
| eps03_dec19 | refine50k | 0,1,2,3,4 | **0.35** | 0.55 | 0.06 0.48 0.59 0.01 0.61 | 2,000,005-2,000,120 | 0.3 | ego_fixed 15x15 grid, refined kept atoms (largo --pick pddl), --dqn-dim 3006 |
| eps03_dec19 | forge | 0,1,2,3,4 | **0.60** | 0.79 | 0.73 0.84 0.71 0.00 0.71 | 2,000,006-2,000,216 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |
| eps03_dec19 | refinedrop | 0,1,2,3,4 | **0.11** | 0.36 | 0.12 0.10 0.09 0.12 0.12 | 2,000,013-2,000,297 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |
| alltypes_dec20 | none | 0,1,2,3,4 | **0.64** | 0.88 | 0.76 0.73 0.76 0.29 0.65 | 2,000,009-2,000,268 | 0.3 | ego_fixed 15x15 grid, all atoms (reprel_none), --dqn-dim 3006 |
| alltypes_dec20 | expert | 0,1,2,3,4 | **0.35** | 0.56 | 0.07 0.77 0.17 0.01 0.71 | 2,000,000-2,000,199 | 0.3 | ego_fixed 15x15 grid, expert abstraction (reprel_dfoci), --dqn-dim 3006 |
| alltypes_dec20 | refine50k | 0,1,2,3,4 | **0.50** | 0.73 | 0.54 0.57 0.69 0.33 0.36 | 2,000,002-2,000,168 | 0.3 | ego_fixed 15x15 grid, refined kept atoms (largo --pick pddl), --dqn-dim 3006 |
| alltypes_dec20 | forge | 0,1,2,3,4 | **0.61** | 0.79 | 0.80 0.70 0.01 0.70 0.83 | 2,000,010-2,000,068 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |
| alltypes_dec20 | refinedrop | 0,1,2,3,4 | **0.02** | 0.09 | 0.01 0.01 0.04 0.01 0.03 | 2,000,010-2,000,273 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |
| dirp_diag_dec20 | dirp | 0,1,2,3,4 | **0.11** | 0.36 | 0.10 0.07 0.14 0.08 0.15 | 2,000,010-2,000,264 | 0.3 | fixed-size tuples, as refinedrop |
| dirp_diag_dec20 | forge | 2 | **0.01** | 0.05 | 0.01 | 2,000,051-2,000,051 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |
| dqncolumns_dec21 | forge | 0,1,2,3,4 | **0.76** | 0.99 | 0.86 0.75 0.79 0.80 0.61 | 2,000,009-2,000,062 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |
| dqncolumns_dec21 | refinedrop | 0,1,2,3,4 | **0.60** | 0.84 | 0.66 0.57 0.54 0.57 0.68 | 2,000,053-2,000,145 | 0.3 | fixed-size tuples, --dqn-relative --dqn-vocab --dqn-drop-static, --dqn-dim 2378 |

## Batches

### eps03_dec19

- Code: origin/FORGE 87e648af (~/cw_swap/repo), before the all-types fix
- Ran: 2026-12-19 21:10 to 2026-12-20 00:03 (local time, from eval timestamps)
- eps floor 0.3 rerun of the Q3 comparison. Abstractions built before the all-types fix (some CraftWorld variables missing).

### alltypes_dec20

- Code: origin/forge-heldout-value-test 66eb3e48 + uncommitted all-types nodes.py fix (nodes_alltypes.patch)
- Ran: 2026-12-20 18:33 to 2026-12-20 21:43 (local time, from eval timestamps)
- Same as eps03 after the all-types fix: refine50k_alltypes/s0 refinement, run3 selections (pick r2c1, go_to r2c0). none and expert do not use the refined abstraction; they were rerun and their eval curves are step-for-step identical to eps03_dec19 (training is deterministic per seed).

### dirp_diag_dec20

- Code: as alltypes_dec20 (66eb3e48 + nodes_alltypes.patch), wrapped by opslog.py (per-operator eval log, ops.jsonl)
- Ran: 2026-12-20 21:58 to 2026-12-20 23:14 (local time, from eval timestamps)
- Diagnostic: dirp = refinedrop with direction(P,Dir) added back (specs/refinedrop_dirp.json); forge = seed-2 rerun of alltypes forge with pick-on-target pickup/Q logging.

### dqncolumns_dec21

- Code: origin/forge-tuple-relative-encoder 9648d90e + nodes_alltypes.patch
- Ran: 2026-12-20 22:55 to 2026-12-21 00:43 (local time, from eval timestamps)
- forge and refinedrop as alltypes_dec20 plus --dqn-columns (tuple keys encoded relative to the agent).

