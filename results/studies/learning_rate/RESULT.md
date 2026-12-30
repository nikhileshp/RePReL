# One learning rate for few-shot: result

Plan: PLAN.md. Written in two steps; this part was committed before any test run.

## Choice, not on test maps

Success on the whole task, mean over the ten checkpoints (3 seeds; LLM: 5 runs). `start`: before learning.

| domain | method | start | 0.1 | 0.01 | shrink |
|---|---|---|---|---|---|
| minigrid | llm | 0.801 | 0.691 | 0.618 | 0.773 |
| minigrid | d2l | 0.000 | 0.000 | 0.000 | 0.000 |
| dungeon | llm | 0.865 | 0.999 | 0.992 | 0.999 |
| dungeon | d2l | 0.740 | 0.630 | 0.442 | 0.647 |
| craftworld | llm | 0.955 | 0.908 | 0.970 | 0.970 |
| craftworld | d2l | 0.575 | 0.813 | 0.760 | 0.903 |
| goldminer | llm | 0.767 | 0.920 | 0.850 | 0.863 |
| goldminer | d2l | 0.657 | 0.684 | 0.578 | 0.579 |
| boxworld | llm | 0.558 | 0.822 | 0.995 | 1.000 |
| boxworld | d2l | 0.774 | 0.012 | 0.000 | 0.000 |
| office | llm | 1.000 | 0.346 | 1.000 | 1.000 |
| office | d2l | 0.480 | 0.633 | 0.933 | 0.733 |
| taxi | llm | 1.000 | 0.925 | 0.999 | 0.998 |
| taxi | d2l | 1.000 | 0.934 | 1.000 | 1.000 |
| **mean of 14** | | | **0.666** | **0.724** | **0.748** |
| mean, LLM | | | 0.802 | 0.918 | 0.943 |
| mean, D2L | | | 0.530 | 0.531 | 0.552 |
| lowest pair | | | 0.000 | 0.000 | 0.000 |

**Chosen: `shrink`**, a = 0.1 / (1 + n / 50), by the rule of the plan (highest mean, ahead by more than .005).

## Choice on the validation maps (addendum), committed before the final test

Maps: the held-out validation maps of `results/studies/validation`. Mean over the ten checkpoints, 3 seeds, LLM
(rule so far, 5 runs) and D2L greedy (size 8). The normal limit decides.

normal limit

| domain | method | start | 0.1 | 0.01 | shrink |
|---|---|---|---|---|---|
| minigrid | LLM | 0.802 | 0.696 | 0.619 | 0.775 |
| minigrid | D2L | 0.000 | 0.000 | 0.000 | 0.000 |
| dungeon | LLM | 0.870 | 0.855 | 0.656 | 0.899 |
| dungeon | D2L | 0.000 | 0.000 | 0.000 | 0.000 |
| craftworld | LLM | 1.000 | 0.837 | 0.852 | 0.961 |
| craftworld | D2L | 0.980 | 0.366 | 0.373 | 0.675 |
| goldminer | LLM | 0.677 | 0.658 | 0.277 | 0.396 |
| goldminer | D2L | 0.000 | 0.220 | 0.000 | 0.080 |
| boxworld | LLM | 0.558 | 0.822 | 0.995 | 1.000 |
| boxworld | D2L | 0.774 | 0.012 | 0.000 | 0.000 |
| office | LLM | 1.000 | 0.730 | 1.000 | 1.000 |
| office | D2L | 0.500 | 0.530 | 0.764 | 0.733 |
| taxi | LLM | 1.000 | 0.686 | 0.594 | 0.765 |
| taxi | D2L | 1.000 | 0.776 | 0.400 | 1.000 |
| **mean of 14** | | | **0.513** | **0.466** | **0.592** |
| mean, LLM | | | 0.755 | 0.713 | 0.828 |
| mean, D2L | | | 0.272 | 0.220 | 0.356 |

twice the plan's steps

| domain | method | start | 0.1 | 0.01 | shrink |
|---|---|---|---|---|---|
| minigrid | LLM | 0.801 | 0.691 | 0.618 | 0.773 |
| minigrid | D2L | 0.000 | 0.000 | 0.000 | 0.000 |
| dungeon | LLM | 0.870 | 0.855 | 0.656 | 0.899 |
| dungeon | D2L | 0.000 | 0.000 | 0.000 | 0.000 |
| craftworld | LLM | 0.871 | 0.713 | 0.740 | 0.844 |
| craftworld | D2L | 0.703 | 0.335 | 0.353 | 0.615 |
| goldminer | LLM | 0.647 | 0.593 | 0.254 | 0.388 |
| goldminer | D2L | 0.000 | 0.220 | 0.000 | 0.078 |
| boxworld | LLM | 0.558 | 0.822 | 0.995 | 1.000 |
| boxworld | D2L | 0.774 | 0.012 | 0.000 | 0.000 |
| office | LLM | 1.000 | 0.729 | 1.000 | 1.000 |
| office | D2L | 0.443 | 0.530 | 0.764 | 0.733 |
| taxi | LLM | 1.000 | 0.686 | 0.594 | 0.765 |
| taxi | D2L | 1.000 | 0.776 | 0.400 | 1.000 |
| **mean of 14** | | | **0.497** | **0.455** | **0.578** |
| mean, LLM | | | 0.727 | 0.694 | 0.810 |
| mean, D2L | | | 0.268 | 0.217 | 0.347 |

**Chosen again: `shrink`**, under both measures. In Taxi and Box World only the normal limit exists; both
tables show it.

**Validation picks with the normal limit** (`picks/`): 12 of the LLM's 80 differ from the saved picks
(MiniGrid 8 of 15, CraftWorld 2 of 10, Gold Miner 2 of 15, none elsewhere); D2L's are the same.

## Learner without abstraction: choice on the validation maps, committed before its test

Mean over the ten checkpoints, 3 seeds, normal limit (last checkpoint in brackets).

| domain | 0.1 | shrink | 1 |
|---|---|---|---|
| minigrid | .015 (.04) | .015 (.04) | .088 (.11) |
| dungeon | 0 (0) | 0 (0) | 0 (0) |
| craftworld | .336 (.78) | .303 (.68) | .358 (.63) |
| goldminer | 0 (0) | 0 (0) | 0 (0) |
| boxworld | .334 (.48) | .305 (.48) | .510 (.57) |
| office | .002 (0) | .001 (0) | .015 (.04) |
| taxi | .002 (0) | .002 (0) | .026 (.09) |
| **mean of 7** | **.098** | **.090** | **.143** |

**Chosen: 1.**
