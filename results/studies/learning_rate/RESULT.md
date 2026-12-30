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
