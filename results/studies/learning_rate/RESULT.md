> **OLD: the tables of 50,000 steps below (both choices of the rate, and the final test).** First larger maps, another learning rate, old Office. Not old: the section "Three starts and eight rates", where this file has it (its Office rows are old), and the picks in `picks/` (except Office). Full list: `results/STATUS.md`.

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

## Final test

**Maps:** the new test maps of `results/studies/validation` (Taxi: six_walls_2p, used before; Box World: 2
maps per set). LLM: 5 runs x 5 seeds, "through". `now`: the rule so far; `held`: the validation pick with
the normal step limit. Few-shot: 50,000 steps, success at the last checkpoint / mean over the ten
checkpoints after step 0. From scratch: same abstraction, every value starts at 0. No abstraction: one
entry per real state, rate 1, from scratch.

### Normal step limit

| domain | pick | zero-shot | 0.1: last / mean | shrink: last / mean | shrink, from scratch: last / mean | no abstraction: last / mean |
|---|---|---|---|---|---|---|
| minigrid | now | 0.79 | 0.62 / 0.37 | 0.45 / 0.32 | 0.62 / 0.45 | 0.01 / 0.01 |
| minigrid | held | 0.80 | 0.70 / 0.53 | 0.53 / 0.41 | 0.69 / 0.58 | 0.01 / 0.01 |
| dungeon | now | 0.75 | 0.75 / 0.71 | 0.98 / 0.91 | 0.93 / 0.79 | 0.00 / 0.00 |
| dungeon | held | 0.90 | 0.80 / 0.73 | 1.00 / 0.94 | 0.94 / 0.83 | 0.00 / 0.00 |
| craftworld | now | 0.88 | 0.63 / 0.56 | 0.85 / 0.83 | 0.90 / 0.88 | 0.16 / 0.09 |
| craftworld | held | 0.92 | 0.65 / 0.58 | 0.86 / 0.85 | 0.91 / 0.89 | 0.16 / 0.09 |
| goldminer | now | 0.51 | 0.33 / 0.25 | 0.16 / 0.11 | 0.17 / 0.11 | 0.00 / 0.00 |
| goldminer | held | 0.97 | 0.48 / 0.37 | 0.21 / 0.21 | 0.17 / 0.11 | 0.00 / 0.00 |
| boxworld | now | 0.53 | 0.67 / 0.70 | 0.97 / 0.96 | 0.95 / 0.92 | 0.58 / 0.55 |
| boxworld | held | 0.96 | 0.78 / 0.68 | 0.98 / 0.98 | 0.98 / 0.96 | 0.58 / 0.55 |
| office | now | 1.00 | 0.65 / 0.62 | 1.00 / 1.00 | 1.00 / 0.98 | 0.01 / 0.01 |
| office | held | 1.00 | 0.65 / 0.62 | 1.00 / 1.00 | 1.00 / 0.98 | 0.01 / 0.01 |
| taxi | now | 1.00 | 0.58 / 0.55 | 0.83 / 0.84 | 0.54 / 0.54 | 0.00 / 0.00 |
| taxi | held | 1.00 | 0.57 / 0.54 | 0.82 / 0.83 | 0.50 / 0.53 | 0.00 / 0.00 |
| **mean of 7** | now | 0.78 | 0.60 / 0.54 | 0.75 / 0.71 | 0.73 / 0.67 | 0.11 / 0.09 |
| **mean of 7** | held | 0.93 | 0.66 / 0.58 | 0.77 / 0.74 | 0.74 / 0.70 | 0.11 / 0.09 |

### Within twice the plan's steps (Taxi and Box World: normal limit)

| domain | pick | zero-shot | 0.1: last / mean | shrink: last / mean | shrink, from scratch: last / mean | no abstraction: last / mean |
|---|---|---|---|---|---|---|
| minigrid | now | 0.79 | 0.62 / 0.37 | 0.45 / 0.32 | 0.62 / 0.45 | 0.00 / 0.00 |
| minigrid | held | 0.80 | 0.70 / 0.53 | 0.52 / 0.41 | 0.69 / 0.58 | 0.00 / 0.00 |
| dungeon | now | 0.75 | 0.75 / 0.71 | 0.97 / 0.91 | 0.92 / 0.78 | 0.00 / 0.00 |
| dungeon | held | 0.90 | 0.80 / 0.73 | 0.99 / 0.94 | 0.94 / 0.83 | 0.00 / 0.00 |
| craftworld | now | 0.82 | 0.56 / 0.50 | 0.78 / 0.77 | 0.82 / 0.80 | 0.12 / 0.05 |
| craftworld | held | 0.86 | 0.59 / 0.52 | 0.81 / 0.80 | 0.84 / 0.82 | 0.12 / 0.05 |
| goldminer | now | 0.45 | 0.29 / 0.22 | 0.16 / 0.11 | 0.17 / 0.11 | 0.00 / 0.00 |
| goldminer | held | 0.91 | 0.46 / 0.33 | 0.20 / 0.20 | 0.16 / 0.10 | 0.00 / 0.00 |
| boxworld | now | 0.53 | 0.67 / 0.70 | 0.97 / 0.96 | 0.95 / 0.92 | 0.58 / 0.55 |
| boxworld | held | 0.96 | 0.78 / 0.68 | 0.98 / 0.98 | 0.98 / 0.96 | 0.58 / 0.55 |
| office | now | 1.00 | 0.65 / 0.62 | 1.00 / 1.00 | 1.00 / 0.98 | 0.00 / 0.00 |
| office | held | 1.00 | 0.65 / 0.62 | 1.00 / 1.00 | 1.00 / 0.98 | 0.00 / 0.00 |
| taxi | now | 1.00 | 0.58 / 0.55 | 0.83 / 0.84 | 0.54 / 0.54 | 0.00 / 0.00 |
| taxi | held | 1.00 | 0.57 / 0.54 | 0.82 / 0.83 | 0.50 / 0.53 | 0.00 / 0.00 |
| **mean of 7** | now | 0.76 | 0.59 / 0.52 | 0.74 / 0.70 | 0.72 / 0.66 | 0.10 / 0.09 |
| **mean of 7** | held | 0.92 | 0.65 / 0.56 | 0.76 / 0.73 | 0.73 / 0.69 | 0.10 / 0.09 |

### Differences, mean of the seven domains, 95% interval from resampling the LLM runs (normal limit)

| comparison | rule so far | validation pick |
|---|---|---|
| few-shot (mean of the curve): shrink - 0.1 | +.175 [+.148, +.201] | +.167 [+.137, +.196] |
| few-shot, shrink: with transfer - from scratch | +.044 [+.015, +.071] | +.047 [+.014, +.078] |
| few-shot, shrink - zero-shot | -.068 [-.140, +.001] | -.190 [-.245, -.145] |
| zero-shot: validation pick - rule so far | | +.155 [+.094, +.217] |

- **The shrinking rate is better on average, not everywhere:** worse than 0.1 in Gold Miner and MiniGrid.
- **Learning on the new maps does not pay off on average.** With the validation pick, zero-shot is higher
  than any few-shot column. Gold Miner falls from .97 to .21, MiniGrid from .80 to .41, Taxi from 1.00
  to .83; Dungeon World gains .05, the others stay within .08.
- **Most of few-shot comes from the abstraction:** .70 from scratch with it, .09 without any. The
  transferred values add .05 on average: much in Taxi, some in Dungeon World and Gold Miner, and they
  hurt in MiniGrid.
- The intervals resample LLM runs, not maps. Why Gold Miner and MiniGrid fall was not tested.
- "No abstraction" has 50,000 steps like the others; with many more it would learn too.

### Old D2L, optimal steps only

To be replaced: D2L is being selected again with the slack of its paper. Complete for three domains
(Gold Miner has 14 single jobs in `final/`). Normal step limit.

| domain | pick | zero-shot | 0.1: last / mean | shrink: last / mean | shrink, from scratch: last / mean | no abstraction: last / mean |
|---|---|---|---|---|---|---|
| dungeon | d2l | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| dungeon | d2l-held | 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 | 0.00 / 0.00 |
| craftworld | d2l | 0.75 | 0.42 / 0.36 | 0.75 / 0.72 | 0.66 / 0.62 | 0.16 / 0.09 |
| craftworld | d2l-held | 0.79 | 0.21 / 0.35 | 0.77 / 0.73 | 0.69 / 0.64 | 0.16 / 0.09 |
| office | d2l | 0.49 | 0.27 / 0.31 | 0.78 / 0.70 | 0.84 / 0.75 | 0.01 / 0.01 |
| office | d2l-held | 0.88 | 0.25 / 0.43 | 1.00 / 0.99 | 0.97 / 0.96 | 0.01 / 0.01 |
| **mean of 3** | d2l | 0.41 | 0.23 / 0.22 | 0.51 / 0.47 | 0.50 / 0.46 | 0.06 / 0.03 |
| **mean of 3** | d2l-held | 0.56 | 0.15 / 0.26 | 0.59 / 0.57 | 0.55 / 0.53 | 0.06 / 0.03 |

### Usual test maps

`test/` holds the first test run (setting chosen on training maps) on the usual maps of `same_facts`:
complete for CraftWorld and Dungeon World, 6 jobs for Office. It is not used in any table.
