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

## Three starts and eight rates on the validation maps (third and fourth addendum)

Validation picks of the LLM, 5 runs, 3 seeds, 50,000 steps, normal limit; 2,520 curves, no test map.
`warm`: training values. `low`: training values minus the operator's largest one, order unchanged.
`scratch`: every value 0. Rate a/c means a / (1 + n / c). At step 0 `low` and `warm` have the same
success in all 840 pairs.

**Chosen for the 1M-step runs: `low` with rate 0.01** (mean .975; next eligible rate .922).

- **Why from scratch could beat few-shot:** the training values are too high on other maps. The pair
  the policy uses is corrected first, falls below wrong pairs, and those must be tried one by one.
  With the old rate (0.1/50) and only the start changed, the mean goes from .830 (`warm`) to .908
  (`low`); `scratch` has .834.
- **The rate alone does not repair it:** the best rate for `warm` is 0.5/50 with .879. Very small rates
  make `warm` worse, because it recovers more slowly. In Gold Miner both changes are needed: `low`
  has .545 with the old rate and .992 with 0.01.
- **Limits.** Before learning, success on these maps is .976 on average already (the picks were chosen
  on them), so this shows that `low` with 0.01 keeps good values, not that it learns much; only MiniGrid
  had room (.840 before, .877 mean over the checkpoints). 0.001, which hardly learns, gets .974.
  `scratch` is best with 0.1/250 (.881) and has only .736 with 0.01.

mean of the ten checkpoints

| start | rate | minigrid | craftworld | goldminer | dungeon | office | boxworld | taxi | mean | lowest |
|---|---|---|---|---|---|---|---|---|---|---|
| warm | 0.5/50 | 0.864 | 0.978 | 0.525 | 0.979 | 1.000 | 0.997 | 0.808 | 0.879 | 0.525 |
| warm | 1/1 | 0.840 | 0.965 | 0.421 | 0.959 | 1.000 | 1.000 | 0.773 | 0.851 | 0.421 |
| warm | 0.1 | 0.792 | 0.842 | 0.731 | 0.829 | 0.730 | 0.787 | 0.670 | 0.769 | 0.670 |
| warm | 0.1/250 | 0.818 | 0.982 | 0.454 | 0.961 | 1.000 | 0.997 | 0.813 | 0.861 | 0.454 |
| warm | 0.1/50 | 0.852 | 0.976 | 0.337 | 0.905 | 1.000 | 1.000 | 0.739 | 0.830 | 0.337 |
| warm | 0.1/10 | 0.745 | 0.975 | 0.503 | 0.960 | 1.000 | 1.000 | 0.818 | 0.857 | 0.503 |
| warm | 0.01 | 0.566 | 0.913 | 0.363 | 0.670 | 1.000 | 0.988 | 0.588 | 0.727 | 0.363 |
| warm | 0.001 | 0.604 | 0.833 | 0.361 | 0.359 | 1.000 | 0.754 | 0.430 | 0.620 | 0.359 |
| low | 0.5/50 | 0.823 | 0.987 | 0.534 | 0.998 | 1.000 | 1.000 | 0.873 | 0.888 | 0.534 |
| low | 1/1 | 0.794 | 0.977 | 0.319 | 1.000 | 1.000 | 0.997 | 0.767 | 0.836 | 0.319 |
| low | 0.1 | 0.850 | 0.851 | 0.775 | 0.920 | 0.712 | 0.774 | 0.920 | 0.829 | 0.712 |
| low | 0.1/250 | 0.893 | 0.994 | 0.611 | 0.994 | 1.000 | 0.994 | 0.966 | 0.922 | 0.611 |
| low | 0.1/50 | 0.876 | 0.995 | 0.545 | 1.000 | 1.000 | 1.000 | 0.942 | 0.908 | 0.545 |
| low | 0.1/10 | 0.912 | 0.999 | 0.214 | 1.000 | 1.000 | 1.000 | 0.865 | 0.856 | 0.214 |
| low | 0.01 | 0.877 | 0.985 | 0.992 | 1.000 | 1.000 | 0.987 | 0.987 | 0.975 | 0.877 |
| low | 0.001 | 0.849 | 0.986 | 0.980 | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 | 0.849 |
| scratch | 0.5/50 | 0.831 | 0.988 | 0.572 | 0.948 | 1.000 | 0.997 | 0.812 | 0.878 | 0.572 |
| scratch | 1/1 | 0.463 | 0.984 | 0.299 | 0.785 | 1.000 | 0.918 | 0.793 | 0.749 | 0.299 |
| scratch | 0.1 | 0.807 | 0.793 | 0.765 | 0.862 | 0.665 | 0.795 | 0.652 | 0.763 | 0.652 |
| scratch | 0.1/250 | 0.771 | 0.995 | 0.724 | 0.930 | 0.980 | 0.997 | 0.772 | 0.881 | 0.724 |
| scratch | 0.1/50 | 0.791 | 0.999 | 0.411 | 0.874 | 1.000 | 0.988 | 0.779 | 0.834 | 0.411 |
| scratch | 0.1/10 | 0.699 | 0.985 | 0.137 | 0.642 | 0.999 | 0.945 | 0.797 | 0.744 | 0.137 |
| scratch | 0.01 | 0.589 | 0.950 | 0.470 | 0.574 | 1.000 | 0.994 | 0.575 | 0.736 | 0.470 |
| scratch | 0.001 | 0.021 | 0.570 | 0.024 | 0.001 | 0.930 | 0.805 | 0.189 | 0.363 | 0.001 |

after 5,000 steps

| start | rate | minigrid | craftworld | goldminer | dungeon | office | boxworld | taxi | mean | lowest |
|---|---|---|---|---|---|---|---|---|---|---|
| warm | 0.5/50 | 0.691 | 0.930 | 0.660 | 0.927 | 1.000 | 1.000 | 0.836 | 0.863 | 0.660 |
| warm | 1/1 | 0.706 | 0.929 | 0.467 | 0.939 | 1.000 | 1.000 | 0.757 | 0.828 | 0.467 |
| warm | 0.1 | 0.523 | 0.858 | 0.740 | 0.695 | 0.861 | 0.755 | 0.770 | 0.743 | 0.523 |
| warm | 0.1/250 | 0.547 | 0.963 | 0.343 | 0.883 | 1.000 | 1.000 | 0.806 | 0.792 | 0.343 |
| warm | 0.1/50 | 0.645 | 0.939 | 0.340 | 0.737 | 1.000 | 1.000 | 0.741 | 0.772 | 0.340 |
| warm | 0.1/10 | 0.653 | 0.945 | 0.540 | 0.916 | 1.000 | 1.000 | 0.856 | 0.844 | 0.540 |
| warm | 0.01 | 0.293 | 0.873 | 0.203 | 0.005 | 1.000 | 0.879 | 0.333 | 0.512 | 0.005 |
| warm | 0.001 | 0.789 | 0.834 | 0.923 | 1.000 | 1.000 | 0.946 | 1.000 | 0.927 | 0.789 |
| low | 0.5/50 | 0.799 | 0.983 | 0.753 | 0.986 | 1.000 | 1.000 | 0.911 | 0.919 | 0.753 |
| low | 1/1 | 0.843 | 0.966 | 0.257 | 1.000 | 1.000 | 1.000 | 0.825 | 0.841 | 0.257 |
| low | 0.1 | 0.863 | 0.875 | 0.857 | 0.800 | 0.533 | 0.933 | 0.897 | 0.823 | 0.533 |
| low | 0.1/250 | 0.869 | 0.983 | 0.977 | 0.994 | 1.000 | 1.000 | 0.918 | 0.963 | 0.869 |
| low | 0.1/50 | 0.891 | 0.971 | 0.777 | 1.000 | 1.000 | 1.000 | 0.921 | 0.937 | 0.777 |
| low | 0.1/10 | 0.914 | 0.986 | 0.267 | 1.000 | 1.000 | 1.000 | 0.888 | 0.865 | 0.267 |
| low | 0.01 | 0.861 | 0.955 | 0.997 | 1.000 | 1.000 | 1.000 | 1.000 | 0.973 | 0.861 |
| low | 0.001 | 0.840 | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 | 0.976 | 0.840 |
| scratch | 0.5/50 | 0.637 | 0.983 | 0.843 | 0.634 | 1.000 | 1.000 | 0.755 | 0.836 | 0.634 |
| scratch | 1/1 | 0.183 | 0.895 | 0.123 | 0.418 | 1.000 | 0.408 | 0.686 | 0.530 | 0.123 |
| scratch | 0.1 | 0.664 | 0.656 | 0.820 | 0.511 | 0.525 | 0.799 | 0.691 | 0.667 | 0.511 |
| scratch | 0.1/250 | 0.587 | 0.983 | 0.670 | 0.647 | 0.800 | 1.000 | 0.747 | 0.776 | 0.587 |
| scratch | 0.1/50 | 0.509 | 0.986 | 0.317 | 0.361 | 1.000 | 0.903 | 0.677 | 0.679 | 0.317 |
| scratch | 0.1/10 | 0.409 | 0.941 | 0.007 | 0.205 | 0.995 | 0.867 | 0.777 | 0.600 | 0.007 |
| scratch | 0.01 | 0.000 | 0.661 | 0.000 | 0.000 | 0.996 | 1.000 | 0.342 | 0.428 | 0.000 |
| scratch | 0.001 | 0.005 | 0.119 | 0.000 | 0.000 | 0.723 | 0.205 | 0.070 | 0.160 | 0.000 |

after 50,000 steps

| start | rate | minigrid | craftworld | goldminer | dungeon | office | boxworld | taxi | mean | lowest |
|---|---|---|---|---|---|---|---|---|---|---|
| warm | 0.5/50 | 0.861 | 0.981 | 0.590 | 0.991 | 1.000 | 1.000 | 0.816 | 0.891 | 0.590 |
| warm | 1/1 | 0.866 | 0.987 | 0.557 | 0.975 | 1.000 | 1.000 | 0.754 | 0.877 | 0.557 |
| warm | 0.1 | 0.845 | 0.920 | 0.753 | 1.000 | 0.797 | 0.799 | 0.708 | 0.832 | 0.708 |
| warm | 0.1/250 | 0.901 | 0.980 | 0.393 | 0.991 | 1.000 | 1.000 | 0.814 | 0.868 | 0.393 |
| warm | 0.1/50 | 0.920 | 0.991 | 0.460 | 0.965 | 1.000 | 1.000 | 0.746 | 0.869 | 0.460 |
| warm | 0.1/10 | 0.797 | 0.983 | 0.493 | 0.966 | 1.000 | 1.000 | 0.830 | 0.867 | 0.493 |
| warm | 0.01 | 0.575 | 0.947 | 0.413 | 0.879 | 1.000 | 1.000 | 0.774 | 0.799 | 0.413 |
| warm | 0.001 | 0.488 | 0.851 | 0.133 | 0.067 | 1.000 | 0.943 | 0.434 | 0.559 | 0.067 |
| low | 0.5/50 | 0.749 | 0.997 | 0.523 | 1.000 | 1.000 | 1.000 | 0.869 | 0.877 | 0.523 |
| low | 1/1 | 0.790 | 0.980 | 0.327 | 1.000 | 1.000 | 1.000 | 0.753 | 0.836 | 0.327 |
| low | 0.1 | 0.891 | 0.801 | 0.717 | 0.925 | 0.664 | 0.867 | 0.915 | 0.826 | 0.664 |
| low | 0.1/250 | 0.907 | 1.000 | 0.523 | 0.994 | 1.000 | 1.000 | 0.996 | 0.917 | 0.523 |
| low | 0.1/50 | 0.829 | 1.000 | 0.543 | 1.000 | 1.000 | 1.000 | 0.953 | 0.904 | 0.543 |
| low | 0.1/10 | 0.907 | 1.000 | 0.193 | 1.000 | 1.000 | 1.000 | 0.832 | 0.848 | 0.193 |
| low | 0.01 | 0.874 | 0.983 | 0.990 | 1.000 | 1.000 | 1.000 | 0.984 | 0.976 | 0.874 |
| low | 0.001 | 0.893 | 1.000 | 0.993 | 1.000 | 1.000 | 1.000 | 1.000 | 0.984 | 0.893 |
| scratch | 0.5/50 | 0.857 | 0.997 | 0.530 | 1.000 | 1.000 | 1.000 | 0.825 | 0.887 | 0.530 |
| scratch | 1/1 | 0.476 | 1.000 | 0.323 | 0.937 | 1.000 | 1.000 | 0.826 | 0.795 | 0.323 |
| scratch | 0.1 | 0.887 | 0.746 | 0.853 | 0.868 | 0.665 | 0.944 | 0.630 | 0.799 | 0.630 |
| scratch | 0.1/250 | 0.835 | 0.983 | 0.593 | 0.986 | 1.000 | 1.000 | 0.824 | 0.889 | 0.593 |
| scratch | 0.1/50 | 0.843 | 1.000 | 0.323 | 0.983 | 1.000 | 1.000 | 0.790 | 0.848 | 0.323 |
| scratch | 0.1/10 | 0.747 | 1.000 | 0.217 | 0.863 | 1.000 | 1.000 | 0.832 | 0.808 | 0.217 |
| scratch | 0.01 | 0.723 | 1.000 | 0.790 | 0.877 | 1.000 | 1.000 | 0.551 | 0.849 | 0.551 |
| scratch | 0.001 | 0.080 | 0.872 | 0.093 | 0.000 | 1.000 | 1.000 | 0.272 | 0.474 | 0.000 |

before learning: minigrid 0.840, craftworld 1.000, goldminer 0.990, dungeon 1.000, office 1.000, boxworld 1.000, taxi 1.000

## Runs of 1M steps on the "new" maps: WRONG after 50,000 steps

`long_llm/` and `more_llm/`: from 50,000 steps on the success was not measured from the test starts (PLAN.md, seventh
addendum). No number after 50,000 steps from there may be used; this includes all statements about collapses at
1M steps. Up to 50,000 steps the numbers are right, on the old maps. The runs are repeated on the final maps.
The corrected code passes, in MiniGrid, CraftWorld, Dungeon World and Gold Miner: (1) curve and values up to 100,000 steps
equal those of a run that forgets nothing, for the LLM's abstraction and without abstraction; (2) with rate 0 the
score stays exactly the zero-shot score up to 125,000 steps, with a stop and resume (`fresh_long.py still`);
`tests/test_longer.py` has short versions of both. Every real run also compares its first checkpoint with the
zero-shot score.

## Distances "through" and "around", zero-shot (sixth addendum)

LLM, 5 runs, validation picks, the "new" maps (8 per size, old test maps), 5 seeds. Intervals: maps (paired) and runs resampled.
Mean of the four domains within the normal limit: through .90, around .85. No version is better everywhere: "around" wins
in CraftWorld and MiniGrid, "through" in Gold Miner; in Dungeon World nothing is shown. With "around" two runs of
Dungeon World and one of Gold Miner solve everything, others do not: the runs differ more. The picks for "through"
are the saved ones (20 of 20) and the scores equal the saved zero-shot scores (55 of 55).

normal step limit

| domain | through | around | around - through | failures that are loops, through | around |
|---|---|---|---|---|---|
| minigrid | 0.80 [+0.65, +0.91] | 0.97 [+0.92, +1.00] | +0.17 [+0.08, +0.28] | 100% of 1470 | 100% of 231 |
| dungeon | 0.90 [+0.80, +0.98] | 0.81 [+0.61, +0.96] | -0.08 [-0.29, +0.09] | 100% of 504 | 71% of 900 |
| craftworld | 0.92 [+0.86, +0.98] | 1.00 [+1.00, +1.00] | +0.08 [+0.02, +0.14] | 100% of 560 | no failures |
| goldminer | 0.97 [+0.93, +1.00] | 0.63 [+0.37, +0.86] | -0.35 [-0.60, -0.12] | 100% of 152 | 59% of 2131 |

twice the plan's steps

| domain | through | around | around - through | failures that are loops, through | around |
|---|---|---|---|---|---|
| minigrid | 0.80 [+0.66, +0.91] | 0.97 [+0.92, +1.00] | +0.17 [+0.08, +0.29] | 100% of 1470 | 100% of 231 |
| dungeon | 0.90 [+0.80, +0.98] | 0.81 [+0.61, +0.96] | -0.08 [-0.30, +0.09] | 100% of 504 | 71% of 900 |
| craftworld | 0.86 [+0.79, +0.93] | 1.00 [+1.00, +1.00] | +0.14 [+0.07, +0.21] | 100% of 560 | no failures |
| goldminer | 0.91 [+0.85, +0.97] | 0.18 [+0.08, +0.34] | -0.73 [-0.86, -0.56] | 100% of 152 | 59% of 2131 |

## Can larger validation maps choose between "through" and "around"? (eighth addendum, exploratory)

Zero-shot, whole task, normal limit, saved picks, 5 runs; `RATE_MAPS`, 4 maps per size; no LLM call. They choose the
version that was better on the old test maps in all three domains. **Weak points:** the old test results were known
before; only three domains; in CraftWorld and MiniGrid the difference comes from one size each (14x14), in MiniGrid
it is .03; in run 1 of Gold Miner both versions solve everything (counted as right). Nothing in the main method changes.
| domain | validation: through | around | chosen | old test: through | around | better | runs where the choice is right |
|---|---|---|---|---|---|---|---|
| craftworld | 0.91 | 1.00 | around | 0.92 | 1.00 | around | 5 of 5 |
|  validation, per run | [0.89, 0.91, 0.91, 0.91, 0.91] | [1.0, 1.0, 1.0, 1.0, 1.0] | | | | | |
|  old test, per run | [0.9, 0.94, 0.9, 0.94, 0.94] | [1.0, 1.0, 1.0, 1.0, 1.0] | | | | | |
| minigrid | 0.97 | 1.00 | around | 0.80 | 0.97 | around | 5 of 5 |
|  validation, per run | [0.97, 0.97, 0.97, 0.97, 0.97] | [1.0, 0.98, 1.0, 1.0, 1.0] | | | | | |
|  old test, per run | [0.8, 0.8, 0.8, 0.8, 0.8] | [1.0, 0.94, 0.95, 0.95, 1.0] | | | | | |
| goldminer | 0.96 | 0.69 | through | 0.97 | 0.63 | through | 5 of 5 |
|  validation, per run | [0.89, 1.0, 1.0, 0.9, 1.0] | [0.83, 1.0, 0.83, 0.0, 0.81] | | | | | |
|  old test, per run | [0.92, 1.0, 1.0, 0.93, 1.0] | [0.66, 1.0, 0.66, 0.17, 0.64] | | | | | |

## Choice between the distances by larger validation maps (December 31, 09:09 UTC)

Tenth and eleventh addendum of the plan; picks that are loop-free by "plan starts"; 16 maps per size; committed before the final maps
(1f75d616). Success on the whole task within the normal limit, mean over sizes. "-": the run is not complete.

| Domain | "around", runs 0 to 4 | "through", runs 0 to 4 | chosen |
|---|---|---|---|
| MiniGrid | 1.00, 1.00, 1.00, 1.00, 1.00 | -, -, -, -, - | around, 5 of 5 |
| Dungeon World | .86, .86, .86, .93, .93 | -, -, .00, -, - | around, 5 of 5 |
| CraftWorld | .98, .98, .98, .98, .98 | .86, .86, -, .87, .87 | around, 5 of 5 |
| Gold Miner | .78, .34, .78, .16, .78 | -, -, -, -, - | around, 5 of 5 |
| Box World | 1.00, 1.00, 1.00, 1.00, 1.00 | -, -, -, -, - | around, 5 of 5 |

A real comparison took place in 5 of the 25 runs. So the row "larger maps choose" equals "around" everywhere. D2L (greedy, size 8), around
and through: MiniGrid 0 and 0, Dungeon World 0 and 0, Gold Miner 0 and 0 (tie: through), CraftWorld .98 and .80, Box World 1.00 and
.56 (around in both).

## Why learning hurts in Gold Miner (exploratory, on final maps)

**Nothing in the method may be tuned from this.** "Through", the picks of the learning curves, normalized start, 10x10 "fresh", 5 runs x 4 groups;
the first 5,000 steps run again with the unchanged learner (`why_goldminer.py`), which gave the saved scores exactly.

- **All or nothing:** 11 of the 20 curves fall to 0, the other 9 stay at .92 or more (mean .96).
- **How:** in the 11 every episode ends in a loop, in `reach` (10) or `mine` (1). No unseen state, no failed task.
- **One operator is enough:** with the zero-shot table back for `reach` alone, 9 of the 11 are at .92 to 1.00 again; one needs `mine`, one needs
  both. The other way round, the learned table for `reach` alone brings 10 of the 11 to 0.
- **What changes:** `reach` has 2 to 4 visited abstract states, so one flipped action affects every map. Example (run 0, 3 groups): in
  ('laser', 'soft') the best action goes from firing at the soft rock to firing at a hard rock. The values of the four sensible actions lie
  between -.76 and -1.01 before and between -1.45 and -1.55 after 5,000 steps (592 to 1130 updates each): the gaps are small from the start,
  and learning makes them smaller than its own noise. Run 3, whose picks are others, never falls to 0.

## Final maps, zero-shot: "around" (main) and "through" (December 31, 10:58 UTC)

Tenth and eleventh addendum of the plan. Rules, picks and choices were committed before (1f75d616, db7d4d69). Whole task, mean over the maps of a size, then over
sizes, then over 5 runs; a run without a complete set of loop-free candidates is 0. In brackets: complete runs. "through, not filtered for loops": the
picks of its learning curves. D2L: one greedy selection of size 8, for the choice by larger maps only; the D2L rows of the paper come from
`../d2l_runs`. Known when "around" was made the main distance: everything but the scores of "around" here.

Within the normal limit:

| row | minigrid | dungeon | craftworld | goldminer | boxworld | mean |
|---|---|---|---|---|---|---|
| around, plan starts, picks | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.48 (5) | 1.00 (5) | 0.88 |
| around, plan starts, no_validation | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.18 (5) | 1.00 (5) | 0.82 |
| around, every state, picks | 0.00 (0) | 0.73 (4) | 1.00 (5) | 0.00 (0) | 1.00 (5) | 0.55 |
| around, every state, no_validation | 0.00 (0) | 0.73 (4) | 1.00 (5) | 0.00 (0) | 1.00 (5) | 0.55 |
| around, starts only, picks | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.57 (5) | 1.00 (5) | 0.89 |
| around, starts only, no_validation | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.27 (5) | 1.00 (5) | 0.83 |
| through, plan starts, picks | 0.00 (0) | 0.00 (1) | 0.74 (4) | 0.00 (0) | 0.00 (0) | 0.15 |
| through, plan starts, no_validation | 0.00 (0) | 0.00 (1) | 0.74 (4) | 0.00 (0) | 0.00 (0) | 0.15 |
| larger maps choose | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.48 (5) | 1.00 (5) | 0.88 |
| through, not filtered for loops | 0.92 (5) | 0.85 (5) | 0.97 (5) | 0.97 (5) | 0.94 (5) | 0.93 |
| D2L size 8, around | 0.00 (1) | 0.00 (1) | 1.00 (1) | 0.00 (1) | 1.00 (1) | 0.40 |
| D2L size 8, through | 0.00 (1) | 0.00 (1) | 0.80 (1) | 0.00 (1) | 0.52 (1) | 0.27 |
| D2L size 8, larger maps choose | 0.00 (1) | 0.00 (1) | 1.00 (1) | 0.00 (1) | 1.00 (1) | 0.40 |
| through, every state, picks | 0.00 (0) | 0.00 (0) | 0.39 (2) | 0.00 (0) | 0.00 (0) | 0.08 |
| through, every state, no_validation | 0.00 (0) | 0.00 (0) | 0.39 (2) | 0.00 (0) | 0.00 (0) | 0.08 |

Within twice the plan (not scored in Box World):

| row | minigrid | dungeon | craftworld | goldminer | mean |
|---|---|---|---|---|---|
| around, plan starts, picks | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.09 (5) | 0.75 |
| around, plan starts, no_validation | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.02 (5) | 0.73 |
| around, every state, picks | 0.00 (0) | 0.73 (4) | 1.00 (5) | 0.00 (0) | 0.43 |
| around, every state, no_validation | 0.00 (0) | 0.73 (4) | 1.00 (5) | 0.00 (0) | 0.43 |
| around, starts only, picks | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.10 (5) | 0.75 |
| around, starts only, no_validation | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.03 (5) | 0.73 |
| through, plan starts, picks | 0.00 (0) | 0.00 (1) | 0.69 (4) | 0.00 (0) | 0.17 |
| through, plan starts, no_validation | 0.00 (0) | 0.00 (1) | 0.69 (4) | 0.00 (0) | 0.17 |
| larger maps choose | 1.00 (5) | 0.90 (5) | 1.00 (5) | 0.09 (5) | 0.75 |
| through, not filtered for loops | 0.92 (5) | 0.85 (5) | 0.91 (5) | 0.90 (5) | 0.89 |
| D2L size 8, around | 0.00 (1) | 0.00 (1) | 1.00 (1) | 0.00 (1) | 0.25 |
| D2L size 8, through | 0.00 (1) | 0.00 (1) | 0.74 (1) | 0.00 (1) | 0.19 |
| D2L size 8, larger maps choose | 0.00 (1) | 0.00 (1) | 1.00 (1) | 0.00 (1) | 0.25 |
| through, every state, picks | 0.00 (0) | 0.00 (0) | 0.36 (2) | 0.00 (0) | 0.09 |
| through, every state, no_validation | 0.00 (0) | 0.00 (0) | 0.36 (2) | 0.00 (0) | 0.09 |

How the episodes of the main rule end (Box World's scoring has the success only; "through": its complete runs):

| domain, distance | solved | loop | limit | unseen | broken | in which operator |
|---|---|---|---|---|---|---|
| minigrid, around | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| dungeon, around | 0.901 | 0.080 | 0.000 | 0.019 | 0.000 | get_key_in_door loop 0.080, get_key_in_door unseen 0.019 |
| dungeon, through | 0.000 | 0.146 | 0.000 | 0.854 | 0.000 | attack_enemy loop 0.002, get_key_in_door loop 0.144, get_key_in_door unseen 0.854 |
| craftworld, around | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| craftworld, through | 0.930 | 0.070 | 0.000 | 0.000 | 0.000 | pick loop 0.018, go_to loop 0.052 |
| goldminer, around | 0.480 | 0.355 | 0.000 | 0.165 | 0.000 | get loop 0.018, reach loop 0.229, reach unseen 0.165, mine loop 0.108 |

- "Around" solves everything in MiniGrid, CraftWorld and Box World, .90 in Dungeon World and .48 in Gold Miner.
- **Gold Miner decides the comparison:** mean .88 for "around" and .93 for "through" without the loop filter; without Gold Miner .98 and .92. Its success falls with
  the size: .95, .65 and .41 on 8x8, 10x10 and 12x12 for runs 0, 2 and 4, and .03 to .04 on 12x12 for runs 1 and 3.
- Validation matters in Gold Miner only (.48 against .18 without it).
- "Every training state" as loop rule leaves MiniGrid and Gold Miner without a complete run.
- **D2L on the final maps** (five runs, sizes chosen on the validation maps, both distances) is scored in `../d2l_runs/RESULT.md` on the branch
  `claude/project-thread-whdgno`; the rows "D2L size 8" above are not the ones to use in the paper. With "around" there: greedy MiniGrid .00, Dungeon World .00,
  CraftWorld .98, Box World 1.00; greedy with slack .75, .46, 1.00, 1.00; Gold Miner is not finished (December 31, 12:41 UTC).

## Office on the final maps, zero-shot (December 31, 18:02 UTC)

Picks committed before (801d8191); 15x12, 18x15 and 21x18, 32 maps each, step limit 600. Within the normal limit (twice the plan):

| Rule | "around" | "through" |
|---|---|---|
| plan starts (main) | **1.00** (1.00), 5 complete runs | .60 (.60), 3 complete runs, each 1.00 |
| not filtered for loops (old picks) | - | .98 (.97) |
| every training state / starts only | 1.00 / 1.00 | .60 / - |

With Office the means over six domains are .90 for "around" and .94 for "through" without the loop filter; without Gold Miner .98 and .93. The table above
has the first five domains; `loop_free_score.py table` prints all six.

## Why learning hurts in Box World with "around" in runs 0 and 4 (exploratory, December 31, 18:12 UTC)

**A diagnosis; nothing in the method may be tuned from it.** Larger validation maps, not the final ones (24 maps, 8 per size), the learner of the curves, 5,000 steps
(`why_boxworld.py`). The same runs fall as on the final maps: run 0 on 24 of 24 maps, run 4 on 21 of 24, runs 1 to 3 on none.

- **One operator each:** run 0 ends in loops in `unlock`, run 4 in `pick_key`. With the zero-shot table back for that operator alone, the success is 1.00 again; the learned table
  for it alone gives 0 and .12.
- **What swaps:** in the only abstract state that the operator visits, the best action goes from "closer to the target" to "further away" or "no change".
- **Why:** in runs 0 and 4 the action feature asks for the target's position *after* the action (`dist(t, t['agent'], t['locks'][P]['at'])`). With the last step the lock is
  open or the key is taken, the position is None and the distance infinite. So **the step that succeeds is labelled "further away"**, and learning gives the reward at the end
  to that action. Traced on one map: every success of the operator in 3,000 steps came with "up", and the best action flipped after 54 (run 0) and 22 steps (run 4). Runs 1 to 3 take
  the position before the action; there the last step is "closer", and the values grow to about +10.
- **Zero-shot hides it:** the training values are means over all states, in which real steps away outweigh the last step. "Closer" still wins, but by less: .16 and .14
  in runs 0 and 4, .24 in runs 1 to 3 (runs 3 and 4 have candidates with the same numbers r1c0, r1c0, but other code).
- The loop test and the validation maps cannot show this: both look at the zero-shot policy only.

## Which chosen candidates label the last step wrongly? (exploratory, December 31, 19:43 UTC)

`last_step.py`, training data only: of the training states from which one step ends the operator with success, the share in which no such step has an abstract action that the
zero-shot policy prefers there. 88 runs: 30 "around", 30 "through" (old picks), the 28 complete runs of "both" before its extra rounds.

| Version | runs with a share of at least .5 | smaller shares | none |
|---|---|---|---|
| around | Box World 0 (unlock 1.00), 4 (pick_key 1.00); Office 0, 4 (deliver .84), 3 (pickup .71) | Dungeon World 0, 1, 3 (attack_enemy .39) | the other 22 |
| through | none | none | all 30 |
| both | Gold Miner 1, 2, 3 (reach 1.00); Box World 3 (unlock .65), 4 (pick_key 1.00) | MiniGrid 0, 3 (reach .06, .24); Dungeon World 1, 3 (attack_enemy .39) | the other 19 |

Success of the "around" curves after 1M steps, normalized start:

| Domain | runs with a share of at least .5 | the other runs |
|---|---|---|
| Box World | .25, .33 | 1.00, 1.00, 1.00 |
| Office | .11, .42, .36 | .67, .75 |

- **It explains the drop in Box World completely and in Office partly:** the marked runs are the worst ones in both domains.
- **It does not explain** Gold Miner (no marked run, "around" 0 to .69, "through" .38 to .98), MiniGrid run 0 (.78), CraftWorld run 2 (.72), or the drop of Office runs 1 and 2. There must be
  another cause; the diagnosis of Gold Miner with "through" found values that lie close together.
- In Dungeon World the share of .39 does no lasting harm: these runs end at .96.
- **"Both"** has the label in 5 of 28 complete runs, among them 3 of 4 in Gold Miner. (Corrected the same day: a wrong label need not do harm. These Gold Miner picks pass the learning
  check on the training maps, `../learning_check/RESULT.md`; of the five only Box World 4 fails it.)

## Real loops or wandering? (December 31, 22:37 UTC)

`loop_kinds.py`, final maps, zero-shot, normal limit, shares of all episodes. closed: a loop that no draw of the policy leaves. wander: back in an old state and at the step limit, but a way to the
operator's end exists. large: more than 3,000 reachable states and no end among them, not decided.

| domain, distance, rule | runs | solved | closed | wander | large | limit | unseen | broken | where |
|---|---|---|---|---|---|---|---|---|---|
| minigrid, around, plan starts | 5 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| minigrid, through, not filtered | 5 | 0.917 | 0.083 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | closed in unlock 0.06, closed in pickup 0.02 |
| dungeon, around, plan starts | 5 | 0.901 | 0.080 | 0.000 | 0.000 | 0.000 | 0.019 | 0.000 | closed in get_key_in_door 0.08, unseen in get_key_in_door 0.02 |
| dungeon, through, plan starts | 1 | 0.000 | 0.146 | 0.000 | 0.000 | 0.000 | 0.854 | 0.000 | unseen in get_key_in_door 0.85, closed in get_key_in_door 0.14 |
| dungeon, through, not filtered | 5 | 0.849 | 0.151 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | closed in get_key_in_door 0.15 |
| craftworld, around, plan starts | 5 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |  |
| craftworld, through, plan starts | 4 | 0.930 | 0.070 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | closed in go_to 0.05, closed in pick 0.02 |
| craftworld, through, not filtered | 5 | 0.975 | 0.023 | 0.000 | 0.000 | 0.000 | 0.003 | 0.000 | closed in pick 0.02 |
| goldminer, around, plan starts | 5 | 0.480 | 0.000 | 0.285 | 0.070 | 0.000 | 0.165 | 0.000 | unseen in reach 0.16, wander in reach 0.16, wander in mine 0.11, large in reach 0.07, wander in get 0.02 |
| goldminer, through, not filtered | 5 | 0.967 | 0.033 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | closed in mine 0.03 |

**In Gold Miner "around" has no closed loop at all:** .285 of the episodes wander to the step limit, .070 are not decided, .165 stop in an unseen state. In all other cases what was called
"loop" is a closed loop.

**Which number for Gold Miner, .48 or .46?** `../main/TABLE.md` (branch `claude/project-thread-u6f9u9`) has .464 where the table here has .480 for "around", zero-shot. The picks, maps, starts, 5 seeds, step limit and
weights are the same, and so are all 127 validation scores. Only the random draws differ: here every one of the 96 starts of a size has its own random numbers, there the numbers begin again on every map
(`same_no_feedback.per_map`). Run 3, which does not wander, is equal (.177). **The paper should use .46** (`main/TABLE.md`): all methods in its tables are scored by that code with the same draws. The numbers here serve for
comparisons within this study ("both", loop rules, kinds of failure), which use one code as well.
