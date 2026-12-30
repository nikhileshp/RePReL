# Sample efficiency, and training in stages

Written Dec 30, 2026, before any run or LLM call. Asked by Nick ("Are we testing sample efficiency",
"What changes would we have to do to make it online"). Status: waiting for Nick's approval.

**Why.** Our main runs use 5.0M (Gold Miner) and 13.0M (CraftWorld) training steps, GRL's .15M to .45M,
so they compare success on larger maps, not sample efficiency. With 10 times the episodes GRL's
zero-shot success stays at 0 to .01, but no study gives every method the same number of steps.

**Questions.**

1. How many environment steps does each method need for zero-shot success on larger maps?
2. Does training in stages from small to large maps, where the abstraction found so far starts the
   Q-values, need fewer steps than sampling all training maps at once?

## Setting

Gold Miner (3 operators) and CraftWorld (2), version "through", whole task, zero-shot.

| | Gold Miner | CraftWorld |
|---|---|---|
| Training | 3x3 to 4x4, the 14 maps used so far | 4x4 to 6x6, the maps of both operators together |
| Validation | 6x6, seeds 100 to 103 | 8x8, seeds 100 to 103 |
| Test, 8 maps per size | 8x8, 10x10, 12x12, seeds 300 to 307 | 10x10, 12x12, 14x14, seeds 300 to 307 |

New test seeds, because 200 to 207 have been used for two studies.

**Budgets.** B = 100k, 300k, 1M and 3M environment steps for the whole task, all operators together. Every
step counts: training, sampling features, validation. Five runs per method and budget, each with its
own data seed (and LLM run). Runs of different budgets share nothing.

## Methods

| Method | Training steps | Validation |
|---|---|---|
| **Fixed** | all training maps at once, optimistic Q-values, then 3 LLM rounds on that log | 10% of B |
| **Staged** | 3 stages, small to large, one LLM round at most per stage (below) | 10% of B |
| **D2L** | the logs of Fixed; candidates are greedy at feature sizes 4 to 8 | 10% of B |
| **GRL**, operators and whole | 3 stages with the authors' code, cut by steps instead of episodes | none; all of B trains |
| **Direct** | no abstraction: Q-learning on ground states with the planner, on the test maps themselves, B steps per size | none |

Direct shows whether training on small maps pays at all. It gets B for every test size, more than
the others. The saved full-budget candidates are scored on the new test maps as a reference line;
they were collected in the old way, so they are not part of any claim.

**Staged.** For each stage: (1) act on its maps for .3 B steps with ground Q-learning; a ground state
seen for the first time starts from the abstract Q-values, or optimistic if there is no abstraction yet
or its abstract state is new or unsafe; (2) sweep the log of all stages until nothing changes and keep
the trusted states; (3) score all earlier candidates again on them; (4) ask the LLM for 4 more, unless a
candidate is safe and meets no new abstract state in this stage; (5) compute the abstract Q-values of
the best candidate by the rule so far. Fixed always uses its 3 calls per operator, so Staged never
gets more.

## What changes for every method, so that no step is free

- **One log for all operators.** So far each operator had its own collection and the steps of the others
  were thrown away.
- **The abstraction in the prompt** ("already found by selecting among the domain's own predicates") was
  refined on the full data. It is refined again on the data of each budget (for Staged, of each stage).
  The prompt names only the map sizes seen so far. D2L's features are generated again too.
- **Validation without the exact solver.** The pick used "within twice the fewest steps", which needs the
  solver. Here: the share of starts finished within the domain's step limit, ties by fewer steps, then the
  rule so far. Candidates take turns, one start each, until 10% of B is spent; safe ones only, if
  there are any. The test measure keeps "twice the fewest steps".
- **Keep rule.** States with an untried action within 3 steps are left out. If fewer than 50 states of an
  operator are left, the distance goes to 2, 1, then 0. The same for Fixed, Staged and D2L; how often this
  happens is reported. If none are left at 0, the run counts as 0 at that budget.
- Predicate and action names are given to every method and cost nothing.

## Measures and bars

Success on the whole task, 100 starts per size, five seeds for ties, mean over the three sizes. Intervals
resample the runs within each domain and budget; if one includes 0, the text says so. Curves are
drawn over total steps, with LLM calls per run in a separate column.

1. **Fewer steps are enough:** Fixed at 1M is at most .05 below Fixed at 3M in both domains.
2. **More sample efficient than the others:** the mean over the four budgets is at least .10 above GRL (the better
   of its two versions), D2L and Direct, each, in both domains. A win over GRL alone is not a claim: it may
   fail for reasons that have nothing to do with samples.
3. **Stages help:** Staged minus Fixed is at least +.10 on average over 100k and 300k, and at least -.05 at 3M,
   mean of the two domains.

Also reported: states kept, share of kept states with the right optimal actions (exact solver, for
the report only), safe share, candidate picked, LLM calls used, steps spent on validation.

If 3 fails because Staged keeps fewer states (the jumpstarted agent tries fewer actions), one variant may be
tried after the result, marked exploratory: optimistic values for every untried action.

## Order and cost

0. **No LLM.** Code and tests; collect the logs of Fixed at every budget and report the kept states. *Stop and
   show Nick:* if 100k keeps almost nothing, the budgets change here, before any success is seen.
1. **LLM, Fixed:** 5 operators x 3 rounds x 5 runs x 4 budgets = 300 Haiku calls.
2. **LLM, Staged:** at most 300 calls.
3. D2L, GRL (2 domains x 2 versions x 4 budgets x 5 seeds = 80 runs), Direct. Then all test scores at once.

From earlier runs on this machine: 60 calls took 23 minutes with 4 workers and cost $0.65 at list price,
so 600 take about 4 hours and $7. GRL needs about .7 hours per run at 3M steps, so about 20 core-hours in all.
D2L's time at small budgets is not known.

## Code

- `grid_sampled.collect`: maps of one stage, starting Q-values, one log for all operators, kept between calls.
- `same_prompt`: training data and refined abstraction passed in, instead of read from the fixed files.
- `same_validate`: the validation described above, counting its steps.
- `grl_authors.run`: a stage ends after a number of steps.
- New: `sample_efficiency.py` (the methods and budgets) and its table. The old paths stay as they are, so the saved
  results can still be made.

## Limits, known before

Two domains, both deterministic. The planner and its operators are given to every method except GRL's whole-task
version. Five runs. The validation maps have been looked at before. LLM tokens have no price in steps.

## Counted before any score (one seed, Gold Miner, one log for all operators, .9 B steps)

States kept at distance 3: get 621, 2,157, 5,568; reach 53, 88, 230; mine 1,244, 7,033, 24,354 at B = 100k,
300k, 1M. CraftWorld with its present log per operator: go_to 29 (50k own steps), 215 (150k), 341 (500k).
The saved logs hold each transition once, without its time, so they cannot be cut: every budget is
collected again (seconds to minutes).
