# Result: does the LLM need the refined and pruned abstraction?

Plan and decision rule: `PLAN.md`, fixed before the runs. Difference = with - without the paragraph
that shows the abstraction, with a 97.5% interval from resampling runs.

| measure | with | without | difference | 97.5% interval | margin |
|---|---|---|---|---|---|
| runs whose pick is safe on the training data | .263 | .126 | +.137 | [+.063, +.211] | .10 |
| training states without a shared optimal action | .045 | .068 | -.023 | [-.037, -.009] | .02 |
| zero-shot success on the whole task | .360 | .431 | -.071 | [-.169, +.021] | .10 |
| few-shot success on the whole task (50,000 steps) | .667 | .694 | -.027 | [-.108, +.052] | .10 |

The first two rows are averages over 19 operators, the last two over seven domains. Five runs of the
LLM per side (3 rounds of 4 candidates), and five seeds per run for success.

**By the rule of the plan the steps help:** two intervals are entirely on the better side and none is
entirely on the worse side. What improves is safety on the training data only. Success is not shown
to improve. Its averages are slightly lower with the abstraction, and the intervals are too wide to
call success equal.

## Whole task, mean of the runs

| domain | zero-shot, with / without | few-shot, with / without |
|---|---|---|
| Taxi | .32 / .48 | .96 / .81 |
| Box World | .33 / .57 | .73 / .75 |
| Blocksworld | .64 / .67 | .77 / .81 |
| MiniGrid | .73 / .83 | .71 / .81 |
| Dungeon World | .27 / .10 | .66 / .50 |
| Craft World | .24 / .24 | .79 / .84 |
| Gold Miner | .00 / .13 | .05 / .34 |

Every run: `proposals/test/summary.json`. Per operator: `proposals/table.md`.

## Other observations (not part of the rule)

- A safe candidate appears in 25 of 95 runs with the abstraction (12 of them in round 1) and in 11 of
  94 without it (1 in round 1).
- The gain in safety comes from six operators: Taxi pickup and drop, Box World unlock, Blocksworld
  put_on, Hanoi, Gold Miner reach. In 11 of the 19 operators no pick is safe on either side. Craft
  World go_to is safe less often with the abstraction (3 of 5 runs against 4 of 5).
- With fewest abstract states as the pick rule, the two training measures give the same
  differences. This follows from the definitions for safety, and success was not rerun.
- Picks made with the abstraction have about 1.5 times as many abstract states (geometric mean over
  operators, 97.5% interval 1.2 to 1.9, computed for the pick with fewest states). Larger maps may
  then contain more abstract states never seen in training. That would explain the lower zero-shot
  averages, but it was not tested.
- Taxi with the never-optimal actions also removed from the data: pickup is safe in 4 of 5 runs and
  drop in 5 of 5, zero-shot .36, few-shot .98.

## Limits

- One Blocksworld run without the abstraction gave no valid answer in its last round, so that side
  has four runs there.
- Hanoi has no whole-task test and Office is 0 for every method, so neither enters the success rows.
  Logistics is left out because every earlier run is safe there.
- Five runs per side leave wide intervals for success.

# Pruning alone

Plan: `PLAN_PRUNE.md`, fixed before the runs. The new side shows the LLM the abstraction of Refine
without the removal of never-optimal actions. Ten operators where Prune removes an action, nine runs
each, against the five saved runs of the other sides. Mean difference and 97.5% interval:

| comparison | rounds to the first safe candidate (none in 3 = 4) | runs with a safe pick | training states without a shared optimal action |
|---|---|---|---|
| Refine and Prune - Refine | -.02 [-.34, +.31] | +.01 [-.11, +.13] | -.006 [-.014, +.004] |
| Refine - neither | -.58 [-.78, -.37] | +.19 [+.10, +.27] | -.016 [-.028, -.003] |
| Refine and Prune - neither | -.60 [-.88, -.31] | +.20 [+.08, +.32] | -.021 [-.033, -.009] |

**Pruning is not shown to save or cost rounds, or to make picks safe more often.** The gain over a
prompt without an abstraction is already there with Refine alone. An effect of about a third of a
round in either direction is not ruled out.

Per operator: `proposals/table_prune.md`. Four of the ten operators (MiniGrid unlock, Dungeon World
attack_enemy, Gold Miner get and mine) never give a safe candidate on any side, so they cannot show a
difference in rounds. Success on the whole task was not measured for Refine alone. The runs of
Refine alone were made about two hours after the others, with the same Haiku version.

# Why success is not higher when safety is

No new LLM calls. Scripts: `failures.py`, `failures_exact.py`, `failures_relation.py`; decided after
the results were known, so this explains them and is not a separate test.

Zero-shot episodes, share that succeed | stop in an abstract state never seen in training | do not
finish within twice the fewest steps:

| domain | with the abstraction | without |
|---|---|---|
| Blocksworld | .64 / .16 / .20 | .67 / .08 / .25 |
| Craft World | .24 / .73 / .03 | .24 / .74 / .02 |
| Dungeon World | .27 / .45 / .28 | .10 / .61 / .29 |
| Gold Miner | .00 / 1.00 / .00 | .13 / .88 / .00 |
| MiniGrid | .73 / .28 / .00 | .83 / .17 / .00 |
| Taxi | .32 / .66 / .03 | .48 / .40 / .12 |
| Box World | .33 / .64 / .03 | .57 / .31 / .12 |

In Taxi and Box World the last share is any other failure, within their step limits.

Over the 69 runs of seven domains, compared within a domain and side (rank correlation, permutation
p-value): zero-shot success goes down with the number of abstract states (-.58, p < .001) and is not
related to the number of safe operators of the run (-.10, p = .48). Few-shot: -.24 (p = .09) and -.12
(p = .41).

Difference with - without in a linear model with one level per domain, 97.5% bootstrap interval:

| | side only | side and log number of abstract states |
|---|---|---|
| zero-shot | -.071 [-.164, +.020] | +.027 [-.041, +.101] |
| few-shot | -.027 [-.106, +.054] | +.037 [-.040, +.116] |

Gold Miner: with the abstraction, the picks for reach stop at unseen states in every test episode in
four of five runs, and those for mine in all five.
