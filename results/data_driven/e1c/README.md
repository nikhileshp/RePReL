# E1c: the loop of E1b part e again, with three changes

**Domain type: deterministic** (Taxi, `eight` layout, distinct pickup depots, 2 and 3
passengers, operator `pickup(P)`, intrinsic reward). The determinism check was run on these
same stored rows in E1b step 0: 0 of 5,326,169 (ground state, action) groups have two
outcomes. Every verdict comes from the conflict rule; no test decides a verdict.

Sections 1 to 4 were written and committed **before** E1c was run and are not edited
afterwards. Results are added in section 5; changes after seeing data in section 6.

## 1. Question

In E1b part e the loop let the independence test choose the blamed variable whenever a cell
had support two and no direct blame had support two yet. The test chose in 14 of 20 learner
runs and added a wrong variable in 4 of 180 loops, each time on 9 to 21 rows, three times by
a tie broken by name. Do three changes remove the wrong additions, and what do they cost in
steps?

## 2. The loop of E1c

As in E1b part e (cell-based, on K with the joint outcome; in-scope rows; checked every 1,000
environment steps from step 1,000 on all `pickup` rows seen so far; the eight lifted
variables only; after an addition the same step is checked again), with these changes:

1. **The loop waits for a direct blame with support two.** If, at a check, some variable is
   blamed directly (two rows of one cell with different outcomes differ in exactly that
   variable outside K) but with support below two, the loop adds nothing and waits for more
   rows. The test is used only when no direct blame exists at all at that check, that is when
   the conflicting rows differ in several variables.
2. **On a tie in G the loop adds nothing and waits.** The test picks a variable only if its
   five p-values are all below 0.05 and its G is strictly larger than the G of every other
   variable tested.
3. **The test may choose only when it runs on at least 50 rows** (the rows of the cells with
   two outcomes at that check). Below that the loop waits.

With several direct blames of support two the one with the largest support is added first
(ties: by name), as in E1b. A check at which no new row has arrived in a cell with two
outcomes since the last check is not made again: it would see the same rows.

## 3. Data and runs

The stored rows of E1b (`../e1b/raw/`, sha256 in `../e1b/raw.sha256`); no new environment
data. Same seeds (0 to 9), 2 and 3 passengers. Learner's logs (source (b), failure on and
off) and random logs at cap 50 (source (a), failure on and off). Starts: H (the hand-written
set), N2 (the known answer with failure on) and the positive control (`at(P,Location)`
masked). Known answer: with failure on H plus `others:on_agent_cell`; with failure off, in
scope, H. The E1b values are read from `../e1b/part_e.json`.

## 4. Predictions

A *wrong variable* is an added variable that is not in the known answer of the setting.

**w1 (Claim A), learner, failure on, start H:** in every seed (2 and 3 passengers) the loop
adds `others:on_agent_cell` by a direct blame and nothing else; no cell with two outcomes is
left at the end; the final set is the known answer.
**w2, learner, failure off, start H:** nothing is added in any seed.
**w3, start N2:** nothing is added in any run, learner and random logs, failure off and on.
**w4, start positive control:** `at(P,Location)` is added in every run, learner and random
logs; no wrong variable is added; the final set is the known answer.
**w5, random logs at cap 50, start H:** as w1 with failure on and as w2 with failure off.
**w6, no wrong variable:** no wrong variable is added in any of the 180 loops.

Each fails on one run that does not do so.

Reported per source, failure setting, start and passenger count, with the E1b value next to
each: step of the first addition; direct or tested; wrong variables added; cells with two
outcomes left at the end (any support and support two); final set equal to the answer; the
number of checks at which the loop waited, by reason; and the **delay**: the step of the
first addition in E1c minus that step in E1b, per seed, where both loops added something.

## 4a. The one cell that 2 passengers never back twice

Not a prediction. From the stored rows of the learner with failure on, 2 passengers: for the
cell "taxi on `l_7_0`, P at `l_0_0`, action `pickup`", every row of the rarer outcome per
seed, with its step, trajectory, instance and lifted values, and the number of rows and
trajectories of the other outcome. No reason is given unless the rows show it.

---

## 5. Results (added after the run; sections 1 to 4a above are unchanged)

**Domain type: deterministic** (checked in E1b step 0 on these rows). Every verdict comes from
the conflict rule. Of the 160 additions made, 158 are direct blames with support two and 2 are
marked "tested" (the test chose among several variables, on 53 and 52 rows).

**What was run.** `uv run python scripts/data_driven_e1c.py --what loop` (180 loops on the 80
stored logs of E1b; 20 s of wall time; git hash `7880252`) and `... --what cell` (3 s). No
environment data was collected. Tables: `loop.md`, `cell.md`; records: `loop.json`,
`cell.json`. Logs: `logs/`.

| Prediction | Result | Number |
|---|---|---|
| w1 (Claim A): learner, failure on, start H | held | 20/20 seeds: `others:on_agent_cell` by a direct blame with support two, nothing else, no cell with two outcomes left, final set = answer |
| w2: learner, failure off, start H | held | nothing added in 20/20 |
| w3: start N2 | held | nothing added in 80/80 loops |
| w4: start positive control | held | `at(P,Location)` added in 80/80; 0 wrong variables; final set = answer in 80/80 |
| w5: random logs at cap 50, start H | held | failure on 20/20 as w1; failure off nothing added in 20/20 |
| w6: no wrong variable in any loop | held | 0 in 180 loops (E1b: 4) |

### The loop against E1b (E1b values in brackets)

Mean over seeds; the delay is per seed, E1c minus E1b.

| source | failure | start | passengers | step of the first addition | delay in steps: mean (min-max) | additions direct / tested | wrong variables | final set = answer |
|---|---|---|---|---|---|---|---|---|
| learner | on | H | 2 | 23,200 [18,800] | 4,400 (0-11,000) | 10 / 0 [5 / 6] | 0 [1] | 10/10 [9/10] |
| learner | on | H | 3 | 23,600 [16,700] | 6,900 (0-14,000) | 10 / 0 [2 / 8] | 0 [0] | 10/10 [10/10] |
| learner | on | positive control | 2 | 8,900 [6,000] | 2,900 (1,000-5,000) | 20 / 0 [5 / 16] | 0 [1] | 10/10 [9/10] |
| learner | on | positive control | 3 | 13,000 [7,100] | 5,900 (1,000-14,000) | 20 / 0 [3 / 18] | 0 [1] | 10/10 [9/10] |
| learner | off | positive control | 2 | 10,100 [6,300] | 3,800 (0-8,000) | 9 / 1 [1 / 9] | 0 [0] | 10/10 [10/10] |
| learner | off | positive control | 3 | 16,500 [7,200] | 9,300 (3,000-17,000) | 9 / 1 [0 / 10] | 0 [0] | 10/10 [10/10] |
| random, cap 50 | on | H | 2 | 2,900 [2,700] | 200 (0-1,000) | 10 / 0 [8 / 2] | 0 [0] | 10/10 [10/10] |
| random, cap 50 | on | H | 3 | 3,300 [3,300] | 0 (0-0) | 10 / 0 [10 / 0] | 0 [0] | 10/10 [10/10] |
| random, cap 50 | on | positive control | 2 | 2,200 [2,000] | 200 (0-1,000) | 20 / 0 [15 / 5] | 0 [0] | 10/10 [10/10] |
| random, cap 50 | on | positive control | 3 | 3,000 [2,500] | 500 (0-2,000) | 20 / 0 [17 / 3] | 0 [0] | 10/10 [10/10] |
| random, cap 50 | off | positive control | 2 | 2,400 [2,200] | 200 (0-1,000) | 10 / 0 [8 / 2] | 0 [0] | 10/10 [10/10] |
| random, cap 50 | off | positive control | 3 | 3,100 [2,200] | 900 (0-2,000) | 10 / 0 [5 / 6] | 0 [1] | 10/10 [9/10] |

- From H with failure off and from N2, nothing is added in any loop, as in E1b.
- No cell with two outcomes is left at the end of any of the 180 loops, as in E1b.
- The loop waited at 445 checks in all: mostly because a direct blame had been seen once, and
  otherwise because the test would have run on fewer than 50 rows. It never waited because of
  a tie in G and never ended with "not explained".
- The two tested additions are both `at(P,Location)`, from the positive control with failure
  off (learner, 2 passengers, seed 7, step 12,000, 53 rows; 3 passengers, seed 6, step
  14,000, 52 rows). Both are right.
- Learner, failure on, from H, per seed: the delay is 0 in 7 of 20 seeds (those where E1b's
  blame was already direct) and 3,000 to 14,000 steps in the other 13. The latest first
  addition is at step 38,000 of 1,000,000 (`loop.md`, second table).

### Claim A, with the waiting loop

On the learner's log with failure on (20 runs): a conflict with support two in 20/20 (first at
7,517 to 26,394 steps with 2 passengers and 6,315 to 21,467 with 3); the blame is direct, with
support two, and is `others:on_agent_cell` in 20/20; nothing else is added; no cell with two
outcomes is left in 20/20; the final set is the known answer in 20/20. Controls: from N2
nothing is added (40/40 learner loops); from the positive control `at(P,Location)` is added
(40/40) and the final set is the known answer (40/40). Claim B is not touched by E1c and
stays not passed.

### The cell that 2 passengers never back twice (taxi on `l_7_0`, P at `l_0_0`, `pickup`)

Learner's log, failure on, 2 passengers, in-scope rows (`cell.md`):

| seed | rows in the cell | outcome "continues" (rows, trajectories) | outcome "fails" (rows, trajectories) |
|---|---|---|---|
| 0 | 28 | 28, 12 | 0 |
| 1 | 26 | 25, 15 | 1, 1 |
| 2 | 22 | 22, 15 | 0 |
| 3 | 35 | 34, 18 | 1, 1 |
| 4 | 39 | 38, 23 | 1, 1 |
| 5 | 31 | 30, 17 | 1, 1 |
| 6 | 32 | 31, 17 | 1, 1 |
| 7 | 24 | 23, 15 | 1, 1 |
| 8 | 34 | 33, 14 | 1, 1 |
| 9 | 31 | 30, 18 | 1, 1 |

Every row of the rarer outcome ("fails", reward -11.1):

| seed | step | trajectory | instance | `others:on_agent_cell` | `others:required`, `others:count` | `dest(P,Location)` |
|---|---|---|---|---|---|---|
| 1 | 6,031 | 6 | `pickup(p1)` | true | true, 1 | `l_7_0` |
| 3 | 19,386 | 19 | `pickup(p1)` | true | true, 1 | `l_7_0` |
| 4 | 15,224 | 15 | `pickup(p1)` | true | true, 1 | `l_0_7` |
| 5 | 3,667 | 4 | `pickup(p1)` | true | true, 1 | `l_7_0` |
| 6 | 14,573 | 15 | `pickup(p1)` | true | true, 1 | `l_7_0` |
| 7 | 9,081 | 9 | `pickup(p1)` | true | true, 1 | `l_7_5` |
| 8 | 40,900 | 48 | `pickup(p1)` | true | true, 1 | `l_0_7` |
| 9 | 7,784 | 8 | `pickup(p1)` | true | true, 1 | `l_0_7` |

What the rows show, and no more: the rarer outcome is the failing one (the other passenger
boards); it has exactly one row, in one trajectory, in 8 seeds and none in 2; all 8 rows
belong to the instance `pickup(p1)` and lie in the first 41,000 steps. The rows do not show
why this cell gets fewer such rows than the other 11.

### Not checked

- Whether the three changes each matter by themselves; they were applied together.
- Other thresholds than 50 rows, and other check spacings than 1,000 steps.
- The loop was run on stored rows after training; it did not change what the learner does.
- A loop on the table of all rows; a per-target loop; directed exploration; E5.
- Why the one cell is backed at most once (the rows give no reason), and why the rarer
  outcome is seen less with 2 passengers in general.
- Everything rests on 10 seeds per setting.

## 6. Changes after seeing data

None. E1c ran once.

## Correction (added with E1d)

The 80 logs with three starts each are **240 loops**, not 180. Every place above that says
"180 loops" should read 240; all 240 were run and are in the tables and records. No other
number changes: the wrong additions of E1b were 4 of 240, and E1c had none in 240.
