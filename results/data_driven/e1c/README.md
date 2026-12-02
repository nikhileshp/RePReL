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
