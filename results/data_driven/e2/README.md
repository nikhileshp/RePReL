# E2: reach. What does the learner's log reach, and what does more exploration cost?

**Domain type: deterministic** (Taxi, declared; checked on the raw ground rows of every new
log before anything else, section 6). Verdicts on cells come from the conflict rule; no
statistical test decides anything in E2.

Written before any E2 data existed. Sections 1 to 9 are not edited after the run; results
are added below them. Thresholds I chose and you confirmed are marked **[B]**.

What existed when this was written: the stored rows of E1b (`../e1b/raw`, seeds 0 to 9) and
of E1d (`../e1d/raw`, seeds 1000 to 1009), the answer key (`../e1/truth/truth.json`), and the
frozen loop. No E2 code and no E2 number existed. None of the three measures of part a had
been computed on any row.

## 1. Question

Claim B (reach). When can "the test passes" be trusted? E1 showed that with 2 passengers the
learner's own log backs only about half of the 12 known cells twice. E2 asks (a) how often
each hidden variable was really compared, (b) which variables were never compared and why,
and (c) what a larger share of random actions buys and what it costs.

## 2. Names and standing rules

- **Names.** The repository names are used everywhere: `at(taxi,Location)`, `in(P,taxi)`,
  `dest(P,Location)`, `delivered(P)`. Where the programme update says `taxi_at(L)` read
  `at(taxi,Location)`; `in_taxi(P)` is `in(P,taxi)`; `at_dest(P)` is `delivered(P)`.
- **New standing rule, from E2 on.** In every log, the rows of operator calls that started
  with the precondition false are dropped before anything is counted, and the number of
  dropped calls and rows is reported per setting. Earlier results (E0 to E1d) stay as they
  are. (The executor issue is in `../ISSUES.md`; it is not fixed.)
- "Variable", never "column". "Missing edge", never "blame". Nothing in code or in earlier
  files is renamed.
- No existing module is changed. The loop module is frozen and is not run in E2.
- E2 finds no missing edge, so the standing best-action measurement does not apply.

## 3. Settings

Taxi, `eight` layout, distinct pickup depots, operator `pickup(P)`, intrinsic reward (-0.1 a
step), terminal reward 11, alpha 0.1, 2 and 3 passengers, failure termination on and off:
four settings. Learner runs have 1,000,000 environment steps. Config:
`reprel/configs/taxi_reprel_dfoci.yaml` with the overrides of E1 (`config()` in
`scripts/data_driven_e1.py`).

**The learner as is already explores.** Its share of random actions falls in a straight line
from 0.75 to 0.01 over the first 2,000 training episodes and stays at 0.01. The three
settings of part c are named by their **floor**:

| floor | share of random actions in a training episode |
|---|---|
| 0.01 (the learner as is) | the schedule above, unchanged |
| 0.05 **[B]** | the larger of the schedule and 0.05 |
| 0.2 **[B]** | the larger of the schedule and 0.2 |

Only a schedule object is passed to the existing `train`. Read from the code, not yet run:

- The share is applied to **primitive actions inside the operator's policy**: the executor
  passes the episode's value to `agent.act(key, rng, epsilon)` of the running operator's
  learner (`reprel/execution/executor.py`, line 118), which picks a uniformly random primitive
  action with that probability (`reprel/agents/q_learning.py`, line 55). The plan and the
  choice of operator are not randomised.
- **Rows from random actions are logged like any other row.** The logger is called once per
  environment step after the action is taken, whatever chose it (`executor.py`, the
  `logger.log(...)` call in the inner loop). The row does not say whether its action was
  random.
- **Evaluation episodes are not written into the rows.** `evaluate` calls
  `runner.run_episode(rng, epsilon, learn=False)` with no logger
  (`reprel/execution/evaluation.py`, line 34); the hook only receives training episodes.
  Evaluation uses its own random stream (`seed + 10,007`, as in E1) and does not learn, so
  it does not change training. With the floor at 0.01 the training run is the same
  computation as an E1 run of that seed.

**Evaluation.** Every 10,000 steps **[B]** on 100 episodes **[B]** at a share of 0.01 (E1:
every 20,000 on 20), plus one before training.

**Random logs** (reference and control): episode cap 50, 100,000 steps, as in E1.

## 4. Seeds

- Part a and b: stored rows, seeds 0 to 9 (E1b) and 1000 to 1009 (E1d), reported apart.
- Part c: seeds **2000 to 2009**, used by no earlier experiment, for every floor (so the
  floors are compared on the same seeds; a run is identical across floors until the schedule
  first falls below the floor) and for the random logs. Training stream `seed`, evaluation
  stream `seed + 10,007`, random logs `[seed, passengers, cap]`, as in E1.

## 5. Measures

All on in-scope rows (the precondition of `pickup(P)` holds), after the dropping rule of
section 2. A cell is the values of the kept variables with the action. "Trajectory" is an
episode. Step counts: 10,000, 30,000, 100,000, 300,000 and 1,000,000 (rows with step number
below the count).

For a kept set K and a hidden variable X (a lifted variable outside K):

1. **Old coverage** (E0's definition, unchanged): the number of cells in which X takes at
   least two values with 5 or more rows each.
2. **Comparisons** (new): in each cell, the largest number of pairs of rows found greedily
   such that the two rows of a pair come from different trajectories, differ in X, and no
   trajectory is used in two pairs (the pairing of "support two"); summed over cells. The
   line at **300 [B]** applies to this number.
3. **Only-difference pairs** (new): as 2, but the two rows must agree in every other hidden
   variable. This is what a missing edge "found directly" needs.

Hidden variables: under H (kept: `at(taxi,Location)`, `at(P,Location)`, `in(P,taxi)`) they
are `dest(P,Location)`, `delivered(P)`, `others:required`, `others:on_agent_cell`,
`others:count`. Under N2 the kept set of the cell also has `others:on_agent_cell`, so four
are hidden. `others:in_taxi` is listed with both and marked as a control variable; it is not
one of the eight lifted variables.

**REACH** (part c, all four settings): the share of the 12 known cells (taxi on a depot
other than P's, action `pickup`) in which both values of `others:on_agent_cell` occur, each
with support two. My reading of "each with support two", so that it lines up with E1's
recall: the cell has at least two pairs of rows, one row with the value true and one with
false, from different trajectories, no trajectory used twice. That is measure 2 for this
variable in this cell being 2 or more.

**Recall** (failure on only, as in E1): the share of the 12 cells with two outcomes and
support two under H.

**REACH on the 4 all-rows cells** (failure off, all rows, reported apart, not in the gate):
the same with `others:in_taxi` in place of `others:on_agent_cell`.

**Success.** "Steps to 90%" of a run: the step count of the first evaluation with success
at or above 0.90 that stays at or above 0.90 for the next two evaluations **[B]**. A run
that never gets there counts as infinite. "Final success" is the last evaluation.
**Ratio** for a floor: median steps to 90% over the 10 seeds, divided by the median at floor
0.01, same setting; limit **1.2 [B]**. Bootstrap 95% interval from 10,000 resamples of the
seeds (the same seeds drawn for both floors); reported with whether it contains 1.2. If a
median is infinite the ratio is reported as infinite and fails the limit.

**Cost while learning** (not gated): mean environment return and success rate of the
training episodes, over the whole run and over its last third, per floor.

Every number over seeds: mean, bootstrap 95% interval, minimum to maximum.

## 6. Order of work

1. Determinism check on the raw ground rows of every new log (120 learner runs, 20 random
   logs): no (ground state, action) followed by two different outcomes. **If one is found,
   E2 stops there.**
2. One learner run is timed first. If the total would pass 2 hours of wall time, E2 stops
   and I ask.
3. Parts a and b from stored rows. Part c from new runs. One factor at a time: the floor is
   the only thing that differs between the arms of part c.
4. If REACH and recall disagree in any cell of any failure-on run, E2 stops and I report.

## 7. Predictions

One or more per part, each with a number. "Seeds" means the 10 seeds of one setting.

**Part a (stored learner rows; each of the 4 settings, E1b and E1d seeds apart: 8 groups)**

| id | prediction |
|---|---|
| a1 | Under H, comparisons of `dest(P,Location)` are at or above 300 by 30,000 steps in 10 of 10 seeds, in all 8 groups. |
| a2 | Under H, comparisons of `others:on_agent_cell` at 1,000,000 steps are at or above 300 in at least 9 of 10 seeds with 3 passengers (4 groups). |
| a3 | Under H, with 2 passengers, comparisons of `others:on_agent_cell` are below 300 at 100,000 steps in at least 9 of 10 seeds, and still below 300 at 1,000,000 steps in at least 6 of 10 seeds (4 groups). |
| a4 | Under H, only-difference pairs of `others:on_agent_cell` at 1,000,000 steps: at least 2 in 10 of 10 seeds in every group, and below 300 in 10 of 10 seeds with 2 passengers. |
| a5 | For every hidden variable and group, comparisons at 1,000,000 steps are at least the only-difference pairs (true by definition; a check of the code, not of the domain). |

**Part b**

| id | prediction |
|---|---|
| b1 | `delivered(P)` and the control variable `others:in_taxi` are constant in scope in all 80 learner logs: never tested, cause "constant in scope". |
| b2 | No hidden variable is "varying but not within any cell": every other hidden variable (`dest(P,Location)`, `others:required`, `others:on_agent_cell`, `others:count`) has comparisons above 0 at 1,000,000 steps in 10 of 10 seeds, in all 8 groups, under H. |
| b3 | Among in-scope states, the exact table varies no hidden variable that the 20 logs of a setting never vary. |

**Part c (new runs, seeds 2000 to 2009)**

| id | prediction |
|---|---|
| c1 | Control that must pass: random logs at cap 50 reach REACH 1.00 and (failure on) recall 1.00 at 100,000 steps in 10 of 10 seeds, 2 and 3 passengers. |
| c2 | Control that must fail: floor 0.01, 2 passengers, failure on: mean recall at 1,000,000 steps between 0.45 and 0.65, and at most 1 of 10 seeds reaches 0.8. |
| c3 | With failure on, REACH and recall agree in every cell of every run (60 runs). |
| c4 | Floor 0.01: mean REACH at 1,000,000 steps is below 0.8 for 2 passengers with failure off as well, and at least 0.95 for 3 passengers with failure on and off. |
| c5 | Floor 0.05, 2 passengers: mean REACH is higher than at floor 0.01 and still below 0.8, with failure on and off. |
| c6 | Floor 0.2: mean REACH at 1,000,000 steps is at least 0.8 in all four settings. |
| c7 | At 100,000 steps the mean REACH of the three floors differs by less than 0.15 in every setting (the schedule is still above the floors for most of that time). |
| c8 | Steps to 90%: the ratio to floor 0.01 is at most 1.2 for floor 0.05 and for floor 0.2, in all four settings. Final success is at least 0.95 (mean over seeds) at every floor. |
| c9 | Cost while learning: the mean return of the training episodes over the last third falls as the floor rises (0.01 above 0.05 above 0.2) in all four settings; the success rate of training episodes in the last third stays at or above 0.9 at floor 0.2. |
| c10 | Comparisons of `others:on_agent_cell` under H at 1,000,000 steps, 2 passengers: the mean rises with the floor (0.01 below 0.05 below 0.2), failure on and off. |
| c11 | The 4 all-rows cells, failure off, floor 0.01: mean REACH on `others:in_taxi` at least 0.9 for 2 and 3 passengers. |
| c12 | Gate (section 8): passed by floor 0.2 and by no other floor. |

How sure I am: c2, c3, a1, b1 rest on earlier tables. a2, a3, c5, c6 and c12 are estimates
from E1b's row counts per cell (about 1 to 2 rows per known cell in the last two thirds at
floor 0.01, and a rarer value in a small share of them); they can fail.

## 8. Gate and controls

**Gate.** There is a floor with REACH at 1,000,000 steps (whole log) at or above 0.8 (mean
over seeds) in **all four settings**, whose ratio of steps to 90% success is at most 1.2
**[B]** in all four settings. The gate table shows the value at 100,000 steps beside the
whole-log value. If no floor passes: the trade-off curve (REACH against the ratio and
against the cost while learning) is reported and E2 stops. The result decides which data
source E6 uses.

**Controls.** Must pass: c1 (random logs). Must fail: c2 (the learner as is, 2 passengers,
failure on, recall below 0.8 as in E1).

## 9. Fixed choices

- 10 seeds per setting; 1,000,000 steps; step counts and thresholds as above.
- Old coverage counts values with at least 5 rows (as before).
- Time limit: 2 hours of wall time for the whole experiment.
- Every log file is kept, also of failed or repeated attempts, renamed with a suffix.
- Changes to anything in sections 3 to 9 after this commit are listed, with the reason, in
  a section "Changes" below the results.

**Not checked by E2, known in advance:** floors other than the three; a share of random
actions that changes over time in another way; directed exploration; the environment
reward; `drop`; shared depots; four or more passengers; whether a floor changes what the
loop adds (the loop is not run); the stochastic rule.

## 10. Additions before the run

Added after your review of the predictions and before any E2 code was run or any E2 number
existed. Sections 1 to 9 above are unchanged.

1. **How the gate combines seeds.** As E1's gate did: for each of the four settings, the
   **mean of REACH over the 10 seeds** at 1,000,000 steps must be at or above 0.8. The number
   of seeds at or above 0.8 is reported beside it and does not decide the gate.
2. **The 4 all-rows cells, failure off.** Floor 0.01 has prediction c11 (mean REACH on
   `others:in_taxi` at least 0.9 for 2 and 3 passengers). For floors 0.05 and 0.2:
   **c13:** mean REACH on `others:in_taxi` at least 0.9 for 2 and 3 passengers at both
   floors. For the random logs on these 4 cells: **no prediction made.** These cells are
   reported apart and are not in the gate.
3. **Decisions 1 to 4 of my last message were accepted as written:** the reading of "each
   with support two" (section 5), the bootstrap of the ratio over seeds drawn for both
   floors, the cost while learning over the whole run and its last third, and seeds 2000 to
   2009 for every floor and for the random logs.
4. **Report layout.** The gate table shows the value at 100,000 steps next to the whole-log
   value. The cost-while-learning table comes directly after the gate table.
