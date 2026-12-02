# E1b: detection on the learner's log, and what is behind the missed cells

**Domain type: deterministic** (Taxi, `eight` layout, distinct pickup depots, 2 and 3
passengers, operator `pickup(P)`, intrinsic reward -0.1 per step, terminal reward 11). The
type is declared here and checked from the data in step 0 before any part runs.

Sections 1 to 6 were written and committed **before** any E1b step was run and are not edited
afterwards. Results are added in section 7; changes after seeing data in section 8. A part's
prediction is not adjusted after that part has run. Files of E1b say "variable" where earlier
files say "column".

## 1. Question

E1's gate measured reach and was not passed. E1b asks the other half separately.

- **Claim A (detection):** the learner's log gives at least one conflict with support two,
  the blame is correct, and adding the blamed variable removes the conflicts.
- **Claim B (reach):** the learner's log covers enough of the V* cells that "no conflict
  found" can be trusted. E1 measured it (not passed). E1b only describes what is behind it.

## 2. Which rule decides (fixed on review)

**Deterministic domain** (this experiment).

- *Wrong:* a cell (values of the kept variables K, action) with two outcomes, with support
  two. The outcome is the reward, the ending and the next value of the kept own variables.
  No statistical test decides this.
- *Blame, direct:* two rows of one cell with different outcomes differ in exactly one
  variable outside the target's parents (for a cell: outside K). A blame may fall on a kept
  variable in the per-target table.
- *Blame, tested:* when the conflicting rows differ in several variables, the record
  "jointly blamed" is kept and the independence test of E0b picks one variable: the one with
  the strongest dependence among those whose five p-values are all below 0.05. It is marked
  "tested". If no variable has all five below 0.05, the verdict is "not explained" and nothing
  is added.
- *Wrong, not explained by any listed variable:* rows that agree in every lifted variable
  and have different outcomes. No test decides it; the loop adds nothing for that cell and
  reports it.
- *Not refuted:* no conflict; coverage is reported per variable outside the parents. A
  variable with zero coverage is "untested", never "passed".
- G and p-values are still computed and are reported in a separate place. They change no
  verdict.

**Stochastic domain** (not used here): the independence test on all rows decides, as fixed in
E0b and E0c; a single pair of different outcomes means nothing; rows per group are given next
to every p-value and a test on groups with fewer than 5 rows is "untested".

In both: a result whose five p-values fall on both sides of 0.05 is "borderline" and triggers
no addition; a blame is acted on only with support two; every test has its own generator,
seeded per check; the report says which rule produced each verdict.

## 3. Data

The E1 logs were not stored as rows (E1 kept rows per cell and outcome for each third). So
they are collected again from the same seeds, and this time the coded rows are kept with
trajectory, step, instance and operator call:

- source (a): the 40 random logs of E1 (2 and 3 passengers, caps 50 and 1,000, seeds 0 to 9,
  100,000 steps, generator `default_rng([seed, passengers, cap])`), lifted for failure off
  and on;
- source (b): the 40 training runs of E1 (2 and 3 passengers, failure off and on, seeds 0 to
  9, 1,000,000 steps, same config and seeding).

No other environment data is collected. Part b uses E1's stored records. Part c uses the
existing exact solver (it sets state; it is an answer key).

**An operator call** is a run of consecutive steps of one operator instance inside one
episode. A replan that restarts the same instance at once counts as the same call.

## 4. Step 0, before part a (stop if either fails)

**S1, the rows are E1's rows.** For every rerun, the rows per cell and outcome of the
hand-written set are equal to E1's stored record: for source (b) the whole run and each third,
in-scope rows and all rows; for source (a) the whole log, failure off and on. *Fails* on one
log that differs; the difference is reported.

**S2, determinism check.** The raw, unlifted steps are grouped by full ground state and
action; the outcome is the next ground state, the environment's reward and its end-of-episode
flag. Source (b): every environment step of every operator. Source (a): every logged step.
*Prediction:* no group has two outcomes. *Fails* on one group; then the conflict rule is not
used and E1b stops.

## 5. Parts and predictions

Candidates: H is the hand-written set read from `taxi.yaml` (K = `at(taxi,Location)`,
`at(P,Location)`, `in(P,taxi)`). N is H with `others:on_agent_cell` as a parent of reward and
done (E1). **N2** is N with `at(taxi,Location)` added as a parent of
`next:at(P,Location)`. The positive control is H with `at(P,Location)` masked. The known
answer with failure on is H plus `others:on_agent_cell`; with failure off, in scope, it is H.

**Part a. N2, the corrected negative control.** The checks of N in E1, on the same logs
(source (a): 5 prefixes, both caps, failure off and on; source (b): whole run and each
third, in-scope rows).
*Prediction a:* no cell of N2 has two outcomes; the per-target check has no blame on an own
target; `dest(P,Location)` is in no blame. *Fails* on one.
*Prediction a-score* (failure on, in-scope rows, the six settings of E1's score table): the
full score of N2 is lower than that of H, of N and of the positive control (mean over seeds),
and N2 has 0 errors on reward and done.
Reported: cells with two outcomes; blames per target with rule and support; the score in
full and on reward and done only; G and p-values at the largest n, separately.

**Part b. Which cells the learner misses.** Source (b), failure on, from E1's records: for
each of the 12 V* cells, rows seen, rows of the rarer outcome, support, rows per third; mean
over seeds and the number of seeds with support two.
*Prediction b:* with 2 passengers the missed cells are not the same in every seed: no cell is
without support two in all 10 seeds. No reason for the difference between 2 and 3 passengers
is given unless the table shows it.

**Part c. Does the best action change?** The existing exact solver
(`reprel.verification.ground.solve_subtask`, value iteration, discount 0.99, called and not
changed) on every state in which the precondition of an instance holds and on what follows
until the subtask ends; best actions are those within its tolerance of 1e-6 of the best
value. For each of the 12 V* cells: the in-scope ground states the cell merges, over the
instances. 2 passengers, failure on and off; 3 passengers if it fits in the time limit.
Second table, failure off: the 4 cells of V*-all, over all reachable states of the cell.
*Prediction c1:* in each of the 12 cells, failure on and off, the set of best actions is the
same in all merged in-scope states, and `pickup`, the conflicting action, is a best action in
none of them.
*Prediction c2:* in each of the 4 cells of V*-all (failure off) the set of best actions is
not the same across the merged states: `pickup` is a best action where nobody rides and not
where another passenger rides.
Reported per cell: number of merged states, the sets of best actions, the loss of `pickup`
against the best action (smallest and largest), and the smallest gap between the best and
the next-best action, so that the effect of the tolerance is visible.

**Part d. `pickup(P)` on a delivered passenger.** Operator calls of `pickup(P)` that start
with P already delivered, and their rows; failure off and on, 2 and 3 passengers, source (b).
For source (a) the count is 0 by construction (a row exists only where the precondition
holds) and is given as such.
*Prediction d:* with failure on, no such call in any run. With failure off, no such call with
2 passengers and at least one in every run with 3 passengers.
Then, from reading the code only: can the existing RePReL training on `dynamic_abstraction`
make the same call.

**Part e. The loop on the learner's log (Claim A).** Cell-based, on K with the joint outcome;
no per-target loop. In-scope rows only. The log is fed in order and checked at every 1,000
environment steps from step 1,000, on all `pickup` rows seen so far. At a check: if a cell
has two outcomes with support two, the blame is found by the rule of section 2, the variable
is added to K, and the same step is checked again until no cell has a conflict with support
two; then feeding goes on. With several direct blames the one with the largest support is
added first (ties: by name). The loop may add the eight lifted variables only.
Runs: source (b), failure on and off, started from H; controls started from N2 and from the
positive control; and the same three starts on source (a) at cap 50.
*Prediction e1 (Claim A), source (b), failure on, start H:* in every seed the loop adds
`others:on_agent_cell` by a direct blame, adds nothing else, no cell has two outcomes at the
end of the log, and the final set is the known answer.
*Prediction e2, failure off, start H:* nothing is added in any seed.
*Prediction e3, start N2:* nothing is added in any run, failure off and on.
*Prediction e4, start positive control:* `at(P,Location)` is added in every run; the final
set is the known answer of the setting.
*Prediction e5, source (a), cap 50:* the same four statements hold.
Reported per seed: step of the first conflict with support two; what was blamed and whether
direct or tested; the set after each addition; conflicts left at the end (any support and
support two); whether the final set equals the known answer. Per-target blames of H are
given in a separate table and are not acted on.

**Part f. Table of all rows, post hoc.** Source (b), failure off: the table of all rows
without the rows of calls that started with the precondition false. **Post hoc: the rule was
decided after seeing E1's data.** Both tables are kept.
*Prediction f:* the removed calls are exactly the calls of part d. After the removal the
control N-out (H plus `others:in_taxi`) has no cell with two outcomes in any run, and H has
no cell with two outcomes outside the 4 cells of V*-all.
Reported: rows and calls removed; cells with two outcomes before and after.

## 6. Fixed numbers and what is not part of E1b

- 2 hours of wall time for step 0 and the parts. If it is not enough, E1b stops at the limit
  and reports what finished. One part at a time, in order; if a part fails in a way that
  makes a later part meaningless, E1b stops there.
- 10 seeds; mean, bootstrap 95% interval, min to max; 1000 permutations; 5 draws; level 0.05;
  coverage counts values with at least 5 rows.
- Not part of E1b: directed exploration, E5, a loop on the table of all rows, a per-target
  loop, the environment reward, shared depots, `drop`, any rerun of E1's analysis.
- Every log is kept, also of failed or repeated attempts.

---

## 7. Results (added after the runs; sections 1 to 6 above are unchanged)

**Domain type: deterministic, and the check agrees.** Every verdict below comes from the
conflict rule (a cell with two outcomes and support two is wrong); no test decided a verdict.
Where the loop used a test to choose which variable to blame, the blame is marked "tested".

**What was run** (this machine: `../e0c/README.md`, section 10; nothing stopped by the time
limit; total about 20 minutes of wall time):

| step | command | wall time |
|---|---|---|
| step 0 | `uv run python scripts/data_driven_e1b_rows.py --workers 11` (80 logs) | 519 s |
| part a | `uv run python scripts/data_driven_e1b.py --part a` | 96 s |
| part b | `... --part b` (E1's records only) | under 1 s |
| part c | `... --part c --workers 10` (exact solver, 10 instances) | 41 s |
| part d | `... --part d` | 13 s |
| part e | `... --part e` (180 loops on 80 logs) | 328 s |
| part f | `... --part f` | 162 s |

Step 0 started at git hash `be440d8`; `step0.json` says `3c25bb3`, because the hash is read at
the end and the loop module and the script of the parts were committed in between (that commit
does not touch the step-0 script or the modules it uses). The parts ran at `3c25bb3`. Tables
per part: `part_a.md` to `part_f.md`; records: `part_*.json`, `step0.json`. Stored rows:
`raw/` (1.3 GB, ignored in git), sha256 of every file in `raw.sha256`. All run logs are in
`logs/`; none was removed.

| Prediction | Result | Number |
|---|---|---|
| S1: the rows are E1's rows | held | 80 of 80 logs equal E1's records in 320 comparisons (rows per cell and outcome, first steps of every conflict) |
| S2: determinism | held | 0 groups with two outcomes; 44,000,853 raw steps, 5,326,169 (state, action) groups summed over the 80 logs |
| a: N2 has no cell with two outcomes, no blame on an own target, `dest(P)` in no blame | held | 0, 0 and 0 in 560 checks; the exact rule was used for all 2,800 own-target checks |
| a-score: N2 has the lowest full score and 0 errors on reward and done | held | all 6 settings, 10/10 seeds each; N2's score is 2.0 (0 errors, size 2) everywhere |
| b: with 2 passengers no cell lacks support two in all 10 seeds | **failed** | 1 of 12 cells has support two in 0/10 seeds (taxi on `l_7_0`, P at `l_0_0`) |
| c1: same best actions in every merged state; `pickup` never a best action | held | 12 of 12 cells, failure on and off, 2 and 3 passengers; `pickup` best in 0 states; it loses at least 0.18 |
| c2: in the 4 cells of V*-all the best actions differ; `pickup` is best exactly where nobody rides | held | 4 of 4 cells, 2 and 3 passengers |
| d: no call for a delivered P with failure on, none with 2 passengers, at least one in every 3-passenger run with failure off | held | 0/10, 0/10, 0/10 and 10/10 runs |
| e1 (Claim A): learner, failure on, start H: `others:on_agent_cell` added by a direct blame, nothing else, no conflict left, final set = answer | **failed in two parts** | added in 20/20 seeds and no conflict left in 20/20; but the blame was direct in 6 and tested in 14, and one seed added `others:required` first, so the final set equals the answer in 19/20 |
| e2: learner, failure off, start H: nothing added | held | 20/20 |
| e3: start N2: nothing added | held | 40/40 learner runs (and 40/40 random logs) |
| e4: start positive control: `at(P,Location)` added, final set = answer | **failed in one part** | `at(P,Location)` added in 40/40; final set = answer in 38/40 (one extra `others:required`, one extra `dest(P,Location)`) |
| e5: the same on random logs at cap 50 | **failed in one part** | start H: 20/20 add `others:on_agent_cell` only (18 direct, 2 tested), final = answer 20/20; N2 adds nothing; positive control: `at(P,Location)` added in 40/40, final = answer in 39/40 (one extra `others:on_agent_cell` with failure off) |
| f (post hoc): removed calls are the part-d calls; afterwards no conflict under N-out and none outside V*-all under H | held | 0 calls differ; N-out 31 cells before, 0 after; outside V*-all under H 7 before, 0 after |

### Part a. N2

| source | checks | cells with two outcomes | blames on own targets | blames with `dest(P)` |
|---|---|---|---|---|
| (a) | 400 | 0 | 0 | 0 |
| (b) | 160 | 0 | 0 | 0 |

Score, failure on (mean over seeds; full score / errors on reward and done):

| setting | H | N | N2 | positive control |
|---|---|---|---|---|
| (a), 2 passengers, cap 50 | 152.0 / 100.6 | 52.4 / 0 | 2.0 / 0 | 252.8 / 201.4 |
| (a), 2 passengers, cap 1,000 | 54.7 / 34.2 | 21.5 / 0 | 2.0 / 0 | 93.7 / 73.2 |
| (b), 2 passengers | 1,846.7 / 11.8 | 1,835.9 / 0 | 2.0 / 0 | 281.8 / 187.2 |
| (a), 3 passengers, cap 50 | 393.8 / 315.2 | 79.6 / 0 | 2.0 / 0 | 548.8 / 470.2 |
| (a), 3 passengers, cap 1,000 | 119.7 / 92.6 | 28.1 / 0 | 2.0 / 0 | 168.9 / 141.8 |
| (b), 3 passengers | 2,131.1 / 46.8 | 2,085.3 / 0 | 2.0 / 0 | 343.9 / 228.6 |

All numbers are from `part_a.md`. G and p-values of N2: no test applies ("n/a") for
any own target, because no group has two outcomes; they are listed in `part_a.md`.

### Part b. Which cells the learner misses (failure on)

Per cell, mean over seeds (full table with intervals and the pattern by seed: `part_b.md`):

| passengers | rows seen per cell | rows of the rarer outcome | cells with support two per seed | cells with support two in 10/10 seeds | in 0/10 seeds |
|---|---|---|---|---|---|
| 2 | 29 to 61 | 0.8 to 3.6 | 5 to 8 (mean 6.6) | 0 | 1 |
| 3 | 38 to 65 | 7.9 to 15.8 | 12 in every seed | 12 | 0 |

- With 2 passengers the cells without support two are not the same in every seed, except one:
  taxi on `l_7_0`, P at `l_0_0` has two outcomes in 8/10 seeds and support two in none (its
  rarer outcome has at most 1 row). The others have support two in 2 to 9 seeds.
- What the table shows about the difference: both passenger counts see about as many rows per
  cell (nearly all in the first third: 27 to 63 of them), but the rarer outcome has 1 to 4
  rows with 2 passengers and 8 to 16 with 3. Which outcome is the rarer one, and why it is
  seen less with 2 passengers, the table does not show.

### Part c. Does the best action change?

Solved: every state in which the precondition of an instance holds, and what follows until
the subtask ends: 8,580 states per instance with failure on and 11,220 with failure off (2
passengers, 2 instances); 93,720 and 162,360 (3 passengers, 3 instances). Nothing was left
unsolved. Values are for one subtask alone (what the planner does afterwards is not in them).

| cells | failure | merged states per cell (2 / 3 passengers) | same set of best actions | `pickup` a best action | loss of `pickup` | smallest gap, best to next-best |
|---|---|---|---|---|---|---|
| the 12 V* cells, in scope | on | 78 / 1,278 | yes, 12 of 12 | in 0 states | 0.18 to 20.58 | 0.18 |
| the 12 V* cells, in scope | off | 78 / 1,278 | yes, 12 of 12 | in 0 states | 0.18 to 3.86 | 0.18 |
| the 4 cells of V*-all, all reachable | off | 102 / 2,214 | no, 4 of 4 | in 78 / 1,278 states (exactly those with nobody riding) | 0 to 0.21 | 0.16 |

- In every V* cell one action is a best action in all merged states (largest loss 0.0000), so
  a learner that keeps one value per cell loses nothing there. The smallest gap between the
  best and the next-best action is 0.18, far above the tolerance of 1e-6: no verdict here
  depends on the tolerance.
- In the 4 cells of V*-all the best action is `pickup` when nobody rides and a move or
  `dropoff` when another passenger rides; playing `pickup` in the whole cell loses at most
  0.21.

### Part d. `pickup(P)` for a passenger already delivered (source (b))

| passengers | failure | runs with such a call | calls per run | rows per run | share of `pickup` rows | longest call |
|---|---|---|---|---|---|---|
| 2 | on, off | 0/10, 0/10 | 0 | 0 | 0 | |
| 3 | on | 0/10 | 0 | 0 | 0 | |
| 3 | off | 10/10 | 5.7 [4.3, 7.1] (1-10) | 3,090 [2,318, 3,950] (941-5,743) | 0.66% (0.21-1.23) | 950 rows |

Nearly all are in the first third (5.4 of 5.7). Every call that starts outside the scope is
such a call and the reverse (0 exceptions). Source (a): 0 by construction.

**From reading the code only** (`reprel/execution/executor.py`; its diff between
`dynamic_abstraction` and this branch is empty, so this is the code that training uses).
`RePReLExecutor.run_episode` skips a planned operator only when its termination condition
already holds (`op.is_terminated(state)`); it does not test the precondition before starting
it. The termination of `pickup(P)` is "P is in the taxi", which is false for a delivered
passenger. The plan is made once per episode and is made again only after a failed subtask
(which needs `fail_on_precondition_break`, off by default) or after `max_operator_steps`
(`null` in the Taxi configs). So with the default settings the existing training can make the
same call: if another passenger boards and is delivered while `pickup` of an earlier one is
running, the later `pickup` of that passenger starts with it delivered, cannot complete, and
runs until the episode's step limit. With 2 passengers the episode ends when the second
passenger is delivered, before such a call can start. Not run and not tested; no old
experiment was rerun.

### Part e. The loop on the log (in-scope rows, checked every 1,000 steps)

Learner's log, failure on, started from H (Claim A):

| passengers | first conflict with support two (step) | check that acted (step) | `others:on_agent_cell` added | by a direct blame / tested | something else added | cell with two outcomes left | final set = answer |
|---|---|---|---|---|---|---|---|
| 2 | 18,123 [14,454, 21,514] (7,517-26,394) | 18,800 (8,000-27,000) | 10/10 | 5 / 5 | 1 seed (`others:required`, tested, first) | 0/10 | 9/10 |
| 3 | 16,182 [12,967, 19,101] (6,315-21,467) | 16,700 (7,000-22,000) | 10/10 | 2 / 8 | 0 | 0/10 | 10/10 |

All starts (seeds in which the final set equals the known answer; additions in `part_e.md`):

| source | failure | start H | start N2 | start positive control |
|---|---|---|---|---|
| (b), 2 passengers | on | 9/10 | 10/10, nothing added | 9/10 |
| (b), 2 passengers | off | 10/10, nothing added | 10/10, nothing added | 10/10 |
| (b), 3 passengers | on | 10/10 | 10/10, nothing added | 9/10 |
| (b), 3 passengers | off | 10/10, nothing added | 10/10, nothing added | 10/10 |
| (a) cap 50, 2 passengers | on | 10/10 | 10/10, nothing added | 10/10 |
| (a) cap 50, 2 passengers | off | 10/10, nothing added | 10/10, nothing added | 10/10 |
| (a) cap 50, 3 passengers | on | 10/10 | 10/10, nothing added | 10/10 |
| (a) cap 50, 3 passengers | off | 10/10, nothing added | 10/10, nothing added | 9/10 |

- No cell with two outcomes is left at the end of any of the 180 loops.
- A blame is "tested" here when a cell had two outcomes with support two but no single
  variable was yet blamed directly with support two (the direct blame was seen once, or the
  conflicting rows differed in several variables). The test then chose.
- On random logs the first conflict with support two comes at step 1,939 (2 passengers) and
  2,907 (3); the blame is direct in 18 of 20 seeds.
- Per-target blames of H (not acted on) and G and p-values (apart): `part_e.md`. Under H,
  `others:on_agent_cell` is blamed alone for reward and done in 10/10 seeds of both sources
  with failure on, and `at(taxi,Location)` for `next:at(P,Location)` in every log (the gap in
  my reading of `taxi.yaml`).

### Part f. Table of all rows, failure off, POST HOC

**Post hoc: the rule was decided after seeing E1's data.** Both tables are kept.

| passengers | table | rows per run | cells of V*-all found under H (any / support two) | cells outside V*-all under H (all seeds) | cells with two outcomes under N-out (all seeds) |
|---|---|---|---|---|---|
| 2 | as in E1 | 421,781 | 4.0 / 3.9 | 0 | 0 |
| 2 | post hoc | 421,781 (nothing removed) | 4.0 / 3.9 | 0 | 0 |
| 3 | as in E1 | 463,679 | 4.0 / 4.0 | 7 | 31, in 10/10 runs |
| 3 | post hoc | 460,589 (3,090 rows, 5.7 calls removed per run) | 4.0 / 4.0 | 0 | 0, in 0/10 runs |

### Claim A and Claim B

**Claim A (detection): holds in part, on 20 learner runs with failure on.** The log gives a
conflict with support two in 20/20 seeds (first at about 18,100 and 16,200 steps), the right
variable `others:on_agent_cell` is added in 20/20 and no cell with two outcomes is left in
20/20; but the blame is direct in only 7 of the 20 additions of that variable and tested in
13, and in 1 seed a wrong variable (`others:required`) was added first, so the final set
equals the known answer in 19/20.

**Claim B (reach): not passed, as E1 recorded (0.55 against 0.8 for 2 passengers).** E1b adds
only a description: with 2 passengers 5 to 8 of the 12 cells have support two per seed, the
cells differ between seeds except one that never has it, and the rarer outcome of a cell has
1 to 4 rows against 8 to 16 with 3 passengers. Part c shows that in all 12 cells the best
action is the same for every merged state and the conflicting action is never a best one.

### Failed predictions and their likely cause

- **b, one cell never has support two (2 passengers).** Cause not tested. The table shows
  only that its rarer outcome was seen at most once per run.
- **e1, the blame was not always direct.** Cause, read from the records (not tested by
  another run): at the first check with a supported conflict, the pair of rows that differ
  only in `others:on_agent_cell` had been seen in fewer than two independent pairs of
  trajectories in 14 of 20 runs, while the cell as a whole already had support two through
  rows that also differ in other variables. The loop as I wrote it then lets the test choose
  instead of waiting. The test chose the right variable in 13 of the 14.
- **e1, e4, e5: a wrong variable was added in 4 of the 180 loops, each time by the test.**
  Read from the records:
  - learner, 2 passengers, failure on, seed 4 (starts H and positive control), step 14,000:
    one conflicting pair, jointly blaming `others:required`, `others:on_agent_cell` and
    `others:count`. The three have the same G (11.5, on 9 rows) and all reject; the tie was
    broken by name and `others:required` was taken. `others:on_agent_cell` was added later by
    a direct blame.
  - random log, 3 passengers, failure off, seed 8, start positive control, step 1,000:
    `at(P,Location)` and `others:on_agent_cell` tie (G 26.7, 21 rows); the name decided for
    the wrong one.
  - learner, 3 passengers, failure on, seed 5, start positive control, step 4,000:
    `dest(P,Location)` had the largest G (21.7 against 20.6 for `others:on_agent_cell`, on 20
    rows) while `at(P,Location)` did not reject.
  All four tests ran on 9 to 21 rows. Whether waiting for a direct blame with support two
  would have avoided all four was not run.

### Not checked

- The loop that waits for a direct blame with support two instead of letting the test choose.
- A tie rule other than "by name" for variables with the same G.
- In the per-target table a joint blame is kept as "jointly blamed", but the variable the
  test would pick is not written next to it; the pick is recorded only for the cell-based
  loop. G and p-values per target are in `part_a.md` and `part_e.md`.
- Why 2 passengers see the rarer outcome less often, and why one cell never has support two.
- The existing training on `dynamic_abstraction` was read, not run.
- Part c values one subtask alone; the whole task was not valued. The environment reward was
  not used.
- The loop on the table of all rows, a per-target loop, directed exploration, E5.
- Whether a rerun of step 0 gives the same bytes in `raw/` (it gave E1's counts).
- Everything rests on 10 seeds.

## 8. Changes after seeing data

- No prediction or threshold was changed.
- The rule "when a cell has support two and no direct blame has support two, the test
  chooses" was in the code of the loop before part e ran (commit `3c25bb3`), but section 2
  and section 5 above describe the tested blame only for rows that "differ in several
  variables". The code is wider than that text: it also lets the test choose when a direct
  blame was seen once. This is reported as it ran.

## Correction (added with E1d)

The 80 logs with three starts each are **240 loops**, not 180. Every place above that says
"180 loops" should read 240; all 240 were run and are in the tables and records. No other
number changes: the wrong additions of E1b were 4 of 240, and E1c had none in 240.
