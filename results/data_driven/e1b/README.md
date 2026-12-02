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
