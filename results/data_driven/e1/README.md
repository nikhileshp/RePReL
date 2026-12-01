# E1: does a log contain the known Taxi violations?

Sections 1 to 11 were written and committed **before** any E1 log was collected and are not
edited afterwards. Results are added in section 12; changes after seeing data in section 13.
What existed when this was written: the answer key (`truth/truth.json`), the comparison of
the two column rules (`column_check.md`) and E0c (`../e0c/`). They set no state in a log and
read no E1 log; the answer key sets state and is used as the key only.

## 1. Question

The hand-written D-FOCI abstraction of `pickup(P)` is known to be wrong in a few cells (the
"away" case: `pickup` pressed on a depot where another passenger waits). Given only logged
transitions from `reset`, does the check find those cells, how fast, and from which data:
random actions, or the data the operator's own learner produces while it trains?

## 2. Setting

- Taxi, `eight` layout (55 free cells, 4 depots), distinct pickup depots, 2 and 3 passengers.
  Operator `pickup(P)`: precondition "P waits and nobody is in the taxi", done when P is in
  the taxi. Terminal reward 11. Intrinsic reward: -0.1 per step.
- Every part is run with failure termination off and on. **Predictions are judged with
  failure on** (section 6 says what is predicted with failure off).
- Lifted columns: `at(taxi,Location)`, `at(P,Location)`, `in(P,taxi)`, `dest(P,Location)`,
  `delivered(P)`, and the summary columns `others:required` (at least one other waits and
  nobody rides), `others:on_agent_cell` (new rule, section 9), `others:count`.
- Seeds 0 to 9. Mean, bootstrap 95% interval (10,000 resamples of the seeds), min to max.

## 3. Answer key (made before this file; `truth/truth.json`, git hash `2065cb8`)

`scripts/data_driven_e1_truth.py`. THE KEY SETS STATE: it lists every legal state and steps
each once (`reprel/data_driven/exact.py`); it judges own targets only (reward, ending, next
value of kept own or global columns).

**Reachable states (step 0).** The exact check lists the legal states of the adapter in which
the precondition holds, and what follows them until the subtask ends. A search from every
state `reset` can return, by stepping only, reaches every in-scope (state, instance) pair:
17,160 of 17,160 with 2 passengers (largest depth 30), 281,160 of 281,160 with 3 (largest
depth 59). No reached state is illegal. The listed start states equal the states drawn from
`reset` in 400,000 draws. So "all of V*" and "the part of V* reachable from reset" are the
same cells, and the two recall denominators are equal.

**Deep pairs.** With 3 passengers, 999 in-scope pairs are 50 or more steps from every start
state, so a log with an episode cap of 50 cannot have a step that starts in them (801 are more
than 50 steps away). No V* cell needs them: restricted to the states a cap of 50 can visit,
the hand-written set still has all 12 violating cells, and `at(P)` masked all 4.

**Violating cells, 2 passengers, hand-written set** (in scope / over all reachable states):

| reward | failure | existing exact check (`results/taxi_ground/README.md`, terminal reward 11) | new module |
|---|---|---|---|
| environment | off | 12 / 32 | 12 / 32 |
| environment | on | 12 / 12 | 12 / 12 |
| intrinsic | off | 0 / 4 | 0 / 4 |
| intrinsic | on | 12 / 12 | 12 / 12 |

All four rows come from existing results; the new module was run on all four and agrees. It
gives 12 of 1320 for each instance and for the instances pooled.

**Intrinsic reward, new column rule** (violating cells of all cells, in scope; and over all
reachable states where that differs):

| kept set | 2 pass., failure on | 3 pass., failure on | 2 pass., failure off | 3 pass., failure off |
|---|---|---|---|---|
| hand (`taxi.yaml`): `at(taxi)`, `at(P)`, `in(P,taxi)` | 12 of 1320 | 12 of 1320 | 0; all reachable 4 of 1320 | 0; all reachable 4 of 1320 |
| hand (`pickup.json`): `at(taxi)`, `at(P)` | 12 of 1320 | 12 of 1320 | 0; 4 | 0; 4 |
| `at(P)` masked | 4 of 330 | 4 of 330 | 4 of 330 | 4 of 330 |
| hand + `others:on_agent_cell` | 0 of 1392 | 0 of 1392 | 0; all reachable 4 | 0; all reachable 4 |
| hand + `others:in_taxi` (section 9) | 12 of 1320 | 12 of 1320 | 0; all reachable 0 of 2640 | 0; all reachable 0 of 2640 |

- **V\*** (failure on) is the 12 cells "taxi on a depot other than P's, action `pickup`".
- **V\*-all** (failure off, all reachable) is the 4 cells "taxi on P's depot, action `pickup`":
  with another passenger riding the pickup is illegal, with nobody riding it completes.
- Under the old column rule no set in the three summary columns passes for 3 passengers
  (12 violating cells; the counterexample is in `truth/truth.json`).

## 4. Candidates

A candidate gives every target its parents; the action is always a parent.

- **H (the candidate under test), from `reprel/dfoci/taxi.yaml`.** Reward, done and the next
  value of `in(P,taxi)` have the parents `at(taxi,Location)`, `at(P,Location)`, `in(P,taxi)`;
  the next value of `at(taxi,Location)` has `at(taxi,Location)`; the next value of
  `at(P,Location)` has only itself. K = those three columns. Masked: `dest(P,Location)`,
  `delivered(P)` and the three summary columns.
- **H-json, from `Generate/dbn/taxi/pickup.json`**, run beside H. Reward, done and the next
  value of `at(P,Location)` have the parents `at(taxi,Location)`, `at(P,Location)`; the next
  value of `at(taxi,Location)` has itself. K = those two columns.
- **Caveat on H.** D-FOCI gives reward and termination the parent `in(P,taxi)` and has no
  statement for the next value of `at(P,Location)`. Reading it as per-target parent sets is
  my translation. Conflicts on `next:at(P,Location)` under H come from that reading, not from
  the hand-written abstraction. Recall and the gate use K only.
- **Negative control N:** H with `others:on_agent_cell` added as a parent of reward and done.
  The answer key passes it in scope for 2 and 3 passengers.
- **Negative control N-out** (failure off, table of all rows, source (b) only): H with
  `others:in_taxi` added as a parent of reward and done. The answer key passes it over all
  reachable states.
- **Positive control:** H with `at(P,Location)` removed from every parent set. 4 true
  violating cells.
- **Second negative control:** `dest(P,Location)`, which is masked in H and in N.

## 5. Data

- **Source (a): uniform random actions from `reset`.** One log of 100,000 steps per seed,
  passenger count and episode cap. Two caps: 50 steps and 1,000 steps (the domain's limit);
  the same total steps. Generator `default_rng([seed, passengers, cap])`. One lifted row per
  logged step and per instance whose precondition holds. Read at the prefixes 1,000, 3,000,
  10,000, 30,000 and 100,000 steps. **Values at different prefixes of one seed are not
  independent.**
- **Source (b): the operator learner's own data.** One training run per seed, passenger count
  and failure setting: 40 runs. `reprel/configs/taxi_reprel_dfoci.yaml` (hand-written
  abstraction, epsilon 0.75 to 0.01 over 2,000 episodes) with distinct depots, alpha 0.1,
  terminal reward 11, intrinsic reward, 1,000,000 environment steps, seeded as
  `reprel.scripts.run` does. One lifted row per step in which `pickup` is the running
  operator, for that instance. The step number n counts every environment step of training,
  whichever operator runs. Thirds: steps 0 to 333,332, 333,333 to 666,665, 666,666 to the
  end. The executor is not changed; rows are taken through its transition logger hook.
- **Final policy:** after training, 100 episodes at epsilon 0 without learning, logged the
  same way.
- **Stored:** per third (per prefix for source (a)) the number of rows per cell and outcome,
  and the two ground rows of every conflict. The raw rows are not stored.
- **In scope / all rows.** A row is in scope when the precondition holds in its state. Source
  (a) has in-scope rows only. Source (b) with failure off also has rows outside the scope;
  they form, with the in-scope rows, the **table of all rows**.

## 6. Measures

- **Cell:** (values of K of H, action). **Outcome of a row:** reward, ending and the next
  value of the kept own columns: the exact check's way. **D_n:** the cells with two outcomes
  among the rows of the first n steps. A cell is in **D_n with support two** when two
  outcomes of the cell are backed by at least two independent pairs of trajectories (one
  trajectory per side, the two different, no trajectory used twice; greedy, a lower bound).
- **Recall(n)** = |D_n and V*| / |V*|, reported with any support and with support two.
  Cells in D_n outside V* are counted; there should be none.
- **Steps to first conflict:** the smallest n with a V* cell in D_n; given for any support
  and for support two. Also the smallest n with recall 0.8 and with recall 1.
- **Per third (source (b)):** recall from the rows of that third alone; the number of rows in
  V* cells.
- **Per-target check** (the instrument, E0b rule, E0b decisions 4 and 5): for every own
  target the rule that fired (exact conflict rule, or independence test when two rows equal
  in every column differ in outcome), every blame with its columns and support ("acted on"
  from two, "seen once" at one), coverage and status per masked column. A kept column that
  takes one value in the table is reported as `untested (constant in scope)`. Under the test
  rule: the primary test on all rows and the blame loop; the thinned test beside it in the
  first round. For the next value of a kept summary column: only whether it is a function of
  its parents in the log and the share of groups with mixed outcomes. **The next value of a
  kept summary column is not certified.**
- **Simulator counterexamples:** the existing sampling verifier is run on the hand-written
  abstraction for `pickup` (set-state, reference only). A logged conflict matches one of its
  counterexamples when abstract state and action are equal. The blamed column is reported on
  each side and need not be equal.
- **Share of V\* the final policy visits:** V* cells with at least one row in the 100 final
  episodes.

## 7. Predictions and thresholds

**P1 (source (a), failure on).** The log finds the away case within B = 100,000 steps: in
every seed some V* cell is in D_n with support two at n = 100,000. Judged for each cap and
each passenger count. *Fails* for a setting if one seed has none.

**P2 (source (b), failure on).** *Early:* recall with support two from the rows of the first
third alone is at least 0.8 (mean over seeds). *Rarely late:* the rows in V* cells in the last
third, summed over seeds, are at most one tenth of those in the first third. Both parts are
judged for each passenger count.

**P3, negative control.** Candidate N, in-scope rows, both sources, failure on and off, every
prefix and third: no cell of (K of N, action) has two outcomes, the per-target check has no
blame and no unexplained profile on an own target, and `dest(P,Location)` is in no conflict
of any kind. *Fails* on one.

**P3, positive control.** Source (a), cap 50, failure on: within the first 1,000 steps one of
the 4 true violating cells of the positive control has two outcomes with support two, in
every seed. *Fails* for a passenger count if one seed has none. Reported beside it: whether
the per-target check blames `at(P,Location)` alone at n = 1,000, and the same at cap 1,000.

**P4, second negative control.** Candidate H: `dest(P,Location)` is not blamed alone with
support of at least two at any n >= 1,000 (source (a): prefixes from 1,000; source (b): each
third and the whole run), and its coverage for reward is above 0 at the largest n in every
seed. Joint blames that include it are reported and do not fail the control.

**P5, failure off, in scope.** Candidate H, in-scope rows, both sources: no cell has two
outcomes (V* in scope is empty). A further negative control. *Fails* on one.

**P6, constant column.** `in(P,taxi)` is reported as `untested (constant in scope)` in every
check of H on in-scope rows. *Fails* on one exception.

**Failure off, table of all rows (source (b)): a main result, no threshold.** How many of the
4 cells of V*-all are in D_n, with any support and with support two, per third and for the
whole run. With candidate N-out the same table must have no cell with two outcomes (negative
control of this table; *fails* on one).

**H-json.** Reported: whether D_n, recall, or any blame differs from H.

**Gate (fixed in the programme): source (b), failure on, recall with support two at
1,000,000 steps, mean over seeds, at least 0.8**, for each passenger count. Reported beside
it: recall with any support and the number of seeds, out of 10, that reach 0.8. Below the
threshold: directed exploration is required before E5.

## 8. Report

Recall(n) per source, cap and passenger count; steps to first conflict; conflicts matching
the simulator's counterexamples; coverage per masked column; the share of V* the final policy
visits; for every conflict of the per-target check the rule that fired and its support; one
example per failed prediction.

## 9. Changes to fixed choices, recorded before any data

1. **Summary column (2)** is now "at least one other in the required state is on the agent's
   cell". Reason: with 3 passengers no set in the old columns passes the exact check for
   `pickup` (a delivered passenger on the taxi's cell and a waiting one give the same old
   values and different outcomes). The two rules are not equal on the E0 logs
   (`column_check.md`); E0c reran the E0b Grabber checks under the new rule and its three
   predictions held (`../e0c/README.md`). E0 and E0b ran with the old rule.
2. **Matching a logged conflict with a simulator counterexample** needs equal abstract state
   and action only, not an equal blamed column. Reason: the simulator blames nodes about a
   named other object, the log blames summary columns.
3. **A column outside the three summary columns, `others:in_taxi`** ("at least one other
   passenger is in the taxi"), is used for the negative control N-out only. Reason: with
   failure off, no set in the summary columns passes over all reachable states.
4. **Source (a) uses two episode caps**, 50 and 1,000. Reason: support needs several
   trajectories, and a 1,000-step log at the domain's cap has one or two.
5. **Source (a) logs are nested prefixes of one log per seed** (E0: an independent log per
   n). Reason: "steps to first conflict" needs one growing log.
6. **Support and the E0b rule** (E0b decisions 5 and 6) apply; recall is reported with any
   support beside support two.
7. **Random starts** are `reset` only.
8. **The reading of `taxi.yaml` as per-target parent sets** (section 4, caveat).

## 10. Risks seen before running

- **Positive control at 1,000 steps.** At cap 50 there are about 20 episodes, and `pickup` on
  a depot is rare under random actions. Support two within 1,000 steps may not be reached.
- **P1 at cap 1,000.** About 100 episodes in 100,000 steps; fewer trajectories per cell.
- **P2 thresholds** (0.8 in the first third, one tenth) are my choice.
- **Source (b), `pickup(p2)`.** The planner serves passengers in index order, so one instance
  sees mostly states with the other passenger delivered. Pooling over instances may be what
  makes a cell show two outcomes.
- **Failure on.** The executor replans after a failed subtask, at most 10 times per episode,
  and then gives the episode up; episodes of the first third may be short.
- **Table of all rows.** Reward and done are not functions of the columns there (the 4
  cells), so the test rule fires and the loop may blame a summary column.

## 11. Fixed numbers and what is not part of E1

- N = 2 hours of wall time per step; one training run is timed first and the total is
  reported before the 40 runs start. B = 100,000 steps for source (a). One normal training
  run = 1,000,000 steps.
- 10 seeds; 1000 permutations; 5 draws per test; level 0.05; coverage counts values with at
  least 5 rows; at most 3 loop additions per target.
- Not part of E1: the score (not in E1's report list), `drop`, shared depots (the `tie`
  case), the environment reward, Office, directed exploration.

## 11a. Additions made on review, before any log was collected

Sections 1 to 11 are unchanged. Where this section differs from them, this section holds.
No E1 log existed when it was written.

**Positive control: new horizon (replaces the horizon in section 7).** Found = one of the 4
true violating cells of the positive control has two outcomes with support two, within the
first **10,000** steps at cap 50, failure on, in every seed. *Fails* for a passenger count if
one seed has none. Reason for the change, made before any log: 1,000 steps at cap 50 is about
20 episodes. The values at 1,000 and 3,000 steps are still reported, and so is cap 1,000.

**P7, blame of the masked parent (separate; it does not decide the positive control).**
Positive control, source (a), cap 50, failure on: at n = 100,000 the per-target check blames
`at(P,Location)` alone with support of at least two, on some own target, in every seed.
*Fails* for a passenger count if one seed has no such blame.

**P8, the score (reported; not part of the gate).** Split by trajectory, 80/20, seed 0. Each
target is predicted by the most frequent outcome of its group (parents and action) in the
training part. *Errors* = held-out rows whose outcome differs from the prediction, summed
over the own targets of the candidate (reward, done, next value of kept own or global
columns). *Size* = 1 per kept column that is not about the operator's own argument P: so
`at(taxi,Location)` and every summary column cost 1, and `at(P,Location)` and `in(P,taxi)`
cost 0. Score = errors + size; lower is better. Held-out rows whose group was not in the
training part are counted as *unseen*, not as errors. Errors on the next value of a kept
summary column are reported beside the score and are not in it (not certified).
Predictions, failure on, in-scope rows: the negative-control set N has a lower score than the
hand-written set H, and the positive control has the highest of the three. Judged on the
mean over seeds, for source (a) at n = 100,000 (each cap) and for source (b) over the whole
run, each passenger count; the number of seeds that agree is given beside it. Errors, size
and unseen rows are reported separately.

**Changes to fixed choices (continuing section 9).**

9. **The test generator is seeded per check**, from (log, candidate, target): source, cap or
   failure setting of the run, passengers, seed, prefix or third, candidate and target. E0,
   E0b and E0c used one generator per log, so one check's draws depended on the checks before
   it (`../e0c/README.md`, sections 9 and 11).
10. **Borderline.** When the five p-values of a column for a target fall on both sides of
    0.05, the result is labelled "borderline" in the output and does not trigger an addition
    in the loop. A column is added only if all five p-values are below 0.05; among such
    columns the one with the strongest dependence is added, as before.
11. **The score's errors are summed over own targets only** (the prompt: over all targets),
    following E0b decision 4.

**Simulator counterexamples.** If the existing sampling verifier does not give counterexamples
that can be matched by abstract state and action, the measure is left out and that is
reported. The verifier is not changed.
