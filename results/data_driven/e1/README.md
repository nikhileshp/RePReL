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

---

## 12. Results (added after the run; sections 1 to 11a above are unchanged)

**What was run.** `uv run python scripts/data_driven_e1.py --workers 11`: 40 random logs of
100,000 steps (source (a)), 40 training runs of 1,000,000 steps with 100 final episodes each
(source (b)), and the existing sampling verifier once per passenger count. 82 tasks, no task
error, wall time 1,621 s, not stopped by the time limit. The run started at git hash
`e9678b0`; `meta.json` says `87131d7`, because the hash is read when the run ends and the
summariser was committed in between (that commit adds only
`scripts/summarise_data_driven_e1.py`). Tables: `tables.md`
(`scripts/summarise_data_driven_e1.py`). One example per failed prediction: `examples.json`.
Raw records: `raw/` (78 MB, ignored in git), sha256 of every file in `raw.sha256`. This
machine: `../e0c/README.md`, section 10.

| Prediction | Result | Number |
|---|---|---|
| P1, source (a) finds the away case within 100,000 steps | held | a V* cell with support two in 10/10 seeds, for 2 and 3 passengers, at both caps |
| P2 early, source (b), first third alone, recall (support two) >= 0.8 | **failed for 2 passengers**, held for 3 | 2 passengers: 0.54 [0.50, 0.58] (0.42-0.67). 3 passengers: 1.00 in every seed |
| P2 rarely late | held | rows in V* cells, first against last third, summed over seeds: 4,876 against 78 (2 passengers), 5,898 against 128 (3) |
| P3, negative control N: no cell with two outcomes | held | 0 cells in 400 checks of source (a) and 160 of source (b) |
| P3, negative control N: no blame on an own target, `dest(P)` in no conflict | **failed** | 412 blames (source (a)) and 160 (source (b)), all on `next:at(P,Location)` and all with `at(taxi,Location)`; 4 of them joint with `dest(P,Location)` |
| P3, positive control, found within 10,000 steps at cap 50 | held | 10/10 seeds for 2 and for 3 passengers (within 1,000 steps: 2/10 and 1/10; within 3,000: 10/10 and 10/10) |
| P4, `dest(P)` under H never blamed alone with support two; coverage above 0 | held | 0 blamed alone in 560 checks; in a joint blame in 244; coverage for reward 1,173 to 1,320 at the largest n, above 0 in 120/120 |
| P5, H with failure off, in scope: no cell with two outcomes | held | 0 cells in 200 + 80 checks |
| P6, `in(P,taxi)` reported `untested (constant in scope)` | held | 560/560 checks |
| P7, positive control: `at(P,Location)` blamed alone with support two at 100,000 steps, cap 50 | held | 10/10 seeds for 2 and for 3 passengers |
| P8, score: N better than H | held | all 6 settings, 10/10 seeds each |
| P8, score: positive control worst | **failed on source (b)**, held on source (a) | source (b): 281.8 against 1,846.7 for H (2 passengers), 343.9 against 2,131.1 (3); 0/10 seeds |
| N-out, failure off, table of all rows: no cell with two outcomes | **failed for 3 passengers**, held for 2 | 3 passengers: 1 to 5 cells per run (31 over the 10 whole runs). 2 passengers: 0 |
| **Gate**: source (b), failure on, recall with support two at 1,000,000 steps >= 0.8 | **not passed for 2 passengers**, passed for 3 | 2 passengers: 0.55 [0.51, 0.59] (0.42-0.67), 0/10 seeds reach 0.8; with any support 0.85 [0.81, 0.89], 8/10 seeds. 3 passengers: 1.00, 10/10 |

### Main tables (all of them: `tables.md`)

**Recall of H, failure on** (mean over 10 seeds; V* = 12 cells; any support / support two):

| source | passengers | 10,000 steps | 30,000 | 100,000 | end of run |
|---|---|---|---|---|---|
| (a), cap 50 | 2 | 0.87 / 0.59 | 1.00 / 0.97 | 1.00 / 1.00 | |
| (a), cap 1,000 | 2 | 0.40 / 0.04 | 0.86 / 0.60 | 1.00 / 1.00 | |
| (a), cap 50 | 3 | 0.96 / 0.82 | 1.00 / 1.00 | 1.00 / 1.00 | |
| (a), cap 1,000 | 3 | 0.52 / 0.08 | 0.95 / 0.77 | 1.00 / 1.00 | |
| (b) | 2 | 0.19 / 0.01 | 0.57 / 0.19 | 0.85 / 0.53 | 0.85 / 0.55 |
| (b) | 3 | 0.29 / 0.01 | 0.84 / 0.38 | 1.00 / 1.00 | 1.00 / 1.00 |

No cell outside V* has two outcomes, in any log of either source.

**Steps to the first conflict in a V* cell** (mean; any support / support two): source (a),
cap 50: 759 / 1,940 (2 passengers), 1,037 / 2,908 (3); cap 1,000: 2,830 / 11,014 and
2,916 / 9,715. Source (b): 5,921 / 18,124 (2 passengers), 5,147 / 16,183 (3).

**Source (b) by third, failure on** (recall from the rows of that third alone, any / two;
rows in V* cells per seed): 2 passengers: 0.85 / 0.54 and 488 rows; 0.01 / 0.00 and 9;
0.00 / 0.00 and 8. 3 passengers: 1.00 / 1.00 and 590; 0.11 / 0.00 and 13; 0.13 / 0.01 and 13.

**Failure off, table of all rows, source (b)** (no threshold; cells of the 4 of V*-all found,
any / support two): 2 passengers: whole run 4.0 / 3.9 (all 4 with support two in 9/10 seeds);
thirds 4.0 / 3.9, 0.2 / 0.0, 0.1 / 0.0. 3 passengers: whole run 4.0 / 4.0 (10/10); thirds
4.0 / 4.0, 3.1 / 1.8, 1.2 / 0.6.

**Final policy (100 episodes at epsilon 0).** Failure on: it visits 0 of the 12 V* cells, in
every seed. Failure off: it visits all 4 cells of V*-all; these cells contain the correct
pickup (taxi on P's depot), so this says nothing about wrong steps. Every episode succeeds.

**Simulator counterexamples.** The verifier stored 7 counterexamples in 6 distinct cells
(2 passengers) and 4 in 4 cells (3 passengers); all are V* cells. The logs of source (a)
contain every one of those cells as a conflict (6 of 6 and 4 of 4, in every seed); source (b)
contains 5.3 of 6 (2 passengers) and 4 of 4 (3). The simulator blames `at(Q,Location)` (9 of
11), once with `dest(Q,Location)` and once `delivered(Q)` with `dest(Q,Location)`; the log
blames `others:on_agent_cell` for reward and done (Table 10).

**Rule and support of every blame:** Table 10. In-scope rows: the exact rule fired for every
own target of every candidate; the independence test fired only on the table of all rows
(Table 9, second part). Under H at the largest n, `others:on_agent_cell` is blamed alone for
reward and done in 10/10 seeds of every setting, with support 213 to 246 (source (a), cap 50,
2 passengers), 28 to 40 (cap 1,000), 8 to 16 (source (b), 2 passengers).

**Coverage per masked column:** Table 11. **Summary target of N** (function of its parents
in 0 of 10 runs; not certified): Table 12.

### The failed predictions

**Gate and P2 early, 2 passengers.** The learner's own data shows two outcomes in 10.2 of
the 12 V* cells on average and backs them with two independent pairs in 6.6. Nearly all of it
comes from the first third (488 rows in V* cells per seed, against 9 and 8 later); recall does
not grow after 100,000 steps. Example (`examples.json`, seed 2): 9 cells show two outcomes; in 4 of them the
rarer outcome is one row of one trajectory, so they have support one. With 3 passengers the same measure is 1.00.

**P3, negative control N, per-target part.** No cell of N has two outcomes, which is what the
answer key certifies. The blames are all on the target `next:at(P,Location)`: N is H with one
column added for reward and done, and H gives that target only itself as parent (my reading
of `taxi.yaml`, section 4, caveat). When P boards, its `at` value changes, and that depends
on the taxi's cell. I wrote the prediction "no blame on an own target" for a candidate that
keeps this gap; the failure is in the candidate I built, and the prediction stands as failed.
The same blames appear under H with failure off (206 in source (a), 80 in source (b); P5
counted cells only).

**P8, positive control worst, source (b).** Of H's 1,846 errors (2 passengers), 1,834 are on
`next:at(P,Location)`, the same gap: every successful pickup in a held-out episode is an
error for H and for N. The positive control has no such target (`at(P,Location)` is masked)
and so has fewer errors (281). On reward and done alone the order is as predicted: N 0, H 5.9,
positive control 93.6 errors per target (2 passengers); N 0, H 23.4, positive 114.3 (3).
H-json, which gives that target the taxi's cell as parent, has 11.8 and 46.8 errors.

**N-out, table of all rows, 3 passengers.** All 31 conflicting cells have one row in which P
is already delivered. With failure off the executor runs `pickup(P)` for a passenger that was
delivered earlier, out of plan order; the operator's end is "P is in the taxi", which is
false, so it starts although its precondition does not hold. The exact check starts only
from states where the precondition holds, so these states are not in its reachable set. **For
this table the log and the answer key do not use the same set of states.** Under H the same
states add 7 conflicting cells outside V*-all (3 passengers, first third). With 2 passengers
no such row made a cell conflict. The per-target blames of N-out (`others:in_taxi` for the
next values of `at(P,Location)` and `in(P,taxi)`) come from adding the column to reward and
done only.

### H against H-json

Cells with two outcomes and their first steps are the same in 560 of 560 checks. The blames
differ on one target only: under H, `next:at(P,Location)` blames `at(taxi,Location)` (alone
in 556 checks, jointly in 16); under H-json there is no such blame. The score differs for the
same reason.

### Not checked

- Why 2 passengers give less recall than 3 in source (b). The planner serving passengers in
  index order was named as a risk; it was not tested.
- How many rows of the table of all rows have P already delivered, and whether the 4 cells of
  V*-all with 3 passengers are found by riding passengers alone. In every run each of the 4
  cells has rows with and without a rider.
- A negative control whose per-target parents are complete (N with the taxi's cell as parent
  of `next:at(P,Location)`). Not run.
- The independence test and the loop on Taxi against a known answer; they fired only on the
  table of all rows, where the answer key does not cover every state.
- The score at other prefixes; the environment reward; shared depots; `drop`.
- Recall, thirds and controls rest on 10 seeds. Values at prefixes of one seed are not
  independent.
- Whether a rerun gives the same raw bytes.

### The decision the gate implies

The gate is not passed for 2 passengers (0.55 against 0.8, with support two). By the rule
fixed in the programme, **directed exploration is required before E5**. For 3 passengers the
gate is passed. Random actions from `reset` reach recall 1.00 with support two within
100,000 steps in every setting.

## 13. Changes to thresholds or measures after seeing data

- No threshold was changed.
- The verdict of P3 (negative control N) is given in two parts, cells and per-target blames,
  because one held and the other failed; the prediction in section 7 has both in one sentence.
- The breakdown of the score's errors by target, the count of N-out conflicts with P already
  delivered, and the table of blames per control were added after seeing the data, to explain
  the failed predictions. They are not predictions.

## 14. Verdict on review (recorded after E1 was accepted; no number above is changed)

- **Domain type: deterministic.** E1 took this on trust; no determinism check was run in E1.
  E1b runs it on the same logs, collected again (`../e1b/README.md`).
- **Gate: not passed.** The gate was written without "per passenger count", so one failure
  decides: 2 passengers reach 0.55 with support two against 0.8. The gate is not reworded.
  Directed exploration and E5 are not started.
- **Two claims, reported separately from now on.** The gate carried two claims.
  *Claim A (detection):* the learner's log gives at least one conflict with support two, the
  blame is correct, and adding the blamed variable removes the conflicts.
  *Claim B (reach):* the learner's log covers enough of the V* cells that "no conflict found"
  can be trusted.
  E1's gate measured Claim B, and it stays "not passed". E1b measures Claim A and looks at
  what is behind Claim B. No E1 number is relabelled.
- **Where E1 differs from the rule fixed for E1b** (E1 is not rerun under it): on the
  failure-off table of all rows E1 let the independence test and the loop decide where rows
  equal in every lifted variable had different outcomes; joint blames were not resolved by a
  test; G and p-values were not computed under the exact rule.
- **Open points answered on review.** The negative control is rerun with the taxi's cell as a
  parent of `next:at(P,Location)`, as N2; N's result stays as recorded. The table of all rows
  is rebuilt without the rows of operator calls that started with the precondition false, and
  that table is labelled post hoc. Both are in E1b.
- From E1b on, files say "variable" where this file says "column".
