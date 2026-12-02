# Data-driven check of operator abstractions: summary up to E1d

The programme is paused after E1d. This file repeats numbers from the READMEs of the
experiments and adds none. Each experiment has its question, predictions and thresholds in
`eK/README.md`, written before its run. Where an earlier file says "column" read "variable",
and where it says "blame" read "missing edge".

Domain type: E0 to E0c use toy domains (Switches and Grabber deterministic, Noisy
stochastic). E1 to E1d use Taxi `pickup(P)`, declared deterministic and checked from the data
in E1b and E1d (0 (ground state, action) groups with two outcomes).

## 1. Experiments

| experiment | question | result | number | commit |
|---|---|---|---|---|
| E0 | Does the check give the right answer on toy domains where the answer is known? | 7 of 10 predictions held; P2 failed for one variable; P6 failed; one cell of P3 on Noisy above 5% | 0 conflicts on own targets in 300 checks of the true parents; 9 of 10 removed parents found in 10 of 10 runs at n = 10,000; 3,834 wrong conflicts on summary targets | `18ee843` |
| E0b | Do three changes remove E0's defects, and is the test on all rows sound? | Q1 to Q5 and the main part of Q6 held; the fallback test and the order by association at n = 3,000 failed | false-alarm rate of the all-rows test 0.011 to 0.048; it finds the removed parent in 7 of 10 runs at n = 100 (thinned test: 0 of 10) | `b3ae696` |
| E0c | Do the E0b Grabber results hold under the new rule for `others:on_agent_cell`? | R1 to R3 held | distinct `get`: 600 checks identical; `put`: the variable is untested in 400 of 400; shared `get`: unexplained conflicts in 10 of 10 runs, 0 missing edges reported | `bec0732` |
| E1 | Does a log contain the known Taxi violations of `pickup`? | random logs: yes; learner's log: gate not passed (one failure decides) | random logs reach recall 1.00 with support two within 100,000 steps; learner, 2 passengers 0.55 against 0.8, 3 passengers 1.00 | `ca7b33b` |
| E1b | Is the detection right on the learner's log (Claim A), and what is behind the missed cells? | determinism holds; N2 clean; best action the same inside every V* cell; loop right in 20 of 20 but 4 wrong additions in 240 loops | 0 of 5,326,169 groups with two outcomes; N2: 0 cells and 0 missing edges in 560 checks; final set = answer in 19 of 20 learner runs | `db53bad` |
| E1c | Do three changes to the loop remove the wrong additions, and what do they cost? | all six predictions held | 0 wrong variables in 240 loops (E1b: 4); delay of the first addition 0 to 14,000 steps on the learner's log | `a51d022` |
| E1d | Do E1c's predictions hold on seeds no experiment used? | five of six held; w1 failed in one part in 1 of 20 seeds; Claim A holds | 0 wrong variables in 240 loops; the right variable added in 20 of 20, 19 found directly and 1 by test on 58 rows | `a5a7d77` |

**Claim A (detection):** holds on seeds 0 to 9 (E1c: 20 of 20 found directly) and on seeds
1000 to 1009 (E1d: 19 found directly, 1 by test on 58 rows). In all 40 learner runs with
failure on, `others:on_agent_cell` is added, nothing else is added, no cell with two outcomes
is left and the final set is the known answer.

**Claim B (reach):** not passed. E1's gate measured it: the learner's log gives recall 0.55
with support two for 2 passengers against a threshold of 0.8 (1.00 for 3 passengers).
Directed exploration and E5 were not started.

Also recorded: `ISSUES.md` (the executor can start `pickup(P)` for a passenger that is
already delivered; not fixed).

## 2. The frozen loop rules, in plain words

The loop was frozen after E1c and run unchanged in E1d (`run_waiting_loop` in
`reprel/data_driven/loop.py`).

1. **What is looked at.** The rows of one operator in which its precondition holds, fed in
   the order they were logged. A cell is the values of the kept variables together with the
   action. The outcome of a row is its reward, how the step ended, and the next value of the
   kept variables about the operator's own objects.
2. **When it looks.** Every 1,000 environment steps, from step 1,000, on all rows seen so
   far. A check at which no new row has arrived in a cell with two outcomes is skipped.
3. **When a cell is wrong.** When it has two outcomes and each is backed by rows from
   different episodes, twice over (support two). No statistical test decides this.
4. **Found directly.** If two rows of one cell with different outcomes differ in exactly one
   variable outside the kept set, that variable is the missing edge. It is added only when
   this has been seen with support two. If it has been seen once, the loop waits.
5. **Found by test.** Only when no pair of conflicting rows differs in exactly one variable:
   the independence test may choose, if it runs on at least 50 rows, if the chosen variable's
   five p-values are all below 0.05, and if its G is strictly the largest of all variables
   tested. On a tie in G, or below 50 rows, the loop waits.
6. **After an addition** the same step is checked again, until no cell has two outcomes with
   support two. Then feeding goes on.
7. **What may be added.** The eight lifted variables only. With several missing edges found
   directly at once, the one with the largest support is added first.
8. **Not decided by the loop.** Rows that agree in every lifted variable and still differ in
   outcome are reported as "wrong, not explained by any listed variable"; nothing is added
   for them. The next value of a kept summary variable is not certified.

## 3. Every failed prediction, with its cause

| experiment | prediction | what failed | cause | cause tested? |
|---|---|---|---|---|
| E0 | P2, one removed parent (`others:count`, `get`, failure on) | found in 2, 7, 10, 8, 6 of 10 runs as n grows | profiles with both outcomes were set aside, leaving no clean pair | yes: E0b Q2 held with nothing set aside (2, 5, 10, 10, 10 of 10) |
| E0 | P6, Grabber | 3,828 wrong conflicts on a summary target | the answer key missed two parents that only change together | yes: E0b Q1 held with the pair added (0 in 200 checks) |
| E0 | P6, Switches | 6 wrong conflicts, all at n = 100 | one chance pair of rows in a 100-step log | yes: E0b Q3, each had 1 supporting pair; 0 with a minimum of two |
| E0 | P3 on Noisy, one cell | 5 of 20 tests rejected at n = 1,000 | the random thinning and permutation draws (the same logs with failure on gave 0 of 20) | no |
| E0b | Q6, fallback test | found the removed parent in 0 of 10 runs at n = 100; it also over-rejects (0.009 to 0.253 as n grows) | not investigated; the test was dropped | no |
| E0b | order of rejections follows Cramér's V | failed at n = 3,000, held at n = 10,000 | not investigated | no |
| E1 | gate and P2 early, 2 passengers | recall 0.55 against 0.8; first third alone 0.54 | the rarer outcome of a cell has 1 to 4 rows with 2 passengers against 8 to 16 with 3 (E1b part b); why is not known | no |
| E1 | P3, negative control N, per-target part | 412 (random logs) and 160 (learner) missing edges reported, all on `next:at(P,Location)` | the candidate I built gave that target only itself as parent (my reading of `taxi.yaml`) | yes: E1b part a, N2 has 0 in 560 checks |
| E1 | P8, positive control scores worst, learner's data | 281.8 against 1,846.7 for H | the same gap: 1,834 of H's errors are on `next:at(P,Location)` | yes: E1b part a, on reward and done the order is as predicted and N2 scores 2.0 |
| E1 | control N-out on the table of all rows, 3 passengers | 31 cells with two outcomes | the executor runs `pickup(P)` for a passenger already delivered; those states are outside the answer key's set | yes, post hoc: E1b parts d and f, 0 cells after removing those calls |
| E1b | b, no cell lacks support two in every seed (2 passengers) | 1 of 12 cells has it in 0 of 10 seeds | its failing outcome was seen in at most one row per run (E1c lists the rows); why is not known | no |
| E1b | e1, found directly in every seed | found by test in 14 of 20 learner runs | the cell had support two before the single-variable pair did, and the loop let the test choose | yes: E1c, with waiting 20 of 20 found directly |
| E1b | e1, e4, e5: final set = answer | a wrong variable added in 4 of 240 loops | the test chose on 9 to 21 rows; three times a tie in G broken by name | partly: E1c had 0 in 240 with three changes applied together, not one by one |
| E1d | w1, found directly in every seed | found by test in 1 of 20 seeds (3 passengers, seed 1009, 58 rows) | at that check no pair of rows differed in exactly one variable | no (read from the record) |

Not a failed prediction but reported: E0c's one own-target verdict that changed (a
borderline permutation draw on a 100-step log; not tested), and E1b's loop being wider than
its README text.

## 4. Not checked (merged)

**The check and the tests**
- The score before E1; the group test for variables that cannot change alone; logs above
  10,000 steps on the toy domains.
- Why the fallback test over-rejects.
- Why `locked(S)` and `dusty(S)` reject on the Switches summary targets (the share of rows
  with `locked(S)` true rises with the step number; no test was run).
- Which targets carry the changed verdicts of shared `get` and of `put` under the new rule;
  the E0b predictions as a whole under the new rule.
- The independence test and the loop on Taxi against a known answer.
- In the per-target table a jointly reported missing edge has no variable picked by test
  next to it.

**The loop**
- Each of the three changes of E1c by itself.
- Thresholds other than 50 rows; check spacings other than 1,000 steps.
- Whether the missing edge found by test in E1d (seed 1009) would have been found directly
  with more rows.
- The loop on the table of all rows; a per-target loop.
- The loop ran on stored rows after training; it did not change what the learner does.

**Reach (Claim B)**
- Why 2 passengers give less recall than 3, and why the rarer outcome is seen less often.
- Why one cell is backed at most once with 2 passengers.
- Recall, the thirds and the gate on seeds 1000 to 1009.
- Directed exploration; E5.

**Taxi setting**
- The environment reward; shared pickup depots (the `tie` case); `drop`; four or more
  passengers; Office.
- Part c values one subtask alone; the whole task was not valued.
- How many rows of the table of all rows have P already delivered beyond the counted calls;
  whether the 4 cells of V*-all are found by riding passengers alone.
- A negative control for the table of all rows inside the three summary variables (none
  passes; `others:in_taxi` was added for that control only).

**The existing code**
- The existing training on `dynamic_abstraction` was read, not run; what the call of
  `pickup(P)` for a delivered passenger costs it.

**Reproducibility and numbers**
- Why the first machine's raw files differ from this machine's (the E0b tables are
  reproduced, the checksums are not); the first machine's versions.
- Whether a rerun gives the same bytes of the stored rows (E1b's rerun gave E1's counts).
- Everything rests on 10 seeds per setting (Claim A: 20 learner runs with failure on in E1c
  and 20 in E1d); values at prefixes of one seed are not independent.

## 5. Glossary

- **Variable.** One lifted quantity of a row. An *own* variable is about the operator's own
  objects or about global things (`at(taxi,Location)`, `at(P,Location)`). A *summary*
  variable says something about the other objects of the same type (`others:on_agent_cell`).
  A *kept* variable is in the candidate set K; a *masked* variable is not.
- **Cell.** The values of the kept variables together with the action.
- **Conflict.** A cell (or, per target, a group of rows with the same parents and action)
  with more than one outcome.
- **Support two.** Two outcomes of a cell each seen in rows from different trajectories, in
  at least two independent pairs (no trajectory used twice). With less, a conflict is "seen
  once" and is not acted on.
- **Missing edge.** A variable outside the parents that explains a conflict. *Found
  directly* when the conflicting rows differ in exactly that one variable; *found by test*
  when they differ in several and the independence test chooses.
- **Coverage.** For a variable outside the parents and a target: the number of groups in
  which the variable takes at least two values with 5 or more rows each. Zero coverage means
  "untested", never "passed".
- **In scope.** A row is in scope when the operator's precondition holds in its state. V* is
  the set of cells that are truly violating over the in-scope states, from the exact check.
