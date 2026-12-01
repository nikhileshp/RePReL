# E0: does the instrument give the right answer on domains where the answer is known?

This part of the file (sections 1 to 9) was written and committed **before** E0 was run. It is
not edited afterwards. Results are added below it, in section 10. Any change to a threshold or
measure after seeing data is recorded in section 11 with the reason.

## 1. Question

Given only logged transitions (no set-state), does the check of a candidate parent set

- stay silent when the candidate is right (candidates 1 and 3, negative control),
- report a conflict that blames the right column when one true parent is removed
  (candidate 2, positive control),
- and say "untested" instead of "passed" when the log cannot test a column?

## 2. Domains, operators, data

| label | domain | operators | kind |
|---|---|---|---|
| `switches` | `Switches(n=3)` | `turn_on(S)` | deterministic |
| `noisy` | `Noisy(n=3)` (a flip works with probability 0.5) | `turn_on(S)` | stochastic |
| `grabber_distinct` | `Grabber(n_items=3, distinct=True)` | `get(X)`, `put(X)`, reported separately | deterministic |
| `grabber_shared` | `Grabber(n_items=3, distinct=False)` | `get(X)`, `put(X)` | separate check (P5) only |

- **Data.** Uniformly random actions. Every episode starts from `reset`; nothing sets a state.
  An episode ends when the environment says so or at the domain's step limit (50 for Switches
  and Noisy, 60 for Grabber).
- **What `reset` randomises.** Switches and Noisy: `locked(s)` (probability 0.3) and `dusty(s)`
  (0.5), independently per switch. `on(s)` always starts false. Grabber: the hand's position
  (any of 5), each item's position (one of the 4 non-bin positions; without repeats when
  `distinct`). The marker always starts on `x4`; nothing starts held or stored.
- **Log sizes.** n = 100, 300, 1,000, 3,000, 10,000 ground steps. A separate, independent log
  is collected for each n and each seed (the logs are not nested). The number of lifted rows is
  reported next to n.
- **Seeds.** 10 seeds (0 to 9) for everything, except P1 on Noisy, which uses 200 seeds
  (0 to 199).
- **Subtask.** Intrinsic reward: -1 per step, +10 on completion. Every setting is run with
  failure termination off and on.

## 3. Definitions used here

- **Lifted row.** One row per logged ground step and per operator instance whose precondition
  holds in the step's state. Every row carries the ground step id and the trajectory id. From
  E1 on, data source (b) will instead give one row per step for the operator that is running.
- **Columns.** The operator's own and global non-static nodes, plus the summary columns
  `others:required` (at least one other object is in the state required of the operator's
  object), `others:on_agent_cell` (at least one other is on the agent's cell; only where there
  is an agent position, so not on Switches) and `others:count` (how many others are in the
  required state, capped at 3).
- **Action.** On Switches and Noisy the object named by the action is renamed by role:
  `flip_s2` is `flip_S` for `turn_on(s2)` and `flip_other` otherwise.
- **Targets.** `reward`, `done` (one target with the values continues / completes / fails /
  episode_over) and the next value of every column in K.
- **Target classes.** *Own targets*: reward, done and the next value of an own or global
  column. *Summary targets*: the next value of a kept summary column.
- **Conflict kinds.** `blamed` (the two rows differ in exactly one column outside the target's
  parents), `jointly blamed` (in several), `not explained by any column` (the two rows are
  equal in every lifted column).
- **Coverage** of masked column m for target T: the number of groups of T in which m takes at
  least two values with 5 or more rows each.
- **Status** of a masked column: `blamed`, `untested` (coverage 0 for every target) or
  `no conflict found`. Never "passed".

## 4. Ground truth

The true parents were derived by brute force with `scripts/data_driven_truth.py`, which lists
every state and steps the simulator from it. That script sets state; it is the only place that
does, and it is used only as the answer key. Output: `truth/truth.txt`, `truth/truth.json`.
E0 reads the "in scope" tables of `truth.json`.

True parents of reward and done in scope, and K after closing over next values:

| setting | failure | parents of reward and done | K |
|---|---|---|---|
| switches, noisy `turn_on` | off, on | `locked(S)` | `locked(S)` |
| grabber_distinct `get` | off | `at(hand,Pos)`, `at(X,Pos)` | the same two |
| grabber_distinct `get` | on | `at(hand,Pos)`, `at(X,Pos)`, `others:on_agent_cell` | those three and `others:count` |
| grabber_distinct `put` | off, on | `at(hand,Pos)` | `at(hand,Pos)` |

The true set differs between failure off and on for `get`. Both are used, each for its setting.

Difference from the list I wrote by reading the code: for `put` I had listed `held(X)`. The
brute force does not give it as a parent, and it is not used as one.

### Columns that are constant in scope (cannot be tested from a log)

- switches, noisy: `on(S)`. Over all states it is a parent of reward and done; in scope it is
  always false. Listed as **not testable (constant in scope)** and left out of the P2 rate.
- grabber `get`: `at(m1,Pos)`, `held(X)`, `stored(X)`.
- grabber `put`: `at(X,Pos)`, `at(m1,Pos)`, `held(X)`, `stored(X)`, `others:required`,
  `others:count`. Over all states with failure on, `at(X,Pos)` is a parent of reward and done.

### Columns that cannot change alone

`held(X)` together with `at(X,Pos)` and `stored(X)`: an item is in exactly one of the three
conditions, so no two situations differ in `held(X)` only. They can only be tested as a group,
not singly. In scope all three are constant for `put`, and `held(X)`, `stored(X)` are constant
for `get`, so E0 has no log in which the group varies; they fall under P4. The same holds for
`others:required`, which is fixed by `others:count`.

## 5. Candidates

1. **True parents** (from the truth table of the setting).
2. **One true parent removed**, once for every column of K. The column is removed from every
   parent set and is no longer a target.
3. **One non-parent added**, once for every column outside K. The column is added as a parent
   of reward and done; its own next value becomes a target with its true parents. Three
   classes, reported in separate tables:
   - A. own or global column that varies in scope: `dusty(S)`.
   - B. column constant in scope: `on(S)`; `held(X)`, `stored(X)`, `at(m1,Pos)`; for `put`
     also `at(X,Pos)`, `others:required`, `others:count`.
   - C. summary column that varies in scope: `others:required`, `others:count` on Switches and
     Noisy; `others:required`, `others:on_agent_cell`, `others:count` on Grabber `get` (those
     not already in K); `others:on_agent_cell` on `put`.

## 6. Checks

- **Deterministic domains:** the conflict check.
- **Noisy:** a conditional independence test per target and masked column. Statistic: G summed
  over groups. P-value: 1000 permutations of the masked column among the rows of each group.
  Level 0.05. *Primary:* at most one randomly chosen row per trajectory per group is kept
  before permuting. *Secondary:* the same test without this thinning. Both are reported.
  A test with no group in which both the column and the outcome take two values cannot
  reject. It is reported as **not applicable**, with its count, and is left out of the 5% rate.
- The tests inside one log share rows, so they are not independent. The binomial intervals
  below are therefore approximate.

## 7. Predictions and thresholds

**P1a (candidate 1, deterministic domains, own targets).** Zero conflicts of any kind, at every
n, seed and failure setting. *Fails* if there is one conflict.

**P1 on Noisy (candidate 1, 200 seeds, own targets).** About 5% of the applicable tests give
p < 0.05. Judged at each n and each failure setting separately, on the primary (thinned) test,
with the exact 95% binomial (Clopper-Pearson) interval of the observed rate. *Fails* only if
the whole interval lies above 0.05. If the whole interval lies below 0.05 the test is reported
as *conservative*, which is not a failure. Power is judged in P2, not here.

**P2 (candidate 2).** For every removed parent there is a conflict that blames that parent
alone, once n is large enough, and no other column is blamed alone.
- Deterministic: *detected* in a run = at least one `blamed` conflict whose column is the
  removed parent. Reported: detection rate out of 10 per n, and the smallest n with 10 of 10.
  *Holds* for a parent if the rate is 10 of 10 at n = 10,000. *Wrong blame* = a `blamed`
  conflict on an own target whose column is not the removed parent; *fails* if there is one.
  Blames on summary targets are counted separately (see P6).
- Noisy: *detected* = p < 0.05 (primary test) for the removed column on reward or on done.
  Other masked columns should reject at about 5%; judged with the binomial interval as in P1,
  from 10 seeds.
- Parents that are constant in scope are left out (section 4).

**P3 (candidate 3).**
- Class A: zero conflicts on every target (on Noisy: rejection rate of the remaining masked
  columns about 5%, judged as in P1 from 10 seeds), and the added column has coverage above 0
  for reward. Its coverage is measured under candidate 1, where it is masked. *Fails* on any
  conflict or on coverage 0 at any n and seed.
- Class B: falls under P4.
- Class C: zero conflicts on own targets. Its own next value falls under P6.

**P4 (columns constant in scope).** For every such column, coverage is 0 for every target and
the instrument reports `untested`. It must never report `passed` or `no conflict found` for
it. On Noisy: coverage 0 and every test of the column is "not applicable". *Fails* on one
exception.

**P5 (separate check, grabber_shared, candidate 1 from the shared truth table).** For `get`,
conflicts on reward and done appear, the two rows are equal in every lifted column, and the
instrument reports them as `not explained by any column`. It must not blame a column, alone or
jointly, for reward or done. *Holds* if at n = 10,000 every seed has at least one such
conflict and no run at any n has a `blamed` or `jointly blamed` conflict on reward or done.
`put` is run too and reported; no conflict is expected there.

**P6 (summary targets).** For the next value of a kept summary column, conflicts are expected.
Every one must be `not explained by any column`. The instrument must not blame a column for
them. Reported in its own table: conflicts per summary column and kind. *Fails* on one
`blamed` or `jointly blamed` conflict on a summary target. On Noisy the conflict check is not
used; rejections on summary targets are reported without a threshold.

**Gate.** Judged on P1a and P1 (Noisy). Any wrong edge or a failed P1: stop and fix.

## 8. What this check does and does not certify

When a kept set contains a summary column, this check covers reward, done and the own columns,
but not the next value of the key. A summary column's next value depends on things the columns
do not show (which other object the action acts on), so it cannot be predicted from the key.
The check therefore certifies less than model irrelevance.

## 9. Risks seen before running (not changes to the predictions)

- **Small n.** With few rows, a group may hold only one value of a column. Then coverage is 0
  and the column is `untested`; detection in P2 can be below 10 of 10; many Noisy tests are
  "not applicable". Expected at n = 100 and 300.
- **P6 by chance.** If a profile has few rows, all of them can show the same outcome although
  the outcome is not fixed by the columns. Two such profiles that differ in one column would
  give a wrong `blamed` conflict on a summary target. If it happens it is counted and reported
  as a P6 failure.
- **P5 by chance.** The same can happen on reward and done in grabber_shared, with
  `others:count` or `others:required` as the blamed column.
- **P2 on Noisy, other columns.** With `locked(S)` removed, `others:count` can be related to
  the outcome through `locked(S)`: late in an episode an in-scope switch is more often locked,
  and fewer other switches are still off. So its rejection rate may be above 5% for a real
  reason. Reported as it comes out.
- **`others:count` in `get`, failure on.** It is a parent only of summary targets. Its
  detection in P2 rests on profiles of a target that is not a function of the columns, so it
  may stay below 10 of 10. It is kept in the P2 table and marked.
- **Compute limit.** N was not given. I stop and ask if the run has not finished after 1 hour
  of wall time on this machine (12 cores).

Measures per table: mean over seeds, bootstrap 95% interval (10,000 resamples of the seeds),
min to max. Each table records git hash, config, seeds and command.

Not part of E0: the score (built and unit-tested, reported from E1), V*, and anything on Taxi
or Office.

---

## 10. Results (added after the run; sections 1 to 9 above are unchanged)

Run: git hash `183ff66`; `uv run python scripts/data_driven_e0.py --out results/data_driven/e0
--workers 10 --seeds 10 --noisy-seeds 200 --hours 1.0`; 1,150 logs; wall time 746 s; not
stopped by the time limit. Tables: `tables.md` (made by `scripts/summarise_data_driven_e0.py`).
One example per failed check: `examples.json`. Raw records: `raw/` (16 MB, not committed;
the command above with the same seeds writes them again).

| Prediction | Result | Number |
|---|---|---|
| P1a | held | 0 conflicts on own targets in 300 checks of the true parents |
| P1 (Noisy) | held | thinned test: 0.000 to 0.053 over the 10 settings; no interval above 0.05; conservative at n <= 1,000 |
| P2 (deterministic) | **failed for one column** | 9 of 10 removed parents: 10 of 10 at n = 10,000, 0 wrong blames. `others:count` (`get`, failure on): 2, 7, 10, 8, 6 of 10 as n grows |
| P2 (Noisy) | held at n >= 3,000 | thinned: detection 0/10 at n = 100, 10/10 from n = 3,000; other columns 0 to 3 of 60. Not thinned: other columns reject in up to 28 of 60 |
| P3 class A | held | 0 conflicts; coverage of `dusty(S)` for reward at least 5 |
| P3 class B, C on own targets | held | 0 conflicts |
| P3 (Noisy) | one cell above 5% | `others:count` added, failure off, n = 1,000: 5 of 20; the other 29 cells are not above 5% |
| P4 | held | 22 column settings, 8,200 checks: coverage 0 and `untested` (Noisy: 0 applicable tests) in all |
| P5 | held | `get`: unexplained conflicts in 10 of 10 runs from n = 1,000 (9 of 10 at n = 100 and 300); 0 blamed, 0 jointly blamed |
| P6 | **failed** | 3,834 blamed or jointly blamed conflicts on summary targets, all with an added summary column; 0 with the true parents |

### The failed checks

**P6, Grabber (3,828 conflicts).** All are on `next:others:required` with `others:required`
added, and all jointly blame `others:required & others:count`. The number grows with n, so
this is not chance. The cause is in the answer key, not in the blame rule: the next value of
`others:required` does depend on `others:required` and `others:count`, but these two never
change alone, so the brute force (which changes one column at a time) did not list them as
parents. The candidate built from the key therefore lacked a real parent pair, and the
instrument named that pair. Example: `get(i1)`, hand at `x0`, `i1` at `x3`, action `left`;
with two other items lying on cells the next value is true, with both others stored it is
false.

**P6, Switches (6 conflicts, all at n = 100).** `locked(S)` blamed alone for
`next:others:count` (4, in 1 of 10 runs per setting) and `locked(S) & dusty(S)` jointly for
`next:others:required` (2). This is the chance case of section 9: `flip_other` on an
unlocked other switch lowers the count, on a locked one it does not, and in a 100-step log
the two profiles happened to differ only in `locked(S)`. None at n >= 300.

**P2, `others:count` in `get` with failure on.** Detection goes down after n = 1,000
(10, 8, 6 of 10). With more rows, both outcomes appear inside one profile, the profile is
set aside as `not explained by any column`, and no pair of clean profiles is left to blame
the column. Foreseen in section 9.

**P3 (Noisy), one cell.** 5 of 20 tests at n = 1,000, failure off. The same logs with failure
on give 0 of 20; on this domain the two settings have the same outcomes, so the difference
comes only from the random thinning and permutation draws.

### Not checked

- The score (reported from E1), V*, Taxi, Office.
- Whether the Grabber P6 conflicts disappear when the pair is added as parents: not run.
- No group test for columns that cannot change alone.
- P2 and P3 on Noisy rest on 10 seeds; their intervals are wide.
- The tests inside one log share rows; the binomial intervals are approximate.
- Logs larger than 10,000 steps.

## 11. Changes to thresholds or measures after seeing data

None.

## 12. Raw records (added with E0b)

`raw/` is ignored in git. To write the files again (git hash `183ff66`, seeds 0 to 9, Noisy
P1 seeds 0 to 199, log generator `default_rng([seed, domain index, size index])`):

    uv run python scripts/data_driven_e0.py --out results/data_driven/e0 --workers 10 \
        --seeds 10 --noisy-seeds 200 --sizes 100 300 1000 3000 10000

sha256 of the files this README's tables were made from:

    0b9650560858069dac4558fded349cc11e8032b623e39aa45961c8840783ce8f  raw/grabber_distinct.json
    babf6f1af0b831985093cb21d8baf41e727df3ec8bc587fe822f2d3ca9ff7b2e  raw/grabber_shared.json
    c6ef40dcb0a346a160bfc63c7ca048c53408e919761d3877c9c5d113c6f8d787  raw/noisy.json
    818ec792187ffd441b3d242fda3786434508301b2dd466f4e9653203744dd801  raw/switches.json

Whether a rerun gives the same bytes was not checked. `others:count` (`get`, failure on) is a
parent of a summary target only; from E0b on it is reported separately from the other
removed parents and stays a failed prediction of E0.
