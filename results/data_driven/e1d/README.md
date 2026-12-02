# E1d: the waiting loop on new seeds

**Domain type: deterministic** (Taxi, `eight` layout, distinct pickup depots, 2 and 3
passengers, operator `pickup(P)`, intrinsic reward -0.1 per step, terminal reward 11). The
type is declared here and checked on the new rows (step 0) before any loop runs. Every verdict
comes from the conflict rule; no test decides a verdict.

Sections 1 to 4 were written and committed **before** E1d was run and are not edited
afterwards. Results are added in section 5; changes after seeing data in section 6.

## 1. Question

E1c's loop rules were chosen after E1b's results on seeds 0 to 9, and E1c was judged on the
same seeds. Do E1c's six predictions hold on seeds that no earlier experiment used?

## 2. What is frozen

Nothing in the loop is changed: `run_waiting_loop` of `reprel/data_driven/loop.py` as E1c ran
it (git hash `7880252`): cell-based on K with the joint outcome, in-scope rows, a check every
1,000 environment steps from step 1,000, a direct blame acted on only with support two, the
test used only when no direct blame exists at the check, only on at least 50 rows, only for a
variable whose five p-values are all below 0.05 and whose G is strictly the largest; the
eight lifted variables only. If a prediction fails it is reported and E1d stops; no rule is
adjusted.

## 3. Data: new seeds

**Seeds 1000 to 1009** (1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009). Seeds
used before in this programme: 0 to 9 (E0 to E1c), 0 to 199 (Noisy in E0 and E0b) and 99
(timing before E1). The evaluation generator of a training run is seeded with seed + 10,007,
that is 11,007 to 11,016, also unused.

Same settings as E1, collected with the same code (`scripts/data_driven_e1b_rows.py`):

- source (b): one training run of 1,000,000 steps per seed, passenger count (2, 3) and
  failure setting (on, off): 40 runs; the rows of `pickup` are stored;
- source (a): one random log of 100,000 steps at episode cap 50 per seed and passenger
  count, lifted for failure off and on: 20 logs, generator `default_rng([seed, passengers,
  50])`.

## 4. Step 0 and predictions

**S2, determinism check (before the loops; E1d stops if it fails).** The raw, unlifted steps
are grouped by full ground state and action; the outcome is the next ground state, the
environment's reward and its end-of-episode flag. *Prediction:* no group has two outcomes in
any of the 60 logs.

**The six predictions of E1c, unchanged.** Starts: H (the hand-written set), N2 (the known
answer with failure on) and the positive control (`at(P,Location)` masked). Known answer:
with failure on H plus `others:on_agent_cell`; with failure off, in scope, H. A *wrong
variable* is an added variable that is not in the known answer of the setting.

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

Reported: E1c's table with the new seeds and E1c's values in brackets: step of the first
addition, additions direct or tested, wrong variables, cells with two outcomes left, final
set equal to the answer, and the checks at which the loop waited. The delay against E1b is
not defined for new seeds and is not reported.

---

## 5. Results (added after the run; sections 1 to 4 above are unchanged)

**Domain type: deterministic, and the check on the new rows agrees.** Every verdict comes
from the conflict rule. Of the 160 additions, 156 are direct blames with support two and 4 are
marked "tested" (the test chose among several variables, on 51 to 58 rows).

**What was run.** `uv run python scripts/data_driven_e1b_rows.py --out
results/data_driven/e1d --e1 "" --workers 11 --seed-list 1000 ... 1009 --caps 50` (60 logs,
515 s, git hash `b07890e`; no comparison with E1, since these seeds have no E1 record), then
`uv run python scripts/data_driven_e1d.py` (240 loops, 21 s). The loop module was not changed
since E1c. Tables: `loop.md`; records: `loop.json`, `step0.json`; stored rows: `raw/`
(ignored in git), sha256 in `raw.sha256`; logs: `logs/`, none removed.

**A count corrected.** 80 logs with three starts each are **240 loops**, not 180. The texts
of E1b, E1c and section 4 above say 180 (w6: "any of the 180 loops"); that was my arithmetic
slip, and the loops themselves were all run and counted in the tables. w6 is judged on all
240.

| Prediction | Result | Number |
|---|---|---|
| S2: determinism | held | 0 groups with two outcomes; 42,001,297 raw steps, 4,679,866 (state, action) groups summed over the 60 logs |
| w1 (Claim A): learner, failure on, start H | **failed in one part, in 1 of 20 seeds** | `others:on_agent_cell` added in 20/20, nothing else added, no cell with two outcomes left in 20/20, final set = answer in 20/20; but the blame was direct in 19 and tested in 1 (3 passengers, seed 1009) |
| w2: learner, failure off, start H | held | nothing added in 20/20 |
| w3: start N2 | held | nothing added in 80/80 loops |
| w4: start positive control | held | `at(P,Location)` added in 80/80; 0 wrong variables; final set = answer in 80/80 |
| w5: random logs at cap 50, start H | held | failure on 20/20 as w1 (all direct); failure off nothing added in 20/20 |
| w6: no wrong variable in any loop | held | 0 in 240 loops |

By the rule fixed for E1d a failed prediction is reported and E1d stops; no rule was adjusted
and nothing was rerun.

### E1c's table with the new seeds (E1c, seeds 0 to 9, in brackets)

Mean over seeds. From H with failure off and from N2 nothing is added in any loop, in both
experiments; those rows are in `loop.md`.

| source | failure | start | passengers | step of the first addition | additions direct / tested | wrong variables | seeds with a cell with two outcomes left | final set = answer |
|---|---|---|---|---|---|---|---|---|
| learner | on | H | 2 | 24,600 (14,000-42,000) [23,200 (8,000-38,000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| learner | on | H | 3 | 21,300 (9,000-32,000) [23,600 (14,000-31,000)] | 9 / 1 [10 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| learner | on | positive control | 2 | 11,100 (8,000-14,000) [8,900 (5,000-12,000)] | 20 / 0 [20 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| learner | on | positive control | 3 | 13,100 (8,000-22,000) [13,000 (7,000-19,000)] | 19 / 1 [20 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| learner | off | positive control | 2 | 9,500 (6,000-15,000) [10,100 (8,000-14,000)] | 9 / 1 [9 / 1] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| learner | off | positive control | 3 | 12,700 (8,000-16,000) [16,500 (9,000-27,000)] | 9 / 1 [9 / 1] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| random, cap 50 | on | H | 2 | 3,700 (2,000-6,000) [2,900 (1,000-4,000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| random, cap 50 | on | H | 3 | 3,600 (1,000-7,000) [3,300 (2,000-5,000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| random, cap 50 | on | positive control | 2 | 2,600 (2,000-6,000) [2,200 (1,000-3,000)] | 20 / 0 [20 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| random, cap 50 | on | positive control | 3 | 3,100 (1,000-6,000) [3,000 (2,000-4,000)] | 20 / 0 [20 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| random, cap 50 | off | positive control | 2 | 2,500 (1,000-5,000) [2,400 (2,000-4,000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |
| random, cap 50 | off | positive control | 3 | 3,400 (2,000-6,000) [3,100 (1,000-4,000)] | 10 / 0 [10 / 0] | 0 [0] | 0/10 [0/10] | 10/10 [10/10] |

- The loop waited at 412 checks in all (E1c: 445). It never waited because of a tie in G and
  never ended with "not explained".
- Learner, failure on, from H: the first conflict with support two comes at step 6,355 to
  41,216 (2 passengers) and 8,618 to 25,428 (3); the first addition at step 14,000 to 42,000
  and 9,000 to 32,000. The per-seed table is in `loop.md`.
- The four tested additions: `others:on_agent_cell` (learner, 3 passengers, failure on, seed
  1009, from H and from the positive control, step 23,000, 58 rows) and `at(P,Location)`
  (learner, failure off, from the positive control: 2 passengers, seed 1008, step 9,000, 56
  rows; 3 passengers, seed 1003, step 16,000, 51 rows). All four are the right variable.

### The failed prediction

**w1, 3 passengers, seed 1009: the blame was tested, not direct.** Read from the record, not
tested by another run. The first conflict with support two was at step 14,725. From step
15,000 the loop waited at 7 checks because the test would have run on fewer than 50 rows. At
step 23,000 three cells had support two, no pair of rows differed in exactly one variable (no
direct blame of any support), and the conflicting rows differed jointly in
`others:on_agent_cell` with `dest(P,Location)` (support 3), with `others:count` (support 2)
and in two larger groups. The test then ran on 58 rows: `others:on_agent_cell` G 58.7, all
five p-values 0.001; `others:count` G 36.1, rejects; `dest(P,Location)` G 24.9, borderline
(0.042 to 0.059); `others:required` G 14.5, does not reject. The loop added
`others:on_agent_cell`, which is right, and no cell with two outcomes was left. The frozen
rules allow this addition; the prediction said "by a direct blame" in every seed, and that
part failed in this one seed.

### Claim A on the new seeds

On the learner's log with failure on (20 runs, seeds 1000 to 1009): a conflict with support
two in 20/20; `others:on_agent_cell` is added in 20/20, by a direct blame with support two in
19 and by the test on 58 rows in 1; nothing else is added; no cell with two outcomes is left
in 20/20; the final set is the known answer in 20/20. Controls: from N2 nothing is added
(40/40 learner loops); from the positive control `at(P,Location)` is added and the final set
is the known answer (40/40). Claim B was not measured in E1d and stays not passed.

### Not checked

- Recall, the thirds and the gate on the new seeds (Claim B); only the loops were run.
- The comparison of the new training runs with any earlier record (there is none for these
  seeds); the collection code is the one that reproduced E1's rows in E1b.
- Whether the tested addition of seed 1009 would have become a direct blame with more rows:
  the loop acted at step 23,000 and was not run further without acting.
- Thresholds other than 50 rows and spacings other than 1,000 steps; the loop on the table of
  all rows; a per-target loop; directed exploration; E5.
- 10 seeds per setting.

## 6. Changes after seeing data

None to the rules or the predictions. The count of loops in the text (180) is corrected to
240 in section 5.

## 7. Verdict on review (recorded after E1d was accepted; nothing above is changed)

- w1 stays "failed in one part, in 1 of 20 seeds", as written in section 5. The prediction is
  not reworded.
- A missing edge found by test, following the frozen rules and picking the right variable, is
  acceptable for Claim A.
- **Claim A on the new seeds: holds.** 19 of the 20 additions were found directly and 1 by
  test on 58 rows.
- From here on files say "missing edge" where this file says "blame": "found directly" when
  the conflicting rows differ in exactly one variable, "found by test" when the test chooses.
- The programme is paused after E1d. A summary of everything so far is in `../SUMMARY.md`.
