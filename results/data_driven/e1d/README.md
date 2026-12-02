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
