# E0b tables

Run: git hash `2120ecc`; command `uv run python scripts/data_driven_e0b.py --out results/data_driven/e0b --workers 11 --seeds 10 --noisy-seeds 200 --hours 2.0`; seeds 0-9 (Noisy true parents: 0-199); sizes [100, 300, 1000, 3000, 10000]; 1000 permutations; 5 draws per test; wall time 2316.6 s; stopped by time limit: False.
Logs: numpy default_rng([seed, domain index, size index]) (as E0). Tests: numpy default_rng([seed, domain index, size index, failure, 2]). Step cost -1.0, terminal reward 10.0.

## Verdicts

- Q1 HELD: 0 blames on next:others:required with the pair as parents.
- Q2 HELD: others:count detected in 10/10 runs at n=1,000 and 10/10 at n=10000 (all n: {100: 2, 300: 5, 1000: 10, 3000: 10, 10000: 10}).
- Other columns blamed on own targets with a parent removed (E0b rule): 0 runs.
- Q3 HELD: E0-rule wrong blames at n=100 have supports [1, 1, 1, 1, 1, 1]; with a minimum of two: 0.
- Q4/P1a HELD: 0 blames or unexplained conflicts on own targets.
- Q4/P3 class A HELD: 0 blames.
- Q4/P4 HELD: 0 columns with an exception.
- Q4/P5 HELD: 0 blames on reward or done; unexplained conflicts in every run at the largest n: yes.
- Blames on summary targets (E0b rule, true and added): exact 0, loop 240, in 1600 target checks.
- Q5 HELD: no setting and draw of the primary test has its interval above 5%.
- Q6: at n=100 (lower of the two failure settings) primary 7/10, thinned 0/10, fallback 0/10. Primary HELD; fallback FAILED.
- Cause (order by primary rejections equals order by Cramér's V): n=3000: FAILED; n=10000: HELD.

## Table 0. Extended answer key: group parents in scope, and the candidates they change

| setting | target | group parent |
|---|---|---|
| grabber_distinct/get/fail=False | `next:others:required` | `others:count` & `others:required` |
| grabber_distinct/get/fail=True | `next:others:required` | `others:count` & `others:required` |
| grabber_shared/get/fail=False | `next:others:required` | `others:count` & `others:required` |
| grabber_shared/get/fail=True | `next:others:required` | `others:count` & `others:required` |

| domain | operator | failure | candidate | column | logs |
|---|---|---|---|---|---|
| grabber_distinct | get | off | added | `others:required` | 50 |
| grabber_distinct | get | on | added | `others:required` | 50 |
| grabber_shared | get | off | added | `others:required` | 50 |
| grabber_shared | get | on | added | `others:required` | 50 |

## Table 1. Rule used per target, true parents (runs with the independence test, of the seeds)

| domain | operator | failure | target | n=100 | n=300 | n=1000 | n=3000 | n=10000 |
|---|---|---|---|---|---|---|---|---|
| switches | turn_on | off | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| switches | turn_on | off | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| switches | turn_on | off | `next:locked(S)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| switches | turn_on | on | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| switches | turn_on | on | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| switches | turn_on | on | `next:locked(S)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | off | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | off | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | off | `next:at(X,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | off | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | on | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | on | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | on | `next:at(X,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | on | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | on | `next:others:count` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | get | on | `next:others:on_agent_cell` | 3/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | off | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | put | off | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | put | off | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | put | on | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | put | on | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_distinct | put | on | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | get | off | `reward` | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | off | `done` | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | off | `next:at(X,Pos)` | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | off | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | get | off | `next:others:count` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | get | off | `next:others:on_agent_cell` | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | on | `reward` | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | on | `done` | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | on | `next:at(X,Pos)` | 9/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | get | on | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | get | on | `next:others:count` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | get | on | `next:others:on_agent_cell` | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_shared | put | off | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | put | off | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | put | off | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | put | on | `reward` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | put | on | `done` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |
| grabber_shared | put | on | `next:at(hand,Pos)` | 0/10 | 0/10 | 0/10 | 0/10 | 0/10 |

## Table 2. Q1: `others:required` added, target `next:others:required` (Grabber `get`)

| domain | failure | n | runs with the test rule | unexplained conflicts | exact blames (E0b) | blamed by the loop (runs) | blamed conflicts, E0 rule on the same key |
|---|---|---|---|---|---|---|---|
| grabber_distinct | off | 100 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | off | 300 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | off | 1000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | off | 3000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | off | 10000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | on | 100 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | on | 300 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | on | 1000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | on | 3000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_distinct | on | 10000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | off | 100 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | off | 300 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | off | 1000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | off | 3000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | off | 10000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | on | 100 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | on | 300 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | on | 1000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | on | 3000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |
| grabber_shared | on | 10000 | 0/10 | 0.0 [0.0, 0.0] (0-0) | 0 | 0 | 0 |

## Table 3. P2 again: one true parent removed (deterministic). Runs detected, of the seeds

Detected = blamed alone by the exact rule with at least the stated support, or blamed by the loop.

| domain | operator | failure | removed | rule | n=100 | n=300 | n=1000 | n=3000 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| switches | turn_on | off | `locked(S)` | E0 rule, any support | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | off | `locked(S)` | E0b, any support | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | off | `locked(S)` | E0b, support >= 1 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | off | `locked(S)` | E0b, support >= 2 | 0/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | on | `locked(S)` | E0 rule, any support | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | on | `locked(S)` | E0b, any support | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | on | `locked(S)` | E0b, support >= 1 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| switches | turn_on | on | `locked(S)` | E0b, support >= 2 | 0/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(X,Pos)` | E0 rule, any support | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(X,Pos)` | E0b, any support | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(X,Pos)` | E0b, support >= 1 | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(X,Pos)` | E0b, support >= 2 | 0/10 | 2/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(hand,Pos)` | E0 rule, any support | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(hand,Pos)` | E0b, any support | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(hand,Pos)` | E0b, support >= 1 | 5/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | off | `at(hand,Pos)` | E0b, support >= 2 | 0/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(X,Pos)` | E0 rule, any support | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(X,Pos)` | E0b, any support | 7/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(X,Pos)` | E0b, support >= 1 | 3/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(X,Pos)` | E0b, support >= 2 | 0/10 | 7/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(hand,Pos)` | E0 rule, any support | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(hand,Pos)` | E0b, any support | 9/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(hand,Pos)` | E0b, support >= 1 | 7/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `at(hand,Pos)` | E0b, support >= 2 | 1/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `others:on_agent_cell` | E0 rule, any support | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `others:on_agent_cell` | E0b, any support | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `others:on_agent_cell` | E0b, support >= 1 | 1/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `others:on_agent_cell` | E0b, support >= 2 | 0/10 | 2/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | off | `at(hand,Pos)` | E0 rule, any support | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | off | `at(hand,Pos)` | E0b, any support | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | off | `at(hand,Pos)` | E0b, support >= 1 | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | off | `at(hand,Pos)` | E0b, support >= 2 | 0/10 | 8/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | on | `at(hand,Pos)` | E0 rule, any support | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | on | `at(hand,Pos)` | E0b, any support | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | on | `at(hand,Pos)` | E0b, support >= 1 | 8/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | put | on | `at(hand,Pos)` | E0b, support >= 2 | 0/10 | 8/10 | 10/10 | 10/10 | 10/10 |

### `others:count`: parent of a summary target only (Q2)

| domain | operator | failure | removed | rule | n=100 | n=300 | n=1000 | n=3000 | n=10000 |
|---|---|---|---|---|---|---|---|---|---|
| grabber_distinct | get | on | `others:count` | E0 rule, any support | 2/10 | 7/10 | 10/10 | 8/10 | 6/10 |
| grabber_distinct | get | on | `others:count` | E0b, any support | 2/10 | 5/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `others:count` | E0b, support >= 1 | 2/10 | 5/10 | 10/10 | 10/10 | 10/10 |
| grabber_distinct | get | on | `others:count` | E0b, support >= 2 | 0/10 | 5/10 | 10/10 | 10/10 | 10/10 |

### Other columns blamed on own targets with a parent removed (E0b rule, runs)

| domain | operator | removed | target | blamed | by | runs |
|---|---|---|---|---|---|---|
| - | - | - | - | - | - | - |

## Table 4. Q3: blames on summary targets, Switches, a summary column added

| rule | n | checks | exact blames | their supporting pairs | blames with support >= 2 | blamed by the loop (target-runs) |
|---|---|---|---|---|---|---|
| E0 rule | 100 | 40 | 6 | 1, 1, 1, 1, 1, 1 | 0 | 0 |
| E0 rule | 300 | 40 | 0 | - | 0 | 0 |
| E0 rule | 1000 | 40 | 0 | - | 0 | 0 |
| E0 rule | 3000 | 40 | 0 | - | 0 | 0 |
| E0 rule | 10000 | 40 | 0 | - | 0 | 0 |
| E0b rule | 100 | 40 | 0 | - | 0 | dusty(S): 4, locked(S): 32 |
| E0b rule | 300 | 40 | 0 | - | 0 | dusty(S): 14, locked(S): 48 |
| E0b rule | 1000 | 40 | 0 | - | 0 | dusty(S): 12, locked(S): 24 |
| E0b rule | 3000 | 40 | 0 | - | 0 | dusty(S): 8, locked(S): 46 |
| E0b rule | 10000 | 40 | 0 | - | 0 | dusty(S): 6, locked(S): 46 |

## Table 5. Q4: P1a, P3 class A, P4, P5 under the E0b rule

### P1a: true parents, own targets

| domain | operator | failure | checks | exact blames | unexplained conflicts | blamed by the loop |
|---|---|---|---|---|---|---|
| switches | turn_on | off | 50 | 0 | 0 | 0 |
| switches | turn_on | on | 50 | 0 | 0 | 0 |
| grabber_distinct | get | off | 50 | 0 | 0 | 0 |
| grabber_distinct | get | on | 50 | 0 | 0 | 0 |
| grabber_distinct | put | off | 50 | 0 | 0 | 0 |
| grabber_distinct | put | on | 50 | 0 | 0 | 0 |

### P3 class A: `dusty(S)` added on Switches: 0 blames in 100 checks

### P4: columns constant in scope

| domain | operator | failure | column | checks | largest coverage | status counts |
|---|---|---|---|---|---|---|
| switches | turn_on | off | `on(S)` | 250 | 0 | untested: 250 |
| switches | turn_on | on | `on(S)` | 250 | 0 | untested: 250 |
| grabber_distinct | get | off | `at(m1,Pos)` | 300 | 0 | untested: 300 |
| grabber_distinct | get | off | `held(X)` | 300 | 0 | untested: 300 |
| grabber_distinct | get | off | `stored(X)` | 300 | 0 | untested: 300 |
| grabber_distinct | get | on | `at(m1,Pos)` | 300 | 0 | untested: 300 |
| grabber_distinct | get | on | `held(X)` | 300 | 0 | untested: 300 |
| grabber_distinct | get | on | `stored(X)` | 300 | 0 | untested: 300 |
| grabber_distinct | put | off | `at(X,Pos)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | off | `at(m1,Pos)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | off | `held(X)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | off | `others:count` | 150 | 0 | untested: 150 |
| grabber_distinct | put | off | `others:required` | 150 | 0 | untested: 150 |
| grabber_distinct | put | off | `stored(X)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | on | `at(X,Pos)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | on | `at(m1,Pos)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | on | `held(X)` | 150 | 0 | untested: 150 |
| grabber_distinct | put | on | `others:count` | 150 | 0 | untested: 150 |
| grabber_distinct | put | on | `others:required` | 150 | 0 | untested: 150 |
| grabber_distinct | put | on | `stored(X)` | 150 | 0 | untested: 150 |

### P5: grabber_shared `get`, true parents, reward and done

| failure | n | unexplained conflicts | runs with one | exact blames | blamed by the loop (runs) | round-0 rejections by column and test (of 2 targets x seeds) |
|---|---|---|---|---|---|---|
| off | 100 | 2.4 [1.6, 3.2] (0-4) | 9/10 | 0 | 0 | 0 |
| off | 300 | 3.0 [1.8, 4.4] (0-6) | 9/10 | 0 | 0 | 0 |
| off | 1000 | 8.4 [7.4, 9.6] (6-12) | 10/10 | 0 | 0 | 0 |
| off | 3000 | 13.0 [11.0, 14.6] (6-16) | 10/10 | 0 | 0 | 0 |
| off | 10000 | 16.0 [16.0, 16.0] (16-16) | 10/10 | 0 | 0 | others:count fallback: 1 |
| on | 100 | 2.4 [1.6, 3.2] (0-4) | 9/10 | 0 | 0 | 0 |
| on | 300 | 3.0 [1.8, 4.4] (0-6) | 9/10 | 0 | 0 | 0 |
| on | 1000 | 8.4 [7.4, 9.6] (6-12) | 10/10 | 0 | 0 | 0 |
| on | 3000 | 13.0 [11.0, 14.6] (6-16) | 10/10 | 0 | 0 | 0 |
| on | 10000 | 16.0 [16.0, 16.0] (16-16) | 10/10 | 0 | 0 | 0 |

## Table 6. Blames on summary targets, E0b rule, true and added candidates (all seeds and n)

| domain | operator | candidate | summary target | blamed | by | checks with it |
|---|---|---|---|---|---|---|
| switches | turn_on | added others:count | next:others:count | dusty(S) | loop | 16/100 |
| switches | turn_on | added others:count | next:others:count | locked(S) | loop | 74/100 |
| switches | turn_on | added others:required | next:others:count | dusty(S) | loop | 16/100 |
| switches | turn_on | added others:required | next:others:count | locked(S) | loop | 74/100 |
| switches | turn_on | added others:required | next:others:required | dusty(S) | loop | 12/100 |
| switches | turn_on | added others:required | next:others:required | locked(S) | loop | 48/100 |

## Table 7. Q5: Noisy, true parents: share of applicable tests with p < 0.05, per draw

Cells: mean over the 5 draws (min-max); then the draw with the highest rate as k/N with its exact 95% interval.

| failure | n | seeds | tests | primary (all rows) | thinned | fallback |
|---|---|---|---|---|---|---|
| off | 100 | 200 | 2400 | 0.011 (0.010-0.012); worst 12/972 [0.006, 0.021] | 0.000 (0.000-0.000); worst 0/346 [0.000, 0.011] | 0.009 (0.008-0.010); worst 10/968 [0.005, 0.019] |
| off | 300 | 200 | 2400 | 0.029 (0.028-0.030); worst 35/1162 [0.021, 0.042] | 0.009 (0.006-0.013); worst 12/902 [0.007, 0.023] | 0.053 (0.052-0.054); worst 63/1162 [0.042, 0.069] |
| off | 1000 | 200 | 2400 | 0.048 (0.046-0.051); worst 61/1200 [0.039, 0.065] | 0.025 (0.022-0.030); worst 33/1088 [0.021, 0.042] | 0.114 (0.113-0.116); worst 139/1200 [0.098, 0.135] |
| off | 3000 | 200 | 2400 | 0.042 (0.042-0.043); worst 52/1200 [0.033, 0.056] | 0.035 (0.030-0.044); worst 52/1194 [0.033, 0.057] | 0.152 (0.150-0.154); worst 185/1200 [0.134, 0.176] |
| off | 10000 | 200 | 2400 | 0.039 (0.037-0.042); worst 50/1200 [0.031, 0.055] | 0.046 (0.043-0.049); worst 59/1200 [0.038, 0.063] | 0.253 (0.248-0.257); worst 308/1200 [0.232, 0.282] |
| on | 100 | 200 | 2400 | 0.011 (0.010-0.011); worst 11/972 [0.006, 0.020] | 0.000 (0.000-0.000); worst 0/340 [0.000, 0.011] | 0.009 (0.007-0.009); worst 9/968 [0.004, 0.018] |
| on | 300 | 200 | 2400 | 0.029 (0.028-0.032); worst 37/1162 [0.023, 0.044] | 0.008 (0.004-0.012); worst 11/914 [0.006, 0.021] | 0.051 (0.050-0.052); worst 61/1162 [0.040, 0.067] |
| on | 1000 | 200 | 2400 | 0.045 (0.043-0.047); worst 56/1200 [0.035, 0.060] | 0.022 (0.020-0.023); worst 25/1067 [0.015, 0.034] | 0.118 (0.116-0.121); worst 145/1200 [0.103, 0.141] |
| on | 3000 | 200 | 2400 | 0.043 (0.042-0.044); worst 53/1200 [0.033, 0.057] | 0.038 (0.030-0.041); worst 49/1195 [0.030, 0.054] | 0.152 (0.151-0.154); worst 185/1200 [0.134, 0.176] |
| on | 10000 | 200 | 2400 | 0.039 (0.037-0.041); worst 49/1200 [0.030, 0.054] | 0.055 (0.049-0.058); worst 70/1200 [0.046, 0.073] | 0.254 (0.252-0.257); worst 308/1200 [0.232, 0.282] |

## Table 8. Q6 and the E0 gap: Noisy, `locked(S)` removed: runs in which it rejects on reward or done

| failure | n | primary (all rows) | thinned | fallback |
|---|---|---|---|---|
| off | 100 | 7/10 | 0/10 | 0/10 |
| off | 300 | 10/10 | 0/10 | 9/10 |
| off | 1000 | 10/10 | 10/10 | 10/10 |
| off | 3000 | 10/10 | 10/10 | 10/10 |
| off | 10000 | 10/10 | 10/10 | 10/10 |
| on | 100 | 7/10 | 0/10 | 0/10 |
| on | 300 | 10/10 | 0/10 | 9/10 |
| on | 1000 | 10/10 | 10/10 | 10/10 |
| on | 3000 | 10/10 | 10/10 | 10/10 |
| on | 10000 | 10/10 | 10/10 | 10/10 |

## Table 9. Cause: other columns on Noisy with `locked(S)` removed (failure off and on pooled)

Rejections: of 40 (10 seeds, 2 targets, 2 failure settings). After the loop adds `locked(S)`: how many of the primary rejections remain.

| n | column | rejects, primary (all rows) | rejects, thinned | rejects, fallback | Cramér's V with locked(S): mean (min-max) | seeds where its test against locked(S) rejects | after locked(S) is added by the loop |
|---|---|---|---|---|---|---|---|
| 100 | `dusty(S)` | 1/40 | 0/40 | 0/40 | 0.146 (0.047-0.348) | 4/10 | 1 stop, 0 remain |
| 100 | `others:required` | 0/40 | 0/40 | 2/40 | 0.157 (0.000-0.304) | 4/10 | 0 stop, 0 remain |
| 100 | `others:count` | 4/40 | 0/40 | 0/40 | 0.263 (0.115-0.557) | 6/10 | 4 stop, 0 remain |
| 300 | `dusty(S)` | 0/40 | 0/40 | 0/40 | 0.075 (0.001-0.186) | 4/10 | 0 stop, 0 remain |
| 300 | `others:required` | 4/40 | 0/40 | 4/40 | 0.109 (0.011-0.289) | 4/10 | 4 stop, 0 remain |
| 300 | `others:count` | 4/40 | 0/40 | 2/40 | 0.146 (0.050-0.324) | 6/10 | 4 stop, 0 remain |
| 1000 | `dusty(S)` | 4/40 | 0/40 | 0/40 | 0.042 (0.002-0.081) | 4/10 | 4 stop, 0 remain |
| 1000 | `others:required` | 8/40 | 0/40 | 8/40 | 0.090 (0.033-0.231) | 6/10 | 8 stop, 0 remain |
| 1000 | `others:count` | 8/40 | 0/40 | 8/40 | 0.139 (0.048-0.291) | 9/10 | 4 stop, 4 remain |
| 3000 | `dusty(S)` | 4/40 | 0/40 | 0/40 | 0.021 (0.007-0.047) | 3/10 | 4 stop, 0 remain |
| 3000 | `others:required` | 24/40 | 0/40 | 16/40 | 0.082 (0.006-0.151) | 9/10 | 20 stop, 4 remain |
| 3000 | `others:count` | 20/40 | 0/40 | 24/40 | 0.104 (0.051-0.183) | 10/10 | 20 stop, 0 remain |
| 10000 | `dusty(S)` | 8/40 | 0/40 | 0/40 | 0.013 (0.002-0.023) | 4/10 | 8 stop, 0 remain |
| 10000 | `others:required` | 24/40 | 0/40 | 4/40 | 0.068 (0.018-0.097) | 9/10 | 24 stop, 0 remain |
| 10000 | `others:count` | 24/40 | 1/40 | 35/40 | 0.082 (0.055-0.115) | 10/10 | 24 stop, 0 remain |

### First column added by the loop (target-runs, of 40 per n)

| n | first added | count |
|---|---|---|
| 100 | locked(S) | 28 |
| 100 | nothing | 12 |
| 300 | locked(S) | 40 |
| 1000 | locked(S) | 40 |
| 3000 | locked(S) | 40 |
| 10000 | locked(S) | 40 |

