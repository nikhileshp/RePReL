# Experiment 1: tables

Git hash `08e2fc7`. Domain type: deterministic. 205 runs.

Numbers written a / b / c are the smallest, the median and the largest over the runs of the row.

## Words used

- **ground state**: the full state (all ground atoms).
- **abstract-state-action pair**: an abstract state x together with one action a.
- **result of a in s**: (reward, ended, abstract next state).
- **ground state mismatch**: two ground states s1, s2 with the same abstract state x whose results for action a differ.
- **simulator check**: the ground truth computed by setting every reachable ground state in the simulator. It is never used in a decision.
- **violating pair**: an abstract-state-action pair for which the simulator check finds a ground state mismatch among all reachable ground states.
- **detected pair**: an abstract-state-action pair for which the learner's log contains a ground state mismatch. Detected pairs are a subset of the violating pairs (deterministic domains).
- **reach**: detected pairs / violating pairs. **Visited**: share of violating pairs whose abstract state and action appear in the log at all.
- **Skolem-constant variable**: a variable whose arguments are the operator's Skolem constants or fixed objects (at(P,L), at(taxi,L) for pickup(P)). **Other-object variable**: a variable about any other object (at(Q,L)).
- Kinds of ground state mismatch, by the variables that differ between s1 and s2 (D_in: Skolem-constant variables, D_out: other-object variables): **one-suspect** (D_out empty, one variable in D_in: it is needed); **several-suspects** (D_out empty, two or more in D_in: at least one is needed); **mixed** (both non-empty: no conclusion); **other-object** (D_in empty: no Skolem-constant variable can fix the pair).
- Status of an abstract-state-action pair at the end: **fixed** (the added variables separate every mismatch); **undecided (several suspects)**; **undecided (mixed)**; **needs an other-object variable**.
- **abstraction share**: the share of G (the distinct (ground state, action) of the round's shared log, the same for every candidate) that lies in an abstract-state-action pair of the candidate holding a several-suspects, mixed or other-object mismatch. Lower is better.
- **DBN share**: per kept target, G is grouped by (the target's parents in the candidate, action); a group is open if it holds such a mismatch on the target. The share is the union over targets of the pairs of G in open groups, over |G|. Lower is better.
- Candidates are ranked by abstraction share, then DBN share, then fewest kept variables, then fewest unsupported edges, then fewest edges. Runs recorded before this ranking are marked **old scoring**.

## Runs

| condition | setting | runs | stopped because | rounds | logs in which one ground state and action had two results | final success | first evaluation with success 0.9 (steps) | final return | simulator check | steps between evaluations |
|---|---|---|---|---|---|---|---|---|---|---|
| 1a | grabber | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 1 / 1 / 1 | 2001 / 2013 / 4011 (never: 0) | 16.45 / 17.35 / 17.8 | yes | 2000 |
| 1a | switches | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.3 / 0.35 / 0.375 | - (never: 10) | -35.9 / -33.55 / -32.375 | yes | 2000 |
| 1a | taxi_p1 | 10 | {'no_change': 10} | 1 / 1 / 1 | 0 | 0.9 / 1 / 1 | 100002 / 100020 / 100059 (never: 0) | -84.01 / 5.8125 / 27.93 | yes | 20000 |
| 1a | taxi_p2 | 10 | {'no_change': 10} | 1 / 1 / 1 | 0 | 0.75 / 0.9 / 1 | 100047 / 100079 / 100148 (never: 3) | -214.52 / -42.3325 / 44.145 | yes | 20000 |
| 1a | taxi_p3 | 10 | {'no_change': 10} | 1 / 1 / 1 | 0 | 0.3 / 0.825 / 0.95 | 100007 / 100030 / 100123 (never: 6) | -588.355 / -83.815 / 30.6 | yes | 20000 |
| 1g | grabber | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 1 / 1 / 1 | 2001 / 2013 / 4011 (never: 0) | 16.45 / 17.35 / 17.8 | yes | 2000 |
| 1g | switches | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.3 / 0.35 / 0.375 | - (never: 10) | -35.9 / -33.55 / -32.375 | yes | 2000 |
| 1g | taxi_p1 | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.95 / 1 / 1 | 85045 / 90030.5 / 100005 (never: 0) | -22.955 / 27.17 / 28.06 | yes | 5000 |
| 1g | taxi_p2 | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.8 / 0.9 / 1 | 90107 / 100056 / 100213 (never: 2) | -200.21 / -43.31 / 18.325 | yes | 5000 |
| 1g | taxi_p3 | 10 | {'no_change': 10} | 2 / 2 / 3 | 0 | 0.55 / 0.775 / 1 | 90170 / 97662.5 / 100188 (never: 6) | -367.25 / -55.41 / 43.105 | yes | 5000 |

"First evaluation with success 0.9" has the resolution of the evaluation interval. In 1a and 1e the Taxi interval is 20,000 steps of a 100,000-step run, so those numbers are limited by it and say little about learning speed; 1b to 1d evaluate every 5,000 steps.

## Per operator

Edge changes are summed over the runs of the row; correct and wrong are against the simulator check.

| condition | setting | operator | final kept variables | edges added / removed / replaced | per reason | correct / wrong | abstract-state-action pairs at the end: needs an other-object variable | undecided (several suspects) | undecided (mixed) | fixed | runs in which the pairs needing an other-object variable are exactly the violating pairs | runs with such a pair that is not a violating pair | violating pairs not found to need an other-object variable | violating pairs | share of ground states in a violating pair | reach (detected pairs / violating pairs) | visited (violating pairs whose abstract state and action appear in the log) | several-suspects constraints left | kept variables found without parents | mismatches compared per log | seconds of the comparison per log | kept variables whose next value could not be compared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1a | grabber | get | {'at(X,Pos), at(hand,Pos), held(X)': 10} | 90 / 0 / 0 | {'one-suspect mismatch': 60, "one-suspect mismatch on a target's own parents": 30} | 90 / 0 | 5 / 10 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 of 10 | 0 | 4 / 6 / 11 | 16 / 16 / 16 | 0.8 / 0.8 / 0.8 | 0.3125 / 0.625 / 0.75 | rows not stored | none | none | 38 / 77 / 86 | 0.035 / 0.0455 / 0.071 | none |
| 1a | grabber | put | {'at(hand,Pos), stored(X)': 10} | 40 / 0 / 0 | {'one-suspect mismatch': 30, "one-suspect mismatch on a target's own parents": 10} | 40 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.027 / 0.0355 / 0.065 | none |
| 1a | switches | turn_on | {'locked(S), on(S)': 10} | 40 / 0 / 0 | {'one-suspect mismatch': 30, "one-suspect mismatch on a target's own parents": 10} | 40 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.015 / 0.016 / 0.016 | none |
| 1a | taxi_p1 | drop | {'at(taxi,Location), dest(P,Location), in(P,taxi)': 10} | 0 / 0 / 0 | none | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.478 / 0.58 / 0.808 | none |
| 1a | taxi_p1 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 0 / 0 / 0 | none | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.337 / 0.424 / 0.497 | none |
| 1a | taxi_p2 | drop | {'at(taxi,Location), dest(P,Location), in(P,taxi)': 10} | 0 / 0 / 0 | none | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.687 / 0.8415 / 0.897 | none |
| 1a | taxi_p2 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 0 / 0 / 0 | none | 0 / 0 | 9 / 10 / 12 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 1 of 10 | 0 | 0 / 2 / 3 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 0.75 / 0.875 / 1 | rows not stored | none | none | 252 / 334 / 428 | 0.463 / 0.6095 / 0.648 | none |
| 1a | taxi_p3 | drop | {'at(taxi,Location), dest(P,Location), in(P,taxi)': 10} | 0 / 0 / 0 | none | 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.658 / 0.8675 / 1.87 | none |
| 1a | taxi_p3 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 0 / 0 / 0 | none | 0 / 0 | 12 / 12 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 1 / 1 / 1 | rows not stored | none | none | 926 / 1258 / 1472 | 0.484 / 0.6035 / 0.711 | none |
| 1g | grabber | get | {'at(X,Pos), at(hand,Pos)': 10} | 70 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 30} | 70 / 0 | 5 / 10 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | none | none | 38 / 77 / 86 | 0.009 / 0.01 / 0.014 | none |
| 1g | grabber | put | {'at(hand,Pos)': 10} | 30 / 0 / 0 | {'one-suspect mismatch': 20, "one-suspect mismatch on a target's own parents": 10} | 30 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | none | none | 0 / 0 / 0 | 0.006 / 0.007 / 0.007 | none |
| 1g | switches | turn_on | {'locked(S)': 10} | 30 / 0 / 0 | {'one-suspect mismatch': 20, "one-suspect mismatch on a target's own parents": 10} | 30 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | none | none | 0 / 0 / 0 | 0.012 / 0.013 / 0.014 | none |
| 1g | taxi_p1 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 60 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 20} | 60 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | none | none | 0 / 0 / 0 | 0.023 / 0.0795 / 0.118 | none |
| 1g | taxi_p1 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 70 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 30} | 70 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.088 / 0.1265 / 0.19 | none |
| 1g | taxi_p2 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 60 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 20} | 60 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | none | none | 0 / 0 / 0 | 0.059 / 0.104 / 0.122 | none |
| 1g | taxi_p2 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 70 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 30} | 70 / 0 | 8 / 10 / 11 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 of 10 | 0 | 1 / 2 / 4 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 0.6667 / 0.8333 / 1 | 1 / 1 / 1 | none | none | 200 / 290 / 384 | 0.092 / 0.112 / 0.154 | none |
| 1g | taxi_p3 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 60 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 20} | 60 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | no simulator check | none | none | 0 / 0 / 0 | 0.067 / 0.108 / 0.128 | none |
| 1g | taxi_p3 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 70 / 0 / 0 | {'one-suspect mismatch': 38, "one-suspect mismatch on a target's own parents": 30, 'several suspects, later settled by data': 2} | 70 / 0 | 12 / 12 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 1 / 1 / 1 | 1 / 1 / 1 | none | none | 188 / 1122 / 2100 | 0.089 / 0.096 / 0.147 | none |

## Condition 1e: one needed edge taken away

| edge taken away (operator, parent -> target) | runs | restored | reason of the restoring change | round | runs with any other edge change | the other changes | target is compared (a kept variable, the reward or the ending) | exposed in round 0 by a one-suspect mismatch | by several-suspects mismatches only | never exposed | of these uncertain |
|---|---|---|---|---|---|---|---|---|---|---|---|
| drop: at(taxi,Location) -> at(P,Location) | 5 | 0 | {'not restored': 5} | {None: 5} | 0 | none | no | 0 | 0 | 5 | 0 |
| drop: at(taxi,Location) -> at(taxi,Location) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: at(taxi,Location) -> delivered(P) | 5 | 0 | {'not restored': 5} | {None: 5} | 0 | none | no | 0 | 0 | 5 | 0 |
| drop: at(taxi,Location) -> in(P,taxi) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: at(taxi,Location) -> reward | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: at(taxi,Location) -> terminated | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: dest(P,Location) -> at(P,Location) | 5 | 0 | {'not restored': 5} | {None: 5} | 0 | none | no | 0 | 0 | 5 | 0 |
| drop: dest(P,Location) -> delivered(P) | 5 | 0 | {'not restored': 5} | {None: 5} | 0 | none | no | 0 | 0 | 5 | 0 |
| drop: dest(P,Location) -> dest(P,Location) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: dest(P,Location) -> in(P,taxi) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: dest(P,Location) -> reward | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| drop: dest(P,Location) -> terminated | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(P,Location) -> at(P,Location) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(P,Location) -> in(P,taxi) | 5 | 0 | {'not restored': 5} | {None: 5} | 0 | none | no | 0 | 0 | 5 | 0 |
| pickup: at(P,Location) -> reward | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(P,Location) -> terminated | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(taxi,Location) -> at(P,Location) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(taxi,Location) -> at(taxi,Location) | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(taxi,Location) -> in(P,taxi) | 5 | 0 | {'not restored': 5} | {None: 5} | 0 | none | no | 0 | 0 | 5 | 0 |
| pickup: at(taxi,Location) -> reward | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |
| pickup: at(taxi,Location) -> terminated | 5 | 5 | {"one-suspect mismatch on a target's own parents": 5} | {0: 5} | 0 | none | yes | 5 | 0 | 0 | 0 |

All edges: restored in 75 of 105 runs; runs with any other edge change: 0.

The stored round holds the edge report after the repair, so "one-suspect mismatch" is read off the change itself (an edge added in round 0 on a mismatch in which one variable alone differs). An edge whose target is not compared cannot be exposed: the next value of a variable the abstraction does not keep is never a target.

## Simulator check: violating pairs per kept set

Ground states are counted per operator instance, over the states in which the operator applies. "every Skolem-constant variable" keeps them all: violating pairs left there need an other-object variable, no edge can fix them.

| setting | operator | kept variables | abstract-state-action pairs | violating pairs | share of ground states in a violating pair |
|---|---|---|---|---|---|
| grabber | get | every Skolem-constant variable | 80 | 16 | 0.8 |
| grabber | get | at(X,Pos), at(hand,Pos) | not in the simulator check | | |
| grabber | get | at(X,Pos), at(hand,Pos), held(X) | 80 | 16 | 0.8 |
| grabber | put | every Skolem-constant variable | 20 | 0 | 0.0 |
| grabber | put | at(hand,Pos) | not in the simulator check | | |
| grabber | put | at(hand,Pos), stored(X) | 20 | 0 | 0.0 |
| switches | turn_on | every Skolem-constant variable | 20 | 0 | 0.0 |
| switches | turn_on | locked(S) | not in the simulator check | | |
| switches | turn_on | locked(S), on(S) | 10 | 0 | 0.0 |
| taxi_p1 | pickup | every Skolem-constant variable | 3960 | 0 | 0.0 |
| taxi_p1 | pickup | at(P,Location), at(taxi,Location) | 1320 | 0 | 0.0 |
| taxi_p1 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p1 | drop | at(taxi,Location), dest(P,Location) | not in the simulator check | | |
| taxi_p1 | drop | at(taxi,Location), dest(P,Location), in(P,taxi) | 1320 | 0 | 0.0 |
| taxi_p2 | pickup | every Skolem-constant variable | 3960 | 36 | 0.05455 |
| taxi_p2 | pickup | at(P,Location), at(taxi,Location) | 1320 | 12 | 0.05455 |
| taxi_p2 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p2 | drop | at(taxi,Location), dest(P,Location) | not in the simulator check | | |
| taxi_p2 | drop | at(taxi,Location), dest(P,Location), in(P,taxi) | 1320 | 0 | 0.0 |
| taxi_p3 | pickup | every Skolem-constant variable | 3960 | 36 | 0.05455 |
| taxi_p3 | pickup | at(P,Location), at(taxi,Location) | 1320 | 12 | 0.05455 |
| taxi_p3 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p3 | drop | at(taxi,Location), dest(P,Location) | not in the simulator check | | |
| taxi_p3 | drop | at(taxi,Location), dest(P,Location), in(P,taxi) | 1320 | 0 | 0.0 |

## Reference rows (no loop)

| abstraction | setting | runs | final success | first evaluation with success 0.9 (steps) | final return | table size per operator |
|---|---|---|---|---|---|---|
| dfoci | taxi_p1 | 10 | 0.9 / 1 / 1 | 100002 / 100020 / 100059 (never: 0) | -84.01 / 5.8125 / 27.93 | {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'} |
| dfoci | taxi_p2 | 10 | 0.75 / 0.9 / 1 | 100047 / 100079 / 100148 (never: 3) | -214.52 / -42.3325 / 44.145 | {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'} |
| dfoci | taxi_p3 | 10 | 0.3 / 0.825 / 0.95 | 100007 / 100030 / 100123 (never: 6) | -588.355 / -83.815 / 30.6 | {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'} |
| none | switches | 10 | 0.285 / 0.335 / 0.39 | - (never: 10) | -36.645 / -34.275 / -31.765 | {'turn_on': '108 / 111.5 / 112'} |
| none | taxi_p1 | 10 | 0 / 0.15 / 0.35 | - (never: 10) | -835.83 / -534.78 / -422.895 | {'pickup': '660 / 660 / 660', 'drop': '220 / 220 / 220'} |
| none | taxi_p2 | 10 | 0 / 0 / 0 | - (never: 10) | -670.8 / -566.05 / -471.3 | {'pickup': '3791 / 3890 / 4350', 'drop': '3188 / 3554.5 / 3781'} |
| none | taxi_p3 | 10 | 0 / 0 / 0 | - (never: 10) | -459.4 / -422.55 / -394.5 | {'pickup': '3608 / 4132.5 / 4491', 'drop': '5615 / 5909 / 6275'} |

Table sizes of the loop's final abstraction (final training run):

- 1a, grabber: {'get': '20 / 20 / 20', 'put': '5 / 5 / 5'}
- 1a, switches: {'turn_on': '2 / 2 / 2'}
- 1a, taxi_p1: {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'}
- 1a, taxi_p2: {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'}
- 1a, taxi_p3: {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'}
- 1g, grabber: {'get': '20 / 20 / 20', 'put': '5 / 5 / 5'}
- 1g, switches: {'turn_on': '2 / 2 / 2'}
- 1g, taxi_p1: {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'}
- 1g, taxi_p2: {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'}
- 1g, taxi_p3: {'pickup': '220 / 220 / 220', 'drop': '220 / 220 / 220'}
