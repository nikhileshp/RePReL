# Experiment 1: tables

Git hash `2a01a18`. Domain type: deterministic. 100 runs.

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
| 1b | grabber | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 1 / 1 / 1 | 2001 / 2013 / 4011 (never: 0) | 16.45 / 17.35 / 17.8 | yes | 2000 |
| 1b | switches | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.3 / 0.35 / 0.375 | - (never: 10) | -35.9 / -33.55 / -32.375 | yes | 2000 |
| 1b | taxi_p1 | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.95 / 1 / 1 | 85045 / 90030.5 / 100005 (never: 0) | -22.955 / 27.17 / 28.06 | yes | 5000 |
| 1b | taxi_p2 | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.8 / 0.9 / 1 | 90107 / 100056 / 100213 (never: 2) | -200.21 / -43.31 / 18.325 | yes | 5000 |
| 1b | taxi_p3 | 10 | {'no_change': 10} | 2 / 2 / 3 | 0 | 0.55 / 0.775 / 1 | 90170 / 97662.5 / 100188 (never: 6) | -367.25 / -55.41 / 43.105 | yes | 5000 |
| 1d | grabber | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 1 / 1 / 1 | 2001 / 2013 / 4011 (never: 0) | 16.45 / 17.35 / 17.8 | yes | 2000 |
| 1d | switches | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.3 / 0.35 / 0.375 | - (never: 10) | -35.9 / -33.55 / -32.375 | yes | 2000 |
| 1d | taxi_p1 | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.95 / 1 / 1 | 85045 / 90030.5 / 100005 (never: 0) | -22.955 / 27.17 / 28.06 | yes | 5000 |
| 1d | taxi_p2 | 10 | {'no_change': 10} | 2 / 2 / 2 | 0 | 0.8 / 0.9 / 1 | 90107 / 100056 / 100213 (never: 2) | -200.21 / -43.31 / 18.325 | yes | 5000 |
| 1d | taxi_p3 | 10 | {'no_change': 10} | 2 / 2 / 3 | 0 | 0.55 / 0.775 / 1 | 90170 / 97662.5 / 100188 (never: 6) | -367.25 / -55.41 / 43.105 | yes | 5000 |

"First evaluation with success 0.9" has the resolution of the evaluation interval. In 1a and 1e the Taxi interval is 20,000 steps of a 100,000-step run, so those numbers are limited by it and say little about learning speed; 1b to 1d evaluate every 5,000 steps.

## Per operator

Edge changes are summed over the runs of the row; correct and wrong are against the simulator check.

| condition | setting | operator | final kept variables | edges added / removed / replaced | per reason | correct / wrong | abstract-state-action pairs at the end: needs an other-object variable | undecided (several suspects) | undecided (mixed) | fixed | runs in which the pairs needing an other-object variable are exactly the violating pairs | runs with such a pair that is not a violating pair | violating pairs not found to need an other-object variable | violating pairs | share of ground states in a violating pair | reach (detected pairs / violating pairs) | visited (violating pairs whose abstract state and action appear in the log) | several-suspects constraints left | kept variables found without parents | mismatches compared per log | seconds of the comparison per log | kept variables whose next value could not be compared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b | grabber | get | {'at(X,Pos), at(hand,Pos)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 5 / 10 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 of 10 | 0 | 4 / 6 / 11 | 16 / 16 / 16 | 0.8 / 0.8 / 0.8 | 0.3125 / 0.625 / 0.75 | 1 / 1 / 1 | none | none | 38 / 83 / 96 | 0.009 / 0.0155 / 0.028 | none |
| 1b | grabber | put | {'at(hand,Pos)': 4, 'at(hand,Pos), held(X), stored(X)': 6} | 26 / 0 / 0 | {'one-suspect mismatch': 8, "one-suspect mismatch on a target's own parents": 18} | 26 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.001 / 0.005 / 0.011 | none |
| 1b | switches | turn_on | {'locked(S), on(S)': 10} | 27 / 0 / 0 | {"one-suspect mismatch on a target's own parents": 27} | 27 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.015 / 0.016 / 0.018 | none |
| 1b | taxi_p1 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.023 / 0.0805 / 0.12 | none |
| 1b | taxi_p1 | pickup | {'at(P,Location), at(taxi,Location)': 7, 'at(P,Location), at(taxi,Location), in(P,taxi)': 3} | 46 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 6} | 46 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.093 / 0.141 / 0.201 | none |
| 1b | taxi_p2 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.059 / 0.105 / 0.123 | none |
| 1b | taxi_p2 | pickup | {'at(P,Location), at(taxi,Location)': 7, 'at(P,Location), at(taxi,Location), in(P,taxi)': 3} | 46 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 6} | 46 / 0 | 8 / 10 / 11 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 of 10 | 0 | 1 / 2 / 4 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 0.6667 / 0.8333 / 1 | 1 / 1 / 1 | none | none | 200 / 290 / 384 | 0.092 / 0.118 / 0.186 | none |
| 1b | taxi_p3 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.068 / 0.112 / 0.118 | none |
| 1b | taxi_p3 | pickup | {'at(P,Location), at(taxi,Location)': 7, 'at(P,Location), at(taxi,Location), in(P,taxi)': 3} | 46 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 6} | 46 / 0 | 12 / 12 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 1 / 1 / 1 | 1 / 1 / 1 | none | none | 188 / 1122 / 2100 | 0.094 / 0.109 / 0.154 | none |
| 1d | grabber | get | {'at(X,Pos), at(hand,Pos)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 5 / 10 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 of 10 | 0 | 4 / 6 / 11 | 16 / 16 / 16 | 0.8 / 0.8 / 0.8 | 0.3125 / 0.625 / 0.75 | 1 / 1 / 1 | none | {'stored(X)': 3} | 38 / 83 / 96 | 0.009 / 0.02 / 0.023 | none |
| 1d | grabber | put | {'at(hand,Pos)': 10} | 27 / 33 / 0 | {"one-suspect mismatch on a target's own parents": 27, 'removal': 33} | 60 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.001 / 0.0035 / 0.007 | none |
| 1d | switches | turn_on | {'locked(S)': 10} | 27 / 20 / 0 | {"one-suspect mismatch on a target's own parents": 27, 'removal': 20} | 47 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.012 / 0.013 / 0.016 | none |
| 1d | taxi_p1 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.023 / 0.0785 / 0.117 | none |
| 1d | taxi_p1 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 50 / 28 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10, 'removal': 28} | 78 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.092 / 0.1335 / 0.184 | none |
| 1d | taxi_p2 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.062 / 0.108 / 0.119 | none |
| 1d | taxi_p2 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 50 / 20 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10, 'removal': 20} | 70 / 0 | 8 / 10 / 11 | 0 / 0 / 0 | 0 / 0 / 1 | 0 / 0 / 0 | 0 of 10 | 0 | 1 / 2 / 4 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 0.6667 / 0.8333 / 1 | 1 / 1 / 1 | none | {'delivered(P)': 7} | 200 / 290 / 384 | 0.092 / 0.112 / 0.153 | none |
| 1d | taxi_p3 | drop | {'at(taxi,Location), dest(P,Location)': 10} | 50 / 0 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10} | 50 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.079 / 0.114 / 0.125 | none |
| 1d | taxi_p3 | pickup | {'at(P,Location), at(taxi,Location)': 10} | 50 / 20 / 0 | {'one-suspect mismatch': 40, "one-suspect mismatch on a target's own parents": 10, 'removal': 20} | 70 / 0 | 12 / 12 / 12 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 10 of 10 | 0 | 0 / 0 / 0 | 12 / 12 / 12 | 0.05455 / 0.05455 / 0.05455 | 1 / 1 / 1 | 1 / 1 / 1 | none | {'delivered(P)': 7} | 188 / 1122 / 2100 | 0.09 / 0.104 / 0.159 | none |

## Simulator check: violating pairs per kept set

Ground states are counted per operator instance, over the states in which the operator applies. "every Skolem-constant variable" keeps them all: violating pairs left there need an other-object variable, no edge can fix them.

| setting | operator | kept variables | abstract-state-action pairs | violating pairs | share of ground states in a violating pair |
|---|---|---|---|---|---|
| grabber | get | every Skolem-constant variable | 80 | 16 | 0.8 |
| grabber | get | at(X,Pos), at(hand,Pos) | 80 | 16 | 0.8 |
| grabber | put | every Skolem-constant variable | 20 | 0 | 0.0 |
| grabber | put | at(hand,Pos) | 20 | 0 | 0.0 |
| grabber | put | at(hand,Pos), held(X), stored(X) | 20 | 0 | 0.0 |
| switches | turn_on | every Skolem-constant variable | 20 | 0 | 0.0 |
| switches | turn_on | locked(S) | 10 | 0 | 0.0 |
| switches | turn_on | locked(S), on(S) | 10 | 0 | 0.0 |
| taxi_p1 | pickup | every Skolem-constant variable | 3960 | 0 | 0.0 |
| taxi_p1 | pickup | at(P,Location), at(taxi,Location) | 1320 | 0 | 0.0 |
| taxi_p1 | pickup | at(P,Location), at(taxi,Location), in(P,taxi) | 1320 | 0 | 0.0 |
| taxi_p1 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p1 | drop | at(taxi,Location), dest(P,Location) | 1320 | 0 | 0.0 |
| taxi_p2 | pickup | every Skolem-constant variable | 3960 | 36 | 0.05455 |
| taxi_p2 | pickup | at(P,Location), at(taxi,Location) | 1320 | 12 | 0.05455 |
| taxi_p2 | pickup | at(P,Location), at(taxi,Location), in(P,taxi) | 1320 | 12 | 0.05455 |
| taxi_p2 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p2 | drop | at(taxi,Location), dest(P,Location) | 1320 | 0 | 0.0 |
| taxi_p3 | pickup | every Skolem-constant variable | 3960 | 36 | 0.05455 |
| taxi_p3 | pickup | at(P,Location), at(taxi,Location) | 1320 | 12 | 0.05455 |
| taxi_p3 | pickup | at(P,Location), at(taxi,Location), in(P,taxi) | 1320 | 12 | 0.05455 |
| taxi_p3 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p3 | drop | at(taxi,Location), dest(P,Location) | 1320 | 0 | 0.0 |

## Starting DBNs from the LLM, per generation

| domain | generation | operator | model | temperature | max tokens | context | distinct DBNs | calls | unreadable answers | retries | failures | duplicates | tokens per call | seconds per call | reasoning tokens | answer tokens | token split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grabber | 0 | get | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 584 | 182.9 | 0 | 1753 | estimated_by_chars |
| grabber | 0 | put | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 6 | 0 | 0 | 0 | 3 | 673 | 213.2 | 0 | 4040 | estimated_by_chars |
| grabber | 1 | get | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 652 | 208.8 | 0 | 1955 | estimated_by_chars |
| grabber | 1 | put | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 4 | 0 | 0 | 0 | 1 | 658 | 212.3 | 0 | 2633 | estimated_by_chars |
| grabber | 2 | get | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 584 | 184.0 | 0 | 1753 | estimated_by_chars |
| grabber | 2 | put | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 4 | 0 | 0 | 0 | 1 | 724 | 231.7 | 0 | 2897 | estimated_by_chars |
| switches | 0 | turn_on | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 403 | 126.8 | 0 | 1208 | estimated_by_chars |
| switches | 1 | turn_on | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 376 | 112.3 | 0 | 1127 | estimated_by_chars |
| switches | 2 | turn_on | llama3.3:70b | 0.7 | 2000 | 24576 | 2 | 6 | 0 | 0 | 0 | 4 | 337 | 101.2 | 0 | 2024 | estimated_by_chars |
| taxi | 0 | pickup | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 695 | 151.7 | 0 | 2084 | estimated_by_chars |
| taxi | 0 | drop | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 581 | 139.2 | 0 | 1742 | estimated_by_chars |
| taxi | 1 | pickup | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 711 | 200.3 | 0 | 2132 | estimated_by_chars |
| taxi | 1 | drop | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 5 | 0 | 0 | 0 | 2 | 627 | 196.2 | 0 | 3134 | estimated_by_chars |
| taxi | 2 | pickup | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 4 | 0 | 0 | 0 | 1 | 751 | 224.3 | 0 | 3003 | estimated_by_chars |
| taxi | 2 | drop | llama3.3:70b | 0.7 | 2000 | 24576 | 3 | 4 | 0 | 0 | 0 | 1 | 695 | 217.3 | 0 | 2779 | estimated_by_chars |

## LLM conditions, per operator

Sums are over the runs of the row. "best" is the candidate placed first in the last round; "all" is every candidate.

| condition | setting | operator | runs | starting candidates | wrong edges added (best / all) | rounds until no several-suspects constraint is left | runs that never got there | several-suspects constraints at the end | LLM picks among several suspects, all: correct / wrong / unconfirmed / no true parent offered | removals, all: removed / harmful / added again | how often the best candidate changed | top two ranked again on their own logs (runs per outcome) | share of the candidate's abstract-state-action pairs that appear in the shared log, last round | scoring (runs) | groups resolved only through a mixed pair (best, last round) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b | grabber | get | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'flips': 3, 'holds': 7} | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1b | grabber | put | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 10} | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1b | switches | turn_on | 10 | 2 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 4, 'level': 6} | 0.6 / 0.6 / 0.6 | {'shares': 10} | 0 |
| 1b | taxi_p1 | drop | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 10} | 0.9992 / 1 / 1 | {'shares': 10} | 0 |
| 1b | taxi_p1 | pickup | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 10} | 0.9992 / 1 / 1 | {'shares': 10} | 0 |
| 1b | taxi_p2 | drop | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 10} | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1b | taxi_p2 | pickup | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 6, 'flips': 4} | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1b | taxi_p3 | drop | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 10} | 1 / 1 / 1 | {'shares': 10} | 3 |
| 1b | taxi_p3 | pickup | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 2 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 7, 'flips': 3} | 1 / 1 / 1 | {'shares': 10} | 10 |
| 1d | grabber | get | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 23 / 0 / 0 | 0 / 0 / 0 | - | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1d | grabber | put | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 71 / 0 / 0 | 0 / 0 / 0 | - | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1d | switches | turn_on | 10 | 2 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 50 / 0 / 0 | 0 / 0 / 0 | - | 0.6 / 0.6 / 0.6 | {'shares': 10} | 0 |
| 1d | taxi_p1 | drop | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | - | 0.9992 / 1 / 1 | {'shares': 10} | 0 |
| 1d | taxi_p1 | pickup | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 54 / 0 / 0 | 0 / 0 / 0 | - | 0.9992 / 1 / 1 | {'shares': 10} | 0 |
| 1d | taxi_p2 | drop | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | - | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1d | taxi_p2 | pickup | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 44 / 0 / 0 | 0 / 0 / 0 | - | 1 / 1 / 1 | {'shares': 10} | 0 |
| 1d | taxi_p3 | drop | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | - | 1 / 1 / 1 | {'shares': 10} | 3 |
| 1d | taxi_p3 | pickup | 10 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 2 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 44 / 0 / 0 | 0 / 0 / 1 | - | 1 / 1 / 1 | {'shares': 10} | 10 |

## Scores of the candidates, per round

Ranked by the first five numbers in order; the rest are for comparison only.

| run | operator | round | candidate | place | abstraction share | DBN share | kept variables | unsupported edges | edges | abstraction share (rows) | DBN share (rows) | unresolved groups (earlier rule) | groups resolved only through a mixed pair | distinct (ground state, action) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b_grabber_3000 | get | 0 | 0 | 0 | 0.157 | 0.157 | 2 | 0 | 15 | 0.284 | 0.284 | 12 | 0 | 363 |
| 1b_grabber_3000 | get | 0 | 1 | 1 | 0.157 | 0.157 | 3 | 1 | 17 | 0.284 | 0.284 | 12 | 0 | 363 |
| 1b_grabber_3000 | get | 0 | 2 | 2 | 0.157 | 0.157 | 3 | 1 | 19 | 0.284 | 0.284 | 12 | 0 | 363 |
| 1b_grabber_3000 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 98 |
| 1b_grabber_3000 | put | 0 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 98 |
| 1b_grabber_3000 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 98 |
| 1b_grabber_3000 | get | 1 | 0 | 0 | 0.131 | 0.131 | 2 | 0 | 15 | 0.040 | 0.040 | 10 | 0 | 360 |
| 1b_grabber_3000 | get | 1 | 1 | 1 | 0.131 | 0.131 | 3 | 1 | 17 | 0.040 | 0.040 | 10 | 0 | 360 |
| 1b_grabber_3000 | get | 1 | 2 | 2 | 0.131 | 0.131 | 3 | 1 | 19 | 0.040 | 0.040 | 10 | 0 | 360 |
| 1b_grabber_3000 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3000 | put | 1 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3000 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3001 | get | 0 | 0 | 2 | 0.164 | 0.164 | 4 | 2 | 20 | 0.268 | 0.268 | 12 | 0 | 365 |
| 1b_grabber_3001 | get | 0 | 1 | 0 | 0.164 | 0.164 | 2 | 0 | 16 | 0.268 | 0.268 | 12 | 0 | 365 |
| 1b_grabber_3001 | get | 0 | 2 | 1 | 0.164 | 0.164 | 3 | 1 | 19 | 0.268 | 0.268 | 12 | 0 | 365 |
| 1b_grabber_3001 | put | 0 | 0 | 2 | 0.000 | 0.000 | 4 | 6 | 16 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1b_grabber_3001 | put | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1b_grabber_3001 | put | 0 | 2 | 1 | 0.000 | 0.000 | 3 | 6 | 17 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1b_grabber_3001 | get | 1 | 0 | 2 | 0.127 | 0.127 | 4 | 2 | 20 | 0.036 | 0.036 | 11 | 0 | 339 |
| 1b_grabber_3001 | get | 1 | 1 | 0 | 0.127 | 0.127 | 2 | 0 | 16 | 0.036 | 0.036 | 11 | 0 | 339 |
| 1b_grabber_3001 | get | 1 | 2 | 1 | 0.127 | 0.127 | 3 | 1 | 19 | 0.036 | 0.036 | 11 | 0 | 339 |
| 1b_grabber_3001 | put | 1 | 0 | 2 | 0.000 | 0.000 | 4 | 6 | 16 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3001 | put | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3001 | put | 1 | 2 | 1 | 0.000 | 0.000 | 3 | 6 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3002 | get | 0 | 0 | 0 | 0.156 | 0.156 | 2 | 0 | 15 | 0.273 | 0.273 | 12 | 0 | 366 |
| 1b_grabber_3002 | get | 0 | 1 | 2 | 0.156 | 0.156 | 3 | 1 | 19 | 0.273 | 0.273 | 12 | 0 | 366 |
| 1b_grabber_3002 | get | 0 | 2 | 1 | 0.156 | 0.156 | 3 | 1 | 17 | 0.273 | 0.273 | 12 | 0 | 366 |
| 1b_grabber_3002 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 5 | 18 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1b_grabber_3002 | put | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1b_grabber_3002 | put | 0 | 2 | 2 | 0.000 | 0.000 | 3 | 6 | 19 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1b_grabber_3002 | get | 1 | 0 | 0 | 0.128 | 0.128 | 2 | 0 | 15 | 0.039 | 0.039 | 10 | 0 | 337 |
| 1b_grabber_3002 | get | 1 | 1 | 2 | 0.128 | 0.128 | 3 | 1 | 19 | 0.039 | 0.039 | 10 | 0 | 337 |
| 1b_grabber_3002 | get | 1 | 2 | 1 | 0.128 | 0.128 | 3 | 1 | 17 | 0.039 | 0.039 | 10 | 0 | 337 |
| 1b_grabber_3002 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 5 | 18 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3002 | put | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3002 | put | 1 | 2 | 2 | 0.000 | 0.000 | 3 | 6 | 19 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3003 | get | 0 | 0 | 0 | 0.164 | 0.164 | 2 | 0 | 15 | 0.261 | 0.261 | 12 | 0 | 354 |
| 1b_grabber_3003 | get | 0 | 1 | 1 | 0.164 | 0.164 | 3 | 1 | 17 | 0.261 | 0.261 | 12 | 0 | 354 |
| 1b_grabber_3003 | get | 0 | 2 | 2 | 0.164 | 0.164 | 3 | 1 | 19 | 0.261 | 0.261 | 12 | 0 | 354 |
| 1b_grabber_3003 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1b_grabber_3003 | put | 0 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1b_grabber_3003 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1b_grabber_3003 | get | 1 | 0 | 0 | 0.144 | 0.144 | 2 | 0 | 15 | 0.043 | 0.043 | 12 | 0 | 348 |
| 1b_grabber_3003 | get | 1 | 1 | 1 | 0.144 | 0.144 | 3 | 1 | 17 | 0.043 | 0.043 | 12 | 0 | 348 |
| 1b_grabber_3003 | get | 1 | 2 | 2 | 0.144 | 0.144 | 3 | 1 | 19 | 0.043 | 0.043 | 12 | 0 | 348 |
| 1b_grabber_3003 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3003 | put | 1 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3003 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3004 | get | 0 | 0 | 2 | 0.161 | 0.161 | 4 | 2 | 20 | 0.261 | 0.261 | 12 | 0 | 373 |
| 1b_grabber_3004 | get | 0 | 1 | 0 | 0.161 | 0.161 | 2 | 0 | 16 | 0.261 | 0.261 | 12 | 0 | 373 |
| 1b_grabber_3004 | get | 0 | 2 | 1 | 0.161 | 0.161 | 3 | 1 | 19 | 0.261 | 0.261 | 12 | 0 | 373 |
| 1b_grabber_3004 | put | 0 | 0 | 2 | 0.000 | 0.000 | 4 | 6 | 16 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1b_grabber_3004 | put | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1b_grabber_3004 | put | 0 | 2 | 1 | 0.000 | 0.000 | 3 | 6 | 17 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1b_grabber_3004 | get | 1 | 0 | 2 | 0.147 | 0.147 | 4 | 2 | 20 | 0.043 | 0.043 | 12 | 0 | 334 |
| 1b_grabber_3004 | get | 1 | 1 | 0 | 0.147 | 0.147 | 2 | 0 | 16 | 0.043 | 0.043 | 12 | 0 | 334 |
| 1b_grabber_3004 | get | 1 | 2 | 1 | 0.147 | 0.147 | 3 | 1 | 19 | 0.043 | 0.043 | 12 | 0 | 334 |
| 1b_grabber_3004 | put | 1 | 0 | 2 | 0.000 | 0.000 | 4 | 6 | 16 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3004 | put | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3004 | put | 1 | 2 | 1 | 0.000 | 0.000 | 3 | 6 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3005 | get | 0 | 0 | 0 | 0.161 | 0.161 | 2 | 0 | 15 | 0.290 | 0.290 | 12 | 0 | 360 |
| 1b_grabber_3005 | get | 0 | 1 | 2 | 0.161 | 0.161 | 3 | 1 | 19 | 0.290 | 0.290 | 12 | 0 | 360 |
| 1b_grabber_3005 | get | 0 | 2 | 1 | 0.161 | 0.161 | 3 | 1 | 17 | 0.290 | 0.290 | 12 | 0 | 360 |
| 1b_grabber_3005 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 5 | 18 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3005 | put | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3005 | put | 0 | 2 | 2 | 0.000 | 0.000 | 3 | 6 | 19 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3005 | get | 1 | 0 | 0 | 0.118 | 0.118 | 2 | 0 | 15 | 0.035 | 0.035 | 10 | 0 | 356 |
| 1b_grabber_3005 | get | 1 | 1 | 2 | 0.118 | 0.118 | 3 | 1 | 19 | 0.035 | 0.035 | 10 | 0 | 356 |
| 1b_grabber_3005 | get | 1 | 2 | 1 | 0.118 | 0.118 | 3 | 1 | 17 | 0.035 | 0.035 | 10 | 0 | 356 |
| 1b_grabber_3005 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 5 | 18 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3005 | put | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3005 | put | 1 | 2 | 2 | 0.000 | 0.000 | 3 | 6 | 19 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3006 | get | 0 | 0 | 0 | 0.168 | 0.168 | 2 | 0 | 15 | 0.297 | 0.297 | 12 | 0 | 352 |
| 1b_grabber_3006 | get | 0 | 1 | 1 | 0.168 | 0.168 | 3 | 1 | 17 | 0.297 | 0.297 | 12 | 0 | 352 |
| 1b_grabber_3006 | get | 0 | 2 | 2 | 0.168 | 0.168 | 3 | 1 | 19 | 0.297 | 0.297 | 12 | 0 | 352 |
| 1b_grabber_3006 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3006 | put | 0 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3006 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3006 | get | 1 | 0 | 0 | 0.113 | 0.113 | 2 | 0 | 15 | 0.030 | 0.030 | 9 | 0 | 345 |
| 1b_grabber_3006 | get | 1 | 1 | 1 | 0.113 | 0.113 | 3 | 1 | 17 | 0.030 | 0.030 | 9 | 0 | 345 |
| 1b_grabber_3006 | get | 1 | 2 | 2 | 0.113 | 0.113 | 3 | 1 | 19 | 0.030 | 0.030 | 9 | 0 | 345 |
| 1b_grabber_3006 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3006 | put | 1 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3006 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3007 | get | 0 | 0 | 2 | 0.158 | 0.158 | 4 | 2 | 20 | 0.268 | 0.268 | 12 | 0 | 367 |
| 1b_grabber_3007 | get | 0 | 1 | 0 | 0.158 | 0.158 | 2 | 0 | 16 | 0.268 | 0.268 | 12 | 0 | 367 |
| 1b_grabber_3007 | get | 0 | 2 | 1 | 0.158 | 0.158 | 3 | 1 | 19 | 0.268 | 0.268 | 12 | 0 | 367 |
| 1b_grabber_3007 | put | 0 | 0 | 2 | 0.000 | 0.000 | 4 | 6 | 16 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3007 | put | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3007 | put | 0 | 2 | 1 | 0.000 | 0.000 | 3 | 6 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3007 | get | 1 | 0 | 2 | 0.091 | 0.091 | 4 | 2 | 20 | 0.033 | 0.033 | 7 | 0 | 339 |
| 1b_grabber_3007 | get | 1 | 1 | 0 | 0.091 | 0.091 | 2 | 0 | 16 | 0.033 | 0.033 | 7 | 0 | 339 |
| 1b_grabber_3007 | get | 1 | 2 | 1 | 0.091 | 0.091 | 3 | 1 | 19 | 0.033 | 0.033 | 7 | 0 | 339 |
| 1b_grabber_3007 | put | 1 | 0 | 2 | 0.000 | 0.000 | 4 | 6 | 16 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3007 | put | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3007 | put | 1 | 2 | 1 | 0.000 | 0.000 | 3 | 6 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3008 | get | 0 | 0 | 0 | 0.165 | 0.165 | 2 | 0 | 15 | 0.273 | 0.273 | 12 | 0 | 363 |
| 1b_grabber_3008 | get | 0 | 1 | 2 | 0.165 | 0.165 | 3 | 1 | 19 | 0.273 | 0.273 | 12 | 0 | 363 |
| 1b_grabber_3008 | get | 0 | 2 | 1 | 0.165 | 0.165 | 3 | 1 | 17 | 0.273 | 0.273 | 12 | 0 | 363 |
| 1b_grabber_3008 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 5 | 18 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3008 | put | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3008 | put | 0 | 2 | 2 | 0.000 | 0.000 | 3 | 6 | 19 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1b_grabber_3008 | get | 1 | 0 | 0 | 0.134 | 0.134 | 2 | 0 | 15 | 0.044 | 0.044 | 11 | 0 | 352 |
| 1b_grabber_3008 | get | 1 | 1 | 2 | 0.134 | 0.134 | 3 | 1 | 19 | 0.044 | 0.044 | 11 | 0 | 352 |
| 1b_grabber_3008 | get | 1 | 2 | 1 | 0.134 | 0.134 | 3 | 1 | 17 | 0.044 | 0.044 | 11 | 0 | 352 |
| 1b_grabber_3008 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 5 | 18 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3008 | put | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3008 | put | 1 | 2 | 2 | 0.000 | 0.000 | 3 | 6 | 19 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3009 | get | 0 | 0 | 0 | 0.156 | 0.156 | 2 | 0 | 15 | 0.307 | 0.307 | 12 | 0 | 366 |
| 1b_grabber_3009 | get | 0 | 1 | 1 | 0.156 | 0.156 | 3 | 1 | 17 | 0.307 | 0.307 | 12 | 0 | 366 |
| 1b_grabber_3009 | get | 0 | 2 | 2 | 0.156 | 0.156 | 3 | 1 | 19 | 0.307 | 0.307 | 12 | 0 | 366 |
| 1b_grabber_3009 | put | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3009 | put | 0 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3009 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1b_grabber_3009 | get | 1 | 0 | 0 | 0.071 | 0.071 | 2 | 0 | 15 | 0.027 | 0.027 | 5 | 0 | 340 |
| 1b_grabber_3009 | get | 1 | 1 | 1 | 0.071 | 0.071 | 3 | 1 | 17 | 0.027 | 0.027 | 5 | 0 | 340 |
| 1b_grabber_3009 | get | 1 | 2 | 2 | 0.071 | 0.071 | 3 | 1 | 19 | 0.027 | 0.027 | 5 | 0 | 340 |
| 1b_grabber_3009 | put | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 4 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3009 | put | 1 | 1 | 2 | 0.000 | 0.000 | 3 | 5 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_grabber_3009 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1b_switches_3000 | turn_on | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 223 |
| 1b_switches_3000 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 223 |
| 1b_switches_3000 | turn_on | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 223 |
| 1b_switches_3000 | turn_on | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3000 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3000 | turn_on | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3001 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1b_switches_3001 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1b_switches_3001 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1b_switches_3001 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1b_switches_3001 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1b_switches_3001 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1b_switches_3002 | turn_on | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3002 | turn_on | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3002 | turn_on | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1b_switches_3002 | turn_on | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1b_switches_3003 | turn_on | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1b_switches_3003 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1b_switches_3003 | turn_on | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1b_switches_3003 | turn_on | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 207 |
| 1b_switches_3003 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 207 |
| 1b_switches_3003 | turn_on | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 207 |
| 1b_switches_3004 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3004 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3004 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3004 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3004 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3004 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1b_switches_3005 | turn_on | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1b_switches_3005 | turn_on | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1b_switches_3005 | turn_on | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 219 |
| 1b_switches_3005 | turn_on | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 219 |
| 1b_switches_3006 | turn_on | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3006 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3006 | turn_on | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3006 | turn_on | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3006 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3006 | turn_on | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1b_switches_3007 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1b_switches_3007 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1b_switches_3007 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1b_switches_3007 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1b_switches_3007 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1b_switches_3007 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1b_switches_3008 | turn_on | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1b_switches_3008 | turn_on | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1b_switches_3008 | turn_on | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1b_switches_3008 | turn_on | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1b_switches_3009 | turn_on | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 209 |
| 1b_switches_3009 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 209 |
| 1b_switches_3009 | turn_on | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 209 |
| 1b_switches_3009 | turn_on | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 2 | 11 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1b_switches_3009 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 2 | 10 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1b_switches_3009 | turn_on | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 3 | 11 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1b_taxi_p1_3000 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3868 |
| 1b_taxi_p1_3000 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3868 |
| 1b_taxi_p1_3000 | pickup | 0 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3868 |
| 1b_taxi_p1_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1276 |
| 1b_taxi_p1_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1276 |
| 1b_taxi_p1_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1276 |
| 1b_taxi_p1_3000 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1b_taxi_p1_3000 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1b_taxi_p1_3000 | pickup | 1 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1b_taxi_p1_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3001 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3860 |
| 1b_taxi_p1_3001 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3860 |
| 1b_taxi_p1_3001 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3860 |
| 1b_taxi_p1_3001 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1287 |
| 1b_taxi_p1_3001 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1287 |
| 1b_taxi_p1_3001 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1287 |
| 1b_taxi_p1_3001 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1b_taxi_p1_3001 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1b_taxi_p1_3001 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1b_taxi_p1_3001 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3001 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3001 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3002 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3858 |
| 1b_taxi_p1_3002 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 4 | 6 | 23 | 0.000 | 0.000 | 0 | 0 | 3858 |
| 1b_taxi_p1_3002 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 4 | 4 | 20 | 0.000 | 0.000 | 0 | 0 | 3858 |
| 1b_taxi_p1_3002 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1311 |
| 1b_taxi_p1_3002 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1311 |
| 1b_taxi_p1_3002 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1311 |
| 1b_taxi_p1_3002 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1b_taxi_p1_3002 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 4 | 6 | 23 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1b_taxi_p1_3002 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 4 | 4 | 20 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1b_taxi_p1_3002 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1319 |
| 1b_taxi_p1_3002 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1319 |
| 1b_taxi_p1_3002 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1319 |
| 1b_taxi_p1_3003 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1b_taxi_p1_3003 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1b_taxi_p1_3003 | pickup | 0 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1b_taxi_p1_3003 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1306 |
| 1b_taxi_p1_3003 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1306 |
| 1b_taxi_p1_3003 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1306 |
| 1b_taxi_p1_3003 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1b_taxi_p1_3003 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1b_taxi_p1_3003 | pickup | 1 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1b_taxi_p1_3003 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3003 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3003 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3004 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3913 |
| 1b_taxi_p1_3004 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3913 |
| 1b_taxi_p1_3004 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3913 |
| 1b_taxi_p1_3004 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1313 |
| 1b_taxi_p1_3004 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1313 |
| 1b_taxi_p1_3004 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1313 |
| 1b_taxi_p1_3004 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3920 |
| 1b_taxi_p1_3004 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3920 |
| 1b_taxi_p1_3004 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3920 |
| 1b_taxi_p1_3004 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3004 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3004 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3005 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3811 |
| 1b_taxi_p1_3005 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 4 | 6 | 23 | 0.000 | 0.000 | 0 | 0 | 3811 |
| 1b_taxi_p1_3005 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 4 | 4 | 20 | 0.000 | 0.000 | 0 | 0 | 3811 |
| 1b_taxi_p1_3005 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1293 |
| 1b_taxi_p1_3005 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1293 |
| 1b_taxi_p1_3005 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1293 |
| 1b_taxi_p1_3005 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3927 |
| 1b_taxi_p1_3005 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 4 | 6 | 23 | 0.000 | 0.000 | 0 | 0 | 3927 |
| 1b_taxi_p1_3005 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 4 | 4 | 20 | 0.000 | 0.000 | 0 | 0 | 3927 |
| 1b_taxi_p1_3005 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3005 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3005 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3006 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1b_taxi_p1_3006 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1b_taxi_p1_3006 | pickup | 0 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1b_taxi_p1_3006 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1245 |
| 1b_taxi_p1_3006 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1245 |
| 1b_taxi_p1_3006 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1245 |
| 1b_taxi_p1_3006 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3944 |
| 1b_taxi_p1_3006 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3944 |
| 1b_taxi_p1_3006 | pickup | 1 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3944 |
| 1b_taxi_p1_3006 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3006 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3006 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3007 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3900 |
| 1b_taxi_p1_3007 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3900 |
| 1b_taxi_p1_3007 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3900 |
| 1b_taxi_p1_3007 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1270 |
| 1b_taxi_p1_3007 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1270 |
| 1b_taxi_p1_3007 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1270 |
| 1b_taxi_p1_3007 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3922 |
| 1b_taxi_p1_3007 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3922 |
| 1b_taxi_p1_3007 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3922 |
| 1b_taxi_p1_3007 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3007 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3007 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3008 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3863 |
| 1b_taxi_p1_3008 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 4 | 6 | 23 | 0.000 | 0.000 | 0 | 0 | 3863 |
| 1b_taxi_p1_3008 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 4 | 4 | 20 | 0.000 | 0.000 | 0 | 0 | 3863 |
| 1b_taxi_p1_3008 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1296 |
| 1b_taxi_p1_3008 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1296 |
| 1b_taxi_p1_3008 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1296 |
| 1b_taxi_p1_3008 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 3 | 2 | 19 | 0.000 | 0.000 | 0 | 0 | 3921 |
| 1b_taxi_p1_3008 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 4 | 6 | 23 | 0.000 | 0.000 | 0 | 0 | 3921 |
| 1b_taxi_p1_3008 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 4 | 4 | 20 | 0.000 | 0.000 | 0 | 0 | 3921 |
| 1b_taxi_p1_3008 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3008 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3008 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3009 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3888 |
| 1b_taxi_p1_3009 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3888 |
| 1b_taxi_p1_3009 | pickup | 0 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3888 |
| 1b_taxi_p1_3009 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1194 |
| 1b_taxi_p1_3009 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1194 |
| 1b_taxi_p1_3009 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1194 |
| 1b_taxi_p1_3009 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3902 |
| 1b_taxi_p1_3009 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 3 | 2 | 18 | 0.000 | 0.000 | 0 | 0 | 3902 |
| 1b_taxi_p1_3009 | pickup | 1 | 2 | 2 | 0.000 | 0.000 | 4 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3902 |
| 1b_taxi_p1_3009 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3009 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3009 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p2_3000 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.004 | 0.004 | 12 | 0 | 13422 |
| 1b_taxi_p2_3000 | pickup | 0 | 1 | 1 | 0.006 | 0.006 | 3 | 2 | 18 | 0.004 | 0.004 | 12 | 0 | 13422 |
| 1b_taxi_p2_3000 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 4 | 3 | 19 | 0.004 | 0.004 | 12 | 0 | 13422 |
| 1b_taxi_p2_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 7605 |
| 1b_taxi_p2_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 7605 |
| 1b_taxi_p2_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 7605 |
| 1b_taxi_p2_3000 | pickup | 1 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.006 | 0.006 | 8 | 0 | 16915 |
| 1b_taxi_p2_3000 | pickup | 1 | 1 | 1 | 0.005 | 0.005 | 3 | 2 | 18 | 0.006 | 0.006 | 8 | 0 | 16915 |
| 1b_taxi_p2_3000 | pickup | 1 | 2 | 2 | 0.005 | 0.005 | 4 | 3 | 19 | 0.006 | 0.006 | 8 | 0 | 16915 |
| 1b_taxi_p2_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14145 |
| 1b_taxi_p2_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14145 |
| 1b_taxi_p2_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14145 |
| 1b_taxi_p2_3001 | pickup | 0 | 0 | 2 | 0.005 | 0.005 | 3 | 2 | 19 | 0.004 | 0.004 | 8 | 0 | 13991 |
| 1b_taxi_p2_3001 | pickup | 0 | 1 | 1 | 0.005 | 0.005 | 2 | 0 | 19 | 0.004 | 0.004 | 8 | 0 | 13991 |
| 1b_taxi_p2_3001 | pickup | 0 | 2 | 0 | 0.005 | 0.005 | 2 | 0 | 18 | 0.004 | 0.004 | 8 | 0 | 13991 |
| 1b_taxi_p2_3001 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 8189 |
| 1b_taxi_p2_3001 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 8189 |
| 1b_taxi_p2_3001 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 8189 |
| 1b_taxi_p2_3001 | pickup | 1 | 0 | 2 | 0.005 | 0.005 | 3 | 2 | 19 | 0.006 | 0.006 | 9 | 0 | 16566 |
| 1b_taxi_p2_3001 | pickup | 1 | 1 | 1 | 0.005 | 0.005 | 2 | 0 | 19 | 0.006 | 0.006 | 9 | 0 | 16566 |
| 1b_taxi_p2_3001 | pickup | 1 | 2 | 0 | 0.005 | 0.005 | 2 | 0 | 18 | 0.006 | 0.006 | 9 | 0 | 16566 |
| 1b_taxi_p2_3001 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14291 |
| 1b_taxi_p2_3001 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14291 |
| 1b_taxi_p2_3001 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14291 |
| 1b_taxi_p2_3002 | pickup | 0 | 0 | 0 | 0.007 | 0.007 | 3 | 2 | 19 | 0.004 | 0.004 | 11 | 0 | 12970 |
| 1b_taxi_p2_3002 | pickup | 0 | 1 | 2 | 0.007 | 0.007 | 4 | 2 | 23 | 0.004 | 0.004 | 11 | 0 | 12970 |
| 1b_taxi_p2_3002 | pickup | 0 | 2 | 1 | 0.007 | 0.007 | 4 | 2 | 20 | 0.004 | 0.004 | 11 | 0 | 12970 |
| 1b_taxi_p2_3002 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 8656 |
| 1b_taxi_p2_3002 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 8656 |
| 1b_taxi_p2_3002 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 8656 |
| 1b_taxi_p2_3002 | pickup | 1 | 0 | 0 | 0.005 | 0.005 | 3 | 2 | 19 | 0.008 | 0.008 | 11 | 0 | 16803 |
| 1b_taxi_p2_3002 | pickup | 1 | 1 | 2 | 0.005 | 0.005 | 4 | 2 | 23 | 0.008 | 0.008 | 11 | 0 | 16803 |
| 1b_taxi_p2_3002 | pickup | 1 | 2 | 1 | 0.005 | 0.005 | 4 | 2 | 20 | 0.008 | 0.008 | 11 | 0 | 16803 |
| 1b_taxi_p2_3002 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14511 |
| 1b_taxi_p2_3002 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14511 |
| 1b_taxi_p2_3002 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14511 |
| 1b_taxi_p2_3003 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.004 | 0.004 | 10 | 0 | 11997 |
| 1b_taxi_p2_3003 | pickup | 0 | 1 | 1 | 0.005 | 0.005 | 3 | 2 | 18 | 0.004 | 0.004 | 10 | 0 | 11997 |
| 1b_taxi_p2_3003 | pickup | 0 | 2 | 2 | 0.005 | 0.005 | 4 | 3 | 19 | 0.004 | 0.004 | 10 | 0 | 11997 |
| 1b_taxi_p2_3003 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 9498 |
| 1b_taxi_p2_3003 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 9498 |
| 1b_taxi_p2_3003 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 9498 |
| 1b_taxi_p2_3003 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.006 | 0.006 | 10 | 0 | 17826 |
| 1b_taxi_p2_3003 | pickup | 1 | 1 | 1 | 0.006 | 0.006 | 3 | 2 | 18 | 0.006 | 0.006 | 10 | 0 | 17826 |
| 1b_taxi_p2_3003 | pickup | 1 | 2 | 2 | 0.006 | 0.006 | 4 | 3 | 19 | 0.006 | 0.006 | 10 | 0 | 17826 |
| 1b_taxi_p2_3003 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14463 |
| 1b_taxi_p2_3003 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14463 |
| 1b_taxi_p2_3003 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14463 |
| 1b_taxi_p2_3004 | pickup | 0 | 0 | 2 | 0.005 | 0.005 | 3 | 2 | 19 | 0.003 | 0.003 | 8 | 1 | 13541 |
| 1b_taxi_p2_3004 | pickup | 0 | 1 | 1 | 0.005 | 0.005 | 2 | 0 | 19 | 0.003 | 0.003 | 8 | 1 | 13541 |
| 1b_taxi_p2_3004 | pickup | 0 | 2 | 0 | 0.005 | 0.005 | 2 | 0 | 18 | 0.003 | 0.003 | 8 | 1 | 13541 |
| 1b_taxi_p2_3004 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 8308 |
| 1b_taxi_p2_3004 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 8308 |
| 1b_taxi_p2_3004 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 8308 |
| 1b_taxi_p2_3004 | pickup | 1 | 0 | 2 | 0.006 | 0.006 | 3 | 2 | 19 | 0.007 | 0.007 | 10 | 0 | 17587 |
| 1b_taxi_p2_3004 | pickup | 1 | 1 | 1 | 0.006 | 0.006 | 2 | 0 | 19 | 0.007 | 0.007 | 10 | 0 | 17587 |
| 1b_taxi_p2_3004 | pickup | 1 | 2 | 0 | 0.006 | 0.006 | 2 | 0 | 18 | 0.007 | 0.007 | 10 | 0 | 17587 |
| 1b_taxi_p2_3004 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14375 |
| 1b_taxi_p2_3004 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14375 |
| 1b_taxi_p2_3004 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14375 |
| 1b_taxi_p2_3005 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 3 | 2 | 19 | 0.003 | 0.003 | 9 | 0 | 13448 |
| 1b_taxi_p2_3005 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 2 | 23 | 0.003 | 0.003 | 9 | 0 | 13448 |
| 1b_taxi_p2_3005 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 2 | 20 | 0.003 | 0.003 | 9 | 0 | 13448 |
| 1b_taxi_p2_3005 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 7822 |
| 1b_taxi_p2_3005 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 7822 |
| 1b_taxi_p2_3005 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 7822 |
| 1b_taxi_p2_3005 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 3 | 2 | 19 | 0.008 | 0.008 | 11 | 0 | 16752 |
| 1b_taxi_p2_3005 | pickup | 1 | 1 | 2 | 0.006 | 0.006 | 4 | 2 | 23 | 0.008 | 0.008 | 11 | 0 | 16752 |
| 1b_taxi_p2_3005 | pickup | 1 | 2 | 1 | 0.006 | 0.006 | 4 | 2 | 20 | 0.008 | 0.008 | 11 | 0 | 16752 |
| 1b_taxi_p2_3005 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 13954 |
| 1b_taxi_p2_3005 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 13954 |
| 1b_taxi_p2_3005 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 13954 |
| 1b_taxi_p2_3006 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.004 | 0.004 | 10 | 2 | 12650 |
| 1b_taxi_p2_3006 | pickup | 0 | 1 | 1 | 0.006 | 0.006 | 3 | 2 | 18 | 0.004 | 0.004 | 10 | 2 | 12650 |
| 1b_taxi_p2_3006 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 4 | 3 | 19 | 0.004 | 0.004 | 10 | 2 | 12650 |
| 1b_taxi_p2_3006 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 1 | 7340 |
| 1b_taxi_p2_3006 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 1 | 7340 |
| 1b_taxi_p2_3006 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 7340 |
| 1b_taxi_p2_3006 | pickup | 1 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.006 | 0.006 | 9 | 0 | 17457 |
| 1b_taxi_p2_3006 | pickup | 1 | 1 | 1 | 0.005 | 0.005 | 3 | 2 | 18 | 0.006 | 0.006 | 9 | 0 | 17457 |
| 1b_taxi_p2_3006 | pickup | 1 | 2 | 2 | 0.005 | 0.005 | 4 | 3 | 19 | 0.006 | 0.006 | 9 | 0 | 17457 |
| 1b_taxi_p2_3006 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14626 |
| 1b_taxi_p2_3006 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14626 |
| 1b_taxi_p2_3006 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14626 |
| 1b_taxi_p2_3007 | pickup | 0 | 0 | 2 | 0.006 | 0.006 | 3 | 2 | 19 | 0.004 | 0.004 | 12 | 0 | 14676 |
| 1b_taxi_p2_3007 | pickup | 0 | 1 | 1 | 0.006 | 0.006 | 2 | 0 | 19 | 0.004 | 0.004 | 12 | 0 | 14676 |
| 1b_taxi_p2_3007 | pickup | 0 | 2 | 0 | 0.006 | 0.006 | 2 | 0 | 18 | 0.004 | 0.004 | 12 | 0 | 14676 |
| 1b_taxi_p2_3007 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 4 | 7032 |
| 1b_taxi_p2_3007 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 4 | 7032 |
| 1b_taxi_p2_3007 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 4 | 7032 |
| 1b_taxi_p2_3007 | pickup | 1 | 0 | 2 | 0.006 | 0.006 | 3 | 2 | 19 | 0.007 | 0.007 | 10 | 0 | 16920 |
| 1b_taxi_p2_3007 | pickup | 1 | 1 | 1 | 0.006 | 0.006 | 2 | 0 | 19 | 0.007 | 0.007 | 10 | 0 | 16920 |
| 1b_taxi_p2_3007 | pickup | 1 | 2 | 0 | 0.006 | 0.006 | 2 | 0 | 18 | 0.007 | 0.007 | 10 | 0 | 16920 |
| 1b_taxi_p2_3007 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 15068 |
| 1b_taxi_p2_3007 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 15068 |
| 1b_taxi_p2_3007 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 15068 |
| 1b_taxi_p2_3008 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 3 | 2 | 19 | 0.004 | 0.004 | 12 | 1 | 13816 |
| 1b_taxi_p2_3008 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 2 | 23 | 0.004 | 0.004 | 12 | 1 | 13816 |
| 1b_taxi_p2_3008 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 2 | 20 | 0.004 | 0.004 | 12 | 1 | 13816 |
| 1b_taxi_p2_3008 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 8219 |
| 1b_taxi_p2_3008 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 1 | 8219 |
| 1b_taxi_p2_3008 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 1 | 8219 |
| 1b_taxi_p2_3008 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 3 | 2 | 19 | 0.008 | 0.008 | 12 | 0 | 17664 |
| 1b_taxi_p2_3008 | pickup | 1 | 1 | 2 | 0.006 | 0.006 | 4 | 2 | 23 | 0.008 | 0.008 | 12 | 0 | 17664 |
| 1b_taxi_p2_3008 | pickup | 1 | 2 | 1 | 0.006 | 0.006 | 4 | 2 | 20 | 0.008 | 0.008 | 12 | 0 | 17664 |
| 1b_taxi_p2_3008 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14160 |
| 1b_taxi_p2_3008 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14160 |
| 1b_taxi_p2_3008 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14160 |
| 1b_taxi_p2_3009 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.003 | 0.003 | 11 | 0 | 14415 |
| 1b_taxi_p2_3009 | pickup | 0 | 1 | 1 | 0.005 | 0.005 | 3 | 2 | 18 | 0.003 | 0.003 | 11 | 0 | 14415 |
| 1b_taxi_p2_3009 | pickup | 0 | 2 | 2 | 0.005 | 0.005 | 4 | 3 | 19 | 0.003 | 0.003 | 11 | 0 | 14415 |
| 1b_taxi_p2_3009 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 7225 |
| 1b_taxi_p2_3009 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 7225 |
| 1b_taxi_p2_3009 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 7225 |
| 1b_taxi_p2_3009 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.008 | 0.008 | 11 | 0 | 17291 |
| 1b_taxi_p2_3009 | pickup | 1 | 1 | 1 | 0.006 | 0.006 | 3 | 2 | 18 | 0.008 | 0.008 | 11 | 0 | 17291 |
| 1b_taxi_p2_3009 | pickup | 1 | 2 | 2 | 0.006 | 0.006 | 4 | 3 | 19 | 0.008 | 0.008 | 11 | 0 | 17291 |
| 1b_taxi_p2_3009 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14088 |
| 1b_taxi_p2_3009 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14088 |
| 1b_taxi_p2_3009 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14088 |
| 1b_taxi_p3_3000 | pickup | 0 | 0 | 0 | 0.008 | 0.008 | 1 | 0 | 15 | 0.003 | 0.003 | 4 | 0 | 12795 |
| 1b_taxi_p3_3000 | pickup | 0 | 1 | 1 | 0.008 | 0.008 | 1 | 0 | 15 | 0.003 | 0.003 | 4 | 0 | 12795 |
| 1b_taxi_p3_3000 | pickup | 0 | 2 | 2 | 0.008 | 0.008 | 2 | 1 | 16 | 0.003 | 0.003 | 4 | 0 | 12795 |
| 1b_taxi_p3_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 7 | 12458 |
| 1b_taxi_p3_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 7 | 12458 |
| 1b_taxi_p3_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 7 | 12458 |
| 1b_taxi_p3_3000 | pickup | 1 | 0 | 0 | 0.013 | 0.013 | 2 | 0 | 17 | 0.044 | 0.044 | 12 | 0 | 17411 |
| 1b_taxi_p3_3000 | pickup | 1 | 1 | 1 | 0.013 | 0.013 | 3 | 2 | 18 | 0.044 | 0.044 | 12 | 0 | 17411 |
| 1b_taxi_p3_3000 | pickup | 1 | 2 | 2 | 0.013 | 0.013 | 4 | 3 | 19 | 0.044 | 0.044 | 12 | 0 | 17411 |
| 1b_taxi_p3_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 15505 |
| 1b_taxi_p3_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 15505 |
| 1b_taxi_p3_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 15505 |
| 1b_taxi_p3_3000 | pickup | 2 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 23675 |
| 1b_taxi_p3_3000 | pickup | 2 | 1 | 1 | 0.008 | 0.008 | 3 | 2 | 18 | 0.008 | 0.008 | 12 | 0 | 23675 |
| 1b_taxi_p3_3000 | pickup | 2 | 2 | 2 | 0.008 | 0.008 | 4 | 3 | 19 | 0.008 | 0.008 | 12 | 0 | 23675 |
| 1b_taxi_p3_3000 | drop | 2 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 27206 |
| 1b_taxi_p3_3000 | drop | 2 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 27206 |
| 1b_taxi_p3_3000 | drop | 2 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27206 |
| 1b_taxi_p3_3001 | pickup | 0 | 0 | 2 | 0.004 | 0.004 | 3 | 2 | 19 | 0.002 | 0.002 | 9 | 23 | 13958 |
| 1b_taxi_p3_3001 | pickup | 0 | 1 | 1 | 0.004 | 0.004 | 2 | 0 | 19 | 0.002 | 0.002 | 9 | 23 | 13958 |
| 1b_taxi_p3_3001 | pickup | 0 | 2 | 0 | 0.004 | 0.004 | 2 | 0 | 18 | 0.002 | 0.002 | 9 | 23 | 13958 |
| 1b_taxi_p3_3001 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 12078 |
| 1b_taxi_p3_3001 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 12078 |
| 1b_taxi_p3_3001 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 12078 |
| 1b_taxi_p3_3001 | pickup | 1 | 0 | 2 | 0.008 | 0.008 | 3 | 2 | 19 | 0.008 | 0.008 | 12 | 0 | 22828 |
| 1b_taxi_p3_3001 | pickup | 1 | 1 | 1 | 0.008 | 0.008 | 2 | 0 | 19 | 0.008 | 0.008 | 12 | 0 | 22828 |
| 1b_taxi_p3_3001 | pickup | 1 | 2 | 0 | 0.008 | 0.008 | 2 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 22828 |
| 1b_taxi_p3_3001 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27543 |
| 1b_taxi_p3_3001 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 27543 |
| 1b_taxi_p3_3001 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 27543 |
| 1b_taxi_p3_3002 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 3 | 2 | 19 | 0.003 | 0.003 | 12 | 2 | 13399 |
| 1b_taxi_p3_3002 | pickup | 0 | 1 | 2 | 0.006 | 0.006 | 4 | 2 | 23 | 0.003 | 0.003 | 12 | 2 | 13399 |
| 1b_taxi_p3_3002 | pickup | 0 | 2 | 1 | 0.006 | 0.006 | 4 | 2 | 20 | 0.003 | 0.003 | 12 | 2 | 13399 |
| 1b_taxi_p3_3002 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 5 | 12165 |
| 1b_taxi_p3_3002 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 5 | 12165 |
| 1b_taxi_p3_3002 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 5 | 12165 |
| 1b_taxi_p3_3002 | pickup | 1 | 0 | 0 | 0.007 | 0.007 | 3 | 2 | 19 | 0.008 | 0.008 | 12 | 0 | 22934 |
| 1b_taxi_p3_3002 | pickup | 1 | 1 | 2 | 0.007 | 0.007 | 4 | 2 | 23 | 0.008 | 0.008 | 12 | 0 | 22934 |
| 1b_taxi_p3_3002 | pickup | 1 | 2 | 1 | 0.007 | 0.007 | 4 | 2 | 20 | 0.008 | 0.008 | 12 | 0 | 22934 |
| 1b_taxi_p3_3002 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 28192 |
| 1b_taxi_p3_3002 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 28192 |
| 1b_taxi_p3_3002 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 28192 |
| 1b_taxi_p3_3003 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.003 | 0.003 | 12 | 10 | 14647 |
| 1b_taxi_p3_3003 | pickup | 0 | 1 | 1 | 0.006 | 0.006 | 3 | 2 | 18 | 0.003 | 0.003 | 12 | 10 | 14647 |
| 1b_taxi_p3_3003 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 4 | 3 | 19 | 0.003 | 0.003 | 12 | 10 | 14647 |
| 1b_taxi_p3_3003 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 2 | 12709 |
| 1b_taxi_p3_3003 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 2 | 12709 |
| 1b_taxi_p3_3003 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 2 | 12709 |
| 1b_taxi_p3_3003 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 23738 |
| 1b_taxi_p3_3003 | pickup | 1 | 1 | 1 | 0.008 | 0.008 | 3 | 2 | 18 | 0.008 | 0.008 | 12 | 0 | 23738 |
| 1b_taxi_p3_3003 | pickup | 1 | 2 | 2 | 0.008 | 0.008 | 4 | 3 | 19 | 0.008 | 0.008 | 12 | 0 | 23738 |
| 1b_taxi_p3_3003 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 27077 |
| 1b_taxi_p3_3003 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 27077 |
| 1b_taxi_p3_3003 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27077 |
| 1b_taxi_p3_3004 | pickup | 0 | 0 | 2 | 0.007 | 0.007 | 3 | 2 | 19 | 0.005 | 0.005 | 10 | 12 | 13017 |
| 1b_taxi_p3_3004 | pickup | 0 | 1 | 1 | 0.007 | 0.007 | 2 | 0 | 19 | 0.005 | 0.005 | 10 | 12 | 13017 |
| 1b_taxi_p3_3004 | pickup | 0 | 2 | 0 | 0.007 | 0.007 | 2 | 0 | 18 | 0.005 | 0.005 | 10 | 12 | 13017 |
| 1b_taxi_p3_3004 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 13130 |
| 1b_taxi_p3_3004 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 1 | 13130 |
| 1b_taxi_p3_3004 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 1 | 13130 |
| 1b_taxi_p3_3004 | pickup | 1 | 0 | 2 | 0.008 | 0.008 | 3 | 2 | 19 | 0.008 | 0.008 | 12 | 0 | 23289 |
| 1b_taxi_p3_3004 | pickup | 1 | 1 | 1 | 0.008 | 0.008 | 2 | 0 | 19 | 0.008 | 0.008 | 12 | 0 | 23289 |
| 1b_taxi_p3_3004 | pickup | 1 | 2 | 0 | 0.008 | 0.008 | 2 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 23289 |
| 1b_taxi_p3_3004 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 28064 |
| 1b_taxi_p3_3004 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 28064 |
| 1b_taxi_p3_3004 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 28064 |
| 1b_taxi_p3_3005 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 3 | 2 | 19 | 0.003 | 0.003 | 9 | 10 | 13072 |
| 1b_taxi_p3_3005 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 2 | 23 | 0.003 | 0.003 | 9 | 10 | 13072 |
| 1b_taxi_p3_3005 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 2 | 20 | 0.003 | 0.003 | 9 | 10 | 13072 |
| 1b_taxi_p3_3005 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 2 | 13059 |
| 1b_taxi_p3_3005 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 2 | 13059 |
| 1b_taxi_p3_3005 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 2 | 13059 |
| 1b_taxi_p3_3005 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 3 | 2 | 19 | 0.007 | 0.007 | 12 | 0 | 22478 |
| 1b_taxi_p3_3005 | pickup | 1 | 1 | 2 | 0.008 | 0.008 | 4 | 2 | 23 | 0.007 | 0.007 | 12 | 0 | 22478 |
| 1b_taxi_p3_3005 | pickup | 1 | 2 | 1 | 0.008 | 0.008 | 4 | 2 | 20 | 0.007 | 0.007 | 12 | 0 | 22478 |
| 1b_taxi_p3_3005 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 26336 |
| 1b_taxi_p3_3005 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 1 | 26336 |
| 1b_taxi_p3_3005 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 1 | 26336 |
| 1b_taxi_p3_3006 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.003 | 0.003 | 11 | 6 | 13202 |
| 1b_taxi_p3_3006 | pickup | 0 | 1 | 1 | 0.006 | 0.006 | 3 | 2 | 18 | 0.003 | 0.003 | 11 | 6 | 13202 |
| 1b_taxi_p3_3006 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 4 | 3 | 19 | 0.003 | 0.003 | 11 | 6 | 13202 |
| 1b_taxi_p3_3006 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 5 | 14613 |
| 1b_taxi_p3_3006 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 5 | 14613 |
| 1b_taxi_p3_3006 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 5 | 14613 |
| 1b_taxi_p3_3006 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 10 | 22302 |
| 1b_taxi_p3_3006 | pickup | 1 | 1 | 1 | 0.008 | 0.008 | 3 | 2 | 18 | 0.008 | 0.008 | 12 | 10 | 22302 |
| 1b_taxi_p3_3006 | pickup | 1 | 2 | 2 | 0.008 | 0.008 | 4 | 3 | 19 | 0.008 | 0.008 | 12 | 10 | 22302 |
| 1b_taxi_p3_3006 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 27607 |
| 1b_taxi_p3_3006 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 27607 |
| 1b_taxi_p3_3006 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27607 |
| 1b_taxi_p3_3007 | pickup | 0 | 0 | 2 | 0.006 | 0.006 | 3 | 2 | 19 | 0.003 | 0.003 | 11 | 12 | 14361 |
| 1b_taxi_p3_3007 | pickup | 0 | 1 | 1 | 0.006 | 0.006 | 2 | 0 | 19 | 0.003 | 0.003 | 11 | 12 | 14361 |
| 1b_taxi_p3_3007 | pickup | 0 | 2 | 0 | 0.006 | 0.006 | 2 | 0 | 18 | 0.003 | 0.003 | 11 | 12 | 14361 |
| 1b_taxi_p3_3007 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 4 | 12082 |
| 1b_taxi_p3_3007 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 4 | 12082 |
| 1b_taxi_p3_3007 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 4 | 12082 |
| 1b_taxi_p3_3007 | pickup | 1 | 0 | 2 | 0.007 | 0.007 | 3 | 2 | 19 | 0.007 | 0.007 | 12 | 0 | 23516 |
| 1b_taxi_p3_3007 | pickup | 1 | 1 | 1 | 0.007 | 0.007 | 2 | 0 | 19 | 0.007 | 0.007 | 12 | 0 | 23516 |
| 1b_taxi_p3_3007 | pickup | 1 | 2 | 0 | 0.007 | 0.007 | 2 | 0 | 18 | 0.007 | 0.007 | 12 | 0 | 23516 |
| 1b_taxi_p3_3007 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 26352 |
| 1b_taxi_p3_3007 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 26352 |
| 1b_taxi_p3_3007 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 26352 |
| 1b_taxi_p3_3008 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 3 | 2 | 19 | 0.003 | 0.003 | 10 | 3 | 13678 |
| 1b_taxi_p3_3008 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 2 | 23 | 0.003 | 0.003 | 10 | 3 | 13678 |
| 1b_taxi_p3_3008 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 2 | 20 | 0.003 | 0.003 | 10 | 3 | 13678 |
| 1b_taxi_p3_3008 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 12887 |
| 1b_taxi_p3_3008 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 12887 |
| 1b_taxi_p3_3008 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 12887 |
| 1b_taxi_p3_3008 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 3 | 2 | 19 | 0.008 | 0.008 | 12 | 0 | 22830 |
| 1b_taxi_p3_3008 | pickup | 1 | 1 | 2 | 0.008 | 0.008 | 4 | 2 | 23 | 0.008 | 0.008 | 12 | 0 | 22830 |
| 1b_taxi_p3_3008 | pickup | 1 | 2 | 1 | 0.008 | 0.008 | 4 | 2 | 20 | 0.008 | 0.008 | 12 | 0 | 22830 |
| 1b_taxi_p3_3008 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 28346 |
| 1b_taxi_p3_3008 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 28346 |
| 1b_taxi_p3_3008 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 28346 |
| 1b_taxi_p3_3009 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.004 | 0.004 | 10 | 4 | 13604 |
| 1b_taxi_p3_3009 | pickup | 0 | 1 | 1 | 0.005 | 0.005 | 3 | 2 | 18 | 0.004 | 0.004 | 10 | 4 | 13604 |
| 1b_taxi_p3_3009 | pickup | 0 | 2 | 2 | 0.005 | 0.005 | 4 | 3 | 19 | 0.004 | 0.004 | 10 | 4 | 13604 |
| 1b_taxi_p3_3009 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 7 | 12584 |
| 1b_taxi_p3_3009 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 7 | 12584 |
| 1b_taxi_p3_3009 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 7 | 12584 |
| 1b_taxi_p3_3009 | pickup | 1 | 0 | 0 | 0.009 | 0.009 | 2 | 0 | 17 | 0.009 | 0.009 | 12 | 0 | 22348 |
| 1b_taxi_p3_3009 | pickup | 1 | 1 | 1 | 0.009 | 0.009 | 3 | 2 | 18 | 0.009 | 0.009 | 12 | 0 | 22348 |
| 1b_taxi_p3_3009 | pickup | 1 | 2 | 2 | 0.009 | 0.009 | 4 | 3 | 19 | 0.009 | 0.009 | 12 | 0 | 22348 |
| 1b_taxi_p3_3009 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 2 | 26639 |
| 1b_taxi_p3_3009 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 2 | 26639 |
| 1b_taxi_p3_3009 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 2 | 26639 |
| 1d_grabber_3000 | get | 0 | 0 | 0 | 0.157 | 0.157 | 2 | 0 | 15 | 0.284 | 0.284 | 12 | 0 | 363 |
| 1d_grabber_3000 | get | 0 | 1 | 1 | 0.157 | 0.157 | 3 | 0 | 16 | 0.284 | 0.284 | 12 | 0 | 363 |
| 1d_grabber_3000 | get | 0 | 2 | 2 | 0.157 | 0.157 | 3 | 0 | 18 | 0.284 | 0.284 | 12 | 0 | 363 |
| 1d_grabber_3000 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 98 |
| 1d_grabber_3000 | put | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 98 |
| 1d_grabber_3000 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 98 |
| 1d_grabber_3000 | get | 1 | 0 | 0 | 0.131 | 0.131 | 2 | 0 | 15 | 0.040 | 0.040 | 10 | 0 | 360 |
| 1d_grabber_3000 | get | 1 | 1 | 1 | 0.131 | 0.131 | 3 | 0 | 16 | 0.040 | 0.040 | 10 | 0 | 360 |
| 1d_grabber_3000 | get | 1 | 2 | 2 | 0.131 | 0.131 | 3 | 0 | 18 | 0.040 | 0.040 | 10 | 0 | 360 |
| 1d_grabber_3000 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3000 | put | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3000 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3001 | get | 0 | 0 | 2 | 0.164 | 0.164 | 4 | 0 | 18 | 0.268 | 0.268 | 12 | 0 | 365 |
| 1d_grabber_3001 | get | 0 | 1 | 0 | 0.164 | 0.164 | 2 | 0 | 16 | 0.268 | 0.268 | 12 | 0 | 365 |
| 1d_grabber_3001 | get | 0 | 2 | 1 | 0.164 | 0.164 | 3 | 0 | 18 | 0.268 | 0.268 | 12 | 0 | 365 |
| 1d_grabber_3001 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1d_grabber_3001 | put | 0 | 1 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1d_grabber_3001 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 13 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1d_grabber_3001 | get | 1 | 0 | 2 | 0.127 | 0.127 | 4 | 0 | 18 | 0.036 | 0.036 | 11 | 0 | 339 |
| 1d_grabber_3001 | get | 1 | 1 | 0 | 0.127 | 0.127 | 2 | 0 | 16 | 0.036 | 0.036 | 11 | 0 | 339 |
| 1d_grabber_3001 | get | 1 | 2 | 1 | 0.127 | 0.127 | 3 | 0 | 18 | 0.036 | 0.036 | 11 | 0 | 339 |
| 1d_grabber_3001 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3001 | put | 1 | 1 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3001 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 13 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3002 | get | 0 | 0 | 0 | 0.156 | 0.156 | 2 | 0 | 15 | 0.273 | 0.273 | 12 | 0 | 366 |
| 1d_grabber_3002 | get | 0 | 1 | 2 | 0.156 | 0.156 | 3 | 0 | 18 | 0.273 | 0.273 | 12 | 0 | 366 |
| 1d_grabber_3002 | get | 0 | 2 | 1 | 0.156 | 0.156 | 3 | 0 | 16 | 0.273 | 0.273 | 12 | 0 | 366 |
| 1d_grabber_3002 | put | 0 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1d_grabber_3002 | put | 0 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1d_grabber_3002 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1d_grabber_3002 | get | 1 | 0 | 0 | 0.128 | 0.128 | 2 | 0 | 15 | 0.039 | 0.039 | 10 | 0 | 337 |
| 1d_grabber_3002 | get | 1 | 1 | 2 | 0.128 | 0.128 | 3 | 0 | 18 | 0.039 | 0.039 | 10 | 0 | 337 |
| 1d_grabber_3002 | get | 1 | 2 | 1 | 0.128 | 0.128 | 3 | 0 | 16 | 0.039 | 0.039 | 10 | 0 | 337 |
| 1d_grabber_3002 | put | 1 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3002 | put | 1 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3002 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3003 | get | 0 | 0 | 0 | 0.164 | 0.164 | 2 | 0 | 15 | 0.261 | 0.261 | 12 | 0 | 354 |
| 1d_grabber_3003 | get | 0 | 1 | 1 | 0.164 | 0.164 | 3 | 0 | 16 | 0.261 | 0.261 | 12 | 0 | 354 |
| 1d_grabber_3003 | get | 0 | 2 | 2 | 0.164 | 0.164 | 3 | 0 | 18 | 0.261 | 0.261 | 12 | 0 | 354 |
| 1d_grabber_3003 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1d_grabber_3003 | put | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1d_grabber_3003 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 97 |
| 1d_grabber_3003 | get | 1 | 0 | 0 | 0.144 | 0.144 | 2 | 0 | 15 | 0.043 | 0.043 | 12 | 0 | 348 |
| 1d_grabber_3003 | get | 1 | 1 | 1 | 0.144 | 0.144 | 3 | 0 | 16 | 0.043 | 0.043 | 12 | 0 | 348 |
| 1d_grabber_3003 | get | 1 | 2 | 2 | 0.144 | 0.144 | 3 | 0 | 18 | 0.043 | 0.043 | 12 | 0 | 348 |
| 1d_grabber_3003 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3003 | put | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3003 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3004 | get | 0 | 0 | 2 | 0.161 | 0.161 | 4 | 0 | 18 | 0.261 | 0.261 | 12 | 0 | 373 |
| 1d_grabber_3004 | get | 0 | 1 | 0 | 0.161 | 0.161 | 2 | 0 | 16 | 0.261 | 0.261 | 12 | 0 | 373 |
| 1d_grabber_3004 | get | 0 | 2 | 1 | 0.161 | 0.161 | 3 | 0 | 18 | 0.261 | 0.261 | 12 | 0 | 373 |
| 1d_grabber_3004 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1d_grabber_3004 | put | 0 | 1 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1d_grabber_3004 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 13 | 0.000 | 0.000 | 0 | 0 | 94 |
| 1d_grabber_3004 | get | 1 | 0 | 2 | 0.147 | 0.147 | 4 | 0 | 18 | 0.043 | 0.043 | 12 | 0 | 334 |
| 1d_grabber_3004 | get | 1 | 1 | 0 | 0.147 | 0.147 | 2 | 0 | 16 | 0.043 | 0.043 | 12 | 0 | 334 |
| 1d_grabber_3004 | get | 1 | 2 | 1 | 0.147 | 0.147 | 3 | 0 | 18 | 0.043 | 0.043 | 12 | 0 | 334 |
| 1d_grabber_3004 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3004 | put | 1 | 1 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3004 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 13 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3005 | get | 0 | 0 | 0 | 0.161 | 0.161 | 2 | 0 | 15 | 0.290 | 0.290 | 12 | 0 | 360 |
| 1d_grabber_3005 | get | 0 | 1 | 2 | 0.161 | 0.161 | 3 | 0 | 18 | 0.290 | 0.290 | 12 | 0 | 360 |
| 1d_grabber_3005 | get | 0 | 2 | 1 | 0.161 | 0.161 | 3 | 0 | 16 | 0.290 | 0.290 | 12 | 0 | 360 |
| 1d_grabber_3005 | put | 0 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3005 | put | 0 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3005 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3005 | get | 1 | 0 | 0 | 0.118 | 0.118 | 2 | 0 | 15 | 0.035 | 0.035 | 10 | 0 | 356 |
| 1d_grabber_3005 | get | 1 | 1 | 2 | 0.118 | 0.118 | 3 | 0 | 18 | 0.035 | 0.035 | 10 | 0 | 356 |
| 1d_grabber_3005 | get | 1 | 2 | 1 | 0.118 | 0.118 | 3 | 0 | 16 | 0.035 | 0.035 | 10 | 0 | 356 |
| 1d_grabber_3005 | put | 1 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3005 | put | 1 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3005 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3006 | get | 0 | 0 | 0 | 0.168 | 0.168 | 2 | 0 | 15 | 0.297 | 0.297 | 12 | 0 | 352 |
| 1d_grabber_3006 | get | 0 | 1 | 1 | 0.168 | 0.168 | 3 | 0 | 16 | 0.297 | 0.297 | 12 | 0 | 352 |
| 1d_grabber_3006 | get | 0 | 2 | 2 | 0.168 | 0.168 | 3 | 0 | 18 | 0.297 | 0.297 | 12 | 0 | 352 |
| 1d_grabber_3006 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3006 | put | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3006 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3006 | get | 1 | 0 | 0 | 0.113 | 0.113 | 2 | 0 | 15 | 0.030 | 0.030 | 9 | 0 | 345 |
| 1d_grabber_3006 | get | 1 | 1 | 1 | 0.113 | 0.113 | 3 | 0 | 16 | 0.030 | 0.030 | 9 | 0 | 345 |
| 1d_grabber_3006 | get | 1 | 2 | 2 | 0.113 | 0.113 | 3 | 0 | 18 | 0.030 | 0.030 | 9 | 0 | 345 |
| 1d_grabber_3006 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3006 | put | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3006 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3007 | get | 0 | 0 | 2 | 0.158 | 0.158 | 4 | 0 | 18 | 0.268 | 0.268 | 12 | 0 | 367 |
| 1d_grabber_3007 | get | 0 | 1 | 0 | 0.158 | 0.158 | 2 | 0 | 16 | 0.268 | 0.268 | 12 | 0 | 367 |
| 1d_grabber_3007 | get | 0 | 2 | 1 | 0.158 | 0.158 | 3 | 0 | 18 | 0.268 | 0.268 | 12 | 0 | 367 |
| 1d_grabber_3007 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3007 | put | 0 | 1 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3007 | put | 0 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 13 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3007 | get | 1 | 0 | 2 | 0.091 | 0.091 | 4 | 0 | 18 | 0.033 | 0.033 | 7 | 0 | 339 |
| 1d_grabber_3007 | get | 1 | 1 | 0 | 0.091 | 0.091 | 2 | 0 | 16 | 0.033 | 0.033 | 7 | 0 | 339 |
| 1d_grabber_3007 | get | 1 | 2 | 1 | 0.091 | 0.091 | 3 | 0 | 18 | 0.033 | 0.033 | 7 | 0 | 339 |
| 1d_grabber_3007 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3007 | put | 1 | 1 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3007 | put | 1 | 2 | 0 | 0.000 | 0.000 | 1 | 0 | 13 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3008 | get | 0 | 0 | 0 | 0.165 | 0.165 | 2 | 0 | 15 | 0.273 | 0.273 | 12 | 0 | 363 |
| 1d_grabber_3008 | get | 0 | 1 | 2 | 0.165 | 0.165 | 3 | 0 | 18 | 0.273 | 0.273 | 12 | 0 | 363 |
| 1d_grabber_3008 | get | 0 | 2 | 1 | 0.165 | 0.165 | 3 | 0 | 16 | 0.273 | 0.273 | 12 | 0 | 363 |
| 1d_grabber_3008 | put | 0 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3008 | put | 0 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3008 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 96 |
| 1d_grabber_3008 | get | 1 | 0 | 0 | 0.134 | 0.134 | 2 | 0 | 15 | 0.044 | 0.044 | 11 | 0 | 352 |
| 1d_grabber_3008 | get | 1 | 1 | 2 | 0.134 | 0.134 | 3 | 0 | 18 | 0.044 | 0.044 | 11 | 0 | 352 |
| 1d_grabber_3008 | get | 1 | 2 | 1 | 0.134 | 0.134 | 3 | 0 | 16 | 0.044 | 0.044 | 11 | 0 | 352 |
| 1d_grabber_3008 | put | 1 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3008 | put | 1 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3008 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3009 | get | 0 | 0 | 0 | 0.156 | 0.156 | 2 | 0 | 15 | 0.307 | 0.307 | 12 | 0 | 366 |
| 1d_grabber_3009 | get | 0 | 1 | 1 | 0.156 | 0.156 | 3 | 0 | 16 | 0.307 | 0.307 | 12 | 0 | 366 |
| 1d_grabber_3009 | get | 0 | 2 | 2 | 0.156 | 0.156 | 3 | 0 | 18 | 0.307 | 0.307 | 12 | 0 | 366 |
| 1d_grabber_3009 | put | 0 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3009 | put | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3009 | put | 0 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 99 |
| 1d_grabber_3009 | get | 1 | 0 | 0 | 0.071 | 0.071 | 2 | 0 | 15 | 0.027 | 0.027 | 5 | 0 | 340 |
| 1d_grabber_3009 | get | 1 | 1 | 1 | 0.071 | 0.071 | 3 | 0 | 16 | 0.027 | 0.027 | 5 | 0 | 340 |
| 1d_grabber_3009 | get | 1 | 2 | 2 | 0.071 | 0.071 | 3 | 0 | 18 | 0.027 | 0.027 | 5 | 0 | 340 |
| 1d_grabber_3009 | put | 1 | 0 | 1 | 0.000 | 0.000 | 1 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3009 | put | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_grabber_3009 | put | 1 | 2 | 2 | 0.000 | 0.000 | 1 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 100 |
| 1d_switches_3000 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 223 |
| 1d_switches_3000 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 223 |
| 1d_switches_3000 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 223 |
| 1d_switches_3000 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3000 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3000 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3001 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1d_switches_3001 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1d_switches_3001 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1d_switches_3001 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1d_switches_3001 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1d_switches_3001 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1d_switches_3002 | turn_on | 0 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3002 | turn_on | 0 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3002 | turn_on | 1 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1d_switches_3002 | turn_on | 1 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 224 |
| 1d_switches_3003 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1d_switches_3003 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1d_switches_3003 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1d_switches_3003 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 207 |
| 1d_switches_3003 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 207 |
| 1d_switches_3003 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 207 |
| 1d_switches_3004 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3004 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3004 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3004 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3004 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3004 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 221 |
| 1d_switches_3005 | turn_on | 0 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1d_switches_3005 | turn_on | 0 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1d_switches_3005 | turn_on | 1 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 219 |
| 1d_switches_3005 | turn_on | 1 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 219 |
| 1d_switches_3006 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3006 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3006 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3006 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3006 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3006 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 213 |
| 1d_switches_3007 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1d_switches_3007 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1d_switches_3007 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 217 |
| 1d_switches_3007 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1d_switches_3007 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1d_switches_3007 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 220 |
| 1d_switches_3008 | turn_on | 0 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1d_switches_3008 | turn_on | 0 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 227 |
| 1d_switches_3008 | turn_on | 1 | 0 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1d_switches_3008 | turn_on | 1 | 1 | 1 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1d_switches_3009 | turn_on | 0 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 209 |
| 1d_switches_3009 | turn_on | 0 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 209 |
| 1d_switches_3009 | turn_on | 0 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 209 |
| 1d_switches_3009 | turn_on | 1 | 0 | 2 | 0.000 | 0.000 | 1 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1d_switches_3009 | turn_on | 1 | 1 | 0 | 0.000 | 0.000 | 1 | 0 | 8 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1d_switches_3009 | turn_on | 1 | 2 | 1 | 0.000 | 0.000 | 1 | 0 | 9 | 0.000 | 0.000 | 0 | 0 | 222 |
| 1d_taxi_p1_3000 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3868 |
| 1d_taxi_p1_3000 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3868 |
| 1d_taxi_p1_3000 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3868 |
| 1d_taxi_p1_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1276 |
| 1d_taxi_p1_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1276 |
| 1d_taxi_p1_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1276 |
| 1d_taxi_p1_3000 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1d_taxi_p1_3000 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1d_taxi_p1_3000 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1d_taxi_p1_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3001 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3860 |
| 1d_taxi_p1_3001 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3860 |
| 1d_taxi_p1_3001 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3860 |
| 1d_taxi_p1_3001 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1287 |
| 1d_taxi_p1_3001 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1287 |
| 1d_taxi_p1_3001 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1287 |
| 1d_taxi_p1_3001 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1d_taxi_p1_3001 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1d_taxi_p1_3001 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1d_taxi_p1_3001 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3001 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3001 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3002 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3858 |
| 1d_taxi_p1_3002 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3858 |
| 1d_taxi_p1_3002 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3858 |
| 1d_taxi_p1_3002 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1311 |
| 1d_taxi_p1_3002 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1311 |
| 1d_taxi_p1_3002 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1311 |
| 1d_taxi_p1_3002 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1d_taxi_p1_3002 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1d_taxi_p1_3002 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1d_taxi_p1_3002 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1319 |
| 1d_taxi_p1_3002 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1319 |
| 1d_taxi_p1_3002 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1319 |
| 1d_taxi_p1_3003 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1d_taxi_p1_3003 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1d_taxi_p1_3003 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3896 |
| 1d_taxi_p1_3003 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1306 |
| 1d_taxi_p1_3003 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1306 |
| 1d_taxi_p1_3003 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1306 |
| 1d_taxi_p1_3003 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1d_taxi_p1_3003 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1d_taxi_p1_3003 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1d_taxi_p1_3003 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3003 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3003 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3004 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3913 |
| 1d_taxi_p1_3004 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3913 |
| 1d_taxi_p1_3004 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3913 |
| 1d_taxi_p1_3004 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1313 |
| 1d_taxi_p1_3004 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1313 |
| 1d_taxi_p1_3004 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1313 |
| 1d_taxi_p1_3004 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3920 |
| 1d_taxi_p1_3004 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3920 |
| 1d_taxi_p1_3004 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3920 |
| 1d_taxi_p1_3004 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3004 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3004 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3005 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3811 |
| 1d_taxi_p1_3005 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3811 |
| 1d_taxi_p1_3005 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3811 |
| 1d_taxi_p1_3005 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1293 |
| 1d_taxi_p1_3005 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1293 |
| 1d_taxi_p1_3005 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1293 |
| 1d_taxi_p1_3005 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3927 |
| 1d_taxi_p1_3005 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3927 |
| 1d_taxi_p1_3005 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3927 |
| 1d_taxi_p1_3005 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3005 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3005 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3006 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1d_taxi_p1_3006 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1d_taxi_p1_3006 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3907 |
| 1d_taxi_p1_3006 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1245 |
| 1d_taxi_p1_3006 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1245 |
| 1d_taxi_p1_3006 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1245 |
| 1d_taxi_p1_3006 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3944 |
| 1d_taxi_p1_3006 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3944 |
| 1d_taxi_p1_3006 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3944 |
| 1d_taxi_p1_3006 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3006 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3006 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3007 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3900 |
| 1d_taxi_p1_3007 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3900 |
| 1d_taxi_p1_3007 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3900 |
| 1d_taxi_p1_3007 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1270 |
| 1d_taxi_p1_3007 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1270 |
| 1d_taxi_p1_3007 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1270 |
| 1d_taxi_p1_3007 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3922 |
| 1d_taxi_p1_3007 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3922 |
| 1d_taxi_p1_3007 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3922 |
| 1d_taxi_p1_3007 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3007 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3007 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3008 | pickup | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3863 |
| 1d_taxi_p1_3008 | pickup | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3863 |
| 1d_taxi_p1_3008 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3863 |
| 1d_taxi_p1_3008 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1296 |
| 1d_taxi_p1_3008 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1296 |
| 1d_taxi_p1_3008 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1296 |
| 1d_taxi_p1_3008 | pickup | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3921 |
| 1d_taxi_p1_3008 | pickup | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 19 | 0.000 | 0.000 | 0 | 0 | 3921 |
| 1d_taxi_p1_3008 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 3921 |
| 1d_taxi_p1_3008 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3008 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3008 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3009 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3888 |
| 1d_taxi_p1_3009 | pickup | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3888 |
| 1d_taxi_p1_3009 | pickup | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3888 |
| 1d_taxi_p1_3009 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1194 |
| 1d_taxi_p1_3009 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1194 |
| 1d_taxi_p1_3009 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1194 |
| 1d_taxi_p1_3009 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 3902 |
| 1d_taxi_p1_3009 | pickup | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 16 | 0.000 | 0.000 | 0 | 0 | 3902 |
| 1d_taxi_p1_3009 | pickup | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 3902 |
| 1d_taxi_p1_3009 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3009 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p1_3009 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1d_taxi_p2_3000 | pickup | 0 | 0 | 1 | 0.006 | 0.006 | 2 | 0 | 17 | 0.004 | 0.004 | 12 | 0 | 13422 |
| 1d_taxi_p2_3000 | pickup | 0 | 1 | 0 | 0.006 | 0.006 | 2 | 0 | 16 | 0.004 | 0.004 | 12 | 0 | 13422 |
| 1d_taxi_p2_3000 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 3 | 0 | 16 | 0.004 | 0.004 | 12 | 0 | 13422 |
| 1d_taxi_p2_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 7605 |
| 1d_taxi_p2_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 7605 |
| 1d_taxi_p2_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 7605 |
| 1d_taxi_p2_3000 | pickup | 1 | 0 | 1 | 0.005 | 0.005 | 2 | 0 | 17 | 0.006 | 0.006 | 8 | 0 | 16915 |
| 1d_taxi_p2_3000 | pickup | 1 | 1 | 0 | 0.005 | 0.005 | 2 | 0 | 16 | 0.006 | 0.006 | 8 | 0 | 16915 |
| 1d_taxi_p2_3000 | pickup | 1 | 2 | 2 | 0.005 | 0.005 | 3 | 0 | 16 | 0.006 | 0.006 | 8 | 0 | 16915 |
| 1d_taxi_p2_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14145 |
| 1d_taxi_p2_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14145 |
| 1d_taxi_p2_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14145 |
| 1d_taxi_p2_3001 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.004 | 0.004 | 8 | 0 | 13991 |
| 1d_taxi_p2_3001 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 2 | 0 | 19 | 0.004 | 0.004 | 8 | 0 | 13991 |
| 1d_taxi_p2_3001 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 2 | 0 | 18 | 0.004 | 0.004 | 8 | 0 | 13991 |
| 1d_taxi_p2_3001 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 8189 |
| 1d_taxi_p2_3001 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 8189 |
| 1d_taxi_p2_3001 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 8189 |
| 1d_taxi_p2_3001 | pickup | 1 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.006 | 0.006 | 9 | 0 | 16566 |
| 1d_taxi_p2_3001 | pickup | 1 | 1 | 2 | 0.005 | 0.005 | 2 | 0 | 19 | 0.006 | 0.006 | 9 | 0 | 16566 |
| 1d_taxi_p2_3001 | pickup | 1 | 2 | 1 | 0.005 | 0.005 | 2 | 0 | 18 | 0.006 | 0.006 | 9 | 0 | 16566 |
| 1d_taxi_p2_3001 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14291 |
| 1d_taxi_p2_3001 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14291 |
| 1d_taxi_p2_3001 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14291 |
| 1d_taxi_p2_3002 | pickup | 0 | 0 | 0 | 0.007 | 0.007 | 2 | 0 | 17 | 0.004 | 0.004 | 11 | 0 | 12970 |
| 1d_taxi_p2_3002 | pickup | 0 | 1 | 2 | 0.007 | 0.007 | 4 | 0 | 21 | 0.004 | 0.004 | 11 | 0 | 12970 |
| 1d_taxi_p2_3002 | pickup | 0 | 2 | 1 | 0.007 | 0.007 | 4 | 0 | 18 | 0.004 | 0.004 | 11 | 0 | 12970 |
| 1d_taxi_p2_3002 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 8656 |
| 1d_taxi_p2_3002 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 8656 |
| 1d_taxi_p2_3002 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 8656 |
| 1d_taxi_p2_3002 | pickup | 1 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.008 | 0.008 | 11 | 0 | 16803 |
| 1d_taxi_p2_3002 | pickup | 1 | 1 | 2 | 0.005 | 0.005 | 4 | 0 | 21 | 0.008 | 0.008 | 11 | 0 | 16803 |
| 1d_taxi_p2_3002 | pickup | 1 | 2 | 1 | 0.005 | 0.005 | 4 | 0 | 18 | 0.008 | 0.008 | 11 | 0 | 16803 |
| 1d_taxi_p2_3002 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14511 |
| 1d_taxi_p2_3002 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14511 |
| 1d_taxi_p2_3002 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14511 |
| 1d_taxi_p2_3003 | pickup | 0 | 0 | 1 | 0.005 | 0.005 | 2 | 0 | 17 | 0.004 | 0.004 | 10 | 0 | 11997 |
| 1d_taxi_p2_3003 | pickup | 0 | 1 | 0 | 0.005 | 0.005 | 2 | 0 | 16 | 0.004 | 0.004 | 10 | 0 | 11997 |
| 1d_taxi_p2_3003 | pickup | 0 | 2 | 2 | 0.005 | 0.005 | 3 | 0 | 16 | 0.004 | 0.004 | 10 | 0 | 11997 |
| 1d_taxi_p2_3003 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 9498 |
| 1d_taxi_p2_3003 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 9498 |
| 1d_taxi_p2_3003 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 9498 |
| 1d_taxi_p2_3003 | pickup | 1 | 0 | 1 | 0.006 | 0.006 | 2 | 0 | 17 | 0.006 | 0.006 | 10 | 0 | 17826 |
| 1d_taxi_p2_3003 | pickup | 1 | 1 | 0 | 0.006 | 0.006 | 2 | 0 | 16 | 0.006 | 0.006 | 10 | 0 | 17826 |
| 1d_taxi_p2_3003 | pickup | 1 | 2 | 2 | 0.006 | 0.006 | 3 | 0 | 16 | 0.006 | 0.006 | 10 | 0 | 17826 |
| 1d_taxi_p2_3003 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14463 |
| 1d_taxi_p2_3003 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14463 |
| 1d_taxi_p2_3003 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14463 |
| 1d_taxi_p2_3004 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.003 | 0.003 | 8 | 1 | 13541 |
| 1d_taxi_p2_3004 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 2 | 0 | 19 | 0.003 | 0.003 | 8 | 1 | 13541 |
| 1d_taxi_p2_3004 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 2 | 0 | 18 | 0.003 | 0.003 | 8 | 1 | 13541 |
| 1d_taxi_p2_3004 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 8308 |
| 1d_taxi_p2_3004 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 8308 |
| 1d_taxi_p2_3004 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 8308 |
| 1d_taxi_p2_3004 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.007 | 0.007 | 10 | 0 | 17587 |
| 1d_taxi_p2_3004 | pickup | 1 | 1 | 2 | 0.006 | 0.006 | 2 | 0 | 19 | 0.007 | 0.007 | 10 | 0 | 17587 |
| 1d_taxi_p2_3004 | pickup | 1 | 2 | 1 | 0.006 | 0.006 | 2 | 0 | 18 | 0.007 | 0.007 | 10 | 0 | 17587 |
| 1d_taxi_p2_3004 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14375 |
| 1d_taxi_p2_3004 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14375 |
| 1d_taxi_p2_3004 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14375 |
| 1d_taxi_p2_3005 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.003 | 0.003 | 9 | 0 | 13448 |
| 1d_taxi_p2_3005 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 0 | 21 | 0.003 | 0.003 | 9 | 0 | 13448 |
| 1d_taxi_p2_3005 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 0 | 18 | 0.003 | 0.003 | 9 | 0 | 13448 |
| 1d_taxi_p2_3005 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 7822 |
| 1d_taxi_p2_3005 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 7822 |
| 1d_taxi_p2_3005 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 7822 |
| 1d_taxi_p2_3005 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.008 | 0.008 | 11 | 0 | 16752 |
| 1d_taxi_p2_3005 | pickup | 1 | 1 | 2 | 0.006 | 0.006 | 4 | 0 | 21 | 0.008 | 0.008 | 11 | 0 | 16752 |
| 1d_taxi_p2_3005 | pickup | 1 | 2 | 1 | 0.006 | 0.006 | 4 | 0 | 18 | 0.008 | 0.008 | 11 | 0 | 16752 |
| 1d_taxi_p2_3005 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 13954 |
| 1d_taxi_p2_3005 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 13954 |
| 1d_taxi_p2_3005 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 13954 |
| 1d_taxi_p2_3006 | pickup | 0 | 0 | 1 | 0.006 | 0.006 | 2 | 0 | 17 | 0.004 | 0.004 | 10 | 2 | 12650 |
| 1d_taxi_p2_3006 | pickup | 0 | 1 | 0 | 0.006 | 0.006 | 2 | 0 | 16 | 0.004 | 0.004 | 10 | 2 | 12650 |
| 1d_taxi_p2_3006 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 3 | 0 | 16 | 0.004 | 0.004 | 10 | 2 | 12650 |
| 1d_taxi_p2_3006 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 1 | 7340 |
| 1d_taxi_p2_3006 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 1 | 7340 |
| 1d_taxi_p2_3006 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 7340 |
| 1d_taxi_p2_3006 | pickup | 1 | 0 | 1 | 0.005 | 0.005 | 2 | 0 | 17 | 0.006 | 0.006 | 9 | 0 | 17457 |
| 1d_taxi_p2_3006 | pickup | 1 | 1 | 0 | 0.005 | 0.005 | 2 | 0 | 16 | 0.006 | 0.006 | 9 | 0 | 17457 |
| 1d_taxi_p2_3006 | pickup | 1 | 2 | 2 | 0.005 | 0.005 | 3 | 0 | 16 | 0.006 | 0.006 | 9 | 0 | 17457 |
| 1d_taxi_p2_3006 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14626 |
| 1d_taxi_p2_3006 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14626 |
| 1d_taxi_p2_3006 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14626 |
| 1d_taxi_p2_3007 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.004 | 0.004 | 12 | 0 | 14676 |
| 1d_taxi_p2_3007 | pickup | 0 | 1 | 2 | 0.006 | 0.006 | 2 | 0 | 19 | 0.004 | 0.004 | 12 | 0 | 14676 |
| 1d_taxi_p2_3007 | pickup | 0 | 2 | 1 | 0.006 | 0.006 | 2 | 0 | 18 | 0.004 | 0.004 | 12 | 0 | 14676 |
| 1d_taxi_p2_3007 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 4 | 7032 |
| 1d_taxi_p2_3007 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 4 | 7032 |
| 1d_taxi_p2_3007 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 4 | 7032 |
| 1d_taxi_p2_3007 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.007 | 0.007 | 10 | 0 | 16920 |
| 1d_taxi_p2_3007 | pickup | 1 | 1 | 2 | 0.006 | 0.006 | 2 | 0 | 19 | 0.007 | 0.007 | 10 | 0 | 16920 |
| 1d_taxi_p2_3007 | pickup | 1 | 2 | 1 | 0.006 | 0.006 | 2 | 0 | 18 | 0.007 | 0.007 | 10 | 0 | 16920 |
| 1d_taxi_p2_3007 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 15068 |
| 1d_taxi_p2_3007 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 15068 |
| 1d_taxi_p2_3007 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 15068 |
| 1d_taxi_p2_3008 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.004 | 0.004 | 12 | 1 | 13816 |
| 1d_taxi_p2_3008 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 0 | 21 | 0.004 | 0.004 | 12 | 1 | 13816 |
| 1d_taxi_p2_3008 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 0 | 18 | 0.004 | 0.004 | 12 | 1 | 13816 |
| 1d_taxi_p2_3008 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 8219 |
| 1d_taxi_p2_3008 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 1 | 8219 |
| 1d_taxi_p2_3008 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 1 | 8219 |
| 1d_taxi_p2_3008 | pickup | 1 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 17664 |
| 1d_taxi_p2_3008 | pickup | 1 | 1 | 2 | 0.006 | 0.006 | 4 | 0 | 21 | 0.008 | 0.008 | 12 | 0 | 17664 |
| 1d_taxi_p2_3008 | pickup | 1 | 2 | 1 | 0.006 | 0.006 | 4 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 17664 |
| 1d_taxi_p2_3008 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14160 |
| 1d_taxi_p2_3008 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 14160 |
| 1d_taxi_p2_3008 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 14160 |
| 1d_taxi_p2_3009 | pickup | 0 | 0 | 1 | 0.005 | 0.005 | 2 | 0 | 17 | 0.003 | 0.003 | 11 | 0 | 14415 |
| 1d_taxi_p2_3009 | pickup | 0 | 1 | 0 | 0.005 | 0.005 | 2 | 0 | 16 | 0.003 | 0.003 | 11 | 0 | 14415 |
| 1d_taxi_p2_3009 | pickup | 0 | 2 | 2 | 0.005 | 0.005 | 3 | 0 | 16 | 0.003 | 0.003 | 11 | 0 | 14415 |
| 1d_taxi_p2_3009 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 7225 |
| 1d_taxi_p2_3009 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 7225 |
| 1d_taxi_p2_3009 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 7225 |
| 1d_taxi_p2_3009 | pickup | 1 | 0 | 1 | 0.006 | 0.006 | 2 | 0 | 17 | 0.008 | 0.008 | 11 | 0 | 17291 |
| 1d_taxi_p2_3009 | pickup | 1 | 1 | 0 | 0.006 | 0.006 | 2 | 0 | 16 | 0.008 | 0.008 | 11 | 0 | 17291 |
| 1d_taxi_p2_3009 | pickup | 1 | 2 | 2 | 0.006 | 0.006 | 3 | 0 | 16 | 0.008 | 0.008 | 11 | 0 | 17291 |
| 1d_taxi_p2_3009 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 14088 |
| 1d_taxi_p2_3009 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 14088 |
| 1d_taxi_p2_3009 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 14088 |
| 1d_taxi_p3_3000 | pickup | 0 | 0 | 0 | 0.008 | 0.008 | 1 | 0 | 15 | 0.003 | 0.003 | 4 | 0 | 12795 |
| 1d_taxi_p3_3000 | pickup | 0 | 1 | 1 | 0.008 | 0.008 | 1 | 0 | 15 | 0.003 | 0.003 | 4 | 0 | 12795 |
| 1d_taxi_p3_3000 | pickup | 0 | 2 | 2 | 0.008 | 0.008 | 2 | 0 | 15 | 0.003 | 0.003 | 4 | 0 | 12795 |
| 1d_taxi_p3_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 7 | 12458 |
| 1d_taxi_p3_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 7 | 12458 |
| 1d_taxi_p3_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 7 | 12458 |
| 1d_taxi_p3_3000 | pickup | 1 | 0 | 1 | 0.013 | 0.013 | 2 | 0 | 17 | 0.044 | 0.044 | 12 | 0 | 17411 |
| 1d_taxi_p3_3000 | pickup | 1 | 1 | 0 | 0.013 | 0.013 | 2 | 0 | 16 | 0.044 | 0.044 | 12 | 0 | 17411 |
| 1d_taxi_p3_3000 | pickup | 1 | 2 | 2 | 0.013 | 0.013 | 3 | 0 | 16 | 0.044 | 0.044 | 12 | 0 | 17411 |
| 1d_taxi_p3_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 15505 |
| 1d_taxi_p3_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 15505 |
| 1d_taxi_p3_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 15505 |
| 1d_taxi_p3_3000 | pickup | 2 | 0 | 1 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 23675 |
| 1d_taxi_p3_3000 | pickup | 2 | 1 | 0 | 0.008 | 0.008 | 2 | 0 | 16 | 0.008 | 0.008 | 12 | 0 | 23675 |
| 1d_taxi_p3_3000 | pickup | 2 | 2 | 2 | 0.008 | 0.008 | 3 | 0 | 16 | 0.008 | 0.008 | 12 | 0 | 23675 |
| 1d_taxi_p3_3000 | drop | 2 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 27206 |
| 1d_taxi_p3_3000 | drop | 2 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 27206 |
| 1d_taxi_p3_3000 | drop | 2 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27206 |
| 1d_taxi_p3_3001 | pickup | 0 | 0 | 0 | 0.004 | 0.004 | 2 | 0 | 17 | 0.002 | 0.002 | 9 | 23 | 13958 |
| 1d_taxi_p3_3001 | pickup | 0 | 1 | 2 | 0.004 | 0.004 | 2 | 0 | 19 | 0.002 | 0.002 | 9 | 23 | 13958 |
| 1d_taxi_p3_3001 | pickup | 0 | 2 | 1 | 0.004 | 0.004 | 2 | 0 | 18 | 0.002 | 0.002 | 9 | 23 | 13958 |
| 1d_taxi_p3_3001 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 12078 |
| 1d_taxi_p3_3001 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 12078 |
| 1d_taxi_p3_3001 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 12078 |
| 1d_taxi_p3_3001 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 22828 |
| 1d_taxi_p3_3001 | pickup | 1 | 1 | 2 | 0.008 | 0.008 | 2 | 0 | 19 | 0.008 | 0.008 | 12 | 0 | 22828 |
| 1d_taxi_p3_3001 | pickup | 1 | 2 | 1 | 0.008 | 0.008 | 2 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 22828 |
| 1d_taxi_p3_3001 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27543 |
| 1d_taxi_p3_3001 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 27543 |
| 1d_taxi_p3_3001 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 27543 |
| 1d_taxi_p3_3002 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.003 | 0.003 | 12 | 2 | 13399 |
| 1d_taxi_p3_3002 | pickup | 0 | 1 | 2 | 0.006 | 0.006 | 4 | 0 | 21 | 0.003 | 0.003 | 12 | 2 | 13399 |
| 1d_taxi_p3_3002 | pickup | 0 | 2 | 1 | 0.006 | 0.006 | 4 | 0 | 18 | 0.003 | 0.003 | 12 | 2 | 13399 |
| 1d_taxi_p3_3002 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 5 | 12165 |
| 1d_taxi_p3_3002 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 5 | 12165 |
| 1d_taxi_p3_3002 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 5 | 12165 |
| 1d_taxi_p3_3002 | pickup | 1 | 0 | 0 | 0.007 | 0.007 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 22934 |
| 1d_taxi_p3_3002 | pickup | 1 | 1 | 2 | 0.007 | 0.007 | 4 | 0 | 21 | 0.008 | 0.008 | 12 | 0 | 22934 |
| 1d_taxi_p3_3002 | pickup | 1 | 2 | 1 | 0.007 | 0.007 | 4 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 22934 |
| 1d_taxi_p3_3002 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 28192 |
| 1d_taxi_p3_3002 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 28192 |
| 1d_taxi_p3_3002 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 28192 |
| 1d_taxi_p3_3003 | pickup | 0 | 0 | 1 | 0.006 | 0.006 | 2 | 0 | 17 | 0.003 | 0.003 | 12 | 10 | 14647 |
| 1d_taxi_p3_3003 | pickup | 0 | 1 | 0 | 0.006 | 0.006 | 2 | 0 | 16 | 0.003 | 0.003 | 12 | 10 | 14647 |
| 1d_taxi_p3_3003 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 3 | 0 | 16 | 0.003 | 0.003 | 12 | 10 | 14647 |
| 1d_taxi_p3_3003 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 2 | 12709 |
| 1d_taxi_p3_3003 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 2 | 12709 |
| 1d_taxi_p3_3003 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 2 | 12709 |
| 1d_taxi_p3_3003 | pickup | 1 | 0 | 1 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 23738 |
| 1d_taxi_p3_3003 | pickup | 1 | 1 | 0 | 0.008 | 0.008 | 2 | 0 | 16 | 0.008 | 0.008 | 12 | 0 | 23738 |
| 1d_taxi_p3_3003 | pickup | 1 | 2 | 2 | 0.008 | 0.008 | 3 | 0 | 16 | 0.008 | 0.008 | 12 | 0 | 23738 |
| 1d_taxi_p3_3003 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 27077 |
| 1d_taxi_p3_3003 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 27077 |
| 1d_taxi_p3_3003 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27077 |
| 1d_taxi_p3_3004 | pickup | 0 | 0 | 0 | 0.007 | 0.007 | 2 | 0 | 17 | 0.005 | 0.005 | 10 | 12 | 13017 |
| 1d_taxi_p3_3004 | pickup | 0 | 1 | 2 | 0.007 | 0.007 | 2 | 0 | 19 | 0.005 | 0.005 | 10 | 12 | 13017 |
| 1d_taxi_p3_3004 | pickup | 0 | 2 | 1 | 0.007 | 0.007 | 2 | 0 | 18 | 0.005 | 0.005 | 10 | 12 | 13017 |
| 1d_taxi_p3_3004 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 13130 |
| 1d_taxi_p3_3004 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 1 | 13130 |
| 1d_taxi_p3_3004 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 1 | 13130 |
| 1d_taxi_p3_3004 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 23289 |
| 1d_taxi_p3_3004 | pickup | 1 | 1 | 2 | 0.008 | 0.008 | 2 | 0 | 19 | 0.008 | 0.008 | 12 | 0 | 23289 |
| 1d_taxi_p3_3004 | pickup | 1 | 2 | 1 | 0.008 | 0.008 | 2 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 23289 |
| 1d_taxi_p3_3004 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 28064 |
| 1d_taxi_p3_3004 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 28064 |
| 1d_taxi_p3_3004 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 28064 |
| 1d_taxi_p3_3005 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.003 | 0.003 | 9 | 10 | 13072 |
| 1d_taxi_p3_3005 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 0 | 21 | 0.003 | 0.003 | 9 | 10 | 13072 |
| 1d_taxi_p3_3005 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 0 | 18 | 0.003 | 0.003 | 9 | 10 | 13072 |
| 1d_taxi_p3_3005 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 2 | 13059 |
| 1d_taxi_p3_3005 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 2 | 13059 |
| 1d_taxi_p3_3005 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 2 | 13059 |
| 1d_taxi_p3_3005 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.007 | 0.007 | 12 | 0 | 22478 |
| 1d_taxi_p3_3005 | pickup | 1 | 1 | 2 | 0.008 | 0.008 | 4 | 0 | 21 | 0.007 | 0.007 | 12 | 0 | 22478 |
| 1d_taxi_p3_3005 | pickup | 1 | 2 | 1 | 0.008 | 0.008 | 4 | 0 | 18 | 0.007 | 0.007 | 12 | 0 | 22478 |
| 1d_taxi_p3_3005 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 1 | 26336 |
| 1d_taxi_p3_3005 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 1 | 26336 |
| 1d_taxi_p3_3005 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 1 | 26336 |
| 1d_taxi_p3_3006 | pickup | 0 | 0 | 1 | 0.006 | 0.006 | 2 | 0 | 17 | 0.003 | 0.003 | 11 | 6 | 13202 |
| 1d_taxi_p3_3006 | pickup | 0 | 1 | 0 | 0.006 | 0.006 | 2 | 0 | 16 | 0.003 | 0.003 | 11 | 6 | 13202 |
| 1d_taxi_p3_3006 | pickup | 0 | 2 | 2 | 0.006 | 0.006 | 3 | 0 | 16 | 0.003 | 0.003 | 11 | 6 | 13202 |
| 1d_taxi_p3_3006 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 5 | 14613 |
| 1d_taxi_p3_3006 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 5 | 14613 |
| 1d_taxi_p3_3006 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 5 | 14613 |
| 1d_taxi_p3_3006 | pickup | 1 | 0 | 1 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 10 | 22302 |
| 1d_taxi_p3_3006 | pickup | 1 | 1 | 0 | 0.008 | 0.008 | 2 | 0 | 16 | 0.008 | 0.008 | 12 | 10 | 22302 |
| 1d_taxi_p3_3006 | pickup | 1 | 2 | 2 | 0.008 | 0.008 | 3 | 0 | 16 | 0.008 | 0.008 | 12 | 10 | 22302 |
| 1d_taxi_p3_3006 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 0 | 27607 |
| 1d_taxi_p3_3006 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 0 | 27607 |
| 1d_taxi_p3_3006 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 27607 |
| 1d_taxi_p3_3007 | pickup | 0 | 0 | 0 | 0.006 | 0.006 | 2 | 0 | 17 | 0.003 | 0.003 | 11 | 12 | 14361 |
| 1d_taxi_p3_3007 | pickup | 0 | 1 | 2 | 0.006 | 0.006 | 2 | 0 | 19 | 0.003 | 0.003 | 11 | 12 | 14361 |
| 1d_taxi_p3_3007 | pickup | 0 | 2 | 1 | 0.006 | 0.006 | 2 | 0 | 18 | 0.003 | 0.003 | 11 | 12 | 14361 |
| 1d_taxi_p3_3007 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 4 | 12082 |
| 1d_taxi_p3_3007 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 4 | 12082 |
| 1d_taxi_p3_3007 | drop | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 4 | 12082 |
| 1d_taxi_p3_3007 | pickup | 1 | 0 | 0 | 0.007 | 0.007 | 2 | 0 | 17 | 0.007 | 0.007 | 12 | 0 | 23516 |
| 1d_taxi_p3_3007 | pickup | 1 | 1 | 2 | 0.007 | 0.007 | 2 | 0 | 19 | 0.007 | 0.007 | 12 | 0 | 23516 |
| 1d_taxi_p3_3007 | pickup | 1 | 2 | 1 | 0.007 | 0.007 | 2 | 0 | 18 | 0.007 | 0.007 | 12 | 0 | 23516 |
| 1d_taxi_p3_3007 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 26352 |
| 1d_taxi_p3_3007 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 26352 |
| 1d_taxi_p3_3007 | drop | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 26352 |
| 1d_taxi_p3_3008 | pickup | 0 | 0 | 0 | 0.005 | 0.005 | 2 | 0 | 17 | 0.003 | 0.003 | 10 | 3 | 13678 |
| 1d_taxi_p3_3008 | pickup | 0 | 1 | 2 | 0.005 | 0.005 | 4 | 0 | 21 | 0.003 | 0.003 | 10 | 3 | 13678 |
| 1d_taxi_p3_3008 | pickup | 0 | 2 | 1 | 0.005 | 0.005 | 4 | 0 | 18 | 0.003 | 0.003 | 10 | 3 | 13678 |
| 1d_taxi_p3_3008 | drop | 0 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 12887 |
| 1d_taxi_p3_3008 | drop | 0 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 12887 |
| 1d_taxi_p3_3008 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 12887 |
| 1d_taxi_p3_3008 | pickup | 1 | 0 | 0 | 0.008 | 0.008 | 2 | 0 | 17 | 0.008 | 0.008 | 12 | 0 | 22830 |
| 1d_taxi_p3_3008 | pickup | 1 | 1 | 2 | 0.008 | 0.008 | 4 | 0 | 21 | 0.008 | 0.008 | 12 | 0 | 22830 |
| 1d_taxi_p3_3008 | pickup | 1 | 2 | 1 | 0.008 | 0.008 | 4 | 0 | 18 | 0.008 | 0.008 | 12 | 0 | 22830 |
| 1d_taxi_p3_3008 | drop | 1 | 0 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 0 | 28346 |
| 1d_taxi_p3_3008 | drop | 1 | 1 | 1 | 0.000 | 0.000 | 2 | 0 | 20 | 0.000 | 0.000 | 0 | 0 | 28346 |
| 1d_taxi_p3_3008 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 2 | 0 | 22 | 0.000 | 0.000 | 0 | 0 | 28346 |
| 1d_taxi_p3_3009 | pickup | 0 | 0 | 1 | 0.005 | 0.005 | 2 | 0 | 17 | 0.004 | 0.004 | 10 | 4 | 13604 |
| 1d_taxi_p3_3009 | pickup | 0 | 1 | 0 | 0.005 | 0.005 | 2 | 0 | 16 | 0.004 | 0.004 | 10 | 4 | 13604 |
| 1d_taxi_p3_3009 | pickup | 0 | 2 | 2 | 0.005 | 0.005 | 3 | 0 | 16 | 0.004 | 0.004 | 10 | 4 | 13604 |
| 1d_taxi_p3_3009 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 7 | 12584 |
| 1d_taxi_p3_3009 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 7 | 12584 |
| 1d_taxi_p3_3009 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 7 | 12584 |
| 1d_taxi_p3_3009 | pickup | 1 | 0 | 1 | 0.009 | 0.009 | 2 | 0 | 17 | 0.009 | 0.009 | 12 | 0 | 22348 |
| 1d_taxi_p3_3009 | pickup | 1 | 1 | 0 | 0.009 | 0.009 | 2 | 0 | 16 | 0.009 | 0.009 | 12 | 0 | 22348 |
| 1d_taxi_p3_3009 | pickup | 1 | 2 | 2 | 0.009 | 0.009 | 3 | 0 | 16 | 0.009 | 0.009 | 12 | 0 | 22348 |
| 1d_taxi_p3_3009 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 2 | 0 | 18 | 0.000 | 0.000 | 0 | 2 | 26639 |
| 1d_taxi_p3_3009 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 2 | 0 | 21 | 0.000 | 0.000 | 0 | 2 | 26639 |
| 1d_taxi_p3_3009 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 17 | 0.000 | 0.000 | 0 | 2 | 26639 |
