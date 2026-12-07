# Experiment 1: tables

Git hash `f24ab7a`. Domain type: deterministic. 2 runs.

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
| 1b | taxi_p1 | 2 | {'no_change': 2} | 2 / 2 / 2 | 0 | 0.95 / 0.975 / 1 | 85049 / 87535 / 90021 (never: 0) | 17.495 / 22.63 / 27.765 | yes | 5000 |

"First evaluation with success 0.9" has the resolution of the evaluation interval. In 1a and 1e the Taxi interval is 20,000 steps of a 100,000-step run, so those numbers are limited by it and say little about learning speed; 1b to 1d evaluate every 5,000 steps.

## Per operator

Edge changes are summed over the runs of the row; correct and wrong are against the simulator check.

| condition | setting | operator | final kept variables | edges added / removed / replaced | per reason | correct / wrong | abstract-state-action pairs at the end: needs an other-object variable | undecided (several suspects) | undecided (mixed) | fixed | runs in which the pairs needing an other-object variable are exactly the violating pairs | runs with such a pair that is not a violating pair | violating pairs not found to need an other-object variable | violating pairs | share of ground states in a violating pair | reach (detected pairs / violating pairs) | visited (violating pairs whose abstract state and action appear in the log) | several-suspects constraints left | kept variables found without parents | mismatches compared per log | seconds of the comparison per log | kept variables whose next value could not be compared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b | taxi_p1 | drop | {'at(taxi,Location), dest(P,Location)': 1, 'at(taxi,Location), delivered(P), dest(P,Location)': 1} | 2 / 0 / 0 | {"one-suspect mismatch on a target's own parents": 2} | 2 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 of 2 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.053 / 0.2525 / 0.313 | none |
| 1b | taxi_p1 | pickup | {'at(P,Location), at(taxi,Location)': 2} | 1 / 0 / 0 | {"one-suspect mismatch on a target's own parents": 1} | 1 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 2 of 2 | 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | no violating pair | no violating pair | none | none | 0 / 0 / 0 | 0.214 / 0.227 / 0.464 | none |

## Simulator check: violating pairs per kept set

Ground states are counted per operator instance, over the states in which the operator applies. "every Skolem-constant variable" keeps them all: violating pairs left there need an other-object variable, no edge can fix them.

| setting | operator | kept variables | abstract-state-action pairs | violating pairs | share of ground states in a violating pair |
|---|---|---|---|---|---|
| taxi_p1 | pickup | every Skolem-constant variable | 3960 | 0 | 0.0 |
| taxi_p1 | pickup | at(P,Location), at(taxi,Location) | 1320 | 0 | 0.0 |
| taxi_p1 | drop | every Skolem-constant variable | 1320 | 0 | 0.0 |
| taxi_p1 | drop | at(taxi,Location), delivered(P), dest(P,Location) | 1320 | 0 | 0.0 |
| taxi_p1 | drop | at(taxi,Location), dest(P,Location) | 1320 | 0 | 0.0 |

## Starting DBNs from the LLM, per generation

| domain | generation | operator | model | temperature | max tokens | context | distinct DBNs | calls | unreadable answers | retries | failures | duplicates | tokens per call | seconds per call | reasoning tokens | answer tokens | token split |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| grabber | 0 | get | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 4318 | 149.9 | 10723 | 2230 | estimated_by_chars |
| grabber | 0 | put | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 1 | 1 | 0 | 0 | 3760 | 127.8 | 12953 | 2086 | estimated_by_chars |
| grabber | 1 | get | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 5047 | 178.9 | 12773 | 2368 | estimated_by_chars |
| grabber | 1 | put | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 3383 | 115.7 | 8131 | 2017 | estimated_by_chars |
| grabber | 2 | get | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 5388 | 178.7 | 13704 | 2460 | estimated_by_chars |
| grabber | 2 | put | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 1 | 1 | 0 | 0 | 3697 | 128.6 | 12368 | 2420 | estimated_by_chars |
| switches | 0 | turn_on | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 2263 | 69.9 | 5715 | 1073 | estimated_by_chars |
| switches | 1 | turn_on | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 4 | 2 | 2 | 0 | 1 | 2840 | 89.8 | 14924 | 2115 | estimated_by_chars |
| switches | 2 | turn_on | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 1 | 1 | 0 | 0 | 2523 | 88.5 | 8787 | 1304 | estimated_by_chars |
| taxi | 0 | pickup | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 3131 | 95.7 | 7698 | 1695 | estimated_by_chars |
| taxi | 0 | drop | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 3453 | 105.8 | 8150 | 2208 | estimated_by_chars |
| taxi | 1 | pickup | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 1 | 1 | 0 | 0 | 3267 | 100.4 | 11360 | 1709 | estimated_by_chars |
| taxi | 1 | drop | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 3377 | 103.7 | 8058 | 2074 | estimated_by_chars |
| taxi | 2 | pickup | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 4 | 0 | 0 | 0 | 1 | 3668 | 114.2 | 12199 | 2472 | estimated_by_chars |
| taxi | 2 | drop | gpt-oss:120b | 0.7 | 16384 | 24576 | 3 | 3 | 0 | 0 | 0 | 0 | 3365 | 109.0 | 8145 | 1949 | estimated_by_chars |

## LLM conditions, per operator

Sums are over the runs of the row. "best" is the candidate placed first in the last round; "all" is every candidate.

| condition | setting | operator | runs | starting candidates | wrong edges added (best / all) | rounds until no several-suspects constraint is left | runs that never got there | several-suspects constraints at the end | LLM picks among several suspects, all: correct / wrong / unconfirmed / no true parent offered | removals, all: removed / harmful / added again | how often the best candidate changed | top two ranked again on their own logs (runs per outcome) | share of the candidate's abstract-state-action pairs that appear in the shared log, last round | scoring (runs) | groups resolved only through a mixed pair (best, last round) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b | taxi_p1 | drop | 2 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 2} | 1 / 1 / 1 | {'shares': 2} | 0 |
| 1b | taxi_p1 | pickup | 2 | 3 / 3 / 3 | 0 / 0 | 1 / 1 / 1 | 0 | 0 / 0 / 0 | 0 / 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | {'holds': 1, 'level': 1} | 1 / 1 / 1 | {'shares': 2} | 0 |

## Scores of the candidates, per round

Ranked by the first five numbers in order; the rest are for comparison only.

| run | operator | round | candidate | place | abstraction share | DBN share | kept variables | unsupported edges | edges | abstraction share (rows) | DBN share (rows) | unresolved groups (earlier rule) | groups resolved only through a mixed pair | distinct (ground state, action) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1b_taxi_p1_3000 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 3 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3923 |
| 1b_taxi_p1_3000 | pickup | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 0 | 11 | 0.000 | 0.000 | 0 | 0 | 3923 |
| 1b_taxi_p1_3000 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 3923 |
| 1b_taxi_p1_3000 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 3 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | drop | 0 | 1 | 2 | 0.000 | 0.000 | 4 | 5 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | drop | 0 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 3 | 4 | 19 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1b_taxi_p1_3000 | pickup | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 0 | 11 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1b_taxi_p1_3000 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 14 | 0.000 | 0.000 | 0 | 0 | 3906 |
| 1b_taxi_p1_3000 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 3 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | drop | 1 | 1 | 2 | 0.000 | 0.000 | 4 | 5 | 20 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3000 | drop | 1 | 2 | 0 | 0.000 | 0.000 | 2 | 0 | 15 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3001 | pickup | 0 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 11 | 0.000 | 0.000 | 0 | 0 | 3903 |
| 1b_taxi_p1_3001 | pickup | 0 | 1 | 0 | 0.000 | 0.000 | 2 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 3903 |
| 1b_taxi_p1_3001 | pickup | 0 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 3903 |
| 1b_taxi_p1_3001 | drop | 0 | 0 | 1 | 0.000 | 0.000 | 3 | 3 | 16 | 0.000 | 0.000 | 0 | 0 | 1303 |
| 1b_taxi_p1_3001 | drop | 0 | 1 | 0 | 0.000 | 0.000 | 3 | 1 | 13 | 0.000 | 0.000 | 0 | 0 | 1303 |
| 1b_taxi_p1_3001 | drop | 0 | 2 | 2 | 0.000 | 0.000 | 4 | 7 | 21 | 0.000 | 0.000 | 0 | 0 | 1303 |
| 1b_taxi_p1_3001 | pickup | 1 | 0 | 2 | 0.000 | 0.000 | 2 | 0 | 11 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1b_taxi_p1_3001 | pickup | 1 | 1 | 0 | 0.000 | 0.000 | 2 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1b_taxi_p1_3001 | pickup | 1 | 2 | 1 | 0.000 | 0.000 | 2 | 0 | 10 | 0.000 | 0.000 | 0 | 0 | 3894 |
| 1b_taxi_p1_3001 | drop | 1 | 0 | 1 | 0.000 | 0.000 | 3 | 3 | 16 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3001 | drop | 1 | 1 | 0 | 0.000 | 0.000 | 3 | 1 | 13 | 0.000 | 0.000 | 0 | 0 | 1320 |
| 1b_taxi_p1_3001 | drop | 1 | 2 | 2 | 0.000 | 0.000 | 4 | 7 | 21 | 0.000 | 0.000 | 0 | 0 | 1320 |
