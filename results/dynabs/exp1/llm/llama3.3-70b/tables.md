# Experiment 1: tables

Git hash `5046cea`. Domain type: deterministic. 0 runs.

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

"First evaluation with success 0.9" has the resolution of the evaluation interval. In 1a and 1e the Taxi interval is 20,000 steps of a 100,000-step run, so those numbers are limited by it and say little about learning speed; 1b to 1d evaluate every 5,000 steps.

## Per operator

Edge changes are summed over the runs of the row; correct and wrong are against the simulator check.

| condition | setting | operator | final kept variables | edges added / removed / replaced | per reason | correct / wrong | abstract-state-action pairs at the end: needs an other-object variable | undecided (several suspects) | undecided (mixed) | fixed | runs in which the pairs needing an other-object variable are exactly the violating pairs | runs with such a pair that is not a violating pair | violating pairs not found to need an other-object variable | violating pairs | share of ground states in a violating pair | reach (detected pairs / violating pairs) | visited (violating pairs whose abstract state and action appear in the log) | several-suspects constraints left | kept variables found without parents | mismatches compared per log | seconds of the comparison per log | kept variables whose next value could not be compared |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

## Simulator check: violating pairs per kept set

Ground states are counted per operator instance, over the states in which the operator applies. "every Skolem-constant variable" keeps them all: violating pairs left there need an other-object variable, no edge can fix them.

| setting | operator | kept variables | abstract-state-action pairs | violating pairs | share of ground states in a violating pair |
|---|---|---|---|---|---|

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
